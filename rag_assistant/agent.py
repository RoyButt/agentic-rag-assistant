"""Agentic RAG: Claude decides what to search, reads what it needs, then answers with citations.

Unlike single-shot RAG (retrieve once, then answer), the model can reformulate
queries, search several times for multi-part questions, open neighbouring sections,
and say so when the documents don't contain the answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import anthropic
from anthropic import beta_tool

from .index import DocIndex

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You answer questions using only the documents available through your tools.

How to work:
- Call search_documents before answering. For questions with several parts, search for each part.
- If a passage looks relevant but cut off, call read_section on the neighbouring chunk ids.
- Base every factual statement on a passage you retrieved, and cite it inline with its chunk id in square brackets, e.g. [incident-response.md#2].
- If the documents do not contain the answer, say so plainly and do not fill the gap from general knowledge.
- Keep the answer short and direct: lead with the answer, then the supporting details."""

CITATION_RE = re.compile(r"\[([\w.\-]+#\d+)\]")


@dataclass
class Answer:
    text: str
    citations: list[str]
    tool_calls: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def build_tools(index: DocIndex):
    """Tools are closures over the index, so one agent can serve any document set."""

    @beta_tool
    def search_documents(query: str, top_k: int = 4) -> str:
        """Search the document collection and return the most relevant passages with their chunk ids.

        Args:
            query: Keywords or a natural-language question to search for.
            top_k: How many passages to return (1-8).
        """
        hits = index.search(query, k=max(1, min(int(top_k), 8)))
        if not hits:
            return "No matching passages. Try different keywords."
        return "\n\n".join(
            f"[{c.id}] (section: {c.heading}; score {score:.2f})\n{c.text}" for c, score in hits
        )

    @beta_tool
    def read_section(chunk_id: str) -> str:
        """Read one passage in full by its chunk id, e.g. 'access-control.md#3'. Useful for neighbouring chunks.

        Args:
            chunk_id: The id shown in square brackets in search results.
        """
        chunk = index.get(chunk_id)
        if chunk is None:
            return f"No passage with id {chunk_id}. Known documents: {', '.join(index.sources)}"
        return f"[{chunk.id}] (section: {chunk.heading})\n{chunk.text}"

    return [search_documents, read_section]


def ask(
    question: str,
    index: DocIndex,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    max_iterations: int = 8,
    on_tool_call=None,
) -> Answer:
    client = client or anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        tools=build_tools(index),
        messages=[{"role": "user", "content": question}],
        output_config={"effort": effort},
        # If a safety classifier declines, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        max_iterations=max_iterations,
    )

    tool_calls: list[str] = []
    final = None
    usage_in = usage_out = 0
    for message in runner:
        final = message
        usage_in += message.usage.input_tokens
        usage_out += message.usage.output_tokens
        for block in message.content:
            if block.type == "tool_use":
                call = f"{block.name}({', '.join(f'{k}={v!r}' for k, v in block.input.items())})"
                tool_calls.append(call)
                if on_tool_call:
                    on_tool_call(call)

    if final is None:
        raise RuntimeError("The model returned no messages.")
    if final.stop_reason == "refusal":
        text = "The request was declined by the model's safety system."
    else:
        text = "\n".join(b.text for b in final.content if b.type == "text").strip()

    cited = [cid for cid in dict.fromkeys(CITATION_RE.findall(text)) if index.get(cid)]
    return Answer(text, cited, tool_calls, final.stop_reason, usage_in, usage_out)
