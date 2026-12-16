"""Offline tests: chunking, retrieval quality, tools and answer assembly (no API calls)."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rag_assistant.agent import ask, build_tools
from rag_assistant.index import DocIndex, chunk_markdown

DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


@pytest.fixture(scope="module")
def index():
    return DocIndex.from_folder(DOCS)


def test_chunks_keep_headings_and_ids():
    text = "# Title\n\n## Section A\n\nAlpha para.\n\n## Section B\n\nBeta para."
    chunks = chunk_markdown(text, "doc.md")
    assert [c.heading for c in chunks] == ["Section A", "Section B"]
    assert [c.id for c in chunks] == ["doc.md#1", "doc.md#2"]


def test_long_paragraph_is_split_under_limit():
    para = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_markdown(para, "long.md", max_chars=300)
    assert len(chunks) > 5
    assert all(len(c.text) <= 330 for c in chunks)


@pytest.mark.parametrize(
    "query, expected_source",
    [
        ("how long do we have to report a lost laptop", "incident-response.md"),
        ("minimum password length and MFA", "access-control.md"),
        ("phishing simulation clicks follow-up", "employee-training.md"),
        ("patient request copy of record days to respond", "hipaa-privacy-policy.md"),
        ("breach notification deadline media", "incident-response.md"),
    ],
)
def test_retrieval_recall_at_3(index, query, expected_source):
    # The agent reads the top results (and can search again), so recall@3 is the metric that matters.
    assert expected_source in [c.source for c, _ in index.search(query, k=3)]


def test_tools_return_ids_and_handle_unknown(index):
    search, read = build_tools(index)
    out = search.call({"query": "workstation lock inactivity", "top_k": 2})
    assert "[access-control.md#" in out
    assert "No passage" in read.call({"chunk_id": "nope.md#9"})


class FakeRunner:
    def __init__(self, messages):
        self.messages = messages

    def __iter__(self):
        return iter(self.messages)


def _msg(content, stop="end_turn"):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5))


def _client(messages):
    captured = {}

    def tool_runner(**kwargs):
        captured.update(kwargs)
        return FakeRunner(messages)

    return NS(beta=NS(messages=NS(tool_runner=tool_runner))), captured


def test_ask_collects_tool_calls_and_valid_citations(index):
    msgs = [
        _msg([NS(type="tool_use", name="search_documents", input={"query": "report incident"})], "tool_use"),
        _msg([NS(type="text", text="Report within 1 hour [incident-response.md#2]. Ignore [made-up.md#1].")]),
    ]
    client, sent = _client(msgs)
    ans = ask("When must I report an incident?", index, client=client)
    assert ans.citations == ["incident-response.md#2"]          # unknown ids are dropped
    assert ans.tool_calls == ["search_documents(query='report incident')"]
    assert (ans.input_tokens, ans.output_tokens) == (20, 10)
    assert sent["fallbacks"] == "default" and sent["model"] == "claude-opus-5-5"


def test_ask_handles_refusal(index):
    client, _ = _client([_msg([], stop="refusal")])
    ans = ask("anything", index, client=client)
    assert "declined" in ans.text and ans.citations == []


def test_heading_directly_followed_by_text():
    chunks = chunk_markdown("## Reporting\nReport within 1 hour.\n\n## Severity\nThree levels.", "x.md")
    assert [(c.heading, c.text) for c in chunks] == [("Reporting", "Report within 1 hour."), ("Severity", "Three levels.")]
