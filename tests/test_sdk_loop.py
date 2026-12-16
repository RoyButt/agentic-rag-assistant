"""Full agent loop through the real Anthropic SDK tool runner, against a fake HTTP server."""
import json
from pathlib import Path

import anthropic
import httpx2

from rag_assistant.agent import ask
from rag_assistant.index import DocIndex

DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


def test_tool_runner_round_trip():
    sent = []
    replies = [
        {"content": [{"type": "tool_use", "id": "tu_1", "name": "search_documents",
                      "input": {"query": "lost laptop report"}}], "stop_reason": "tool_use"},
        {"content": [{"type": "text", "text": "Within 1 hour [incident-response.md#3]."}], "stop_reason": "end_turn"},
    ]

    def handler(request):
        sent.append(json.loads(request.content))
        body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "stop_sequence": None,
                "usage": {"input_tokens": 50, "output_tokens": 10}, **replies[len(sent) - 1]}
        return httpx2.Response(200, json=body)

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    answer = ask("How soon must I report a lost laptop?", DocIndex.from_folder(DOCS), client=client)

    assert answer.citations == ["incident-response.md#3"]
    assert [t["name"] for t in sent[0]["tools"]] == ["search_documents", "read_section"]
    assert sent[0]["fallbacks"] == "default"
    tool_result = next(b for b in sent[1]["messages"][-1]["content"] if b["type"] == "tool_result")
    assert "[incident-response.md#" in str(tool_result["content"])   # our tool really ran and its output went back
