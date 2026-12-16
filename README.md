# Agentic RAG Assistant

[![tests](https://github.com/RoyButt/agentic-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/RoyButt/agentic-rag-assistant/actions/workflows/tests.yml)

Ask questions about a folder of documents and get short answers with **citations to the exact passage**.
Unlike basic RAG (retrieve once, then answer), Claude runs the retrieval itself: it decides what to search for, searches again for each part of a multi-part question, opens neighbouring sections when a passage is cut off, and says so when the documents don't contain the answer.

The sample documents are the (fictional) security and privacy policies of a small clinic: HIPAA privacy, incident response, access control and staff training.

```
question ─► Claude ──search_documents("lost laptop report")──► TF-IDF index ─► passages [incident-response.md#2] …
              │  ◄────────────────────────────────────────────────────────────┘
              ├──read_section("incident-response.md#3")──► full passage
              ▼
     answer with inline citations ─► citation check (unknown ids dropped)
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ant auth login          # or: export ANTHROPIC_API_KEY=...

python -m rag_assistant "How quickly must a lost laptop be reported, and when do patients have to be notified?" -v
python -m rag_assistant --docs path/to/your/docs     # interactive mode on your own .md/.txt files
python -m rag_assistant --search "MFA"               # retrieval only, no API call
```

`-v` prints every tool call, so you can watch the agent plan its searches.

## How it works

| Part | File | Notes |
|---|---|---|
| Chunking | `rag_assistant/index.py` | Splits by markdown heading, packs paragraphs up to ~900 chars, splits long paragraphs on sentences. Every chunk keeps its heading and a stable id (`file.md#n`) used for citations. |
| Retrieval | `rag_assistant/index.py` | TF-IDF with word bigrams (scikit-learn). Runs anywhere with no embedding service. The agent only depends on `DocIndex.search()`, so pgvector or FAISS can replace it. |
| Agent | `rag_assistant/agent.py` | Claude (`claude-opus-5-5`) through the Anthropic SDK's tool runner, with two tools: `search_documents` and `read_section`. The system prompt requires a citation for every fact and an explicit "not in the documents" when retrieval finds nothing. |
| Guardrails | `rag_assistant/agent.py` | Citations are checked against the index, so made-up ids are dropped. Refusals are handled, and server-side fallbacks retry a declined request on a fallback model within the same call. |
| Tests | `tests/test_rag.py` | Run offline with no API key: chunking, retrieval recall@3 on labelled questions, tool outputs, answer assembly and refusal handling (fake client). |

```bash
pytest -q
```

## Ideas to extend
- Swap TF-IDF for embeddings + pgvector, and compare recall@k on the labelled questions in the tests
- Add PDF ingestion
- Score answers with [llm-eval-harness](https://github.com/RoyButt/llm-eval-harness)

Built by [Rehan Butt](https://www.linkedin.com/in/rehan-butt-589a0519b/). MIT licensed.
