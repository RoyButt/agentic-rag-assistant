"""Command line: python -m rag_assistant "question" --docs sample_docs"""
from __future__ import annotations

import argparse
import sys

import anthropic

from .agent import DEFAULT_MODEL, ask
from .index import DocIndex


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag_assistant", description="Agentic RAG over a folder of .md/.txt files.")
    p.add_argument("question", nargs="?", help="Question to ask. Omit for interactive mode.")
    p.add_argument("--docs", default="sample_docs", help="Folder of .md/.txt documents (default: sample_docs)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--search", metavar="QUERY", help="Only run retrieval (no API call) and print the top passages.")
    p.add_argument("-v", "--verbose", action="store_true", help="Show each tool call the agent makes.")
    args = p.parse_args(argv)

    index = DocIndex.from_folder(args.docs)
    print(f"Indexed {len(index.chunks)} passages from {len(index.sources)} documents.\n", file=sys.stderr)

    if args.search:
        for chunk, score in index.search(args.search, k=5):
            print(f"[{chunk.id}] {score:.3f}  {chunk.heading}\n  {chunk.text[:160]}...\n")
        return 0

    def run(question: str) -> None:
        trace = (lambda c: print(f"  -> {c}", file=sys.stderr)) if args.verbose else None
        try:
            answer = ask(question, index, model=args.model, effort=args.effort, on_tool_call=trace)
        except anthropic.AuthenticationError:
            sys.exit("Not signed in. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        except anthropic.APIError as e:
            sys.exit(f"API error: {e}")
        print(answer.text)
        print(f"\nSources: {', '.join(answer.citations) or 'none'}")
        print(f"({len(answer.tool_calls)} tool calls, {answer.input_tokens} in / {answer.output_tokens} out tokens)",
              file=sys.stderr)

    if args.question:
        run(args.question)
        return 0
    print("Ask a question (empty line to quit).")
    while (q := input("\n> ").strip()):
        run(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
