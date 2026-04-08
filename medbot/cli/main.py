"""
CLI entry-point for ingestion and one-off searches.

Usage:
    python -m medbot.cli ingest          # ingest PDFs from SOURCES_PATH
    python -m medbot.cli search "query"  # run a search
"""

import os
import sys
import json

from medbot.core.config import settings
from medbot.services.rag import MedicalGraphRAG


def cmd_ingest():
    """Ingest all PDFs from the configured sources directory."""
    rag = MedicalGraphRAG()
    sources = settings.SOURCES_PATH
    pdf_files = [f for f in os.listdir(sources) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"No PDF files found in {sources}")
        return

    for pdf in pdf_files:
        path = os.path.join(sources, pdf)
        print(f"\n{'='*60}")
        rag.ingest_pdf(path)

    rag.save_data()
    print("\nIngestion complete!")


def cmd_search(query: str):
    """Run a search and print results."""
    rag = MedicalGraphRAG()
    results = rag.search(query, top_k=3)

    if not results:
        print("No results found.")
        return

    top_chunks = [
        {
            "chunk_id": r.chunk_id,
            "content": r.content,
            "score": r.score,
            "metadata": r.metadata,
        }
        for r in results
    ]

    llm_response = rag.get_answer_from_prompt(query, top_chunks)
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")
    print(llm_response)


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m medbot.cli [ingest|search] [args]")
        sys.exit(1)

    command = sys.argv[1]
    if command == "ingest":
        cmd_ingest()
    elif command == "search":
        if len(sys.argv) < 3:
            print("Usage: python -m medbot.cli search \"your query here\"")
            sys.exit(1)
        cmd_search(sys.argv[2])
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
