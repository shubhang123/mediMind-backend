# Medbot — Scalable Medical GraphRAG System

Medbot is an advanced Retrieval-Augmented Generation (RAG) system specialized for the medical domain. It combines vector similarity search, BM25 keyword matching, medical entity extraction via spaCy/scispaCy, and NetworkX Knowledge Graphs to deliver highly accurate, hallucination-resistant medical insights powered by the Groq API.

## What's New: The V2 Architecture
The Medbot repository has been completely restructured from a single monolithic `app.py` into a robust, Domain-Driven Design (DDD) inspired Python package architecture. 

### Key Improvements \& Benefits Over V1
1. **Massive Memory & Speed Optimizations**: 
   - V1 stored dense float32 GPU tensors inside JSON documents, massively inflating JSON footprint and server RAM utilization. V2 drops array serialization entirely, relying strictly on the memory-mapped FAISS index.
   - True GPU Batched Tokenization was implemented. V1 tokenized sentences via iterating native Python loops which was incredibly slow. V2 processes document chunk arrays natively in the Hugging Face Tokenizers for immediate embeddings throughput.
   - Reorganized search execution loops and removed slow numpy `.copy()` abstractions.
2. **Centralized Configuration**: All tunable parameters, paths, API Keys, and relevance weights are now gracefully handled via `pydantic-settings` pulling from a `.env` file. You never need to touch a Python file again to tune the system.
3. **Plug-and-Play Infrastructure**: Need to swap BioBERT for OpenAI embeddings? Replace Groq with Llama.cpp? Because of the new `infrastructure/` abstraction layer, you just drop in a class replacement without modifying the presentation (`api/`) or orchestration pipelines (`services/`).
4. **Developer Tooling**: A unified `Makefile` handles environment logic, and a CLI application was built allowing developers to execute operations directly from the terminal.

## Architecture Layout
```
medbot/
├── core/                   # Domain definitions & Configuration
│   ├── config.py           # Global settings (.env loader)
│   └── models.py           # Core dataclasses representing documents & chunks
├── infrastructure/         # External systems & Tool integrations
│   ├── embeddings.py       # Handles BioBERT / PubMedBERT
│   ├── nlp.py              # Handles scispaCy/spaCy entity extraction
│   ├── graph.py            # NetworkX serialization and graph math
│   ├── vector_store.py     # FAISS Index initialization and I/O
│   ├── llm.py              # Groq API conversational client
│   └── search.py           # The SearchEngine handling hybrid algorithm relevance
├── services/               # Orchestration workflows
│   ├── rag.py              # Main MedicalGraphRAG orchestrator unifying the pipeline
│   └── ingestion.py        # PDF extraction and semantic chunking pipelines
├── api/                    # HTTP presentation layer
│   ├── app.py              # FastAPI Bootstrapper with Lifespan context
│   ├── routes.py           # /literature endpoints
│   └── schemas.py          # Strict Pydantic I/O models
└── cli/                    # Command-line Access
    └── main.py             # CLI commands for ingestion and debugging
```

## Quickstart

### 1. Configure the Environment
Copy the example config and add your API Keys:
```bash
cp .env.example .env
# Edit .env and input your GROQ_API_KEY
```

### 2. Run the Application
You can interact with the app via the REST API or the CLI. We have provided `Makefile` aliases for convenience.

**Start the FastAPI Server:**
```bash
make serve
# The API will be available at http://localhost:8000
```

**Ingest medical PDFs:**
Put your medical PDFs inside `./sources` and run:
```bash
make ingest
```

**Search using the CLI:**
```bash
python -m medbot.cli.main search "What are the common symptoms of diabetes?"
```

## How the Search Engine Works
Medbot's retrieval pipeline is uniquely equipped for clinical documents. When you search for "diabetes treatment":
1. **Vector Relevance**: The query is embedded via `BioBERT` and checked against the FAISS index to find semantically similar text chunks.
2. **Lexical Relevance**: (Optional) It checks exact keyword matches via BM25.
3. **Entity Extraction**: It uses `scispaCy` to identify specific medical entities from the query (like conditions, drugs).
4. **Graph Bonus**: The entities are compared to the NetworkX Knowledge graph generated during ingestion. It checks the shortest-path distances between known medical conditions. If graph correlations are very close, the chunk's score is boosted significantly upstream.
5. **Generation**: Top ranked chunks are forwarded into the Groq LLM (e.g. `llama-3.3-70b-versatile`) with a strict clinical instructions prompt, generating the final response.
