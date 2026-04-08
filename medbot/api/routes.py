"""
API routes — separated from the app factory for cleanliness.
"""

from fastapi import APIRouter, HTTPException

from medbot.api.schemas import QueryRequest, QueryResponse

router = APIRouter()

# The RAG system is injected at startup via app.state — see app.py
_rag = None


def set_rag_system(rag):
    """Called once during app lifespan to inject the RAG system."""
    global _rag
    _rag = rag


@router.get("/health")
def health_check():
    """Health check endpoint."""
    doc_count = len(_rag.document_store) if _rag else 0
    vector_count = _rag.vector_store.total if _rag else 0
    return {
        "status": "ok",
        "documents": doc_count,
        "vectors": vector_count,
    }


@router.post("/literature", response_model=QueryResponse)
def search_query(request: QueryRequest):
    """Search medical literature and return an LLM-generated answer."""
    query = request.query
    print(f"Received query: {query}")

    results = _rag.search(query, top_k=5)

    if not results:
        raise HTTPException(status_code=404, detail="No results found.")

    top_chunks = [
        {
            "chunk_id": r.chunk_id,
            "content": r.content,
            "score": r.score,
            "metadata": r.metadata,
        }
        for r in results
    ]

    llm_response = _rag.get_structured_prompt_with_llm(query, results)

    return QueryResponse(
        query=query,
        top_chunks=top_chunks,
        llm_response=llm_response,
    )
