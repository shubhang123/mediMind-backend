"""
FastAPI application factory with modern lifespan management.

Start with:
    uvicorn medbot.api.app:app --host 0.0.0.0 --port 8000 --reload
Or simply:
    make serve
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from medbot.core.config import settings
from medbot.services.rag import MedicalGraphRAG
from medbot.api.routes import router, set_rag_system


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the RAG system once at startup, tear down on shutdown."""
    print("Initializing MedicalGraphRAG system...")
    rag_system = MedicalGraphRAG()
    set_rag_system(rag_system)

    if rag_system.vector_store.total == 0:
        print(
            "Warning: No documents in the database. "
            "Please ingest documents before querying."
        )

    yield  # app is now running

    print("Shutting down — saving data...")
    rag_system.save_data()
    rag_system.graph.close()


app = FastAPI(
    title="MedBot API",
    description="Medical Document Retrieval with GraphRAG + Vector DB",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
