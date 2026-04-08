"""
MedicalGraphRAG — top-level orchestrator.

Composes every sub-module into a single entry-point used by the API and CLI.
This preserves the exact same public API as the original monolith.
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

import numpy as np

from medbot.core.config import settings
from medbot.core.models import MedicalDocument, SearchResult
from medbot.infrastructure.embeddings import MedicalEmbeddingModel
from medbot.infrastructure.nlp import MedicalNLP
from medbot.infrastructure.graph import KnowledgeGraph
from medbot.infrastructure.vector_store import VectorStore
from medbot.infrastructure.search import SearchEngine
from medbot.services.ingestion import IngestionPipeline
from medbot.infrastructure.llm import LLMClient


class MedicalGraphRAG:
    """
    Graph-based Retrieval-Augmented Generation for medical documents.

    This class **composes** all sub-systems and exposes high-level methods:
      • ingest_pdf / ingest_text_dataset
      • search
      • get_answer_from_prompt / get_structured_prompt_with_llm
      • save_data / load_existing_data
    """

    def __init__(self, storage_path: str | None = None):
        self.storage_path = Path(storage_path or settings.STORAGE_PATH)
        self.storage_path.mkdir(exist_ok=True)

        # Derived paths
        self._vector_db_path = self.storage_path / "vector_db"
        self._metadata_path = self.storage_path / "metadata.json"
        self._cache_path = self.storage_path / "embeddings_cache.pickle"

        # ── Sub-systems ──────────────────────────────────────────
        print("Loading medical embedding model...")
        self.embedding_model = MedicalEmbeddingModel()

        self.nlp = MedicalNLP()

        self.graph = KnowledgeGraph()
        self.vector_store = VectorStore(self._vector_db_path)

        # Shared mutable state
        self.document_store: Dict[str, MedicalDocument] = {}
        self.chunk_metadata: List[Dict[str, Any]] = []
        self.embeddings_cache_dict: Dict = {}

        # Load persisted data
        self.load_existing_data()

        # Placeholder ontology loading
        self._load_medical_ontology("umls")
        self._load_medical_ontology("snomed_ct")

        # Compose high-level helpers
        self.search_engine = SearchEngine(
            embedding_model=self.embedding_model,
            nlp=self.nlp,
            graph=self.graph,
            vector_store=self.vector_store,
            chunk_metadata=self.chunk_metadata,
        )
        self.ingestion = IngestionPipeline(
            embedding_model=self.embedding_model,
            nlp=self.nlp,
            graph=self.graph,
            vector_store=self.vector_store,
            document_store=self.document_store,
            chunk_metadata=self.chunk_metadata,
        )
        self.llm = LLMClient()

        # Auto-build BM25 index from loaded chunk metadata
        if self.chunk_metadata:
            self.search_engine.build_bm25_index()

    # ── Data Persistence ─────────────────────────────────────────

    def load_existing_data(self) -> None:
        """Load previously ingested data from local storage."""
        try:
            self.vector_store.load()
            self.graph.load()

            if self._metadata_path.exists():
                with open(self._metadata_path, "r") as f:
                    metadata = json.load(f)
                    raw_docs = metadata.get("documents", {})
                    self.chunk_metadata.clear()
                    self.chunk_metadata.extend(metadata.get("chunks", []))
                print(f"Loaded metadata for {len(raw_docs)} documents")

                self.document_store = {
                    doc_id: MedicalDocument(
                        doc_id=doc["doc_id"],
                        title=doc["title"],
                        content=doc["content"],
                        chunks=doc["chunks"],
                        metadata=doc["metadata"],
                        entities=doc["entities"],
                    )
                    for doc_id, doc in raw_docs.items()
                }

            if self._cache_path.exists():
                with open(self._cache_path, "rb") as f:
                    self.embeddings_cache_dict = pickle.load(f)
            else:
                self.embeddings_cache_dict = {}

        except Exception as exc:
            print(f"Error loading existing data: {exc}")
            self.embeddings_cache_dict = {}

    def save_data(self) -> None:
        """Persist all data locally."""
        self.vector_store.save()
        self.graph.save()

        serializable = {
            doc_id: {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "chunks": doc.chunks,
                "metadata": doc.metadata,
                "entities": doc.entities,
            }
            for doc_id, doc in self.document_store.items()
        }

        with open(self._metadata_path, "w") as f:
            json.dump(
                {
                    "documents": serializable,
                    "chunks": self.chunk_metadata,
                    "last_updated": datetime.now().isoformat(),
                },
                f,
                indent=2,
            )

        with open(self._cache_path, "wb") as f:
            pickle.dump(self.embeddings_cache_dict, f)

        print(f"Data saved to {self.storage_path}")

    # ── Public API (backward-compatible) ─────────────────────────

    def ingest_pdf(self, pdf_path: str, force_reprocess: bool = False) -> MedicalDocument:
        doc = self.ingestion.ingest_pdf(pdf_path, force_reprocess)
        self.save_data()
        self.search_engine.build_bm25_index()  # rebuild after new data
        return doc

    def ingest_text_dataset(self, dataset, **kwargs) -> None:
        self.ingestion.ingest_text_dataset(dataset, **kwargs)
        self.save_data()
        self.search_engine.build_bm25_index()  # rebuild after new data

    def search(self, query: str, top_k: int = 5, **kwargs) -> List[SearchResult]:
        return self.search_engine.search(query, top_k=top_k, **kwargs)

    def build_bm25_index(self, dataset, bm25_col: str = "contents") -> None:
        corpus = [doc for doc in dataset[bm25_col]]
        self.search_engine.build_bm25_index(corpus)

    def bm25_search(self, query: str, top_k: int = 5):
        return self.search_engine.bm25_search(query, top_k)

    def get_answer_from_prompt(self, query: str, top_chunks: list) -> str:
        return self.llm.generate(query, top_chunks)

    def get_structured_prompt_with_llm(
        self, query: str, search_results: List[SearchResult]
    ) -> str:
        top_chunks = [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "score": r.score,
                "metadata": r.metadata,
            }
            for r in search_results
        ]
        return self.llm.generate(query, top_chunks)

    def get_structured_prompt(
        self, query: str, search_results: List[SearchResult]
    ) -> str:
        """Generate structured prompt for medical diagnosis (prompt only, no LLM call)."""
        prompt = f"""<medical_context>
You are a medical AI assistant analyzing patient information and medical literature to assist in diagnosis.

## Query
{query}

## Relevant Medical Information
"""
        for i, result in enumerate(search_results, 1):
            prompt += f"""
### Source {i} (Relevance: {result.score:.3f})
**Content:** {result.content}

**Medical Entities Identified:**
"""
            for entity in result.metadata.get("entities", []):
                prompt += f"- {entity['text']} ({entity['label']})\n"

            if result.graph_context:
                prompt += "\n**Related Medical Concepts:**\n"
                for related in result.graph_context.get("related_entities", [])[:5]:
                    prompt += f"- {related}\n"

        prompt += """
</medical_context>

<instructions>
Based on the medical context provided above:

1. **Analyze** the relevant medical information in relation to the query.
2. **Identify** key medical concepts, symptoms, conditions, or treatments mentioned.
3. **Synthesize** the information to provide a comprehensive and structured response.
4. **Consider** differential diagnoses if applicable, and highlight any potential comorbidities.
5. **Note** any important contraindications, warnings, or drug interactions.
6. **Cite** specific sources when making medical claims, ensuring traceability.
7. **Provide Recommendations** for further investigation, tests, or treatments based on the context.

Important Guidelines:
- Be precise and use appropriate medical terminology.
- Acknowledge any limitations or uncertainties in the available information.
- Recommend consultation with healthcare professionals for actual medical decisions.
- Do not provide definitive diagnoses without sufficient evidence.
- Consider patient safety as the top priority.
- Ensure the response is empathetic and patient-centric.
</instructions>

Please provide your detailed medical analysis:"""
        return prompt

    # ── Private Helpers ──────────────────────────────────────────

    @staticmethod
    def _load_medical_ontology(name: str) -> None:
        print(f"Loading medical ontology: {name} (placeholder)")
