"""
Ingestion — PDF and dataset ingestion pipelines.
"""

import os
import hashlib
from typing import List, Dict, Any
from datetime import datetime

import numpy as np
import pymupdf  # fitz
from langchain.text_splitter import RecursiveCharacterTextSplitter

from medbot.core.config import settings
from medbot.core.models import MedicalDocument
from medbot.infrastructure.embeddings import MedicalEmbeddingModel
from medbot.infrastructure.nlp import MedicalNLP
from medbot.infrastructure.graph import KnowledgeGraph
from medbot.infrastructure.vector_store import VectorStore


class IngestionPipeline:
    """Handles PDF and dataset ingestion into the RAG system."""

    def __init__(
        self,
        embedding_model: MedicalEmbeddingModel,
        nlp: MedicalNLP,
        graph: KnowledgeGraph,
        vector_store: VectorStore,
        document_store: Dict[str, MedicalDocument],
        chunk_metadata: List[Dict[str, Any]],
    ):
        self.embedding_model = embedding_model
        self.nlp = nlp
        self.graph = graph
        self.vector_store = vector_store
        self.document_store = document_store
        self.chunk_metadata = chunk_metadata

    # ── PDF Ingestion ────────────────────────────────────────────

    def ingest_pdf(
        self, pdf_path: str, force_reprocess: bool = False
    ) -> MedicalDocument:
        """Ingest a PDF document with medical-aware processing."""
        doc_id = hashlib.md5(pdf_path.encode()).hexdigest()

        if doc_id in self.document_store and not force_reprocess:
            print(f"Document {pdf_path} already processed. Use force_reprocess=True.")
            return self.document_store[doc_id]

        print(f"Processing PDF: {pdf_path}")

        # Extract text
        pdf_document = pymupdf.open(pdf_path)
        full_text = "".join(page.get_text() for page in pdf_document)
        print(f"Extracted {len(full_text)} characters from PDF.")

        doc = MedicalDocument(
            doc_id=doc_id,
            title=os.path.basename(pdf_path),
            content=full_text,
            chunks=[],
            metadata={
                "path": pdf_path,
                "pages": len(pdf_document),
                "processed_at": datetime.now().isoformat(),
            },
            entities=[],
        )

        # Extract medical entities (in 100k-char batches for memory)
        print("Extracting medical entities...")
        chunk_size = 100_000
        for i in range(0, len(full_text), chunk_size):
            batch_entities = self.nlp.extract_entities(full_text[i : i + chunk_size])
            for ent in batch_entities:
                self.graph.add_entity(ent["text"], ent["label"])
            doc.entities.extend(batch_entities)
            print(f"  Batch {i // chunk_size + 1}: {len(batch_entities)} entities")

        # Chunk + embed
        chunks = self._chunk_text(full_text, doc_id)
        doc.chunks = chunks

        chunk_texts = [c["content"] for c in chunks]
        embeddings = self.embedding_model.embed_batch(chunk_texts)
        self.vector_store.add(embeddings)

        self.document_store[doc_id] = doc
        print(f"Successfully ingested {pdf_path}")
        return doc

    # ── Dataset Ingestion ────────────────────────────────────────

    def ingest_text_dataset(
        self,
        dataset,
        text_column: str = "content",
        title_column: str | None = "title",
        metadata_columns: list | None = None,
        bm25_column: str = "contents",
    ) -> None:
        """Ingest a HuggingFace text dataset."""
        metadata_columns = metadata_columns or ["id", "title"]
        print(f"Ingesting dataset with {len(dataset)} samples...")

        for i, sample in enumerate(dataset):
            text = sample[text_column]
            title = (
                sample.get(title_column, f"Sample {i + 1}")
                if title_column
                else f"Sample {i + 1}"
            )
            metadata = {col: sample[col] for col in metadata_columns if col in sample}
            doc_id = hashlib.md5(f"medrag_{i}_{title}".encode()).hexdigest()

            if doc_id in self.document_store:
                continue

            print(f"Extracting entities for: {title}")
            doc_entities = self.nlp.extract_entities(text)
            for ent in doc_entities:
                self.graph.add_entity(ent["text"], ent["label"])

            doc = MedicalDocument(
                doc_id=doc_id,
                title=title,
                content=text,
                chunks=[],
                metadata=metadata,
                entities=doc_entities,
            )

            chunks = self._chunk_text(text, doc_id)
            doc.chunks = chunks

            chunk_texts = [c["content"] for c in chunks]
            embeddings = self.embedding_model.embed_batch(chunk_texts)
            self.vector_store.add(embeddings)

            doc.entities.extend(
                ent for chunk in chunks for ent in chunk["entities"]
            )
            self.document_store[doc_id] = doc

        print("Dataset ingestion complete.")

    # ── Text Chunking ────────────────────────────────────────────

    def _chunk_text(
        self, text: str, doc_id: str
    ) -> List[Dict[str, Any]]:
        """Chunk text with medical context awareness."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        raw_chunks = splitter.split_text(text)
        processed: List[Dict[str, Any]] = []

        for i, content in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            entities = self.nlp.extract_entities(content)

            # Update graph with chunk-level entities + relationships
            for ent in entities:
                self.graph.add_entity(ent["text"], ent["label"])
            for j, e1 in enumerate(entities):
                for e2 in entities[j + 1 :]:
                    if abs(e1["start"] - e2["start"]) < 200:
                        self.graph.add_relationship(e1["text"], e2["text"])

            chunk_data = {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "content": content,
                "position": i,
                "entities": entities,
                "metadata": {
                    "char_count": len(content),
                    "entity_count": len(entities),
                },
            }
            processed.append(chunk_data)
            self.chunk_metadata.append(chunk_data)

        return processed
