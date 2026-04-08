"""
Search Engine — hybrid retrieval with cross-encoder reranking.

Pipeline:
  1. FAISS vector search  → top-N candidates (by cosine similarity)
  2. BM25 lexical search  → top-N candidates (by term matching)
  3. Reciprocal Rank Fusion (RRF) to merge both lists
  4. Entity-overlap + graph bonus (hub-filtered, weight-aware)
  5. Cross-encoder reranking for final precision
"""

from typing import List, Dict, Any, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from medbot.core.config import settings
from medbot.core.models import SearchResult
from medbot.infrastructure.embeddings import MedicalEmbeddingModel
from medbot.infrastructure.nlp import MedicalNLP
from medbot.infrastructure.graph import KnowledgeGraph
from medbot.infrastructure.vector_store import VectorStore


class SearchEngine:
    """Hybrid search: RRF(vector + BM25) → graph rerank → cross-encoder."""

    def __init__(
        self,
        embedding_model: MedicalEmbeddingModel,
        nlp: MedicalNLP,
        graph: KnowledgeGraph,
        vector_store: VectorStore,
        chunk_metadata: List[Dict[str, Any]],
    ):
        self.embedding_model = embedding_model
        self.nlp = nlp
        self.graph = graph
        self.vector_store = vector_store
        self.chunk_metadata = chunk_metadata

        # BM25 state (built lazily)
        self.bm25: BM25Okapi | None = None
        self.bm25_corpus: List[str] = []

        # Cross-encoder (loaded lazily on first search)
        self._cross_encoder: Optional[CrossEncoder] = None

    # ── Lazy Loaders ─────────────────────────────────────────────

    @property
    def cross_encoder(self) -> CrossEncoder:
        if self._cross_encoder is None:
            print(f"Loading cross-encoder: {settings.CROSS_ENCODER_MODEL}...")
            self._cross_encoder = CrossEncoder(settings.CROSS_ENCODER_MODEL)
            print("Cross-encoder ready.")
        return self._cross_encoder

    # ── Main Search Pipeline ─────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_graph: bool = True,
        similarity_threshold: float | None = None,
    ) -> List[SearchResult]:
        threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD

        if self.vector_store.total == 0:
            print("No documents in database. Please ingest documents first.")
            return []

        print(f"Searching: {query}")

        # ── Stage 1: Retrieve candidates from both systems ───────
        retrieval_n = max(top_k * 4, 20)  # fetch plenty for fusion

        # 1a. Vector search
        query_embedding = self.embedding_model.embed_text(query)
        vec_distances, vec_indices = self.vector_store.search(
            query_embedding, retrieval_n
        )

        # 1b. BM25 search (if index is available)
        bm25_results: List[Dict[str, Any]] = []
        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(query.lower().split())
            bm25_top = np.argsort(bm25_scores)[::-1][:retrieval_n]
            bm25_results = [
                {"index": int(idx), "score": float(bm25_scores[idx])}
                for idx in bm25_top
                if bm25_scores[idx] > 0
            ]

        # ── Stage 2: Reciprocal Rank Fusion ──────────────────────
        rrf_k = settings.RRF_K
        rrf_scores: Dict[int, float] = {}

        # Vector ranks
        for rank, idx in enumerate(vec_indices[0]):
            idx = int(idx)
            if 0 <= idx < len(self.chunk_metadata):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

        # BM25 ranks
        for rank, bm25_hit in enumerate(bm25_results):
            idx = bm25_hit["index"]
            if 0 <= idx < len(self.chunk_metadata):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

        # Sort by RRF score → top candidates for detailed scoring
        rrf_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        candidate_indices = [idx for idx, _ in rrf_ranked[: settings.RERANKER_TOP_N * 2]]

        # ── Stage 3: Entity + Graph scoring ──────────────────────
        query_entities = self.nlp.extract_entities(query)
        query_entity_texts = [e["text"].lower() for e in query_entities]
        query_entity_set = set(query_entity_texts)
        print(f"Query entities: {query_entity_texts}")

        # Build a lookup from vec_index → cosine distance
        vec_score_map: Dict[int, float] = {}
        for dist, idx in zip(vec_distances[0], vec_indices[0]):
            vec_score_map[int(idx)] = float(dist)

        scored_candidates: List[Dict[str, Any]] = []
        for idx in candidate_indices:
            chunk = self.chunk_metadata[idx]
            chunk_entity_set = {
                e["text"].lower() for e in chunk.get("entities", [])
            }
            chunk_entity_texts = list(chunk_entity_set)

            # Individual signal scores (raw)
            raw_vector = vec_score_map.get(idx, 0.0)
            raw_rrf = rrf_scores.get(idx, 0.0)

            entity_overlap = len(query_entity_set & chunk_entity_set)
            raw_entity = float(entity_overlap)

            raw_graph = 0.0
            if use_graph and query_entity_texts:
                raw_graph = self.graph.calculate_relevance(
                    query_entity_texts, chunk_entity_texts
                )

            scored_candidates.append(
                {
                    "idx": idx,
                    "chunk": chunk,
                    "chunk_entity_texts": chunk_entity_texts,
                    "raw_vector": raw_vector,
                    "raw_rrf": raw_rrf,
                    "raw_entity": raw_entity,
                    "raw_graph": raw_graph,
                }
            )

        # ── Stage 4: Normalize & combine ─────────────────────────
        if not scored_candidates:
            return []

        self._normalize_and_score(scored_candidates)

        # Filter by threshold on combined score
        scored_candidates = [
            c for c in scored_candidates if c["combined_score"] >= threshold
        ]
        scored_candidates.sort(key=lambda c: c["combined_score"], reverse=True)

        # ── Stage 5: Cross-encoder reranking on top-N ────────────
        rerank_n = min(settings.RERANKER_TOP_N, len(scored_candidates))
        if rerank_n > 0:
            rerank_candidates = scored_candidates[:rerank_n]
            pairs = [
                (query, cand["chunk"]["content"]) for cand in rerank_candidates
            ]
            print(f"Cross-encoder reranking {len(pairs)} candidates...")
            ce_scores = self.cross_encoder.predict(pairs)

            for cand, ce_score in zip(rerank_candidates, ce_scores):
                cand["cross_encoder_score"] = float(ce_score)

            # Final sort: cross-encoder is the authoritative signal
            rerank_candidates.sort(
                key=lambda c: c["cross_encoder_score"], reverse=True
            )
            # Replace the reranked portion
            scored_candidates[:rerank_n] = rerank_candidates

        # ── Build results ────────────────────────────────────────
        results: List[SearchResult] = []
        for cand in scored_candidates[:top_k]:
            chunk = cand["chunk"]
            final_score = cand.get("cross_encoder_score", cand["combined_score"])

            results.append(
                SearchResult(
                    doc_id=chunk["doc_id"],
                    chunk_id=chunk["chunk_id"],
                    content=chunk["content"],
                    score=final_score,
                    metadata={
                        "position": chunk["position"],
                        "entities": chunk.get("entities", []),
                        "vector_score": cand["raw_vector"],
                        "rrf_score": cand["raw_rrf"],
                        "entity_overlap": cand["raw_entity"],
                        "graph_score": cand["raw_graph"],
                        "combined_score": cand["combined_score"],
                        "cross_encoder_score": cand.get("cross_encoder_score"),
                    },
                    graph_context=(
                        self.graph.get_context(cand["chunk_entity_texts"])
                        if use_graph
                        else None
                    ),
                )
            )

        print(f"Found {len(results)} results (threshold={threshold})")
        return results

    # ── Score Normalization ──────────────────────────────────────

    @staticmethod
    def _normalize_and_score(candidates: List[Dict[str, Any]]) -> None:
        """Min-max normalize each signal to [0, 1], then weighted combine."""

        def _min_max(values: List[float]) -> List[float]:
            lo, hi = min(values), max(values)
            span = hi - lo
            if span < 1e-9:
                return [0.5] * len(values)
            return [(v - lo) / span for v in values]

        # Normalize each signal independently
        norm_rrf = _min_max([c["raw_rrf"] for c in candidates])
        norm_entity = _min_max([c["raw_entity"] for c in candidates])
        norm_graph = _min_max([c["raw_graph"] for c in candidates])

        # Weights from config
        w_rrf = settings.VECTOR_WEIGHT + settings.BM25_WEIGHT  # RRF already fuses these
        w_entity = settings.ENTITY_OVERLAP_WEIGHT
        w_graph = settings.GRAPH_BONUS_WEIGHT

        for i, cand in enumerate(candidates):
            cand["combined_score"] = (
                w_rrf * norm_rrf[i]
                + w_entity * norm_entity[i]
                + w_graph * norm_graph[i]
            )

    # ── BM25 Index Management ────────────────────────────────────

    def build_bm25_index(self, corpus: List[str] | None = None) -> None:
        """Build BM25 index from a corpus or from chunk_metadata."""
        if corpus is None:
            corpus = [c["content"] for c in self.chunk_metadata]
        if not corpus:
            print("No corpus available for BM25 index.")
            return
        print(f"Building BM25 index for {len(corpus)} documents...")
        self.bm25_corpus = corpus
        tokenized = [doc.lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)
        print("BM25 index ready.")

    def bm25_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25:
            print("BM25 index not built. Call build_bm25_index() first.")
            return []

        scores = self.bm25.get_scores(query.lower().split())
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"index": int(idx), "score": float(scores[idx]), "content": self.bm25_corpus[idx]}
            for idx in top_indices
        ]
