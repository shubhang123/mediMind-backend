"""
Knowledge Graph — Memgraph-backed medical entity graph.

All data lives in Memgraph (in-memory graph DB accessible via Bolt).
Scoring uses hub-filtered, edge-weight-aware 1-hop / 2-hop Cypher queries.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from neo4j import GraphDatabase

from medbot.core.config import settings


class KnowledgeGraph:
    """Manages a directed knowledge graph of medical entities in Memgraph."""

    def __init__(self, graph_path: Path | None = None):
        """Initialise the graph client.

        ``graph_path`` is accepted (and ignored) for backward-compat
        with the old pickle-based implementation.
        """
        self._hub_threshold = settings.HUB_DEGREE_THRESHOLD
        self._driver: Optional[GraphDatabase.driver] = None

        # Write buffers — flushed automatically or via flush()
        self._entity_buffer: List[Dict[str, Any]] = []
        self._rel_buffer: List[Dict[str, str]] = []
        self._BUFFER_SIZE = 500

    # ── Connection Management ────────────────────────────────────

    def _connect(self) -> None:
        if self._driver is not None:
            return
        uri = f"bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}"
        auth = (
            (settings.MEMGRAPH_USER, settings.MEMGRAPH_PASSWORD)
            if settings.MEMGRAPH_USER
            else None
        )
        self._driver = GraphDatabase.driver(uri, auth=auth)

    @property
    def driver(self):
        self._connect()
        return self._driver

    def _run(self, query: str, **params):
        """Execute a Cypher query and return a list of records."""
        with self.driver.session() as session:
            return list(session.run(query, **params))

    # ── Persistence (Memgraph is always-on) ──────────────────────

    def load(self, path: Path | None = None) -> None:
        """Connect to Memgraph, ensure index, print stats."""
        try:
            self._connect()
            # Idempotent index creation
            try:
                self._run("CREATE INDEX ON :Entity(name)")
            except Exception:
                pass  # index already exists
            result = self._run("MATCH (n:Entity) RETURN count(n) AS c")
            count = result[0]["c"] if result else 0
            print(f"Connected to Memgraph — {count:,} entity nodes")
        except Exception as exc:
            print(f"⚠ Could not connect to Memgraph: {exc}")
            print("  Start Memgraph:  docker compose up -d memgraph")

    def save(self, path: Path | None = None) -> None:
        """Flush buffered writes. Data already persists in Memgraph."""
        self.flush()

    # ── Entity / Relationship Management ─────────────────────────

    def add_entity(self, text: str, label: str) -> None:
        """Buffer an entity upsert (auto-flushes at buffer limit)."""
        self._entity_buffer.append({"name": text.lower(), "label": label})
        if len(self._entity_buffer) >= self._BUFFER_SIZE:
            self._flush_entities()

    def add_relationship(self, entity1: str, entity2: str) -> None:
        """Buffer a relationship upsert (auto-flushes at buffer limit)."""
        self._rel_buffer.append({"src": entity1.lower(), "dst": entity2.lower()})
        if len(self._rel_buffer) >= self._BUFFER_SIZE:
            self._flush_relationships()

    def flush(self) -> None:
        """Flush all buffered entity/relationship writes to Memgraph."""
        self._flush_entities()
        self._flush_relationships()
        # Invalidate hub-degree cache after writes
        self._is_hub.cache_clear()

    def _flush_entities(self) -> None:
        if not self._entity_buffer:
            return
        batch, self._entity_buffer = self._entity_buffer[:], []
        self._run(
            """
            UNWIND $batch AS e
            MERGE (n:Entity {name: e.name})
            ON CREATE SET n.label = e.label, n.frequency = 1
            ON MATCH  SET n.frequency = n.frequency + 1
            """,
            batch=batch,
        )

    def _flush_relationships(self) -> None:
        if not self._rel_buffer:
            return
        batch, self._rel_buffer = self._rel_buffer[:], []
        self._run(
            """
            UNWIND $batch AS r
            MATCH (a:Entity {name: r.src}), (b:Entity {name: r.dst})
            MERGE (a)-[rel:RELATED]->(b)
            ON CREATE SET rel.weight = 1
            ON MATCH  SET rel.weight = rel.weight + 1
            """,
            batch=batch,
        )

    # ── Scoring Helpers (hub-filtered, weight-aware) ─────────────

    @lru_cache(maxsize=16384)
    def _is_hub(self, node: str) -> bool:
        """Check if a node's degree exceeds the hub threshold (cached)."""
        result = self._run(
            "MATCH (n:Entity {name: $name}) RETURN size((n)--()) AS deg",
            name=node,
        )
        if not result:
            return False
        return result[0]["deg"] > self._hub_threshold

    def calculate_relevance(
        self, query_entities: List[str], chunk_entities: List[str]
    ) -> float:
        """Compute relevance via batch Cypher: exact + 1-hop + 2-hop."""
        # Filter hubs in Python (cached lookups)
        non_hub_q = [e for e in query_entities if not self._is_hub(e)]
        non_hub_c = [e for e in chunk_entities if not self._is_hub(e)]

        score = 0.0

        # Exact entity matches
        exact = set(non_hub_q) & set(non_hub_c)
        score += len(exact) * 1.0

        if not non_hub_q or not non_hub_c:
            return score

        try:
            # ── 1-hop: direct edges ──────────────────────────────
            rows_1 = self._run(
                """
                UNWIND $qents AS qe
                UNWIND $cents AS ce
                WITH qe, ce WHERE qe <> ce
                MATCH (q:Entity {name: qe})-[r:RELATED]-(c:Entity {name: ce})
                RETURN qe, ce, max(r.weight) AS weight
                """,
                qents=non_hub_q,
                cents=non_hub_c,
            )

            found_1hop: set = set()
            for row in rows_1:
                pair = frozenset({row["qe"], row["ce"]})
                if pair not in found_1hop:
                    found_1hop.add(pair)
                    score += float(np.log1p(row["weight"])) * 0.5

            # ── 2-hop: through non-hub intermediary ──────────────
            rows_2 = self._run(
                """
                UNWIND $qents AS qe
                UNWIND $cents AS ce
                WITH qe, ce WHERE qe <> ce
                MATCH (q:Entity {name: qe})-[r1:RELATED]-
                      (mid:Entity)-[r2:RELATED]-
                      (c:Entity {name: ce})
                WHERE mid.name <> qe AND mid.name <> ce
                  AND size((mid)--()) <= $hub_t
                WITH qe, ce,
                     CASE WHEN r1.weight < r2.weight
                          THEN r1.weight ELSE r2.weight END AS min_w
                RETURN qe, ce, max(min_w) AS best_weight
                """,
                qents=non_hub_q,
                cents=non_hub_c,
                hub_t=self._hub_threshold,
            )

            for row in rows_2:
                pair = frozenset({row["qe"], row["ce"]})
                if pair not in found_1hop:  # don't double-count
                    score += float(np.log1p(row["best_weight"])) * 0.15

        except Exception as exc:
            print(f"Graph scoring error: {exc}")

        return score

    # ── Context Retrieval ────────────────────────────────────────

    def get_context(self, entities: List[str]) -> Dict[str, Any]:
        """Return strongest related entities + edges for a set of entities."""
        context: Dict[str, Any] = {
            "related_entities": set(),
            "relationships": [],
        }
        non_hub = [e for e in entities if not self._is_hub(e)]
        if not non_hub:
            context["related_entities"] = []
            return context

        try:
            rows = self._run(
                """
                UNWIND $ents AS ent
                MATCH (n:Entity {name: ent})-[r:RELATED]->(m:Entity)
                WHERE m.name <> n.name AND size((m)--()) <= $hub_t
                RETURN n.name AS src, m.name AS dst, r.weight AS weight
                ORDER BY weight DESC
                LIMIT 25
                """,
                ents=non_hub,
                hub_t=self._hub_threshold,
            )

            per_entity: Dict[str, int] = {}
            for row in rows:
                src = row["src"]
                if per_entity.get(src, 0) >= 5:
                    continue
                per_entity[src] = per_entity.get(src, 0) + 1
                context["related_entities"].add(row["dst"])
                context["relationships"].append(
                    {"from": src, "to": row["dst"], "weight": row["weight"]}
                )
        except Exception as exc:
            print(f"Graph context error: {exc}")

        context["related_entities"] = list(context["related_entities"])
        return context

    # ── Cleanup ──────────────────────────────────────────────────

    def close(self) -> None:
        """Close the Memgraph driver connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
