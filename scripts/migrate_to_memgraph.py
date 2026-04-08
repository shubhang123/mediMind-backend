#!/usr/bin/env python3
"""
Migrate the knowledge graph from NetworkX pickle -> Memgraph.

Supports resuming after a crash: already-inserted edges are skipped
automatically.  A fresh Bolt session is opened per batch so a dropped
connection never kills the whole run.

Prerequisites:
  1. Memgraph running:   docker run -d -p 7687:7687 --name memgraph memgraph/memgraph
  2. neo4j driver:       pip install neo4j

Usage:
  python scripts/migrate_to_memgraph.py            # first run or resume
  python scripts/migrate_to_memgraph.py --fresh    # wipe and restart
  python scripts/migrate_to_memgraph.py --batch 2000
"""

import pickle
import sys
import time
import argparse
from pathlib import Path

import networkx as nx
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, SessionExpired

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medbot.core.config import settings  # noqa: E402

PICKLE_PATH = ROOT / settings.STORAGE_PATH / "knowledge_graph.pickle"
DEFAULT_BATCH = 2_000
MAX_RETRIES   = 5


def make_driver():
    uri  = f"bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}"
    auth = (
        (settings.MEMGRAPH_USER, settings.MEMGRAPH_PASSWORD)
        if settings.MEMGRAPH_USER else None
    )
    return GraphDatabase.driver(uri, auth=auth)


def run_with_retry(driver, query, batch, retries=MAX_RETRIES):
    """Run a batched Cypher write, reconnecting on dropped connections."""
    for attempt in range(1, retries + 1):
        try:
            with driver.session() as session:
                session.run(query, batch=batch)
            return
        except (ServiceUnavailable, SessionExpired, OSError) as exc:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"  Connection error ({exc}), retry {attempt}/{retries} in {wait}s ...")
            time.sleep(wait)


def count_existing(driver, what: str) -> int:
    cypher = (
        "MATCH (n:Entity) RETURN count(n) AS c"
        if what == "nodes"
        else "MATCH ()-[r:RELATED]->() RETURN count(r) AS c"
    )
    with driver.session() as session:
        return session.run(cypher).single()["c"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh",  action="store_true",
                        help="Wipe Memgraph and start from scratch")
    parser.add_argument("--batch",  type=int, default=DEFAULT_BATCH,
                        help=f"Batch size (default {DEFAULT_BATCH})")
    args = parser.parse_args()

    # ── Load pickle ──────────────────────────────────────────────
    print(f"Loading pickle from {PICKLE_PATH} ...")
    with open(PICKLE_PATH, "rb") as f:
        graph: nx.DiGraph = pickle.load(f)
    print(f"  Nodes : {len(graph.nodes):>12,}")
    print(f"  Edges : {len(graph.edges):>12,}")

    driver = make_driver()

    # Verify connection
    with driver.session() as session:
        session.run("RETURN 1").single()
    print(f"Connected to Memgraph at bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}")

    # ── Optionally wipe ──────────────────────────────────────────
    if args.fresh:
        print("--fresh: wiping existing data ...")
        with driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    # Ensure index
    try:
        with driver.session() as session:
            session.run("CREATE INDEX ON :Entity(name)")
    except Exception:
        pass

    # ── Nodes ────────────────────────────────────────────────────
    already_nodes = count_existing(driver, "nodes")
    nodes = [
        {
            "name":      name,
            "label":     data.get("label", "ENTITY"),
            "frequency": data.get("frequency", 1),
        }
        for name, data in graph.nodes(data=True)
    ]
    total_nodes = len(nodes)

    if already_nodes >= total_nodes:
        print(f"Nodes already fully loaded ({already_nodes:,}) — skipping.")
    else:
        skip = (already_nodes // args.batch) * args.batch
        print(f"Inserting nodes (resuming from {skip:,}) ...")
        t0 = time.time()
        for i in range(skip, total_nodes, args.batch):
            batch = nodes[i : i + args.batch]
            run_with_retry(
                driver,
                """
                UNWIND $batch AS node
                MERGE (n:Entity {name: node.name})
                ON CREATE SET n.label = node.label, n.frequency = node.frequency
                """,
                batch,
            )
            done = min(i + args.batch, total_nodes)
            elapsed = time.time() - t0 or 0.001
            print(f"  {done:>10,} / {total_nodes:,}  ({done/elapsed:,.0f} nodes/s)")

    # ── Edges ─────────────────────────────────────────────────────
    already_edges = count_existing(driver, "edges")
    edges = [
        {"src": src, "dst": dst, "weight": data.get("weight", 1)}
        for src, dst, data in graph.edges(data=True)
    ]
    total_edges = len(edges)

    if already_edges >= total_edges:
        print(f"Edges already fully loaded ({already_edges:,}) — skipping.")
    else:
        # Resume: round down to nearest full batch
        skip = (already_edges // args.batch) * args.batch
        print(f"Inserting edges (resuming from {skip:,}) ...")
        t0 = time.time()
        for i in range(skip, total_edges, args.batch):
            batch = edges[i : i + args.batch]
            run_with_retry(
                driver,
                """
                UNWIND $batch AS edge
                MATCH (a:Entity {name: edge.src}),
                      (b:Entity {name: edge.dst})
                CREATE (a)-[:RELATED {weight: edge.weight}]->(b)
                """,
                batch,
            )
            done  = min(i + args.batch, total_edges)
            elapsed = time.time() - t0 or 0.001
            rate  = done / elapsed
            eta   = (total_edges - done) / rate if rate else 0
            print(
                f"  {done:>12,} / {total_edges:,}  "
                f"({rate:,.0f} edges/s, ETA {eta/60:.1f} min)"
            )

    # ── Verify ───────────────────────────────────────────────────
    n = count_existing(driver, "nodes")
    e = count_existing(driver, "edges")
    print()
    print("=" * 50)
    print(f"  Nodes: {n:,}  (expected {total_nodes:,})")
    print(f"  Edges: {e:,}  (expected {total_edges:,})")
    if n == total_nodes and e == total_edges:
        print("  Migration complete!")
    else:
        remaining_edges = total_edges - e
        print(f"  Partial — {remaining_edges:,} edges remaining.")
        print("  Re-run the script to resume from where it stopped.")
    print("=" * 50)

    driver.close()


if __name__ == "__main__":
    main()
