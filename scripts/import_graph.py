#!/usr/bin/env python3
"""
Import a graph archive (produced by scripts/export_graph.py) into Memgraph.

Accepts a local .tar.gz file. Download from Google Drive first, then run:

    python scripts/import_graph.py --src graph_export_20260408_120000.tar.gz

Options:
    --src   Path to the .tar.gz archive            (required)
    --clear Clear existing graph before import     (default: true)
    --batch Batch size for Cypher writes            (default: 10000)
"""

import csv
import io
import sys
import tarfile
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medbot.core.config import settings  # noqa: E402
from neo4j import GraphDatabase            # noqa: E402

BATCH_SIZE_DEFAULT = 10_000


def get_driver():
    uri = f"bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}"
    auth = (
        (settings.MEMGRAPH_USER, settings.MEMGRAPH_PASSWORD)
        if settings.MEMGRAPH_USER
        else None
    )
    return GraphDatabase.driver(uri, auth=auth)


def import_graph(src: Path, clear: bool, batch_size: int) -> None:
    if not src.exists():
        print(f"Error: file not found: {src}")
        sys.exit(1)

    # ── Read archive ─────────────────────────────────────────────
    print(f"Reading archive: {src}  ({src.stat().st_size / 1e6:.1f} MB)")
    with tarfile.open(src, "r:gz") as tar:
        nodes_text = tar.extractfile("nodes.csv").read().decode("utf-8")
        edges_text = tar.extractfile("edges.csv").read().decode("utf-8")

    node_rows = list(csv.DictReader(io.StringIO(nodes_text)))
    edge_rows = list(csv.DictReader(io.StringIO(edges_text)))
    print(f"  {len(node_rows):,} nodes, {len(edge_rows):,} edges to import")

    driver = get_driver()
    with driver.session() as session:
        session.run("RETURN 1 AS ok").single()
        print(f"Connected to Memgraph at bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}")

        if clear:
            print("Clearing existing graph ...")
            session.run("MATCH (n) DETACH DELETE n")

        # Ensure index
        try:
            session.run("CREATE INDEX ON :Entity(name)")
        except Exception:
            pass

        # ── Insert nodes ─────────────────────────────────────────
        print(f"Inserting {len(node_rows):,} nodes ...")
        for i in range(0, len(node_rows), batch_size):
            batch = [
                {
                    "name": r["name"],
                    "label": r.get("label", "ENTITY"),
                    "frequency": int(r.get("frequency") or 1),
                }
                for r in node_rows[i : i + batch_size]
            ]
            session.run(
                """
                UNWIND $batch AS node
                CREATE (n:Entity {
                    name: node.name,
                    label: node.label,
                    frequency: node.frequency
                })
                """,
                batch=batch,
            )
            done = min(i + batch_size, len(node_rows))
            print(f"  nodes {done:>10,} / {len(node_rows):,}")

        # ── Insert edges ─────────────────────────────────────────
        print(f"Inserting {len(edge_rows):,} edges ...")
        for i in range(0, len(edge_rows), batch_size):
            batch = [
                {
                    "src": r["src"],
                    "dst": r["dst"],
                    "weight": int(r.get("weight") or 1),
                }
                for r in edge_rows[i : i + batch_size]
            ]
            session.run(
                """
                UNWIND $batch AS edge
                MATCH (a:Entity {name: edge.src}),
                      (b:Entity {name: edge.dst})
                CREATE (a)-[:RELATED {weight: edge.weight}]->(b)
                """,
                batch=batch,
            )
            done = min(i + batch_size, len(edge_rows))
            pct = 100 * done / len(edge_rows)
            print(f"  edges {done:>12,} / {len(edge_rows):,}  ({pct:.1f}%)")

        # ── Verify ───────────────────────────────────────────────
        n = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        e = session.run("MATCH ()-[r:RELATED]->() RETURN count(r) AS c").single()["c"]
        print()
        print("=" * 50)
        print("Import complete!")
        print(f"  Nodes: {n:,}  (expected {len(node_rows):,})")
        print(f"  Edges: {e:,}  (expected {len(edge_rows):,})")
        ok = n == len(node_rows) and e == len(edge_rows)
        print("  OK - counts match" if ok else "  WARNING - count mismatch")
        print("=" * 50)

    driver.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a graph .tar.gz into Memgraph")
    parser.add_argument("--src", type=Path, required=True, help="Path to .tar.gz archive")
    parser.add_argument("--no-clear", dest="clear", action="store_false",
                        help="Skip clearing existing data before import")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE_DEFAULT, help="Batch size")
    parser.set_defaults(clear=True)
    args = parser.parse_args()
    import_graph(args.src, args.clear, args.batch)


if __name__ == "__main__":
    main()
