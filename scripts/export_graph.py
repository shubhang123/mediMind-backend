#!/usr/bin/env python3
"""
Export the Memgraph knowledge graph to a portable compressed archive.

Output: medical_rag_storage/graph_export_<timestamp>.tar.gz
  Contains:
    nodes.csv  —  name, label, frequency
    edges.csv  —  src, dst, weight

The archive can be uploaded to Google Drive (or anywhere) and restored
with scripts/import_graph.py on any machine.

Usage:
    python scripts/export_graph.py
    python scripts/export_graph.py --out /tmp/my_export.tar.gz
"""

import csv
import io
import sys
import tarfile
import argparse
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medbot.core.config import settings  # noqa: E402
from neo4j import GraphDatabase            # noqa: E402


def get_driver():
    uri = f"bolt://{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}"
    auth = (
        (settings.MEMGRAPH_USER, settings.MEMGRAPH_PASSWORD)
        if settings.MEMGRAPH_USER
        else None
    )
    return GraphDatabase.driver(uri, auth=auth)


def export(out_path: Path) -> None:
    driver = get_driver()
    with driver.session() as session:
        # ── Nodes ────────────────────────────────────────────────
        print("Reading nodes from Memgraph ...")
        node_rows = session.run(
            "MATCH (n:Entity) RETURN n.name AS name, n.label AS label, n.frequency AS frequency"
        ).data()
        print(f"  {len(node_rows):,} nodes")

        nodes_buf = io.StringIO()
        writer = csv.DictWriter(nodes_buf, fieldnames=["name", "label", "frequency"])
        writer.writeheader()
        writer.writerows(node_rows)

        # ── Edges ────────────────────────────────────────────────
        print("Reading edges from Memgraph ...")
        edge_rows = session.run(
            "MATCH (a:Entity)-[r:RELATED]->(b:Entity) "
            "RETURN a.name AS src, b.name AS dst, r.weight AS weight"
        ).data()
        print(f"  {len(edge_rows):,} edges")

        edges_buf = io.StringIO()
        writer = csv.DictWriter(edges_buf, fieldnames=["src", "dst", "weight"])
        writer.writeheader()
        writer.writerows(edge_rows)

    driver.close()

    # ── Pack into .tar.gz ────────────────────────────────────────
    print(f"Writing archive to {out_path} ...")
    with tarfile.open(out_path, "w:gz") as tar:
        for name, buf in [("nodes.csv", nodes_buf), ("edges.csv", edges_buf)]:
            data = buf.getvalue().encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    size_mb = out_path.stat().st_size / 1e6
    print(f"Done — {out_path.name}  ({size_mb:.1f} MB)")
    print("Upload this file to Google Drive, then restore with:")
    print(f"  python scripts/import_graph.py --src {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Memgraph graph to .tar.gz")
    default_out = (
        Path(settings.STORAGE_PATH)
        / f"graph_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tar.gz"
    )
    parser.add_argument("--out", type=Path, default=default_out, help="Output path")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export(args.out)


if __name__ == "__main__":
    main()
