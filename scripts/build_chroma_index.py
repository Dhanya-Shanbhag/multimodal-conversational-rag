"""
Build a frozen Chroma index from artifacts/ingest/chunks.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.embed_index import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, IndexConfig, build_index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chunks",
        default=str(ROOT / "artifacts" / "ingest" / "chunks.jsonl"),
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(ROOT / "artifacts" / "chroma" / "v1"),
    )
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not delete existing collection first (default rebuilds cleanly)",
    )
    args = parser.parse_args()

    config = IndexConfig(
        embed_model=args.embed_model,
        collection_name=args.collection,
        chroma_dir=Path(args.chroma_dir),
        batch_size=args.batch_size,
    )
    manifest = build_index(
        Path(args.chunks),
        config=config,
        reset=not args.no_reset,
    )
    out = Path(args.chroma_dir) / "index_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
