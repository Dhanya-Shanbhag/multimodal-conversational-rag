"""
Build text chunks from all page artifacts under artifacts/ingest/pages/.

Does not embed or write to a vector DB.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest.chunking import (
    DEFAULT_CHUNK_CHARS,
    DEFAULT_CHUNK_OVERLAP,
    OCR_NATIVE_CHAR_MAX,
    build_chunks_from_pages_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk page artifacts")
    parser.add_argument(
        "--pages-dir",
        default=str(ROOT / "artifacts" / "ingest" / "pages"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "ingest" / "chunks.jsonl"),
    )
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    pages_dir = Path(args.pages_dir)
    if not pages_dir.exists():
        print(f"Missing pages dir: {pages_dir}", file=sys.stderr)
        return 1

    chunks = build_chunks_from_pages_dir(
        pages_dir,
        chunk_chars=args.chunk_chars,
        overlap=args.overlap,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    by_type = Counter(c.type for c in chunks)
    by_pdf = Counter(c.pdf_name for c in chunks)
    pages_with_chunks = len({c.page_id for c in chunks})
    char_lens = [len(c.text) for c in chunks]

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pages_dir": str(pages_dir),
        "chunks_path": str(out_path),
        "chunk_chars": args.chunk_chars,
        "overlap": args.overlap,
        "ocr_policy": "include_whenever_page_artifact_has_ocr",
        "ocr_native_char_max_legacy": OCR_NATIVE_CHAR_MAX,
        "n_chunks": len(chunks),
        "n_pages_with_chunks": pages_with_chunks,
        "by_type": dict(by_type),
        "by_pdf": dict(by_pdf),
        "chars_min": min(char_lens) if char_lens else 0,
        "chars_max": max(char_lens) if char_lens else 0,
        "chars_avg": round(sum(char_lens) / len(char_lens), 1) if char_lens else 0,
    }
    manifest_path = out_path.with_name("chunks_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out_path}")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
