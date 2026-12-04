"""
Embed chunks and persist a frozen local Chroma collection.

Generic: works for any chunks.jsonl produced by ingest/chunking.
Does not rerank or call an LLM.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_COLLECTION = "multimodal_rag_v1"


@dataclass
class IndexConfig:
    embed_model: str = DEFAULT_EMBED_MODEL
    collection_name: str = DEFAULT_COLLECTION
    chroma_dir: Path = Path("artifacts/chroma/v1")
    batch_size: int = 32


def load_chunks_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _metadata_for_chroma(chunk: dict[str, Any]) -> dict[str, Any]:
    # Chroma metadata values must be str/int/float/bool (no None).
    fig = chunk.get("figure_id")
    return {
        "pdf_name": str(chunk["pdf_name"]),
        "pdf_stem": str(chunk.get("pdf_stem") or ""),
        "page": int(chunk["page"]),
        "page_id": str(chunk["page_id"]),
        "type": str(chunk["type"]),
        "figure_id": str(fig) if fig else "",
        "chunk_index": int(chunk.get("chunk_index") or 0),
        "schema_version": str(chunk.get("schema_version") or ""),
    }


def get_client(chroma_dir: Path) -> chromadb.PersistentClient:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def build_index(
    chunks_path: Path,
    *,
    config: IndexConfig,
    reset: bool = True,
) -> dict[str, Any]:
    chunks = load_chunks_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks in {chunks_path}")

    model = SentenceTransformer(config.embed_model)
    client = get_client(config.chroma_dir)

    if reset:
        try:
            client.delete_collection(config.collection_name)
        except Exception:
            pass

    collection: Collection = client.get_or_create_collection(
        name=config.collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embed_model": config.embed_model,
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [_metadata_for_chroma(c) for c in chunks]

    # Encode in batches for memory safety on 16GB machines.
    embeddings: list[list[float]] = []
    for i in range(0, len(documents), config.batch_size):
        batch = documents[i : i + config.batch_size]
        vecs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embeddings.extend(v.tolist() for v in vecs)

    # Chroma add also in batches.
    for i in range(0, len(ids), config.batch_size):
        collection.add(
            ids=ids[i : i + config.batch_size],
            documents=documents[i : i + config.batch_size],
            metadatas=metadatas[i : i + config.batch_size],
            embeddings=embeddings[i : i + config.batch_size],
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunks_path": str(chunks_path),
        "chroma_dir": str(config.chroma_dir),
        "collection_name": config.collection_name,
        "embed_model": config.embed_model,
        "n_chunks_indexed": collection.count(),
        "distance": "cosine",
        "normalize_embeddings": True,
        "frozen": True,
        "note": "Do not rebuild casually during eval; version a new dir (v2) instead.",
    }
    return manifest


def query_collection(
    query: str,
    *,
    config: IndexConfig,
    n_results: int = 5,
    model: SentenceTransformer | None = None,
) -> dict[str, Any]:
    model = model or SentenceTransformer(config.embed_model)
    client = get_client(config.chroma_dir)
    collection = client.get_collection(config.collection_name)
    qvec = model.encode([query], normalize_embeddings=True)[0].tolist()
    raw = collection.query(
        query_embeddings=[qvec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for i in range(len(raw["ids"][0])):
        hits.append(
            {
                "chunk_id": raw["ids"][0][i],
                "distance": raw["distances"][0][i],
                "text": raw["documents"][0][i],
                "metadata": raw["metadatas"][0][i],
            }
        )
    return {"query": query, "n_results": n_results, "hits": hits}
