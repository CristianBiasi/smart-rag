import json
from pathlib import Path
from threading import Lock
from typing import Any

import faiss
import numpy as np


class VectorStore:
    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir
        self._index_path = self._index_dir / "vectors.index"
        self._metadata_path = self._index_dir / "metadata.json"
        self._lock = Lock()
        self._index: faiss.Index | None = None
        self._metadata: list[dict[str, Any]] = []

        self._index_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        if not vectors:
            return
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata size mismatch")

        matrix = np.array(vectors, dtype="float32")
        faiss.normalize_L2(matrix)

        with self._lock:
            if self._index is None:
                self._index = faiss.IndexFlatIP(matrix.shape[1])

            if matrix.shape[1] != self._index.d:
                raise ValueError(
                    f"Embedding dimension mismatch. Expected {self._index.d}, got {matrix.shape[1]}"
                )

            self._index.add(matrix)
            self._metadata.extend(metadata)
            self._persist()

    def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        if self._index is None or self._index.ntotal == 0:
            return []

        query = np.array([query_vector], dtype="float32")
        faiss.normalize_L2(query)

        with self._lock:
            scores, indices = self._index.search(query, top_k)

        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            item = dict(self._metadata[idx])
            item["score"] = float(score)
            hits.append(item)

        return hits

    def total_chunks(self) -> int:
        return len(self._metadata)

    def list_indexed_files(self) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for item in self._metadata:
            file_name = str(item.get("file_name", "desconhecido"))
            if file_name not in grouped:
                grouped[file_name] = {
                    "file_name": file_name,
                    "chunks_indexed": 0,
                    "indexed_at": item.get("indexed_at"),
                }
            grouped[file_name]["chunks_indexed"] += 1

        rows = list(grouped.values())
        rows.sort(key=lambda x: x["file_name"].lower())
        return rows

    def clear_all(self) -> int:
        removed_chunks = len(self._metadata)
        with self._lock:
            self._index = None
            self._metadata = []
            if self._index_path.exists():
                self._index_path.unlink()
            if self._metadata_path.exists():
                self._metadata_path.unlink()
        return removed_chunks

    def _load(self) -> None:
        if self._index_path.exists():
            self._index = faiss.read_index(str(self._index_path))

        if self._metadata_path.exists():
            self._metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))

    def _persist(self) -> None:
        if self._index is not None:
            faiss.write_index(self._index, str(self._index_path))
        self._metadata_path.write_text(
            json.dumps(self._metadata, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
