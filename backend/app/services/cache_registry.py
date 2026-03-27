import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class CacheRegistry:
    def __init__(self, registry_path: Path) -> None:
        self._registry_path = registry_path
        self._lock = Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def get(self, file_hash: str) -> dict[str, Any] | None:
        return self._entries.get(file_hash)

    def upsert(self, file_hash: str, payload: dict[str, Any]) -> None:
        data = dict(payload)
        data["indexed_at"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._entries[file_hash] = data
            self._persist()

    def list_entries(self) -> list[dict[str, Any]]:
        entries = []
        for file_hash, item in self._entries.items():
            row = dict(item)
            row["file_hash"] = file_hash
            entries.append(row)
        entries.sort(key=lambda x: str(x.get("indexed_at", "")), reverse=True)
        return entries

    def clear(self) -> None:
        with self._lock:
            self._entries = {}
            if self._registry_path.exists():
                self._registry_path.unlink()

    def _load(self) -> None:
        if not self._registry_path.exists():
            return
        raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            self._entries = raw

    def _persist(self) -> None:
        self._registry_path.write_text(
            json.dumps(self._entries, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
