"""SQLite translation cache (Task 1.4).

Exact-match cache keyed by ``(rom_hash, source_text)`` per
``docs/03-ai-pipelines.md`` §1: a repeat line answers in 0ms without any
LLM call. Thread-safe; async callers wrap the sync methods in
:func:`asyncio.to_thread`.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS translations (
    rom_hash     TEXT NOT NULL,
    source_text  TEXT NOT NULL,
    translation  TEXT NOT NULL,
    speaker      TEXT,
    created_at   REAL NOT NULL,
    PRIMARY KEY (rom_hash, source_text)
)
"""


class TranslationCache:
    """Persistent exact-match dialogue translation cache."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def get(self, rom_hash: str, source_text: str) -> tuple[str, str | None] | None:
        """Return ``(translation, speaker)`` for an exact source line, else None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT translation, speaker FROM translations "
                "WHERE rom_hash = ? AND source_text = ?",
                (rom_hash, source_text),
            ).fetchone()
        if row is None:
            return None
        return row[0], row[1]

    def put(
        self, rom_hash: str, source_text: str, translation: str, speaker: str | None = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO translations (rom_hash, source_text, translation, "
                "speaker, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(rom_hash, source_text) DO UPDATE SET "
                "translation = excluded.translation, speaker = excluded.speaker, "
                "created_at = excluded.created_at",
                (rom_hash, source_text, translation, speaker, time.time()),
            )
            self._conn.commit()

    def clear(self, rom_hash: str | None = None) -> int:
        """Delete cached translations for *rom_hash* (or all ROMs if None)."""
        with self._lock:
            if rom_hash is not None:
                cur = self._conn.execute(
                    "DELETE FROM translations WHERE rom_hash = ?", (rom_hash,)
                )
            else:
                cur = self._conn.execute("DELETE FROM translations")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def __len__(self) -> int:
        with self._lock:
            (n,) = self._conn.execute("SELECT COUNT(*) FROM translations").fetchone()
        return int(n)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> TranslationCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()