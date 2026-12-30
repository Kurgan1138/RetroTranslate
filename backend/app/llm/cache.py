"""SQLite translation cache (Task 1.4).

Exact-match cache keyed by ``(rom_hash, source_text)`` per
``docs/03-ai-pipelines.md`` §1: a repeat line answers in 0ms without any
LLM call. Thread-safe; async callers wrap the sync methods in
:func:`asyncio.to_thread`.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS translations (
    rom_hash       TEXT NOT NULL,
    source_text    TEXT NOT NULL,
    translation    TEXT NOT NULL,
    speaker        TEXT,
    created_at     REAL NOT NULL,
    normalized_key TEXT,
    PRIMARY KEY (rom_hash, source_text)
)
"""

_CTRL_LEAD = re.compile(r"^[!v#$@\s\u3000]+")
_CTRL_TRAIL = re.compile(r"[#$@\s\u3000]+$")
_WS_RE = re.compile(r"[\s\u3000]+")


def normalize_cache_key(text: str) -> str:
    """Normalize *text* for fallback cache matching across OCR/script differences."""
    s = _CTRL_LEAD.sub("", text)
    s = _CTRL_TRAIL.sub("", s)
    return _WS_RE.sub("", s)


class TranslationCache:
    """Persistent exact-match dialogue translation cache."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            # Migrate older DBs created before normalized_key existed.
            try:
                self._conn.execute("ALTER TABLE translations ADD COLUMN normalized_key TEXT")
            except sqlite3.OperationalError:
                pass
            rows = self._conn.execute(
                "SELECT rom_hash, source_text FROM translations WHERE normalized_key IS NULL"
            ).fetchall()
            if rows:
                self._conn.executemany(
                    "UPDATE translations SET normalized_key = ? "
                    "WHERE rom_hash = ? AND source_text = ?",
                    [(normalize_cache_key(src), rh, src) for rh, src in rows],
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_translations_norm "
                "ON translations (rom_hash, normalized_key)"
            )
            self._conn.commit()

    def get(self, rom_hash: str, source_text: str) -> tuple[str, str | None] | None:
        """Return ``(translation, speaker)`` for an exact or normalized match, else None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT translation, speaker FROM translations "
                "WHERE rom_hash = ? AND source_text = ?",
                (rom_hash, source_text),
            ).fetchone()
            if row is not None:
                return row[0], row[1]
            nkey = normalize_cache_key(source_text)
            if not nkey:
                return None
            row = self._conn.execute(
                "SELECT translation, speaker FROM translations "
                "WHERE rom_hash = ? AND normalized_key = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (rom_hash, nkey),
            ).fetchone()
        if row is None:
            return None
        return row[0], row[1]

    def put(
        self, rom_hash: str, source_text: str, translation: str, speaker: str | None = None
    ) -> None:
        nkey = normalize_cache_key(source_text)
        with self._lock:
            self._conn.execute(
                "INSERT INTO translations (rom_hash, source_text, translation, "
                "speaker, created_at, normalized_key) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(rom_hash, source_text) DO UPDATE SET "
                "translation = excluded.translation, speaker = excluded.speaker, "
                "created_at = excluded.created_at, normalized_key = excluded.normalized_key",
                (rom_hash, source_text, translation, speaker, time.time(), nkey),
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