"""SQLite document store. Uploaded notes survive a server restart.

Chunks are stored as JSON. The BM25 index is cheap to build, so it is not saved: it is
rebuilt when a document is first used and then kept in a small in-memory cache.
"""
import json
import sqlite3
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.config import get_settings
from app.services.documents import Chunk, chunk_text
from app.services.retrieval import BM25Index

CACHE_SIZE = 32

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    text        TEXT NOT NULL,
    chunks      TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


@dataclass
class StoredDocument:
    id: str
    filename: str
    text: str
    chunks: list[Chunk]
    index: BM25Index = field(repr=False)


@dataclass
class DocumentInfo:
    id: str
    filename: str
    chunk_count: int


class DocumentStore:
    def __init__(self, path: str | None = None) -> None:
        self._path = path
        self._cache: OrderedDict[str, StoredDocument] = OrderedDict()
        self._lock = threading.Lock()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation, so any worker thread can use the store."""
        path = Path(self._path or get_settings().database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
        try:
            with conn:  # commit on success, roll back on error
                conn.execute(_SCHEMA)
                yield conn
        finally:
            conn.close()

    def _remember(self, doc: StoredDocument) -> None:
        with self._lock:
            self._cache[doc.id] = doc
            self._cache.move_to_end(doc.id)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)

    def add(self, filename: str, pages: list[tuple[int | None, str]]) -> StoredDocument:
        s = get_settings()
        chunks = chunk_text(pages, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ValueError("No readable text found in the document.")
        doc = StoredDocument(
            id=uuid.uuid4().hex[:12],
            filename=filename,
            text="\n\n".join(t for _, t in pages),
            chunks=chunks,
            index=BM25Index(chunks),
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, filename, text, chunks, chunk_count) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc.id, filename, doc.text, json.dumps([asdict(c) for c in chunks]), len(chunks)),
            )
        self._remember(doc)
        return doc

    def get(self, doc_id: str) -> StoredDocument | None:
        with self._connect() as conn:
            # Ask the database first: another process may have deleted the document.
            if not conn.execute("SELECT 1 FROM documents WHERE id = ?", (doc_id,)).fetchone():
                return None
            with self._lock:
                cached = self._cache.get(doc_id)
            if cached is None:
                filename, text, raw = conn.execute(
                    "SELECT filename, text, chunks FROM documents WHERE id = ?", (doc_id,)
                ).fetchone()
        if cached is None:
            chunks = [Chunk(**c) for c in json.loads(raw)]
            cached = StoredDocument(doc_id, filename, text, chunks, BM25Index(chunks))
        self._remember(cached)
        return cached

    def all(self) -> list[DocumentInfo]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, filename, chunk_count FROM documents ORDER BY rowid")
            return [DocumentInfo(*row) for row in rows]

    def delete(self, doc_id: str) -> bool:
        with self._connect() as conn:
            deleted = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0
        with self._lock:
            self._cache.pop(doc_id, None)
        return deleted


store = DocumentStore()
