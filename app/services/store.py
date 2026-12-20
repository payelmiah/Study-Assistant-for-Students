"""In-memory document store. Documents live for the lifetime of the server process."""
import uuid
from dataclasses import dataclass, field

from app.config import get_settings
from app.services.documents import Chunk, chunk_text
from app.services.retrieval import BM25Index


@dataclass
class StoredDocument:
    id: str
    filename: str
    text: str
    chunks: list[Chunk]
    index: BM25Index = field(repr=False)


class DocumentStore:
    def __init__(self) -> None:
        self._docs: dict[str, StoredDocument] = {}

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
        self._docs[doc.id] = doc
        return doc

    def get(self, doc_id: str) -> StoredDocument | None:
        return self._docs.get(doc_id)

    def all(self) -> list[StoredDocument]:
        return list(self._docs.values())

    def delete(self, doc_id: str) -> bool:
        return self._docs.pop(doc_id, None) is not None


store = DocumentStore()
