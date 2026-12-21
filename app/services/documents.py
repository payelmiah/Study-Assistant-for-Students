"""Text extraction and chunking for lecture notes."""
import io
import re
from dataclasses import dataclass

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


class UnsupportedFileError(ValueError):
    pass


class UnreadableFileError(ValueError):
    pass


@dataclass
class Chunk:
    id: int
    text: str
    page: int | None = None


def extract_text(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text) pairs. Page is None for plain text."""
    name = filename.lower()
    if name.endswith(".pdf"):
        import pdfplumber

        pages = []
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for number, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append((number, text))
        except Exception as exc:  # the PDF parser raises many different error types
            raise UnreadableFileError(
                "Could not read this PDF. It may be damaged or password-protected."
            ) from exc
        return pages
    if name.endswith((".txt", ".md")):
        return [(None, data.decode("utf-8-sig", errors="replace"))]
    raise UnsupportedFileError(
        f"Unsupported file type: {filename}. Use one of {', '.join(SUPPORTED_EXTENSIONS)}."
    )


def normalize(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphens from PDFs
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join hyphenated line breaks
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(
    pages: list[tuple[int | None, str]], chunk_size: int = 120, overlap: int = 30
) -> list[Chunk]:
    """Split text into overlapping word windows, keeping track of the source page."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be > 0 and 0 <= overlap < chunk_size")
    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for page, raw in pages:
        words = normalize(raw).split()
        start = 0
        while start < len(words):
            window = words[start : start + chunk_size]
            chunks.append(Chunk(id=len(chunks), text=" ".join(window), page=page))
            if start + chunk_size >= len(words):
                break
            start += step
    return chunks
