"""Lightweight BM25 retriever: no model download, no GPU, works fully offline."""
import math
import re
from collections import Counter

from app.services.documents import Chunk

_TOKEN = re.compile(r"[^\W_]+")  # letters and digits, including ä, ß, é
_ENGLISH = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "which",
    "who", "why", "with", "does", "do", "can",
}
# "war" (was) and "hat" (has) are left out: they are meaningful words in English notes.
_GERMAN = {
    "aber", "als", "am", "auch", "auf", "aus", "bei", "beim", "bis", "das", "dass", "dem",
    "den", "der", "des", "die", "dies", "diese", "dieser", "dieses", "durch", "ein", "eine",
    "einem", "einen", "einer", "eines", "er", "es", "für", "haben", "ich", "im", "ist", "kann",
    "man", "mit", "nach", "nicht", "oder", "sich", "sie", "sind", "so", "über", "um", "und",
    "von", "vom", "vor", "warum", "welche", "welcher", "welches", "wenn", "wer", "werden",
    "wie", "wird", "wo", "zu", "zum", "zur", "zwischen",
}
_STOPWORDS = _ENGLISH | _GERMAN


def tokenize(text: str) -> list[str]:
    return [t for t in (m.lower() for m in _TOKEN.findall(text)) if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths, strict=True):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                    score += self.idf[t] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
