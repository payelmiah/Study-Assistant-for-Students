"""Study features: summaries, MCQs, exam questions and grounded Q&A (RAG).

Each feature uses the configured LLM when a token is set. Without one, it falls back
to a simple extractive method so the API still works offline (and in tests).
"""
import json
import random
import re
from collections import Counter

from app.services.documents import normalize
from app.services.llm import LLM, LLMError, get_llm
from app.services.retrieval import BM25Index, tokenize

MAX_CONTEXT_CHARS = 12000

SYSTEM_PROMPT = (
    "You are a careful study assistant for university students. Use only the material "
    "provided. If the material does not contain the answer, say so plainly."
)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", normalize(text))
    return [p for p in parts if len(p.split()) >= 5]


def _keywords(text: str, n: int = 20) -> list[str]:
    counts = Counter(t for t in tokenize(text) if len(t) > 3 and not t.isdigit())
    return [w for w, _ in counts.most_common(n)]


def _extract_json(raw: str) -> list:
    """Find the first JSON list of objects in the reply, ignoring any text around it."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", raw):
        try:
            value, _ = decoder.raw_decode(raw, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and any(isinstance(v, dict) for v in value):
            return value
    raise LLMError("Model did not return a valid JSON list")


def _fit_context(text: str, limit: int = MAX_CONTEXT_CHARS, parts: int = 8) -> tuple[str, bool]:
    """Shorten long notes to `limit` characters by taking evenly spaced excerpts.

    Cutting at the limit would ignore the end of a long lecture. Returns the text and
    whether it was shortened.
    """
    if len(text) <= limit:
        return text, False
    separator = "\n[...]\n"
    size = (limit - len(separator) * (parts - 1)) // parts
    starts = [round(i * (len(text) - size) / (parts - 1)) for i in range(parts)]
    return separator.join(text[start : start + size] for start in starts), True


def _is_valid_mcq(q) -> bool:
    if not isinstance(q, dict) or not isinstance(q.get("question"), str):
        return False
    options = q.get("options")
    return (
        isinstance(options, list)
        and len(options) == 4
        and all(isinstance(o, str) for o in options)
        and len(set(options)) == 4
        and q.get("answer") in options
    )


# ---------- Summary ----------

def _extractive_summary(text: str, max_sentences: int = 5) -> str:
    sentences = _sentences(text)
    if not sentences:
        return normalize(text)[:500]
    freq = Counter(tokenize(text))
    scored = [
        (sum(freq[t] for t in tokenize(s)) / (len(tokenize(s)) or 1), i, s)
        for i, s in enumerate(sentences)
    ]
    best = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in best)


def summarize(text: str, llm: LLM | None = None) -> dict:
    llm = llm or get_llm()
    if llm is None:
        return {"mode": "offline", "summary": _extractive_summary(text)}
    notes, shortened = _fit_context(text)
    prompt = (
        "Summarize these lecture notes for exam revision. Use short bullet points covering "
        "the key concepts, definitions and relationships.\n\n"
        f"NOTES:\n{notes}"
    )
    summary = llm.complete(SYSTEM_PROMPT, prompt)
    return {"mode": "llm", "summary": summary, "shortened": shortened}


# ---------- Multiple-choice questions ----------

def _offline_mcqs(text: str, n: int, seed: int = 0) -> list[dict]:
    """Cloze-style MCQs: blank out a key term and use other key terms as distractors."""
    rng = random.Random(seed)
    keywords = _keywords(text, 30)
    questions = []
    used = set()
    for sentence in _sentences(text):
        if len(questions) >= n:
            break
        lowered = tokenize(sentence)
        answer = next((k for k in keywords if k in lowered and k not in used), None)
        if not answer:
            continue
        distractors = [k for k in keywords if k != answer and k not in lowered][:6]
        if len(distractors) < 3:
            continue
        options = rng.sample(distractors, 3) + [answer]
        rng.shuffle(options)
        pattern = rf"\b{re.escape(answer)}\b"
        blanked = re.sub(pattern, "_____", sentence, count=1, flags=re.IGNORECASE)
        questions.append(
            {
                "question": f"Fill in the blank: {blanked}",
                "options": options,
                "answer": answer,
                "explanation": sentence,
            }
        )
        used.add(answer)
    return questions


def generate_mcqs(text: str, n: int = 5, llm: LLM | None = None) -> dict:
    llm = llm or get_llm()
    if llm is None:
        return {"mode": "offline", "mcqs": _offline_mcqs(text, n)}
    notes, shortened = _fit_context(text)
    prompt = (
        f"Write {n} multiple-choice questions that test understanding of the notes below. "
        "Return ONLY a JSON list. Each item must have the keys "
        '"question", "options" (list of 4 strings), "answer" (one of the options) '
        'and "explanation".\n\n'
        f"NOTES:\n{notes}"
    )
    items = _extract_json(llm.complete(SYSTEM_PROMPT, prompt, max_tokens=1500))
    valid = [q for q in items if _is_valid_mcq(q)]
    if not valid:
        raise LLMError("Model returned no usable questions, please try again")
    return {"mode": "llm", "mcqs": valid[:n], "shortened": shortened}


# ---------- Exam questions ----------

def generate_exam_questions(text: str, n: int = 5, llm: LLM | None = None) -> dict:
    llm = llm or get_llm()
    if llm is None:
        templates = [
            "Define '{k}' and explain its role in this topic.",
            "Explain how '{k}' relates to '{k2}'. Give an example.",
            "What are the main advantages and limitations of '{k}'?",
            "Describe a situation where '{k}' would be applied, step by step.",
        ]
        kws = _keywords(text, n + 1) or ["the main concept"]
        questions = [
            {"question": templates[i % len(templates)].format(k=k, k2=kws[(i + 1) % len(kws)])}
            for i, k in enumerate(kws[:n])
        ]
        return {"mode": "offline", "exam_questions": questions}
    notes, shortened = _fit_context(text)
    prompt = (
        f"Write {n} exam-style open questions about the notes below, mixing recall, "
        "explanation and application. Return ONLY a JSON list of objects with the keys "
        '"question" and "model_answer".\n\n'
        f"NOTES:\n{notes}"
    )
    items = _extract_json(llm.complete(SYSTEM_PROMPT, prompt, max_tokens=1500))
    return {
        "mode": "llm",
        "exam_questions": [q for q in items if isinstance(q, dict) and "question" in q][:n],
        "shortened": shortened,
    }


# ---------- Grounded Q&A (RAG) ----------

def answer_question(index: BM25Index, question: str, top_k: int = 4,
                    llm: LLM | None = None) -> dict:
    hits = index.search(question, top_k)
    sources = [
        {"ref": i + 1, "chunk_id": c.id, "page": c.page, "score": round(s, 3), "text": c.text}
        for i, (c, s) in enumerate(hits)
    ]
    if not hits:
        return {"mode": "none", "answer": "I couldn't find anything about that in this document.",
                "sources": []}
    llm = llm or get_llm()
    if llm is None:
        return {"mode": "offline", "answer": hits[0][0].text, "sources": sources}
    def _label(s: dict) -> str:
        return f"[{s['ref']}] (page {s['page']})" if s["page"] else f"[{s['ref']}]"

    context = "\n\n".join(f"{_label(s)} {s['text']}" for s in sources)
    prompt = (
        "Answer the question using only the numbered excerpts. Cite the excerpts you use "
        "like [1] or [2]. If they don't contain the answer, say you can't find it in the notes.\n\n"
        f"EXCERPTS:\n{context}\n\nQUESTION: {question}"
    )
    return {"mode": "llm", "answer": llm.complete(SYSTEM_PROMPT, prompt), "sources": sources}
