"""Regression tests for bad files, German notes, long notes and messy model replies."""
import json

import pytest

from app.api import document as document_api
from app.services import llm as llm_module
from app.services import study
from app.services.documents import chunk_text
from app.services.llm import HuggingFaceLLM, LLMError
from app.services.retrieval import BM25Index, tokenize

GERMAN = "Die Fotosynthese wandelt Licht um. Die Zelle ist von der Membran und dem Plasma umgeben."


class Reply:
    def __init__(self, text):
        self.text, self.prompt = text, ""

    def complete(self, system, user, max_tokens=800):
        self.prompt = user
        return self.text


def mcq(**changes):
    return {"question": "Q?", "options": ["a", "b", "c", "d"], "answer": "a", **changes}


def test_damaged_pdf_gives_a_clear_error(client):
    resp = client.post("/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert resp.status_code == 422
    assert "damaged" in resp.json()["detail"]


def test_too_large_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(document_api, "MAX_UPLOAD_BYTES", 10)
    resp = client.post("/documents", files={"file": ("x.txt", b"a" * 11, "text/plain")})
    assert resp.status_code == 413


def test_german_filler_words_do_not_match():
    index = BM25Index(chunk_text([(None, GERMAN)]))
    assert index.search("Was ist die Hauptstadt von Frankreich und der Schweiz?") == []
    assert index.search("Was ist die Fotosynthese?")


def test_tokenizer_keeps_accented_words_whole():
    assert tokenize("Größe théorème snake_case") == ["größe", "théorème", "snake", "case"]


def test_long_notes_include_the_end_and_are_flagged():
    llm = Reply("- summary")
    text = "START " + "filler " * 5000 + "THE_END"
    assert study.summarize(text, llm)["shortened"] is True
    assert "START" in llm.prompt and "THE_END" in llm.prompt
    assert len(study._fit_context(text)[0]) <= study.MAX_CONTEXT_CHARS
    assert study.summarize("short notes", llm)["shortened"] is False


def test_json_is_found_despite_other_brackets():
    raw = f"Based on [1] and [see notes]:\n{json.dumps([mcq()])}\nHope that helps [end]."
    assert study.generate_mcqs("notes", 5, Reply(raw))["mcqs"] == [mcq()]


@pytest.mark.parametrize("bad", [
    mcq(options=None), mcq(options="abcd"), mcq(options=["a", "b"]),
    mcq(options=["a", "a", "b", "c"]), mcq(answer="z"), mcq(question=None),
])
def test_malformed_mcqs_never_reach_the_student(bad):
    good = mcq(question="Good?")
    assert study.generate_mcqs("notes", 5, Reply(json.dumps([bad, good])))["mcqs"] == [good]
    with pytest.raises(LLMError):
        study.generate_mcqs("notes", 5, Reply(json.dumps([bad])))


@pytest.mark.parametrize("content", [None, "", "  "])
def test_empty_model_answer_is_an_llm_error(monkeypatch, content):
    class Response:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: Response())
    with pytest.raises(LLMError):
        HuggingFaceLLM("token", "model", "http://example.test").complete("s", "u")
