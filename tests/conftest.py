import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import llm as llm_module
from app.services.store import store

NOTES = """
Photosynthesis is the process by which green plants convert light energy into chemical energy.
It takes place mainly in the chloroplasts, which contain the pigment chlorophyll.
During the light-dependent reactions, water molecules are split and oxygen is released.
The Calvin cycle uses carbon dioxide and ATP to produce glucose in the stroma.
Cellular respiration releases the energy stored in glucose and produces ATP in the mitochondria.
Mitochondria are often called the powerhouse of the cell because they generate most ATP.
Enzymes are proteins that speed up chemical reactions by lowering the activation energy.
Temperature and pH strongly influence how quickly enzymes can catalyse a reaction.
"""


class FakeLLM:
    """Deterministic stand-in for the real model."""

    def __init__(self):
        self.calls = []

    def complete(self, system, user, max_tokens=800):
        self.calls.append(user)
        if "multiple-choice" in user:
            return "Here you go:\n" + json.dumps([
                {"question": "Where does the Calvin cycle occur?",
                 "options": ["Stroma", "Nucleus", "Ribosome", "Cell wall"],
                 "answer": "Stroma", "explanation": "Stated in the notes."},
                {"question": "Broken item", "options": ["a", "b"], "answer": "c"},
            ])
        if "exam-style" in user:
            return json.dumps([{"question": "Explain photosynthesis.", "model_answer": "..."}])
        if "EXCERPTS" in user:
            return "Glucose is produced in the stroma by the Calvin cycle [1]."
        return "- Plants convert light into chemical energy."


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Default every test to offline mode with an empty store."""
    llm_module.set_llm(None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    store._cache.clear()
    yield
    llm_module.set_llm(None)
    store._cache.clear()


@pytest.fixture
def fake_llm():
    fake = FakeLLM()
    llm_module.set_llm(fake)
    return fake


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def notes():
    return NOTES
