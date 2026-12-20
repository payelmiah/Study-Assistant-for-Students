# Contributing

Thanks for helping make studying easier! Contributions of any size are welcome: bug reports, docs fixes, new features or better prompts.

## Set up

```bash
git clone https://github.com/payelmiah/Study-Assistant-for-Students.git
cd Study-Assistant-for-Students
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .   # lint
pytest -q      # tests run offline, no API token needed
```

- Keep pull requests focused on one change.
- Add or update tests for behaviour you change. Tests must not call real model APIs; use the `fake_llm` fixture in `tests/conftest.py`.
- Never commit `.env` or API tokens.

## Project layout

```
app/
  api/          FastAPI routes (documents, ask, study endpoints, health)
  services/
    documents.py  PDF/text extraction and chunking
    retrieval.py  BM25 retriever
    llm.py        OpenAI-compatible client (Hugging Face router by default)
    study.py      Summaries, MCQs, exam questions, grounded Q&A
    store.py      In-memory document store
  config.py     Settings from environment variables
tests/          pytest suite
```

## Good first issues

Look for issues labelled `good first issue`. Ideas: more file types (DOCX, PPTX), a German stopword list, or flashcard export (Anki CSV).
