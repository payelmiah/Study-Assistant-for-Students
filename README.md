# AI Study Assistant

[![CI](https://github.com/payelmiah/Study-Assistant-for-Students/actions/workflows/ci.yml/badge.svg)](https://github.com/payelmiah/Study-Assistant-for-Students/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

An open-source, self-hostable API that turns your lecture notes into study material, and answers questions **from your own notes with cited sources** (retrieval-augmented generation, RAG).

Most AI study tools are closed, paid, and send your course material to a proprietary service. This one is free, runs on open models through Hugging Face (or any OpenAI-compatible server, including a local one), and even works fully **offline** with no API key.

## Features

| Feature | Endpoint | With an LLM | Offline (no key) |
|---|---|---|---|
| Upload notes (PDF, TXT, MD) | `POST /documents` | ✓ | ✓ |
| Ask questions, get cited answers (RAG) | `POST /ask` | Answer written from retrieved passages, with `[1]` `[2]` citations and page numbers | Returns the best-matching passages |
| Summaries | `POST /generate_summary/` | Bullet-point revision summary | Extractive summary |
| Multiple-choice questions | `POST /generate_mcqs/` | Structured JSON, validated | Fill-in-the-blank MCQs from key terms |
| Exam questions | `POST /generate_exam_questions/` | Questions with model answers | Template questions from key concepts |

## How it works

```
PDF / notes ──► extract text (per page) ──► chunk (overlapping windows) ──► SQLite + BM25 index
                                                                              │
question ─────────────────────────────────────────────────► retrieve top-k chunks
                                                                              │
                                          LLM answers using only those chunks, citing [n]
```

Uploaded notes are saved in a local SQLite file, so they are still there after a restart. Retrieval uses BM25 with English and German stopwords, so there's no embedding model to download and it runs on any laptop. The LLM client speaks the OpenAI chat-completions format, so you can point it at Hugging Face Inference Providers, Ollama, vLLM, or another compatible server.

## Getting started

### 1. Install

```bash
git clone https://github.com/payelmiah/Study-Assistant-for-Students.git
cd Study-Assistant-for-Students
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure (optional)

```bash
cp .env.example .env
```

Set `HF_TOKEN` to a [Hugging Face access token](https://huggingface.co/settings/tokens) to use an LLM. Leave it empty to run in offline mode.

To use a local model with [Ollama](https://ollama.com) instead:

```env
HF_TOKEN=ollama
HF_BASE_URL=http://localhost:11434/v1
HF_MODEL=llama3.1
```

### 3. Run

```bash
python run.py
```

Open the interactive API docs at **http://127.0.0.1:8000/docs**.

### Or with Docker

```bash
docker build -t study-assistant .
docker run -p 8000:8000 --env-file .env -e DATABASE_PATH=/data/study.db -v study-data:/data study-assistant
```

## Example

```bash
# Upload lecture notes
curl -F "file=@lecture3.pdf" http://127.0.0.1:8000/documents
# {"doc_id": "62b203f4a12b", "filename": "lecture3.pdf", "chunks": 42}

# Ask a question about them
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "62b203f4a12b", "question": "How does backpropagation compute gradients?"}'

# Generate 5 MCQs from the same document
curl -X POST http://127.0.0.1:8000/generate_mcqs/ \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "62b203f4a12b", "n": 5}'
```

Every study endpoint also accepts raw text: `{"content": "your notes here"}`.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | *(empty)* | API token. Empty = offline mode. `HUGGINGFACE_API_KEY` also works. |
| `HF_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Chat model to use |
| `HF_BASE_URL` | `https://router.huggingface.co/v1` | Any OpenAI-compatible endpoint |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `120` / `30` | Chunk length and overlap, in words |
| `TOP_K` | `4` | Passages retrieved per question |
| `DATABASE_PATH` | `data/study.db` | SQLite file for uploaded notes |

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q        # runs offline, no token needed
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the project layout and guidelines.

## Roadmap

- [x] Persistent storage (SQLite) so documents survive restarts
- [ ] Hybrid retrieval (BM25 + embeddings)
- [ ] Simple web UI for uploading notes and practising questions
- [ ] Full German and multilingual support (German stopwords are done)
- [ ] Flashcard export (Anki CSV)
- [ ] Evaluation suite for answer faithfulness and question quality

## Limitations

- There is no login, and notes are stored unencrypted in the SQLite file. Run it on your own machine, not on the public internet.
- Scanned PDFs without a text layer are not supported (no OCR).
- With an LLM, notes over 12,000 characters are shortened to evenly spaced excerpts for summaries and questions. The response then says `"shortened": true`. `/ask` always searches the full document.
- Generated questions can contain mistakes, so always check them against your course material.

## License

[MIT](LICENSE) © Payel Miah
