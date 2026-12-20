"""Study endpoints: upload notes, ask questions, generate study material."""
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, model_validator

from app.config import get_settings
from app.services import study
from app.services.documents import UnsupportedFileError, extract_text
from app.services.llm import LLMError
from app.services.store import store

router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class StudyRequest(BaseModel):
    """Either paste `content` directly or reference an uploaded document by `doc_id`."""
    content: str | None = Field(None, description="Raw lecture notes text")
    doc_id: str | None = Field(None, description="ID returned by POST /documents")
    n: int = Field(5, ge=1, le=20, description="Number of questions to generate")

    @model_validator(mode="after")
    def _one_source(self):
        if not (self.content and self.content.strip()) and not self.doc_id:
            raise ValueError("Provide either 'content' or 'doc_id'.")
        return self


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(None, ge=1, le=10)


def _text_for(req: StudyRequest) -> str:
    if req.doc_id:
        doc = store.get(req.doc_id)
        if doc is None:
            raise HTTPException(404, f"Document '{req.doc_id}' not found")
        return doc.text
    return req.content


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/documents", status_code=201, tags=["documents"])
async def upload_document(file: UploadFile = File(...)):
    """Upload lecture notes (PDF, TXT or Markdown). Returns a `doc_id` for later requests."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB")
    try:
        pages = extract_text(file.filename or "", data)
        doc = store.add(file.filename or "upload", pages)
    except UnsupportedFileError as exc:
        raise HTTPException(415, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"doc_id": doc.id, "filename": doc.filename, "chunks": len(doc.chunks)}


@router.get("/documents", tags=["documents"])
async def list_documents():
    return [{"doc_id": d.id, "filename": d.filename, "chunks": len(d.chunks)} for d in store.all()]


@router.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
async def delete_document(doc_id: str):
    if not store.delete(doc_id):
        raise HTTPException(404, f"Document '{doc_id}' not found")


@router.post("/ask", tags=["rag"])
async def ask(req: AskRequest):
    """Answer a question grounded in an uploaded document, with cited source passages."""
    doc = store.get(req.doc_id)
    if doc is None:
        raise HTTPException(404, f"Document '{req.doc_id}' not found")
    top_k = req.top_k or get_settings().top_k
    return _run(study.answer_question, doc.index, req.question, top_k)


@router.post("/generate_summary/", tags=["study"])
async def generate_summary(req: StudyRequest):
    return _run(study.summarize, _text_for(req))


@router.post("/generate_mcqs/", tags=["study"])
async def generate_mcqs(req: StudyRequest):
    return _run(study.generate_mcqs, _text_for(req), req.n)


@router.post("/generate_exam_questions/", tags=["study"])
async def generate_exam_questions(req: StudyRequest):
    return _run(study.generate_exam_questions, _text_for(req), req.n)
