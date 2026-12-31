import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi import File, UploadFile
from pydantic import BaseModel
from chunker import create_chunks
from embedder import create_embeddings
from pdf_processor import extract_text_from_pdf
from retriever import answer_question, vector_store


logger = logging.getLogger(__name__)
PDF_DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "pdfs"
MAX_UPLOAD_SIZE = 20 * 1024 * 1024
DEFAULT_USER_ID = "default_user"

app = FastAPI()


class QuestionRequest(BaseModel):
    question: str
    user_id: str = "default_user"

class SourceResponse(BaseModel):
    doc: str
    page: int

class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]

class DocumentUploadResponse(BaseModel):
    doc_name: str
    pages: int
    chunks: int

class DocumentSummary(BaseModel):
    doc_name: str
    chunks: int


@app.get("/")
def home():
    return {"message": "AI Study Assistant API is running"}

@app.post("/documents/upload", response_model=DocumentUploadResponse)
def upload_document(file: UploadFile = File(...)):
    raw_filename = file.filename or ""
    doc_name = raw_filename.replace("\\", "/").split("/")[-1]
    if not doc_name or doc_name in {".", ".."} or ".." in doc_name:
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")
    if Path(doc_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    if (file.content_type or "").split(";", 1)[0].strip().lower() != "application/pdf":
        raise HTTPException(status_code=400, detail="Content type must be application/pdf.")

    try:
        contents = file.file.read(MAX_UPLOAD_SIZE + 1)
        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF must be smaller than 20 MB.",
            )

        PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
        pdf_path = PDF_DIRECTORY / doc_name
        pdf_path.write_bytes(contents)

        pages = extract_text_from_pdf(pdf_path)
        chunks = create_chunks(pages)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="The PDF contains no extractable text.",
            )
        chunks = create_embeddings(chunks)

        vector_store.collection.delete(where={"doc_name": doc_name})
        vector_store.add_chunks(
            chunks=chunks,
            doc_name=doc_name,
            user_id=DEFAULT_USER_ID,
        )
        return DocumentUploadResponse(
            doc_name=doc_name,
            pages=len(pages),
            chunks=len(chunks),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to upload and ingest PDF %s.", doc_name)
        raise HTTPException(
            status_code=500,
            detail="Failed to process the uploaded PDF.",
        ) from None


@app.get("/documents", response_model=list[DocumentSummary])
def list_documents():
    try:
        stored_chunks = vector_store.collection.get(include=["metadatas"])
        document_counts: dict[str, int] = {}
        for metadata in stored_chunks["metadatas"] or []:
            if metadata and isinstance(metadata.get("doc_name"), str):
                doc_name = metadata["doc_name"]
                document_counts[doc_name] = document_counts.get(doc_name, 0) + 1

        return [
            DocumentSummary(doc_name=doc_name, chunks=count)
            for doc_name, count in sorted(document_counts.items())
        ]
    except Exception:
        logger.exception("Failed to list stored PDF documents.")
        raise HTTPException(
            status_code=500,
            detail="Failed to list documents.",
        ) from None


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    try:
        result = answer_question(request.question, request.user_id)
        return AnswerResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Failed to process the question."
        )