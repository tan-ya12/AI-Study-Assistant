import argparse
from pathlib import Path
from typing import Sequence

from chunker import create_chunks
from embedder import create_embeddings
from pdf_processor import extract_text_from_pdf
from vector_store import VectorStore


DEFAULT_PDF_DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "pdfs"


def ingest_pdf(
    pdf_path: Path,
    store: VectorStore,
    user_id: str = "default_user",
) -> int:
    pages = extract_text_from_pdf(pdf_path)
    chunks = create_chunks(pages)
    if not chunks:
        raise ValueError(f"No text chunks were extracted from {pdf_path.name}.")

    chunks = create_embeddings(chunks)
    store.add_chunks(
        chunks=chunks,
        doc_name=pdf_path.name,
        user_id=user_id,
    )
    print(
        f"Ingested {pdf_path.name}: {len(pages)} pages, {len(chunks)} chunks."
    )
    return len(chunks)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs from the study_documents collection."
    )
    parser.add_argument(
        "--user-id",
        default="default_user",
        help="Owner ID to store on every chunk (default: default_user).",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        type=Path,
        help="PDF files to ingest (defaults to all PDFs in Backend/data/pdfs).",
    )
    args = parser.parse_args(argv)

    pdf_paths = args.pdfs or sorted(DEFAULT_PDF_DIRECTORY.glob("*.pdf"))
    if not pdf_paths:
        parser.error(f"No PDF files found in {DEFAULT_PDF_DIRECTORY}.")

    store = VectorStore()
    for pdf_path in pdf_paths:
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, got: {pdf_path}")
        ingest_pdf(pdf_path, store, args.user_id)


if __name__ == "__main__":
    main()
