import argparse
from typing import Sequence

from test_pdf import DEFAULT_PDF_DIRECTORY, ingest_pdf
from vector_store import VectorStore


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Delete and rebuild the study_documents collection from PDFs."
    )
    parser.add_argument(
        "--user-id",
        default="default_user",
        help="Owner ID to store on every chunk (default: default_user).",
    )
    args = parser.parse_args(argv)

    pdf_paths = sorted(DEFAULT_PDF_DIRECTORY.glob("*.pdf"))
    if not pdf_paths:
        parser.error(f"No PDF files found in {DEFAULT_PDF_DIRECTORY}.")

    store = VectorStore()
    store.client.delete_collection(name=store.collection_name)
    store = VectorStore()

    for pdf_path in pdf_paths:
        ingest_pdf(pdf_path, store, args.user_id)


if __name__ == "__main__":
    main()
