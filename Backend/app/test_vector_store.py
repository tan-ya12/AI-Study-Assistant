from uuid import NAMESPACE_URL, uuid5

import chromadb

from vector_store import VectorStore


def test_collection_uses_cosine_and_search_is_user_scoped(tmp_path):
    store = VectorStore(persist_directory=tmp_path / "chroma")

    assert store.collection.metadata["hnsw:space"] == "cosine"

    store.add_chunks(
        chunks=[{"text": "Alice's notes", "embedding": [1.0, 0.0], "page_number": 1}],
        doc_name="notes.pdf",
        user_id="alice",
    )
    store.add_chunks(
        chunks=[{"text": "Bob's notes", "embedding": [1.0, 0.0], "page_number": 1}],
        doc_name="bob-notes.pdf",
        user_id="bob",
    )

    results = store.search([1.0, 0.0], user_id="alice", top_k=5)

    assert [result["text"] for result in results] == ["Alice's notes"]
    assert results[0]["id"] == "notes.pdf_1_0"
    assert results[0]["metadata"] == {
        "document_id": uuid5(
            NAMESPACE_URL,
            "ai-study-assistant:alice:notes.pdf",
        ).hex,
        "doc_name": "notes.pdf",
        "filename": "notes.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "user_id": "alice",
    }

    store.delete_document(results[0]["metadata"]["document_id"])

    assert store.search([1.0, 0.0], user_id="alice", top_k=5) == []
    assert store.search([1.0, 0.0], user_id="bob", top_k=5)[0]["text"] == "Bob's notes"


def test_reingesting_document_removes_stale_chunks(tmp_path):
    store = VectorStore(persist_directory=tmp_path / "chroma")

    store.add_chunks(
        chunks=[
            {"text": "First", "embedding": [1.0, 0.0], "page_number": 1},
            {"text": "Second", "embedding": [0.0, 1.0], "page_number": 1},
        ],
        doc_name="notes.pdf",
        user_id="alice",
    )
    store.add_chunks(
        chunks=[{"text": "Updated", "embedding": [1.0, 0.0], "page_number": 1}],
        doc_name="notes.pdf",
        user_id="alice",
    )

    results = store.search([1.0, 0.0], user_id="alice", top_k=5)

    assert [result["text"] for result in results] == ["Updated"]


def test_non_cosine_collection_is_preserved_when_migrating(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    legacy = client.create_collection(name="study_documents")
    legacy.add(ids=["old"], documents=["Legacy"], embeddings=[[1.0, 0.0]])

    store = VectorStore(persist_directory=tmp_path / "chroma")

    assert store.collection.metadata["hnsw:space"] == "cosine"
    assert client.get_collection("study_documents_legacy_l2").count() == 1
