import logging
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import NAMESPACE_URL, uuid5

import chromadb


logger = logging.getLogger(__name__)
DEFAULT_PERSIST_DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "study_documents"


def _as_float_list(embedding: Any) -> list[float]:
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    return [float(value) for value in embedding]


class VectorStore:
    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection_name = collection_name

        try:
            existing_collection = self.client.get_collection(name=collection_name)
        except chromadb.errors.NotFoundError:
            existing_collection = None
        if existing_collection is not None:
            metadata = existing_collection.metadata or {}
            if metadata.get("hnsw:space") != "cosine":
                existing_names = {
                    item if isinstance(item, str) else item.name
                    for item in self.client.list_collections()
                }
                legacy_name = f"{collection_name}_legacy_l2"
                suffix = 2
                while legacy_name in existing_names:
                    legacy_name = f"{collection_name}_legacy_l2_{suffix}"
                    suffix += 1

                existing_collection.modify(name=legacy_name)
                logger.warning(
                    "Renamed the existing non-cosine Chroma collection to %s; "
                    "its vectors were preserved.",
                    legacy_name,
                )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: Sequence[Mapping[str, Any]],
        doc_name: str,
        user_id: str = "default_user",
    ) -> None:
        if not doc_name.strip():
            raise ValueError("doc_name must not be empty.")
        if not user_id.strip():
            raise ValueError("user_id must not be empty.")
        if not chunks:
            raise ValueError("At least one chunk is required.")

        document_id = uuid5(
            NAMESPACE_URL,
            f"ai-study-assistant:{user_id}:{doc_name}",
        ).hex
        ids: list[str] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, str | int]] = []

        for chunk_index, chunk in enumerate(chunks):
            text = chunk.get("text")
            page_number = chunk.get("page_number")
            embedding = chunk.get("embedding")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {chunk_index} must have non-empty text.")
            if not isinstance(page_number, int) or page_number < 1:
                raise ValueError(f"Chunk {chunk_index} must have a positive page_number.")
            if embedding is None:
                raise ValueError(f"Chunk {chunk_index} must have an embedding.")

            ids.append(f"{doc_name}_{page_number}_{chunk_index}")
            documents.append(text)
            embeddings.append(_as_float_list(embedding))
            metadatas.append(
                {
                    "document_id": document_id,
                    "doc_name": doc_name,
                    "filename": doc_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "user_id": user_id,
                }
            )

        existing = self.collection.get(
            where={
                "$and": [
                    {"document_id": document_id},
                    {"user_id": user_id},
                ]
            },
            include=[],
        )
        previous_ids = set(existing["ids"])

        if previous_ids:
            self.collection.delete(ids=sorted(previous_ids))

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: Any,
        user_id: str = "default_user",
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not user_id.strip():
            raise ValueError("user_id must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        where = {"user_id": user_id}
        matching_chunks = self.collection.get(where=where, limit=1, include=[])
        if not matching_chunks["ids"]:
            return []

        result = self.collection.query(
            query_embeddings=[_as_float_list(query_embedding)],
            n_results=top_k,
            where=where,
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        return [
            {
                "id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
            for chunk_id, text, metadata, distance in zip(
                ids, documents, metadatas, distances
            )
        ]

    def delete_document(self, document_id: str) -> None:
        if not document_id.strip():
            raise ValueError("document_id must not be empty.")
        self.collection.delete(where={"document_id": document_id})
