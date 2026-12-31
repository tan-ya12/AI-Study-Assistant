import re
from math import sqrt
from typing import Any

from rank_bm25 import BM25Okapi

from retriever import create_query_embedding, vector_store


_TOKEN_PATTERN = re.compile(r"\w+(?:[\/.,]\w+)*|[\/.]\w+", re.UNICODE)
_INDEXED_COUNT = -1
_INDEX_RECORDS: list[dict[str, Any]] = []
_BM25_INDEX: BM25Okapi | None = None


def tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def _rebuild_index_if_needed() -> None:
    global _INDEXED_COUNT, _INDEX_RECORDS, _BM25_INDEX

    collection = vector_store.collection
    collection_count = collection.count()
    if _BM25_INDEX is not None and collection_count == _INDEXED_COUNT:
        return

    stored_chunks = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )
    embeddings = stored_chunks["embeddings"]
    if embeddings is None:
        embeddings = []
    records = []
    seen_texts = set()
    for chunk_id, text, metadata, embedding in zip(
        stored_chunks["ids"],
        stored_chunks["documents"] or [],
        stored_chunks["metadatas"] or [],
        embeddings,
    ):
        if text in seen_texts:
            continue
        seen_texts.add(text)
        records.append(
            {
                "id": chunk_id,
                "text": text,
                "metadata": metadata,
                "embedding": [float(value) for value in embedding],
            }
        )

    if not records:
        raise ValueError("Cannot build BM25 index: ChromaDB has no stored chunks.")

    _INDEX_RECORDS = records
    _BM25_INDEX = BM25Okapi([tokenize(record["text"]) for record in records])
    _INDEXED_COUNT = collection_count


def _cosine_distance(
    query_embedding: Any,
    chunk_embedding: list[float],
) -> float:
    if hasattr(query_embedding, "tolist"):
        query_embedding = query_embedding.tolist()
    query_values = [float(value) for value in query_embedding]
    dot_product = sum(
        query_value * chunk_value
        for query_value, chunk_value in zip(query_values, chunk_embedding)
    )
    query_norm = sqrt(sum(value * value for value in query_values))
    chunk_norm = sqrt(sum(value * value for value in chunk_embedding))
    if not query_norm or not chunk_norm:
        raise ValueError("Cannot compute cosine distance for a zero embedding.")
    return 1 - dot_product / (query_norm * chunk_norm)


def hybrid_retrieve(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    _rebuild_index_if_needed()
    if _BM25_INDEX is None:
        raise RuntimeError("BM25 index was not initialized.")

    query_embedding = create_query_embedding(question)
    dense_results = vector_store.search(
        query_embedding=query_embedding,
        user_id="default_user",
        top_k=20,
    )

    dense_by_text = {}
    for result in dense_results:
        dense_by_text.setdefault(result["text"], result)

    bm25_scores = _BM25_INDEX.get_scores(tokenize(question))
    bm25_indexes = sorted(
        range(len(_INDEX_RECORDS)),
        key=lambda index: bm25_scores[index],
        reverse=True,
    )[:20]
    bm25_results = []
    for index in bm25_indexes:
        record = _INDEX_RECORDS[index]
        dense_result = dense_by_text.get(record["text"])
        bm25_results.append(
            dense_result
            if dense_result is not None
            else {
                "id": record["id"],
                "text": record["text"],
                "metadata": record["metadata"],
                "distance": _cosine_distance(
                    query_embedding,
                    record["embedding"],
                ),
            }
        )

    ranked_records: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = {}
    for ranked_results in (dense_by_text.values(), bm25_results):
        for rank, result in enumerate(ranked_results, start=1):
            text = result["text"]
            ranked_records.setdefault(text, result)
            rrf_scores[text] = rrf_scores.get(text, 0.0) + 1 / (60 + rank)

    ranked_texts = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )[:top_k]
    return [ranked_records[text] for text in ranked_texts]
