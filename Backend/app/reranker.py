from typing import Any

from sentence_transformers import CrossEncoder


model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(
    question: str,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not chunks:
        return []

    pairs = [(question, chunk["text"]) for chunk in chunks]
    scores = model.predict(pairs)

    scored_chunks = []
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)
        scored_chunks.append(chunk)

    return sorted(
        scored_chunks,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True,
    )[:top_k]
