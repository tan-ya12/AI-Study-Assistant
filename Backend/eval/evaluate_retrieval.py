import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Any


EVAL_DIRECTORY = Path(__file__).resolve().parent
BACKEND_DIRECTORY = EVAL_DIRECTORY.parent
sys.path.insert(0, str(BACKEND_DIRECTORY / "app"))

from config import DISTANCE_THRESHOLD, RERANK_SCORE_THRESHOLD
from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from retriever import create_query_embedding, retrieve_chunks


def retrieve_dense(question: str, top_k: int) -> list[dict[str, Any]]:
    query_embedding = create_query_embedding(question)
    return retrieve_chunks(
        query_embedding,
        user_id="default_user",
        top_k=top_k,
    )


def retrieve_hybrid(question: str, top_k: int) -> list[dict[str, Any]]:
    return hybrid_retrieve(question, top_k=top_k)


def retrieve_hybrid_rerank(
    question: str,
    top_k: int,
) -> list[dict[str, Any]]:
    candidates = hybrid_retrieve(question, top_k=20)
    candidates = [
        chunk
        for chunk in candidates
        if chunk["distance"] <= DISTANCE_THRESHOLD
    ]
    reranked = rerank(question, candidates, top_k=top_k)
    if not reranked or reranked[0]["rerank_score"] < RERANK_SCORE_THRESHOLD:
        return []
    return reranked


RETRIEVAL_FUNCTIONS: dict[
    str, Callable[[str, int], list[dict[str, Any]]]
] = {
    "dense": retrieve_dense,
    "hybrid": retrieve_hybrid,
    "hybrid_rerank": retrieve_hybrid_rerank,
}


def matches_expected_page(
    chunk: dict[str, Any],
    expected_doc: str,
    expected_pages: list[int],
) -> bool:
    metadata = chunk["metadata"]
    doc_name = metadata.get("doc_name", metadata.get("filename"))
    return (
        doc_name == expected_doc
        and metadata.get("page_number") in expected_pages
    )


def is_off_topic(item: dict[str, Any]) -> bool:
    return item["expected_doc"] is None and not item["expected_pages"]


def evaluate(
    testset_path: Path,
    retriever_name: str,
    verbose: bool = False,
) -> dict[str, Any]:
    if retriever_name not in RETRIEVAL_FUNCTIONS:
        available = ", ".join(sorted(RETRIEVAL_FUNCTIONS))
        raise ValueError(
            f"Retriever '{retriever_name}' is not registered. "
            f"Available retrievers: {available}."
        )

    testset = json.loads(testset_path.read_text(encoding="utf-8"))
    retrieve = RETRIEVAL_FUNCTIONS[retriever_name]

    factual_questions = [item for item in testset if not is_off_topic(item)]
    off_topic_questions = [item for item in testset if is_off_topic(item)]
    if not factual_questions:
        raise ValueError("The test set must include at least one factual question.")
    if not off_topic_questions:
        raise ValueError("The test set must include at least one off-topic question.")

    hits_at = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []
    correctly_rejected = 0
    off_topic_counts_by_type: dict[str, int] = {}
    off_topic_rejections_by_type: dict[str, int] = {}
    wrongly_answered_off_topic_ids = []
    question_results = []
    factual_metrics_by_type: dict[str, dict[str, float]] = {}

    for item in testset:
        chunks = retrieve(item["question"], 5)

        if is_off_topic(item):
            best_distance = chunks[0]["distance"] if chunks else None
            rejected = (
                best_distance is None
                or best_distance >= DISTANCE_THRESHOLD
            )
            correctly_rejected += int(rejected)
            question_type = item["type"]
            off_topic_counts_by_type[question_type] = (
                off_topic_counts_by_type.get(question_type, 0) + 1
            )
            off_topic_rejections_by_type[question_type] = (
                off_topic_rejections_by_type.get(question_type, 0)
                + int(rejected)
            )
            if not rejected:
                wrongly_answered_off_topic_ids.append(item["id"])
            question_results.append({
                "id": item["id"],
                "type": item["type"],
                "is_off_topic": True,
                "correctly_rejected": rejected,
                "retrieved_chunks": len(chunks),
                "best_match_distance": best_distance,
                "hit_at_1": False,
                "hit_at_3": False,
                "hit_at_5": False,
            })
            if verbose:
                print_question_results(item, chunks, False, False, False)
            continue

        expected_doc = item["expected_doc"]
        expected_pages = item["expected_pages"]
        matching_ranks = [
            rank
            for rank, chunk in enumerate(chunks, start=1)
            if matches_expected_page(chunk, expected_doc, expected_pages)
        ]
        first_match_rank = matching_ranks[0] if matching_ranks else None
        question_hits = {
            k: any(rank <= k for rank in matching_ranks)
            for k in hits_at
        }

        for k in hits_at:
            if question_hits[k]:
                hits_at[k] += 1
        reciprocal_rank = 1 / first_match_rank if first_match_rank else 0
        reciprocal_ranks.append(reciprocal_rank)
        type_metrics = factual_metrics_by_type.setdefault(
            item["type"],
            {"count": 0, "hit_at_1": 0, "hit_at_5": 0, "reciprocal_rank_sum": 0},
        )
        type_metrics["count"] += 1
        type_metrics["hit_at_1"] += int(question_hits[1])
        type_metrics["hit_at_5"] += int(question_hits[5])
        type_metrics["reciprocal_rank_sum"] += reciprocal_rank
        question_results.append({
            "id": item["id"],
            "type": item["type"],
            "is_off_topic": False,
            "first_relevant_rank": first_match_rank,
            "relevant_chunks_retrieved": len(matching_ranks),
            "hit_at_1": question_hits[1],
            "hit_at_3": question_hits[3],
            "hit_at_5": question_hits[5],
        })
        if verbose:
            print_question_results(
                item,
                chunks,
                question_hits[1],
                question_hits[3],
                question_hits[5],
            )

    factual_count = len(factual_questions)
    metrics = {
        f"hit_rate_at_{k}": hits_at[k] / factual_count
        for k in hits_at
    }
    metrics.update({
        f"recall_at_{k}": hits_at[k] / factual_count
        for k in hits_at
    })
    metrics["mrr"] = sum(reciprocal_ranks) / factual_count
    metrics["off_topic_rejection_rate"] = (
        correctly_rejected / len(off_topic_questions)
    )
    metrics["off_topic_rejection_rate_by_type"] = {
        question_type: off_topic_rejections_by_type[question_type] / count
        for question_type, count in off_topic_counts_by_type.items()
    }
    metrics_by_type = {
        question_type: {
            "count": int(type_metrics["count"]),
            "hit_rate_at_1": type_metrics["hit_at_1"] / type_metrics["count"],
            "hit_rate_at_5": type_metrics["hit_at_5"] / type_metrics["count"],
            "mrr": type_metrics["reciprocal_rank_sum"] / type_metrics["count"],
        }
        for question_type, type_metrics in factual_metrics_by_type.items()
    }

    return {
        "retriever": retriever_name,
        "metrics": metrics,
        "metrics_by_type": metrics_by_type,
        "counts": {
            "total_questions": len(testset),
            "factual_questions": factual_count,
            "off_topic_questions": len(off_topic_questions),
        },
        "question_results": question_results,
        "wrongly_answered_off_topic_ids": wrongly_answered_off_topic_ids,
    }


def print_question_results(
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
    hit_at_1: bool,
    hit_at_3: bool,
    hit_at_5: bool,
) -> None:
    print(f"\nQuestion {item['id']} [{item['type']}]: {item['question']}")
    retrieved = [
        (
            chunk["metadata"].get(
                "doc_name",
                chunk["metadata"].get("filename"),
            ),
            chunk["metadata"].get("page_number"),
            chunk["distance"],
        )
        for chunk in chunks[:5]
    ]
    print(f"  Top 5 (doc_name, page_number, distance): {retrieved}")
    print(
        f"  hit@1={hit_at_1}, hit@3={hit_at_3}, hit@5={hit_at_5}"
    )


def print_results_table(result: dict[str, Any]) -> None:
    metrics = result["metrics"]
    rows = [
        ("Hit rate @1", metrics["hit_rate_at_1"]),
        ("Hit rate @3", metrics["hit_rate_at_3"]),
        ("Hit rate @5", metrics["hit_rate_at_5"]),
        ("Recall @1", metrics["recall_at_1"]),
        ("Recall @3", metrics["recall_at_3"]),
        ("Recall @5", metrics["recall_at_5"]),
        ("MRR", metrics["mrr"]),
        ("Off-topic rejection", metrics["off_topic_rejection_rate"]),
    ]
    rows.extend(
        (
            f"{question_type} rejection",
            rejection_rate,
        )
        for question_type, rejection_rate
        in metrics["off_topic_rejection_rate_by_type"].items()
    )
    label_width = max(len(label) for label, _ in rows)

    print(f"Retrieval evaluation: {result['retriever']}")
    print(f"+-{'-' * label_width}-+----------+")
    print(f"| {'Metric':<{label_width}} | {'Score':>8} |")
    print(f"+-{'-' * label_width}-+----------+")
    for label, score in rows:
        print(f"| {label:<{label_width}} | {score:>7.1%} |")
    print(f"+-{'-' * label_width}-+----------+")
    print("\nFactual retrieval metrics by question type:")
    for question_type, type_metrics in result["metrics_by_type"].items():
        print(
            f"  {question_type}: "
            f"hit rate @1={type_metrics['hit_rate_at_1']:.1%}, "
            f"hit rate @5={type_metrics['hit_rate_at_5']:.1%}, "
            f"MRR={type_metrics['mrr']:.1%}"
        )

    missed_at_1 = [
        item["id"]
        for item in result["question_results"]
        if not item["is_off_topic"] and not item["hit_at_1"]
    ]
    missed_at_5 = [
        item["id"]
        for item in result["question_results"]
        if not item["is_off_topic"] and not item["hit_at_5"]
    ]
    print(f"Question IDs missed at k=1: {missed_at_1}")
    print(f"Question IDs missed at k=5: {missed_at_5}")
    print(
        "Wrongly answered off-topic question IDs: "
        f"{result['wrongly_answered_off_topic_ids']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval against eval/testset.json."
    )
    parser.add_argument(
        "--retriever",
        default="dense",
        help="Registered retrieval strategy name (currently: dense).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print question text and retrieved chunks with hit@k details.",
    )
    args = parser.parse_args()

    result = evaluate(
        EVAL_DIRECTORY / "testset.json",
        args.retriever,
        verbose=args.verbose,
    )
    print_results_table(result)
    results_name = (
        "results_dense.json"
        if args.retriever == "dense"
        else f"results_{args.retriever}.json"
    )
    results_path = EVAL_DIRECTORY / results_name
    results_path.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
