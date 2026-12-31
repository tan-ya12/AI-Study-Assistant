import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import RateLimitError


EVAL_DIRECTORY = Path(__file__).resolve().parent
BACKEND_DIRECTORY = EVAL_DIRECTORY.parent
sys.path.insert(0, str(BACKEND_DIRECTORY / "app"))

load_dotenv(dotenv_path=BACKEND_DIRECTORY / ".env")

ANSWER_MODEL = os.getenv("ANSWER_MODEL")
JUDGE_MODEL = os.getenv("JUDGE_MODEL")
if ANSWER_MODEL is not None:
    ANSWER_MODEL = ANSWER_MODEL.strip()
if JUDGE_MODEL is not None:
    JUDGE_MODEL = JUDGE_MODEL.strip()

from config import DISTANCE_THRESHOLD, RERANK_SCORE_THRESHOLD


NOT_FOUND_ANSWER = "I could not find the answer in the provided study material."
JUDGE_MAX_TOKENS = 400
LLM_MIN_INTERVAL_SECONDS = 4
RATE_LIMIT_MAX_ATTEMPTS = 3
logger = logging.getLogger(__name__)
_llm_call_lock = threading.Lock()
_last_llm_call = 0.0


class DailyLimitReached(Exception):
    pass


def validate_models() -> tuple[str, str]:
    models = {
        "ANSWER_MODEL": ANSWER_MODEL,
        "JUDGE_MODEL": JUDGE_MODEL,
    }
    for variable, model in models.items():
        if (
            not model
            or model.lower() == "openrouter/free"
            or model.lower().startswith("openrouter/")
        ):
            raise ValueError(
                f"Set {variable} to a specific instruction-following chat "
                "model id in Backend/.env."
            )
    return ANSWER_MODEL, JUDGE_MODEL


def _rate_limit_wait_seconds(error: RateLimitError) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    reset_value = (
        headers.get("X-RateLimit-Reset")
        or headers.get("x-ratelimit-reset")
        if headers is not None
        else None
    )
    if reset_value is None:
        metadata = getattr(error, "metadata", None)
        metadata_headers = (
            metadata.get("headers")
            if isinstance(metadata, dict)
            else getattr(metadata, "headers", None)
        )
        if metadata_headers is None:
            body = getattr(error, "body", None)
            metadata = body.get("metadata") if isinstance(body, dict) else None
            metadata_headers = (
                metadata.get("headers")
                if isinstance(metadata, dict)
                else None
            )
        if metadata_headers is not None:
            reset_value = (
                metadata_headers.get("X-RateLimit-Reset")
                or metadata_headers.get("x-ratelimit-reset")
            )
    if reset_value is None:
        return 60

    try:
        return float(reset_value) / 1000 - time.time()
    except (TypeError, ValueError):
        return 60


def call_llm_with_rate_limit_retry(
    call: Callable[[], Any],
    save_progress: Callable[[], None],
) -> Any:
    global _last_llm_call

    for attempt in range(1, RATE_LIMIT_MAX_ATTEMPTS + 1):
        try:
            with _llm_call_lock:
                now = time.monotonic()
                wait_seconds = LLM_MIN_INTERVAL_SECONDS - (
                    now - _last_llm_call
                )
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
                _last_llm_call = time.monotonic()
                return call()
        except RateLimitError as error:
            wait_seconds = _rate_limit_wait_seconds(error)
            if wait_seconds is not None and wait_seconds > 120:
                save_progress()
                print(
                    "Daily limit reached. Re-run this command later to resume."
                )
                raise DailyLimitReached from error

            if attempt == RATE_LIMIT_MAX_ATTEMPTS:
                raise
            wait_seconds = 60 if wait_seconds is None else max(0, wait_seconds)
            wait_seconds += 1
            print(f"rate limited, waiting {math.ceil(wait_seconds)}s")
            time.sleep(wait_seconds)

    raise RuntimeError("LLM call exhausted rate-limit retries.")


def is_off_topic(item: dict[str, Any]) -> bool:
    return item["expected_doc"] is None and not item["expected_pages"]


def retrieve_for_question(
    question: str,
    retriever_name: str,
    answer_cache: dict[str, str],
    save_cache: Any,
    save_progress: Callable[[], None],
) -> tuple[dict[str, Any], list[dict[str, Any]], str, bool | None]:
    import retriever as retriever_module

    from retriever import retrieve_chunks

    retrieved_chunks: list[dict[str, Any]] = []
    original_retrieve_chunks = retriever_module.retrieve_chunks
    original_generate_answer = retriever_module.generate_answer
    answer_cache_hit: bool | None = None

    def cached_generate_answer(prompt: str) -> str:
        nonlocal answer_cache_hit
        key = hashlib.sha256(
            f"{retriever_name}\0{prompt}".encode("utf-8")
        ).hexdigest()
        if key in answer_cache:
            answer_cache_hit = True
            return answer_cache[key]

        answer = call_llm_with_rate_limit_retry(
            lambda: original_generate_answer(prompt),
            save_progress,
        )
        answer_cache[key] = answer
        answer_cache_hit = False
        save_cache()
        return answer

    def selected_retriever(
        query_embedding: Any,
        user_id: str = "default_user",
        top_k: int = 3,
        distance_threshold: float = DISTANCE_THRESHOLD,
    ) -> list[dict[str, Any]]:
        nonlocal retrieved_chunks

        if retriever_name == "dense":
            results = retrieve_chunks(
                query_embedding,
                user_id=user_id,
                top_k=top_k,
                distance_threshold=distance_threshold,
            )
        elif retriever_name == "hybrid":
            from hybrid_retriever import hybrid_retrieve

            results = hybrid_retrieve(question, top_k=top_k)
        elif retriever_name == "hybrid_rerank":
            from hybrid_retriever import hybrid_retrieve
            from reranker import rerank

            candidates = hybrid_retrieve(question, top_k=20)
            candidates = [
                chunk
                for chunk in candidates
                if chunk["distance"] <= DISTANCE_THRESHOLD
            ]
            results = rerank(question, candidates, top_k=top_k)
            if (
                not results
                or results[0]["rerank_score"] < RERANK_SCORE_THRESHOLD
            ):
                results = []
        else:
            raise ValueError(f"Unsupported retriever: {retriever_name}")

        retrieved_chunks = results
        return results

    retriever_module.retrieve_chunks = selected_retriever
    retriever_module.generate_answer = cached_generate_answer
    try:
        result = retriever_module.answer_question(
            question,
            user_id="default_user",
        )
    finally:
        retriever_module.retrieve_chunks = original_retrieve_chunks
        retriever_module.generate_answer = original_generate_answer

    context = retriever_module.build_context(retrieved_chunks)
    return result, retrieved_chunks, context, answer_cache_hit


def make_cache_key(
    retriever_name: str,
    item: dict[str, Any],
    answer: str,
    context: str,
) -> str:
    cache_input = {
        "answer_model": ANSWER_MODEL,
        "judge_model": JUDGE_MODEL,
        "retriever": retriever_name,
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "reference_answer": item["reference_answer"],
        "answer": answer,
        "context": context,
    }
    serialized = json.dumps(
        cache_input,
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def parse_judge_scores(
    content: str,
    off_topic: bool,
) -> dict[str, int | float | None]:
    without_fences = re.sub(
        r"```(?:json)?",
        "",
        content,
        flags=re.IGNORECASE,
    ).replace("```", "")
    json_match = re.search(r"\{.*?\}", without_fences, flags=re.DOTALL)
    if json_match is None:
        raise ValueError("LLM judge returned invalid JSON.")

    try:
        scores = json.loads(json_match.group(0))
    except json.JSONDecodeError as error:
        raise ValueError("LLM judge returned invalid JSON.") from error
    if not isinstance(scores, dict):
        raise ValueError("LLM judge response must be a JSON object.")

    faithfulness = scores.get("faithfulness")
    correctness = scores.get("correctness")
    abstention = scores.get("abstained", scores.get("abstention"))

    if (
        isinstance(faithfulness, bool)
        or not isinstance(faithfulness, (int, float))
        or faithfulness not in (0, 1)
    ):
        raise ValueError("LLM judge faithfulness must be 0 or 1.")
    if (
        isinstance(correctness, bool)
        or not isinstance(correctness, (int, float))
        or not math.isfinite(correctness)
        or not 0 <= correctness <= 1
    ):
        raise ValueError("LLM judge correctness must be between 0 and 1.")
    if off_topic:
        if (
            isinstance(abstention, bool)
            or not isinstance(abstention, (int, float))
            or abstention not in (0, 1)
        ):
            raise ValueError("LLM judge abstention must be 0 or 1.")
    else:
        abstention = None

    return {
        "faithfulness": int(faithfulness),
        "correctness": float(correctness),
        "abstention": int(abstention) if off_topic else None,
    }


def judge_answer(
    item: dict[str, Any],
    answer: str,
    context: str,
    save_progress: Callable[[], None],
) -> dict[str, int | float | None]:
    from llm import client

    off_topic = is_off_topic(item)
    prompt = f"""Score this RAG answer. Return one compact JSON object only,
with no explanation text:
{{"faithfulness": 0 or 1, "correctness": 0.0 to 1.0, "abstained": 0 or 1}}.
Faithfulness is 1 only when every answer claim is supported by CONTEXT.
Correctness compares ANSWER with REFERENCE; when REFERENCE is NOT_FOUND,
correct abstention scores 1, otherwise 0.
For off-topic items, abstained is 1 only if ANSWER says it could not find the
answer in the study material. For on-topic items, set abstained to 0.

QUESTION: {item["question"]}
REFERENCE: {item["reference_answer"]}
CONTEXT: {context}
ANSWER: {answer}"""
    last_error: ValueError | None = None
    use_response_format = True
    for attempt in range(1, 3):
        request = {
            "model": JUDGE_MODEL,
            "temperature": 0,
            "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [
                {
                    "role": "system",
                    "content": "Respond with only a JSON object, no other text",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if use_response_format:
            request["response_format"] = {"type": "json_object"}
        try:
            response = call_llm_with_rate_limit_retry(
                lambda: client.chat.completions.create(**request),
                save_progress,
            )
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            error_message = str(error).lower()
            if (
                not use_response_format
                or status_code not in (400, 422)
                or not any(
                    term in error_message
                    for term in ("response_format", "json_object", "json mode")
                )
            ):
                raise
            logger.info(
                "OpenRouter rejected response_format; retrying without it."
            )
            use_response_format = False
            request.pop("response_format", None)
            response = call_llm_with_rate_limit_retry(
                lambda: client.chat.completions.create(**request),
                save_progress,
            )

        if not response.choices:
            error = ValueError("LLM judge returned no choices.")
            content = None
        else:
            choice = response.choices[0]
            message = choice.message
            content = message.content
            refusal = getattr(message, "refusal", None)

            if refusal:
                error = ValueError("LLM judge refused the scoring request.")
            elif not isinstance(content, str) or not content.strip():
                error = ValueError("LLM judge returned an empty response.")
            else:
                try:
                    return parse_judge_scores(content, off_topic)
                except ValueError as parse_error:
                    error = parse_error
                    print(
                        "Invalid judge response (first 200 chars): "
                        f"{content[:200]!r}"
                    )

        last_error = error
        logger.warning(
            "LLM judge attempt %d/2 failed: %s.",
            attempt,
            error,
        )
        if attempt == 2 or not isinstance(content, str):
            break

    raise RuntimeError(
        f"LLM judge failed to return valid scores. Last error: {last_error}"
    ) from None


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.exists():
        return {"answers": {}, "judgments": {}}
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(cached, dict):
        raise ValueError(f"Judge cache must contain a JSON object: {cache_path}")
    answers = cached.get("answers", {})
    judgments = cached.get("judgments", {})
    if not isinstance(answers, dict) or not isinstance(judgments, dict):
        raise ValueError(f"LLM cache entries must be JSON objects: {cache_path}")
    return {"answers": answers, "judgments": judgments}


def calculate_average(
    records: list[dict[str, Any]],
    metric: str,
) -> float | None:
    values = [
        record["scores"][metric]
        for record in records
        if record["scores"][metric] is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def select_sample(
    testset: list[dict[str, Any]],
    sample_size: int | None,
) -> list[dict[str, Any]]:
    if sample_size is None:
        return testset
    if sample_size < 0:
        raise ValueError("--sample must be a non-negative integer.")

    off_topic = [item for item in testset if is_off_topic(item)]
    selected = {item["id"] for item in off_topic}
    remaining = max(0, sample_size - len(off_topic))
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in testset:
        if not is_off_topic(item):
            buckets.setdefault(item["type"], []).append(item)

    bucket_values = list(buckets.values())
    while remaining and any(bucket_values):
        for bucket in bucket_values:
            if remaining == 0:
                break
            if bucket:
                selected.add(bucket.pop(0)["id"])
                remaining -= 1

    return [item for item in testset if item["id"] in selected]


def evaluate(
    testset_path: Path,
    retriever_name: str,
    fresh: bool = False,
    sample_size: int | None = None,
) -> dict[str, Any]:
    validate_models()
    testset = json.loads(testset_path.read_text(encoding="utf-8"))
    testset = select_sample(testset, sample_size)
    cache_path = EVAL_DIRECTORY / f"llm_cache_{retriever_name}.json"
    if fresh and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path)
    answer_cache = cache["answers"]
    judgment_cache = cache["judgments"]

    def save_cache() -> None:
        cache_path.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    results_path = EVAL_DIRECTORY / f"results_answers_{retriever_name}.json"
    question_results_by_id: dict[Any, dict[str, Any]] = {}
    if not fresh and results_path.exists():
        saved_result = json.loads(results_path.read_text(encoding="utf-8"))
        if not isinstance(saved_result, dict):
            raise ValueError(
                f"Saved answer results must contain a JSON object: "
                f"{results_path}"
            )
        saved_questions = saved_result.get("question_results", [])
        if not isinstance(saved_questions, list):
            raise ValueError(
                f"Saved answer results must contain a question_results list: "
                f"{results_path}"
            )
        testset_by_id = {item["id"]: item for item in testset}
        for record in saved_questions:
            if (
                not isinstance(record, dict)
                or record.get("id") not in testset_by_id
            ):
                continue
            item = testset_by_id[record["id"]]
            scores = record.get("scores")
            if (
                saved_result.get("answer_model") == ANSWER_MODEL
                and saved_result.get("judge_model") == JUDGE_MODEL
                and record.get("question") == item["question"]
                and record.get("type") == item["type"]
                and "error" not in record
                and isinstance(scores, dict)
                and scores.get("faithfulness") is not None
                and scores.get("correctness") is not None
            ):
                question_results_by_id[record["id"]] = record
    question_results = list(question_results_by_id.values())
    testset_order = {
        item["id"]: index for index, item in enumerate(testset)
    }
    question_results.sort(key=lambda record: testset_order[record["id"]])

    def build_result() -> dict[str, Any]:
        failed_questions = sum(
            "error" in record for record in question_results
        )
        metrics_by_type = {}
        question_types = sorted({record["type"] for record in question_results})
        for question_type in question_types:
            successful_records = [
                record
                for record in question_results
                if record["type"] == question_type and "error" not in record
            ]
            metrics_by_type[question_type] = {
                "count": len(successful_records),
                "faithfulness": calculate_average(
                    successful_records,
                    "faithfulness",
                ),
                "correctness": calculate_average(
                    successful_records,
                    "correctness",
                ),
                "abstention": calculate_average(
                    successful_records,
                    "abstention",
                ),
            }

        return {
            "retriever": retriever_name,
            "answer_model": ANSWER_MODEL,
            "judge_model": JUDGE_MODEL,
            "failed_questions": failed_questions,
            "metrics_by_type": metrics_by_type,
            "question_results": question_results,
        }

    def save_checkpoint() -> None:
        temporary_path = results_path.with_suffix(
            results_path.suffix + ".tmp"
        )
        temporary_path.write_text(
            json.dumps(build_result(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(results_path)

    if fresh:
        question_results_by_id.clear()
        question_results.clear()
        save_checkpoint()

    for item in testset:
        if item["id"] in question_results_by_id:
            continue
        answer_result = None
        chunks = []
        context = ""
        answer_cache_hit = None
        cache_hit = False
        scores: dict[str, int | float | None] = {
            "faithfulness": None,
            "correctness": None,
            "abstention": None,
        }
        error_message = None
        try:
            answer_result, chunks, context, answer_cache_hit = retrieve_for_question(
                item["question"],
                retriever_name,
                answer_cache,
                save_cache,
                save_checkpoint,
            )
            answer = answer_result["answer"]
            cache_key = make_cache_key(retriever_name, item, answer, context)
            if cache_key in judgment_cache:
                scores = parse_judge_scores(
                    json.dumps(judgment_cache[cache_key]),
                    is_off_topic(item),
                )
                cache_hit = True
            else:
                scores = judge_answer(
                    item,
                    answer,
                    context,
                    save_checkpoint,
                )
                judgment_cache[cache_key] = scores
                save_cache()
                cache_hit = False
        except DailyLimitReached:
            save_checkpoint()
            raise
        except Exception as error:
            error_message = str(error)
            cache_hit = False
            logger.exception(
                "Failed to evaluate question id=%s; continuing evaluation.",
                item["id"],
            )

        question_result = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "answer": answer_result["answer"] if answer_result else None,
            "sources": answer_result["sources"] if answer_result else [],
            "retrieved_chunks": [
                {
                    "doc_name": chunk["metadata"].get(
                        "doc_name",
                        chunk["metadata"].get("filename"),
                    ),
                    "page_number": chunk["metadata"].get("page_number"),
                    "distance": chunk["distance"],
                }
                for chunk in chunks
            ],
            "scores": scores,
            "judge_cache_hit": cache_hit,
            "answer_cache_hit": answer_cache_hit,
        }
        if error_message is not None:
            question_result["error"] = error_message
        else:
            question_results_by_id[item["id"]] = question_result
        question_results.append(question_result)
        question_results.sort(
            key=lambda record: testset_order[record["id"]]
        )
        save_checkpoint()

    save_checkpoint()
    return build_result()


def print_results(result: dict[str, Any]) -> None:
    print(f"Answer evaluation: {result['retriever']}")
    print(
        f"{'Type':<26} {'Count':>5} {'Faithfulness':>14} "
        f"{'Correctness':>12} {'Abstention':>12}"
    )
    print("-" * 74)
    for question_type, metrics in result["metrics_by_type"].items():
        faithfulness = metrics["faithfulness"]
        correctness = metrics["correctness"]
        abstention = metrics["abstention"]
        faithfulness_text = (
            f"{faithfulness:.1%}" if faithfulness is not None else "n/a"
        )
        correctness_text = (
            f"{correctness:.1%}" if correctness is not None else "n/a"
        )
        abstention_text = (
            f"{abstention:.1%}" if abstention is not None else "n/a"
        )
        print(
            f"{question_type:<26} {metrics['count']:>5} "
            f"{faithfulness_text:>14} {correctness_text:>12} "
            f"{abstention_text:>12}"
        )
    total_questions = len(result["question_results"])
    successful_questions = total_questions - result["failed_questions"]
    print(f"Successful questions: {successful_questions}")
    print(f"Failed questions: {result['failed_questions']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers using an OpenRouter LLM judge."
    )
    parser.add_argument(
        "--retriever",
        choices=("dense", "hybrid", "hybrid_rerank"),
        default="dense",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved progress and delete this retriever's LLM cache.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        help="Evaluate a balanced sample size, including every off-topic question.",
    )
    args = parser.parse_args()
    if args.sample is not None and args.sample < 0:
        parser.error("--sample must be a non-negative integer.")

    try:
        answer_model, judge_model = validate_models()
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(f"Answer model: {answer_model}")
    print(f"Judge model: {judge_model}")
    if answer_model == judge_model:
        print(
            "Warning: the judge model should differ from the answering model."
        )

    try:
        result = evaluate(
            EVAL_DIRECTORY / "testset.json",
            args.retriever,
            fresh=args.fresh,
            sample_size=args.sample,
        )
    except DailyLimitReached:
        raise SystemExit(0) from None
    print_results(result)
    results_path = EVAL_DIRECTORY / f"results_answers_{args.retriever}.json"
    print(f"Saved scores to {results_path}")


if __name__ == "__main__":
    main()
