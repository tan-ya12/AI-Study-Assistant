from embedder import model
from config import DISTANCE_THRESHOLD
from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from vector_store import VectorStore


RELEVANT_QUESTIONS = [
    "What does clustering organize data into?",
    "What is the difference between intra-cluster and inter-cluster similarity?",
    "Why is clustering considered an unsupervised learning technique?",
    "How does hierarchical clustering build groups of data points?",
    "How does k-means clustering assign points to clusters?",
    "What is the difference between a LAN and a WAN?",
    "How do bandwidth, throughput, and latency differ?",
    "What role do protocols play in computer networks?",
    "How does TCP establish a connection using the three-way handshake?",
    "What is the purpose of routing in a computer network?",
     "What are the responsibilities of each layer in the OSI model?",
]

IRRELEVANT_QUESTIONS = [
    "How does binary search find an item in a sorted list?",
    "Which cricket fielding position stands behind the batter?",
    "How long should I boil an egg for a soft yolk?",
    "What is the capital city of Portugal?",
    "How do I train a puppy to walk on a leash?",
    "What ingredients are needed to bake a chocolate cake?",
    "Why do leaves change color in autumn?",
    "How can I repair a flat bicycle tire?",
    "How do decision trees choose a feature split using information gain?",
    "How does a SQL LEFT JOIN differ from an INNER JOIN?",
    "How does gradient descent update parameters to minimize a loss function?",
    "How does recursion use a base case to terminate function calls?",
    "How do Python decorators wrap a function while preserving its behavior?",
    "How does the silhouette score differ from the elbow method?",
    "What is the difference between k-means and k-medoids?",
    "How does Ward's linkage merge clusters?",
    "How does BGP exchange routes between autonomous systems?",
    "What is the difference between TCP Reno and TCP Cubic?",
    "How does IPv6 stateless address autoconfiguration work?"
]


def evaluate_questions(
    questions: list[str],
    label: str,
    store: VectorStore,
) -> tuple[list[float], list[float]]:
    best_match_distances = []
    best_rerank_scores = []

    for question in questions:
        query_embedding = model.encode(question)
        results = store.search(
            query_embedding=query_embedding,
            user_id="default_user",
            top_k=5,
        )
        if not results:
            raise RuntimeError(
                f"No ChromaDB results found for question: {question}"
            )

        best_match = results[0]
        metadata = best_match["metadata"]
        distances = [result["distance"] for result in results[:3]]
        best_distance = best_match["distance"]
        best_match_distances.append(best_distance)

        print(f"{label}: {question}")
        print(f"  Top 3 cosine distances: {distances}")
        print(
            "  Best match: "
            f"{metadata['doc_name']}, page {metadata['page_number']}"
        )

        hybrid_chunks = hybrid_retrieve(question, top_k=20)
        hybrid_chunks = [
            chunk
            for chunk in hybrid_chunks
            if chunk["distance"] <= DISTANCE_THRESHOLD
        ]
        reranked_chunks = rerank(question, hybrid_chunks, top_k=5)
        best_rerank_score = (
            reranked_chunks[0]["rerank_score"] if reranked_chunks else None
        )
        if best_rerank_score is not None:
            best_rerank_scores.append(best_rerank_score)
        print(f"  Best rerank score: {best_rerank_score}")

    return best_match_distances, best_rerank_scores


def main() -> None:
    store = VectorStore()
    relevant_distances, relevant_rerank_scores = evaluate_questions(
        RELEVANT_QUESTIONS,
        "Relevant",
        store,
    )
    irrelevant_distances, irrelevant_rerank_scores = evaluate_questions(
        IRRELEVANT_QUESTIONS,
        "Irrelevant",
        store,
    )

    largest_relevant_distance = max(relevant_distances)
    smallest_irrelevant_distance = min(irrelevant_distances)
    suggested_threshold = (
        largest_relevant_distance + smallest_irrelevant_distance
    ) / 2

    print(f"Largest relevant best-match distance: {largest_relevant_distance:.4f}")
    print(f"Smallest irrelevant best-match distance: {smallest_irrelevant_distance:.4f}")
    print(f"Suggested threshold: {suggested_threshold:.4f}")

    if not relevant_rerank_scores or not irrelevant_rerank_scores:
        raise ValueError(
            "Cannot suggest a rerank threshold without scores from both question sets."
        )

    lowest_relevant_rerank_score = min(relevant_rerank_scores)
    highest_irrelevant_rerank_score = max(irrelevant_rerank_scores)
    suggested_rerank_threshold = (
        lowest_relevant_rerank_score + highest_irrelevant_rerank_score
    ) / 2
    print(f"Lowest relevant rerank score: {lowest_relevant_rerank_score:.4f}")
    print(f"Highest irrelevant rerank score: {highest_irrelevant_rerank_score:.4f}")
    print(f"Suggested rerank threshold: {suggested_rerank_threshold:.4f}")


if __name__ == "__main__":
    main()
