from sentence_transformers import SentenceTransformer
from config import DISTANCE_THRESHOLD
from vector_store import VectorStore
from llm import generate_answer
model = SentenceTransformer("all-MiniLM-L6-v2")
vector_store = VectorStore()


def create_query_embedding(question):
    question_embedding = model.encode(question)

    return question_embedding

def retrieve_chunks(
    question_embedding,
    user_id="default_user",
    top_k=3,
    distance_threshold=DISTANCE_THRESHOLD,
):
    results = vector_store.search(
        query_embedding=question_embedding,
        user_id=user_id,
        top_k=top_k,
    )
    retrieved_chunks = []
    for result in results:
        if result["distance"] > distance_threshold:
            continue

        metadata = result["metadata"]
        if "doc_name" not in metadata and "filename" in metadata:
            metadata = {**metadata, "doc_name": metadata["filename"]}
        retrieved_chunks.append({**result, "metadata": metadata})

    return retrieved_chunks

def build_context(results):
    context_parts = []

    for result in results:
        document = result["text"]
        doc_name = result["metadata"]["doc_name"]
        page_number = result["metadata"]["page_number"]

        context_parts.append(
            f"[Source: {doc_name}, Page {page_number}]\n{document}"
        )

    context = "\n\n".join(context_parts)

    return context

def build_prompt(question, context):
    prompt = f"""
You are an AI study assistant.

Answer the question using only the provided context.

Do not include page numbers in the answer. Source page numbers are returned separately.

If the answer cannot be found in the context, say:
"I could not find the answer in the provided study material."

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt


def answer_question(question, user_id="default_user"):
    question_embedding = create_query_embedding(question)

    results = retrieve_chunks(
        question_embedding,
        user_id=user_id,
        top_k=3
    )

    if not results:
        return {
            "answer": "I could not find the answer in the provided study material.",
            "sources": []
        }

    context = build_context(results)

    prompt = build_prompt(
        question,
        context
    )

    answer = generate_answer(prompt)

    sources = []
    seen_sources = set()

    for result in results:
        doc_name = result["metadata"]["doc_name"]
        page_number = result["metadata"]["page_number"]
        source_key = (doc_name, page_number)

        if source_key not in seen_sources:
            sources.append({"doc": doc_name, "page": page_number})
            seen_sources.add(source_key)

    return {
        "answer": answer,
        "sources": sources
    }