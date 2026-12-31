from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
answer_model = os.getenv("ANSWER_MODEL", "").strip()
if not answer_model or answer_model == "openrouter/free":
    raise ValueError(
        "Set ANSWER_MODEL to a specific model id in Backend/.env."
    )

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)
def generate_answer(prompt):
    response = client.responses.create(
        model=answer_model,
        input=prompt,
        max_output_tokens=800,
    )

    return response.output_text