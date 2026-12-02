import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
COLLECTION_NAME = "student_faqs"
CHAT_MODEL = "deepseek-chat"
N_RESULTS = 3

SYSTEM_PROMPT = (
    "You answer questions for a university student affairs office. "
    "Answer only from the provided context. If the context does not contain the "
    "answer, say that you don't know instead of guessing. Keep the answer short."
)

load_dotenv(ROOT / ".env")


def _get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(ROOT / "models" / "chroma"))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _build_messages(question: str, chunks: list[str]) -> list[dict]:
    context = "\n\n".join(f"[{index}] {chunk}" for index, chunk in enumerate(chunks, start=1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def answer(question: str) -> tuple[str, float]:
    """Answer ``question`` from the indexed FAQs.

    Retrieves the top ``N_RESULTS`` chunks from the Chroma collection and asks
    DeepSeek to answer using only that context. Returns the generated answer and
    the retrieval distance of the best matching chunk.
    """
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string")
    question = question.strip()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is not set.")

    collection = _get_collection()
    results = collection.query(query_texts=[question], n_results=N_RESULTS)
    chunks = (results.get("documents") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    if not chunks:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' is empty. Run `python src/embed.py` first."
        )

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=_build_messages(question, chunks),
        temperature=0.0,
    )
    return completion.choices[0].message.content.strip(), float(distances[0])


def main():
    question = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()
    answer_text, best_distance = answer(question)
    print(answer_text)
    print(f"\nBest chunk distance: {best_distance:.4f}")


if __name__ == "__main__":
    main()
