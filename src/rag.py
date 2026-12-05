import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
COLLECTION_NAME = "student_faqs"
CHAT_MODEL = "deepseek-chat"
N_RESULTS = 3
NO_ANSWER_TOKEN = "NO_ANSWER"
CLARIFICATION_PREFIX = "CLARIFY:"
SOURCE_URL = re.compile(r"""https://[^\s<>()\[\]"']+""")

SYSTEM_PROMPT = (
    "You answer questions about Conestoga College student services using the "
    "retrieved context as reference material. "
    "For an ambiguous request with multiple reasonable interpretations, ask one "
    "short follow-up if the context may support one of them. Use this format:\n"
    "CLARIFY: <one short question>\n"
    "OPTION: <short button label> | <complete question about that choice>\n"
    "OPTION: <short button label> | <complete question about that choice>\n"
    "For example, a student asking where to get a loan might choose Apply for a "
    "student loan (Where do I apply for OSAP as a Conestoga student?) or Check "
    "where funding goes (Where is approved OSAP funding deposited?). "
    "Treat a student's clarification as part of their request. "
    "For a clear request, including questions with several explicit parts, "
    "reply with exactly NO_ANSWER if the context does not cover the entire request. "
    "Otherwise, write a concise answer using only the context. "
    "The interface displays source links separately."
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


def retrieve(question: str) -> tuple[list[str], list[float]]:
    """Retrieve the top ``N_RESULTS`` knowledge base chunks for ``question``.

    Validates the question and queries the Chroma collection, returning the
    matching chunk texts and their distances. Does not need the API key.
    """
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string")
    question = question.strip()

    collection = _get_collection()
    results = collection.query(query_texts=[question], n_results=N_RESULTS)
    chunks = (results.get("documents") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    if not chunks:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' is empty. Run `python src/embed.py` first."
        )
    return chunks, distances


def generate(question: str, chunks: list[str]) -> str:
    """Answer ``question`` with DeepSeek using only ``chunks`` as context."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is not set.")

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=_build_messages(question, chunks),
        temperature=0.0,
    )
    return completion.choices[0].message.content.strip()


def is_no_answer(text: str) -> bool:
    """Return True when the model declined to answer from the FAQ context."""
    stripped = text.strip()
    return stripped.upper().startswith(NO_ANSWER_TOKEN) or stripped.lower().startswith(
        ("i don't know", "i do not know")
    )


def retrieved_sources(chunks: Iterable[str]) -> list[tuple[str, str]]:
    """Return each source URL and the title of the retrieved document that lists it."""
    sources = {}
    for chunk in chunks:
        title = chunk.split("\n", 1)[0].strip()
        for match in SOURCE_URL.finditer(chunk):
            url = match.group().rstrip(".,;")
            if urlsplit(url).hostname:
                sources.setdefault(url, title)
    return [(title, url) for url, title in sources.items()]


def parse_clarification(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Read the follow-up question and any usable choices from the model reply."""
    first_line, _, remaining = text.strip().partition("\n")
    prefix, _, question = first_line.partition(":")
    if f"{prefix.upper()}:" != CLARIFICATION_PREFIX:
        return "", []

    choices = {}
    for line in remaining.splitlines():
        marker, _, payload = line.strip().partition(":")
        if marker.upper() != "OPTION":
            continue
        label, separator, query = (part.strip() for part in payload.partition("|"))
        if separator and label and query:
            choices.setdefault(label, query)
    return question.strip(), list(choices.items())[:2]


def clarification_text(text: str) -> str:
    """Read the follow-up question from a clarification reply."""
    question, _ = parse_clarification(text)
    return question


def answer(question: str) -> tuple[str, float]:
    """Answer ``question`` from the indexed FAQs.

    Retrieves the top ``N_RESULTS`` chunks from the Chroma collection and asks
    DeepSeek to answer using only that context. Returns the generated answer and
    the retrieval distance of the best matching chunk.
    """
    chunks, distances = retrieve(question)
    return generate(question.strip(), chunks), float(distances[0])


def main():
    question = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()
    answer_text, best_distance = answer(question)
    print(answer_text)
    print(f"\nBest chunk distance: {best_distance:.4f}")


if __name__ == "__main__":
    main()
