import json
from pathlib import Path

import chromadb


def main():
    root = Path(__file__).resolve().parents[1]
    docs_path = root / "data" / "processed" / "docs.json"
    docs = json.loads(docs_path.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=str(root / "models" / "chroma"))
    collection = client.get_or_create_collection(name="student_faqs")
    collection.upsert(
        ids=[doc["id"] for doc in docs],
        documents=[doc["text"] for doc in docs],
    )
    print(f"Indexed {collection.count()} documents.")


if __name__ == "__main__":
    main()