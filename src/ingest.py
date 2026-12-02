import csv
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "raw" / "faqs.csv"
    with input_path.open(encoding="utf-8", newline="") as source:
        docs = [
            {
                "id": f"faq-{index}",
                "category": row["category"],
                "question": row["question"],
                "answer": row["answer"],
                "text": f"{row['question']}\n{row['answer']}",
            }
            for index, row in enumerate(csv.DictReader(source), start=1)
        ]
    output_path = root / "data" / "processed" / "docs.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
