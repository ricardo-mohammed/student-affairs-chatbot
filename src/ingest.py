import csv
import json
import re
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
    policy_path = input_path.with_name("policies.md")
    sections = re.split(r"^## +(.+)$", policy_path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    for index, (title, body) in enumerate(zip(sections[1::2], sections[2::2]), start=1):
        title = title.strip()
        body = body.strip()
        docs.append({
            "id": f"policy-{index}",
            "category": "Policy reference",
            "question": title,
            "answer": body,
            "text": f"{title}\n{body}",
        })

    output_path = root / "data" / "processed" / "docs.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
