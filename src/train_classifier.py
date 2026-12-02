"""Check FAQ data and create an unfitted text classification pipeline."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def load_data(csv_path):
    # Step 1: Read the FAQ file without changing the original CSV.
    data = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig")
    required_columns = ["question", "category"]
    if not set(required_columns).issubset(data.columns):
        raise ValueError("The CSV must contain question and category columns.")
    if data.empty:
        raise ValueError("The FAQ file is empty.")

    # Keep only the columns needed for classification.
    data = data[required_columns].copy()
    for column in required_columns:
        data[column] = data[column].fillna("").str.strip()

    # Stop if a question or category is missing.
    if data.eq("").any().any():
        raise ValueError("Some questions or categories are empty. Check the CSV.")

    # The same question should not have different category labels.
    label_counts = data.groupby("question")["category"].nunique()
    if (label_counts > 1).any():
        raise ValueError("Some questions have conflicting categories. Check the CSV.")

    # Remove repeated questions in memory only.
    duplicate_count = int(data.duplicated(subset="question").sum())
    data = data.drop_duplicates(subset="question").reset_index(drop=True)
    if data["category"].nunique() < 2:
        raise ValueError("At least two categories are needed for classification.")

    print(f"Duplicate questions removed in memory: {duplicate_count}")
    return data


def build_pipeline():
    # Step 3: Connect text features to the classifier. Do not train yet.
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def main():
    # Find the data from the project root, regardless of the terminal folder.
    root = Path(__file__).resolve().parents[1]
    data = load_data(root / "data" / "raw" / "faqs.csv")

    # Step 2: Separate input questions (X) from target categories (y).
    X = data["question"]
    y = data["category"]

    pipeline = build_pipeline()

    # Display checks only. No training, predictions, or files are saved.
    print(f"Questions ready: {len(X)}")
    print(f"Categories: {y.nunique()}")
    print("\nQuestions per category:")
    print(y.value_counts().sort_index().to_string())
    print("\nPipeline created:")
    print(pipeline)
    print("\nSteps 1-3 complete. The model has not been trained or saved.")


if __name__ == "__main__":
    main()
