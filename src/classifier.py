"""Predict a question category with the saved model, without retraining."""

from functools import lru_cache
from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "intent_classifier.joblib"


@lru_cache(maxsize=1)
def _load_model(path: str, modified_ns: int, size: int):
    # Reuse the loaded model. File details refresh the cache after retraining.
    return joblib.load(path)


def classify(question: str) -> tuple[str, float]:
    """Return the predicted category and its confidence, between 0 and 1."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    # Resolve the model from the project folder, not the terminal folder.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Saved classifier not found. Run dvc repro or "
            "python src/train_classifier.py first."
        )
    details = MODEL_PATH.stat()
    model = _load_model(str(MODEL_PATH), details.st_mtime_ns, details.st_size)

    # Use the saved TF-IDF transformation and classifier. Do not train here.
    probabilities = model.predict_proba([question.strip()])[0]
    best_index = int(probabilities.argmax())
    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    return category, confidence
