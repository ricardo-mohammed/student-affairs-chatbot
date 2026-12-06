"""Decide whether a question can be answered or needs a human advisor."""

import hashlib
import json
import math
from pathlib import Path


def _load_thresholds():
    # Keep previous behavior until validation has generated a configuration.
    root = Path(__file__).resolve().parents[1]
    path = root / "models/routing_thresholds.json"
    if not path.exists():
        return 1.25, None
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("Unknown routing configuration. Run dvc repro.")
    # Do not apply old cutoffs to a different model or knowledge base.
    files = {
        "model_sha256": root / "models/intent_classifier.joblib",
        "knowledge_sha256": root / "data/processed/docs.json",
        "retrieval_code_sha256": root / "src/rag.py",
        "classifier_code_sha256": root / "src/classifier.py",
        "routing_code_sha256": root / "src/routing.py",
    }
    for name, file in files.items():
        if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != config["signatures"][name]:
            raise ValueError("Routing configuration is out of date. Run dvc repro.")
    validation = root / "data/raw/validation_queries.csv"
    if not validation.exists() or hashlib.sha256(validation.read_bytes()).hexdigest() != config["validation_sha256"]:
        raise ValueError("Validation changed. Run dvc repro.")
    distance = float(config["distance_threshold"])
    confidence = config["confidence_threshold"]
    if not math.isfinite(distance):
        raise ValueError("Distance threshold must be finite.")
    if confidence is not None and not 0 <= float(confidence) <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    return distance, None if confidence is None else float(confidence)


# Restart Streamlit after recalibration to load the new settings.
DISTANCE_THRESHOLD, CONFIDENCE_THRESHOLD = _load_thresholds()


def route(best_distance: float, confidence: float | None = None) -> str:
    """Return "answer" or "escalate" for a retrieval distance and confidence.

    Lower distance means a closer match, so a distance above the threshold
    means the FAQ does not really cover the question. The confidence signal is
    optional and ignored until ``CONFIDENCE_THRESHOLD`` is set.
    """
    if best_distance > DISTANCE_THRESHOLD:
        return "escalate"
    if (
        CONFIDENCE_THRESHOLD is not None
        and confidence is not None
        and confidence < CONFIDENCE_THRESHOLD
    ):
        return "escalate"
    return "answer"
