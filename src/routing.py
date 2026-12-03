"""Decide whether a question can be answered or needs a human advisor."""

# Best cutoff from src/run_test_queries.py (17/20 = 85% correct, <= 1.2519).
DISTANCE_THRESHOLD = 1.25

# Placeholder for the intent classifier confidence; not used yet.
CONFIDENCE_THRESHOLD = None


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
