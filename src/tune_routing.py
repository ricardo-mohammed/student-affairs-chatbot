"""Choose routing cutoffs using validation only, never final test labels."""

import json

import pandas as pd

from evaluate import (ROOT, check_overlap, collect_predictions, predict_routes,
                      read_queries, routing_scores, sha256, signatures)


def candidates(values, lower, upper):
    # Midpoints cover each possible split between observed validation values.
    unique = sorted(set(float(value) for value in values))
    return [lower] + [(a + b) / 2 for a, b in zip(unique, unique[1:])] + [upper]


def main():
    path = ROOT / "data/raw/validation_queries.csv"
    queries = read_queries(path)
    check_overlap(queries, [ROOT / "data/raw/faqs.csv", ROOT / "data/raw/test_queries.csv"])
    if set(queries["expected_route"]) != {"answer", "escalate"}:
        raise ValueError("Validation needs both answerable and escalation cases.")
    data, _ = collect_predictions(queries)
    distances = candidates(data["best_distance"], float(data["best_distance"].min()) - 1e-9,
                           float(data["best_distance"].max()) + 1e-9)
    confidences = [None] + candidates(data["confidence"], 0.0, 1.0)
    rows, best, best_key = [], None, None
    for distance in distances:
        for confidence in confidences:
            predicted = predict_routes(data, distance, confidence)
            scores = routing_scores(data["expected_route"], predicted)
            rows.append({"distance_threshold": distance, "confidence_threshold": confidence,
                         **{key: value for key, value in scores.items() if key != "confusion_matrix"}})
            # Prefer balanced accuracy, escalation recall, then overall accuracy.
            # On equal scores, prefer no confidence cutoff and the old distance.
            key = (scores["balanced_accuracy"], scores["escalation_recall"], scores["accuracy"],
                   confidence is None, -abs(distance - 1.25))
            if best_key is None or key > best_key:
                best_key = key
                best = {"distance_threshold": distance, "confidence_threshold": confidence,
                        "validation_scores": scores}

    best.update(schema_version=1, validation_sha256=sha256(path), signatures=signatures(),
                validation_questions=len(data), data_origin="proposed synthetic validation cases",
                selection_rule="Maximize balanced accuracy, escalation recall, then accuracy. "
                               "Ties prefer no confidence cutoff and distance closest to 1.25.")
    config_path = ROOT / "models/routing_thresholds.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    folder = ROOT / "results/validation"
    folder.mkdir(parents=True, exist_ok=True)
    data["predicted_route"] = predict_routes(data, best["distance_threshold"], best["confidence_threshold"])
    data.to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "threshold_comparison.csv", index=False)
    confidence = best["confidence_threshold"]
    print(f"Distance cutoff: {best['distance_threshold']:.4f}")
    print(f"Confidence cutoff: {'disabled (no validation benefit)' if confidence is None else f'{confidence:.2%}'}")
    print(f"Validation balanced accuracy: {best['validation_scores']['balanced_accuracy']:.2%}")
    print("Thresholds are frozen. Final test labels were not read or used for tuning.")


if __name__ == "__main__":
    main()
