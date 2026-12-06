"""Evaluate a frozen model and router. DeepSeek answer review is optional."""

import argparse
import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/evaluation"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signatures():
    # Record the exact model, knowledge, and inference code used in validation.
    return {name: sha256(ROOT / path) for name, path in {
        "model_sha256": "models/intent_classifier.joblib",
        "knowledge_sha256": "data/processed/docs.json",
        "retrieval_code_sha256": "src/rag.py",
        "classifier_code_sha256": "src/classifier.py",
        "routing_code_sha256": "src/routing.py",
    }.items()}


def read_queries(path):
    # Proposed synthetic cases need review; they are not real student requests.
    data = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    columns = ["question", "expected_category", "expected_route", "relevant_doc_ids", "reference_answer"]
    if data.empty or not set(columns).issubset(data.columns):
        raise ValueError(f"Expected non-empty query data with columns: {columns}")
    data = data[columns].copy()
    for column in columns:
        data[column] = data[column].str.strip()
    if data[["question", "expected_category", "expected_route"]].eq("").any().any():
        raise ValueError("A question, category, or route is empty.")
    if not data["expected_route"].isin(["answer", "escalate"]).all():
        raise ValueError("Routes must be answer or escalate.")
    if data["question"].str.casefold().duplicated().any():
        raise ValueError("Repeated questions found in this split.")
    routine = data["expected_route"] == "answer"
    if data.loc[routine, ["relevant_doc_ids", "reference_answer"]].eq("").any().any():
        raise ValueError("Answerable queries need reference document IDs and an answer.")
    return data


def check_overlap(data, other_paths):
    # Prevent exact reuse across training, old experiments, and new splits.
    current = set(data["question"].str.strip().str.casefold())
    for path in other_paths:
        other = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        overlap = current & set(other["question"].str.strip().str.casefold())
        if overlap:
            raise ValueError(f"Repeated questions across splits: {path.name}: {sorted(overlap)}")


@contextmanager
def evaluation_collection():
    # Chroma can update storage on reads. Query a copy to keep DVC outputs stable.
    import chromadb
    from rag import COLLECTION_NAME

    with TemporaryDirectory(prefix="student-chatbot-evaluation-") as folder:
        index = Path(folder) / "chroma"
        shutil.copytree(ROOT / "models/chroma", index)
        # Closing the client releases file locks before cleanup on Windows.
        with chromadb.PersistentClient(path=str(index)) as client:
            yield client.get_collection(name=COLLECTION_NAME)


def collect_predictions(data):
    # No training and no LLM calls happen in this function.
    from classifier import classify
    from rag import N_RESULTS

    docs = json.loads((ROOT / "data/processed/docs.json").read_text(encoding="utf-8"))
    text_to_ids = {}
    for doc in docs:
        text_to_ids.setdefault(doc["text"], set()).add(doc["id"])
    known_ids = {doc["id"] for doc in docs}
    categories = set(pd.read_csv(ROOT / "data/raw/faqs.csv")["category"])
    rows, contexts = [], []
    with evaluation_collection() as collection:
        if collection.count() != len(docs):
            raise ValueError("Index document count differs from docs.json. Rebuild ingest and embed.")
        for row in data.to_dict("records"):
            expected_ids = set(filter(None, row["relevant_doc_ids"].split("|")))
            routine = row["expected_route"] == "answer"
            if not expected_ids.issubset(known_ids):
                raise ValueError("Unknown reference document. Rebuild the index and check relevant_doc_ids.")
            if routine and row["expected_category"] not in categories:
                raise ValueError(f"Unknown routine category: {row['expected_category']}")
            category, confidence = classify(row["question"])
            matches = collection.query(query_texts=[row["question"]], n_results=N_RESULTS)
            chunks = (matches.get("documents") or [[]])[0]
            distances = (matches.get("distances") or [[]])[0]
            # Map retrieved text to IDs without changing rag.py.
            if not chunks or len(chunks) != len(distances):
                raise ValueError("Retrieval returned empty or inconsistent matches.")
            if any(chunk not in text_to_ids for chunk in chunks):
                raise ValueError("Index and docs.json disagree. Rebuild ingest and embed with DVC.")
            retrieved = [text_to_ids[chunk] for chunk in chunks]
            if not np.isfinite(distances).all() or not np.isfinite(confidence):
                raise ValueError("Non-finite confidence or retrieval distance.")
            row.update(
                predicted_category=category, confidence=float(confidence), best_distance=float(distances[0]),
                top_match=chunks[0].split("\n", 1)[0],
                retrieved_doc_ids="|".join(sorted(set.union(*retrieved))),
                category_correct=(category == row["expected_category"]) if routine else None,
                retrieval_hit_at_1=bool(expected_ids & retrieved[0]) if routine else None,
                retrieval_hit_at_3=bool(expected_ids & set.union(*retrieved)) if routine else None,
            )
            rows.append(row)
            contexts.append(chunks)
    return pd.DataFrame(rows), contexts


def predict_routes(data, distance_threshold, confidence_threshold):
    # Match the live routing rule: distant OR low-confidence queries escalate.
    escalate = data["best_distance"].to_numpy() > distance_threshold
    if confidence_threshold is not None:
        escalate |= data["confidence"].to_numpy() < confidence_threshold
    return np.where(escalate, "escalate", "answer")


def routing_scores(expected, predicted):
    # Escalation is the positive class. Count both types of routing error.
    actual, guess = np.asarray(expected) == "escalate", np.asarray(predicted) == "escalate"
    tp, tn = int((actual & guess).sum()), int((~actual & ~guess).sum())
    fp, fn = int((~actual & guess).sum()), int((actual & ~guess).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "accuracy": (tp + tn) / len(actual), "balanced_accuracy": (recall + specificity) / 2,
        "escalation_precision": tp / (tp + fp) if tp + fp else 0.0, "escalation_recall": recall,
        "unnecessary_escalations": fp, "missed_escalations": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def save_figures(data, labels, category_matrix, route_matrix):
    # Save static graphs without opening a window.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = RESULTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    def matrix_plot(matrix, names, title, name):
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set(xlabel="Predicted", ylabel="Actual", title=title)
        midpoint = float(np.asarray(matrix).max()) / 2
        for i in range(len(names)):
            for j in range(len(names)):
                color = "white" if matrix[i][j] > midpoint else "black"
                ax.text(j, i, str(matrix[i][j]), ha="center", va="center", color=color)
        fig.tight_layout()
        fig.savefig(folder / name, dpi=150)
        plt.close(fig)
    matrix_plot(category_matrix, labels, "Categories: final synthetic test", "classifier_confusion.png")
    matrix_plot(route_matrix, ["answer", "escalate"], "Routing: before LLM generation", "routing_confusion.png")
    routine = data[data["expected_route"] == "answer"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for correct, label in [(True, "Correct category"), (False, "Incorrect category")]:
        values = routine.loc[routine["category_correct"] == correct, "confidence"]
        ax.hist(values, bins=np.linspace(0, 1, 11), alpha=0.6, label=label)
    ax.set(xlabel="Category confidence", ylabel="Questions", title="Confidence is not answer accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "confidence_distribution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Hit@1", "Hit@3"], [routine["retrieval_hit_at_1"].mean(), routine["retrieval_hit_at_3"].mean()], color="steelblue")
    ax.set(ylim=(0, 1), ylabel="Fraction of answerable questions", title="Expected document retrieved")
    fig.tight_layout()
    fig.savefig(folder / "retrieval_hit_rate.png", dpi=150)
    plt.close(fig)


def review_answers(data, contexts):
    # Optional paid API calls. Human labels remain blank; do not auto-grade text.
    from rag import generate, is_no_answer, parse_clarification, retrieved_sources
    path = RESULTS / "llm_review.csv"
    if path.exists():
        raise FileExistsError("llm_review.csv exists. Keep or rename it before starting a new API run.")
    rows = []
    for row, chunks in zip(data.to_dict("records"), contexts):
        row.update(reply="", response_type="router_escalated", api_error="", supported_by_sources="",
                   covers_request="", appropriate_action="", reviewer_notes="")
        if row["predicted_route"] == "answer":
            try:
                text = generate(row["question"], chunks)
                clarification, _ = parse_clarification(text)
                row["reply"] = text
                row["response_type"] = ("clarify" if clarification else
                    "llm_escalated" if not text or is_no_answer(text) else "answer")
            except Exception as exc:
                row["response_type"], row["api_error"] = "error", str(exc)
        row["retrieved_context"] = json.dumps(chunks, ensure_ascii=False)
        row["retrieved_sources"] = json.dumps(retrieved_sources(chunks), ensure_ascii=False)
        rows.append(row)
        # Save completed calls incrementally and preserve previous manual reviews.
        pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Review sheet saved to {path}. Human ratings are intentionally blank.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-llm", action="store_true", help="Call DeepSeek and save a human review sheet")
    args = parser.parse_args()
    # Read frozen settings before opening final test labels.
    config_path = ROOT / "models/routing_thresholds.json"
    if not config_path.exists():
        raise FileNotFoundError("Run dvc repro or python src/tune_routing.py first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["signatures"] != signatures():
        raise ValueError("Model, knowledge, or inference code changed. Run dvc repro.")
    validation_path = ROOT / "data/raw/validation_queries.csv"
    if config["validation_sha256"] != sha256(validation_path):
        raise ValueError("Validation data changed. Run dvc repro.")
    test_path = ROOT / "data/raw/final_test_queries.csv"
    queries = read_queries(test_path)
    check_overlap(queries, [ROOT / "data/raw/faqs.csv", validation_path, ROOT / "data/raw/test_queries.csv"])
    if set(queries["expected_route"]) != {"answer", "escalate"}:
        raise ValueError("Final test data needs both answer and escalation cases.")
    data, contexts = collect_predictions(queries)
    data["predicted_route"] = predict_routes(data, config["distance_threshold"], config["confidence_threshold"])
    # Confirm that batch scoring agrees with the live chatbot router.
    from routing import route
    live_routes = [route(float(row.best_distance), float(row.confidence)) for row in data.itertuples()]
    if not np.array_equal(data["predicted_route"].to_numpy(), live_routes):
        raise ValueError("Batch evaluation and live routing disagree. Check routing.py.")
    data["route_correct"] = data["predicted_route"] == data["expected_route"]
    routine = data[data["expected_route"] == "answer"]
    labels = sorted(pd.read_csv(ROOT / "data/raw/faqs.csv")["category"].unique())
    report = classification_report(routine["expected_category"], routine["predicted_category"], labels=labels,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(routine["expected_category"], routine["predicted_category"], labels=labels)
    route_metrics = routing_scores(data["expected_route"], data["predicted_route"])
    metrics = {
        "dataset": "final_test_queries.csv", "data_origin": "proposed synthetic test cases",
        "test_sha256": sha256(test_path), "signatures": signatures(),
        "total_questions": len(data), "category_questions": len(routine),
        "thresholds": {key: config[key] for key in ["distance_threshold", "confidence_threshold"]},
        "category_accuracy": float(accuracy_score(routine["expected_category"], routine["predicted_category"])),
        "classification_report": report, "routing": route_metrics,
        "baseline_distance_only": routing_scores(data["expected_route"], predict_routes(data, 1.25, None)),
        "tuned_distance_without_confidence": routing_scores(data["expected_route"],
            predict_routes(data, config["distance_threshold"], None)),
        "retrieval": {"hit_at_1": float(routine["retrieval_hit_at_1"].mean()),
                      "hit_at_3": float(routine["retrieval_hit_at_3"].mean())},
        "limitation": "Small synthetic splits; routing is measured before LLM refusal or clarification. "
                      "Retrieval hits do not prove answer correctness.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULTS / "predictions.csv", index=False)
    pd.DataFrame(report).T.to_csv(RESULTS / "classification_report.csv")
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(RESULTS / "confusion_matrix.csv")
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_figures(data, labels, matrix.tolist(), route_metrics["confusion_matrix"])
    print(f"Category accuracy: {metrics['category_accuracy']:.2%} ({len(routine)} questions)")
    print(f"Routing accuracy: {route_metrics['accuracy']:.2%}; balanced accuracy: {route_metrics['balanced_accuracy']:.2%}")
    print(f"Retrieval hit@3: {metrics['retrieval']['hit_at_3']:.2%}")
    print(f"Reports and figures: {RESULTS}")
    print(metrics["limitation"])
    if args.with_llm:
        review_answers(data, contexts)


if __name__ == "__main__":
    main()
