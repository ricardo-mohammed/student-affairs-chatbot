"""Run retrieval on every test query and save distances for route tuning.

Only ``retrieve()`` is called (never the LLM), so no API key is needed.
"""

from pathlib import Path

import pandas as pd

from rag import retrieve

ROOT = Path(__file__).resolve().parents[1]


def run_queries(queries: pd.DataFrame) -> pd.DataFrame:
    """Retrieve the best chunk for each question and add distance columns."""
    results = queries.copy()
    retrievals = [retrieve(question) for question in queries["question"]]
    results["best_distance"] = [float(distances[0]) for _, distances in retrievals]
    results["top_match"] = [chunks[0][:80] for chunks, _ in retrievals]
    return results.sort_values("best_distance").reset_index(drop=True)


def print_summary(results: pd.DataFrame) -> None:
    print("\nBest distance by expected route:")
    for route, distances in results.groupby("expected_route")["best_distance"]:
        print(
            f"  {route}: count={len(distances)}, min={distances.min():.4f}, "
            f"median={distances.median():.4f}, max={distances.max():.4f}"
        )


def print_sweep(results: pd.DataFrame) -> None:
    """Try each midpoint between sorted distances as an answer/escalate cutoff."""
    ordered = results.sort_values("best_distance").reset_index(drop=True)
    distances = ordered["best_distance"].tolist()
    midpoints = [(low + high) / 2 for low, high in zip(distances, distances[1:])]
    expected_answer = ordered["expected_route"] == "answer"

    print("\nThreshold sweep (answer when distance <= threshold):")
    best = None
    for threshold in midpoints:
        hits = int(((ordered["best_distance"] <= threshold) == expected_answer).sum())
        print(f"  <= {threshold:.4f}: {hits}/{len(ordered)} correct ({hits / len(ordered):.1%})")
        if best is None or hits > best[1]:
            best = (threshold, hits)

    if best is not None:
        threshold, hits = best
        print(
            f"\nBest threshold: <= {threshold:.4f} -> "
            f"{hits}/{len(ordered)} correct ({hits / len(ordered):.1%})"
        )


def main():
    queries = pd.read_csv(ROOT / "data" / "raw" / "test_queries.csv", encoding="utf-8-sig")
    results = run_queries(queries)

    output_path = ROOT / "results" / "test_retrieval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {len(results)} retrieval results to {output_path}")

    print_summary(results)
    print_sweep(results)


if __name__ == "__main__":
    main()
