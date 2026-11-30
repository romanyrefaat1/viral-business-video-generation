"""Run a deterministic retrieval benchmark against the current local Layer 3 index.

Usage:
  python -m evals.run_retrieval_eval --brand go-native
  python -m evals.run_retrieval_eval --brand go-native --top-k 3
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import RetrievalConstraintError, retrieve_candidate_formats
from src.onboarding.service import load_saved_business_profile

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVAL_DIR / "retrieval_cases.json"
DEFAULT_RUNS = EVAL_DIR / "runs"


def evaluate_case(
    *, case: dict[str, Any], loader: KnowledgeLoader, profile: Any, top_k: int,
) -> dict[str, Any]:
    retrieval_error = None
    try:
        candidates = retrieve_candidate_formats(
            loader=loader,
            profile=profile,
            user_prompt=case["prompt"],
            top_k=top_k,
        )
    except RetrievalConstraintError as exc:
        candidates = []
        retrieval_error = str(exc)
    expected = set(case.get("expected_recipes", []))
    ranked_recipes = [candidate.recipe_id for candidate in candidates]
    first_relevant_rank = next(
        (rank for rank, recipe in enumerate(ranked_recipes, start=1) if recipe in expected),
        None,
    ) if expected else None

    expects_single_shot = bool(case.get("expect_single_shot"))
    constraint_violations = [
        candidate.format_id
        for candidate in candidates
        if expects_single_shot and candidate.shot_count != 1
    ]

    return {
        "id": case["id"],
        "prompt": case["prompt"],
        "expected_recipes": sorted(expected),
        "ranked_recipes": ranked_recipes,
        "ranked_format_ids": [candidate.format_id for candidate in candidates],
        "hit_at_1": bool(expected and ranked_recipes and ranked_recipes[0] in expected),
        "hit_at_k": bool(first_relevant_rank is not None),
        "reciprocal_rank": round(1 / first_relevant_rank, 4) if first_relevant_rank else 0.0,
        "constraint_violations": constraint_violations,
        "retrieval_error": retrieval_error,
        "candidates": [candidate.model_dump() for candidate in candidates],
    }


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    labelled = [item for item in items if item["expected_recipes"]]
    rr = [item["reciprocal_rank"] for item in labelled]
    return {
        "cases": len(items),
        "labelled_cases": len(labelled),
        "hit_at_1": round(mean([float(item["hit_at_1"]) for item in labelled]), 3) if labelled else None,
        "hit_at_k": round(mean([float(item["hit_at_k"]) for item in labelled]), 3) if labelled else None,
        "mean_reciprocal_rank": round(mean(rr), 3) if rr else None,
        "empty_results": sum(not item["ranked_format_ids"] for item in items),
        "constraint_violations": sum(len(item["constraint_violations"]) for item in items),
        "unsatisfied_hard_constraints": sum(bool(item["retrieval_error"]) for item in items),
    }


def write_report(out_dir: Path, brand: str, top_k: int, metrics: dict[str, Any], items: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "brand": brand,
            "top_k": top_k,
            "source": "Layer 3 deterministic retrieval benchmark",
        },
        "metrics": metrics,
        "items": items,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Retrieval benchmark",
        "",
        f"- Brand: {brand}",
        f"- Candidate depth: {top_k}",
        f"- Cases: {metrics['cases']} ({metrics['labelled_cases']} with expected recipe labels)",
        f"- Hit@1: {metrics['hit_at_1']}",
        f"- Hit@{top_k}: {metrics['hit_at_k']}",
        f"- Mean reciprocal rank: {metrics['mean_reciprocal_rank']}",
        f"- Empty results: {metrics['empty_results']}",
        f"- Hard-constraint violations: {metrics['constraint_violations']}",
        f"- Unsatisfied hard constraints: {metrics['unsatisfied_hard_constraints']}",
        "",
        "## Cases",
        "",
        "| Case | Expected recipes | Retrieved recipes | Hit@1 | Hit@K |",
        "|---|---|---|---:|---:|",
    ]
    for item in items:
        lines.append(
            f"| {item['id']} | {', '.join(item['expected_recipes']) or '—'} | "
            f"{', '.join(recipe or '—' for recipe in item['ranked_recipes']) or '—'} | "
            f"{item['hit_at_1']} | {item['hit_at_k']} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Expected recipe groups are routing targets for human review, not objective truth or a measure of virality. "
        "Inspect each case's candidate reasons in results.json before changing weights or route triggers.",
    ])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brand", default="go-native")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    profile = load_saved_business_profile(args.brand)
    loader = KnowledgeLoader()
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]

    items = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case['id']}: {case['prompt'][:72]}")
        items.append(evaluate_case(case=case, loader=loader, profile=profile, top_k=args.top_k))
        print(f"    recipes={items[-1]['ranked_recipes']} hit@k={items[-1]['hit_at_k']}")

    metrics = aggregate(items)
    out_dir = Path(args.out_dir) if args.out_dir else (
        DEFAULT_RUNS / ("retrieval_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    )
    write_report(out_dir, args.brand, args.top_k, metrics, items)
    print("\nMetrics:", json.dumps(metrics, indent=2))
    print(f"Saved: {out_dir / 'results.json'}")
    print(f"Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
