"""Eval harness for the viral video pipeline (run from the repo root, venv active).

  python -m evals.run_eval run --brand go-native                 # full 20-prompt run
  python -m evals.run_eval run --brand go-native --only vague-1,drop-1 --no-judge
  python -m evals.run_eval run --resume evals/runs/<dir>         # continue an interrupted run
  python -m evals.run_eval score-files outputs/*_blueprint.json  # score blueprints you already have
  python -m evals.run_eval compare evals/baseline.json evals/runs/<dir>/results.json
  python -m evals.run_eval calibrate --init evals/runs/<dir>/results.json
  python -m evals.run_eval calibrate evals/runs/<dir>/results.json evals/human_labels.json

Save your first full run as the baseline:  cp evals/runs/<dir>/results.json evals/baseline.json
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from src.ai.creative_director import VideoBlueprint
from src.config import OLLAMA_MODEL
from src.models.business import BusinessProfile

from evals.checks import run_checks
from evals.judge import CHECKLIST, judge_blueprint

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS = EVAL_DIR / "prompts.json"
RUNS_DIR = EVAL_DIR / "runs"


# --------------------------------------------------------------------------- scoring


def evaluate_blueprint(
    *,
    item: dict[str, Any],
    blueprint: VideoBlueprint,
    profile: BusinessProfile,
    use_judge: bool,
    judge_model: str,
    validator_passed: Optional[bool] = None,
    attempts: Optional[int] = None,
    seconds: Optional[float] = None,
) -> dict[str, Any]:
    checks = run_checks(blueprint, profile, item.get("expect"))
    judge = judge_blueprint(blueprint, profile, item["prompt"], judge_model) if use_judge else []

    det_score = sum(c.passed for c in checks) / len(checks)
    answered = [j for j in judge if j["answer"] in ("yes", "no")]
    judge_score = (sum(j["answer"] == "yes" for j in answered) / len(answered)) if answered else None
    parts = [det_score] + ([judge_score] if judge_score is not None else [])

    return {
        **item,
        "error": None,
        "validator_passed": validator_passed,
        "attempts": attempts,
        "seconds": round(seconds, 1) if seconds is not None else None,
        "title": blueprint.concept.title,
        "core_idea": blueprint.concept.core_idea,
        "captions": [s.on_screen_text for s in blueprint.video.scenes],
        "format_ids": blueprint.references.format_ids,
        "recipe_ids": blueprint.references.recipe_ids,
        "creative_strategy": (
            blueprint.creative_strategy.model_dump()
            if getattr(blueprint, "creative_strategy", None) is not None
            else None
        ),
        "checks": [c.to_dict() for c in checks],
        "judge": judge,
        "det_score": round(det_score, 3),
        "judge_score": round(judge_score, 3) if judge_score is not None else None,
        "score": round(mean(parts), 3),
    }


def failed_item(item: dict[str, Any], error: str, seconds: float) -> dict[str, Any]:
    return {**item, "error": error[:500], "seconds": round(seconds, 1), "checks": [], "judge": [],
            "det_score": 0.0, "judge_score": None, "score": 0.0,
            "format_ids": [], "recipe_ids": [], "title": "", "core_idea": "", "captions": [],
            "validator_passed": None, "attempts": None}


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [i for i in items if not i.get("error")]
    check_rates: dict[str, list[bool]] = {}
    judge_rates: dict[str, list[bool]] = {}
    for i in ok:
        for c in i["checks"]:
            check_rates.setdefault(c["id"], []).append(c["passed"])
        for j in i["judge"]:
            if j["answer"] in ("yes", "no"):
                judge_rates.setdefault(j["id"], []).append(j["answer"] == "yes")

    def rate(xs: list[bool]) -> float:
        return round(sum(xs) / len(xs), 3)

    primary = [i["recipe_ids"][0] for i in ok if i["recipe_ids"]]
    titles = [i["title"].strip().lower() for i in ok if i["title"]]
    vals = [i["validator_passed"] for i in ok if i["validator_passed"] is not None]
    judge_scores = [i["judge_score"] for i in ok if i["judge_score"] is not None]
    secs = [i["seconds"] for i in ok if i["seconds"] is not None]

    return {
        "n": len(items),
        "crashed": len(items) - len(ok),
        "mean_score": round(mean([i["score"] for i in items]), 3) if items else 0.0,
        "mean_det": round(mean([i["det_score"] for i in ok]), 3) if ok else 0.0,
        "mean_judge": round(mean(judge_scores), 3) if judge_scores else None,
        "pipeline_validator_pass_rate": round(sum(vals) / len(vals), 3) if vals else None,
        "distinct_primary_recipes": len(set(primary)),
        "title_unique_rate": round(len(set(titles)) / len(titles), 3) if titles else None,
        "mean_seconds": round(mean(secs), 1) if secs else None,
        "check_rates": {k: rate(v) for k, v in sorted(check_rates.items())},
        "judge_rates": {k: rate(v) for k, v in sorted(judge_rates.items())},
    }


def write_results(out_dir: Path, meta: dict[str, Any], items: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "metrics": aggregate(items), "items": items}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_report(out_dir: Path, results: dict[str, Any]) -> None:
    m = results["metrics"]
    lines = [
        f"# Eval report: {results['meta'].get('created')}",
        "",
        f"- items: {m['n']} (crashed: {m['crashed']})",
        f"- mean score: **{m['mean_score']}** (deterministic {m['mean_det']}, judge {m['mean_judge']})",
        f"- pipeline's own validator pass rate: {m['pipeline_validator_pass_rate']}",
        f"- distinct primary recipes: {m['distinct_primary_recipes']}, title unique rate: {m['title_unique_rate']}",
        f"- mean seconds per item: {m['mean_seconds']}",
        "",
        "## Check pass rates",
        *[f"- {k}: {v}" for k, v in m["check_rates"].items()],
        "",
        "## Judge yes rates",
        *[f"- {k}: {v}" for k, v in m["judge_rates"].items()],
        "",
        "## Per item",
        "| id | score | det | judge | recipe | failed checks | title |",
        "|---|---|---|---|---|---|---|",
    ]
    for i in results["items"]:
        failed = ", ".join(c["id"] for c in i["checks"] if not c["passed"]) or "-"
        recipe = (i["recipe_ids"] or ["-"])[0]
        lines.append(
            f"| {i['id']} | {i['score']} | {i['det_score']} | {i['judge_score']} | {recipe} | "
            f"{failed if not i['error'] else 'CRASH: ' + i['error'][:60]} | {i['title'][:40]} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- commands


def _load_profile(slug: str) -> BusinessProfile:
    from src.onboarding.service import load_saved_business_profile

    return load_saved_business_profile(slug)


def cmd_run(args: argparse.Namespace) -> None:
    from src.pipeline import run_creative_pipeline

    profile = _load_profile(args.brand)
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        prompts = [p for p in prompts if p["id"] in wanted]
    if args.limit:
        prompts = prompts[: args.limit]

    if args.resume:
        out_dir = Path(args.resume)
        prior = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        items = [i for i in prior["items"] if not i.get("error")]
        meta = prior["meta"]
    else:
        out_dir = RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        items = []
        meta = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "brand": args.brand,
            "pipeline_model": OLLAMA_MODEL,
            "judge_model": args.judge_model,
            "judge_enabled": not args.no_judge,
        }
    (out_dir / "blueprints").mkdir(parents=True, exist_ok=True)
    done = {i["id"] for i in items}

    for n, item in enumerate(prompts, start=1):
        if item["id"] in done:
            continue
        print(f"[{n}/{len(prompts)}] {item['id']}: {item['prompt'][:70]}")
        t0 = time.time()
        try:
            result = run_creative_pipeline(profile=profile, user_prompt=item["prompt"])
            (out_dir / "blueprints" / f"{item['id']}.json").write_text(
                result.blueprint.model_dump_json(indent=2), encoding="utf-8"
            )
            rec = evaluate_blueprint(
                item=item, blueprint=result.blueprint, profile=profile,
                use_judge=not args.no_judge, judge_model=args.judge_model,
                validator_passed=result.validation.passed, attempts=result.attempts,
                seconds=time.time() - t0,
            )
        except Exception as exc:
            rec = failed_item(item, f"{type(exc).__name__}: {exc}", time.time() - t0)
        print(f"    score={rec['score']} error={rec['error']}")
        items.append(rec)
        write_results(out_dir, meta, items)  # checkpoint after every prompt

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    write_report(out_dir, results)
    print(f"\nSaved: {out_dir / 'results.json'}\nReport: {out_dir / 'report.md'}")
    print(f"Mean score: {results['metrics']['mean_score']}")


def cmd_score_files(args: argparse.Namespace) -> None:
    profile = _load_profile(args.brand)
    items = []
    for f in args.files:
        path = Path(f)
        item = {"id": path.stem, "prompt": args.prompt or "(unknown prompt)", "tags": ["existing"], "expect": {}}
        try:
            bp = VideoBlueprint.model_validate_json(path.read_text(encoding="utf-8"))
            items.append(evaluate_blueprint(
                item=item, blueprint=bp, profile=profile,
                use_judge=not args.no_judge, judge_model=args.judge_model,
            ))
        except Exception as exc:
            items.append(failed_item(item, f"{type(exc).__name__}: {exc}", 0.0))
        print(f"{path.name}: score={items[-1]['score']}")
    out_dir = RUNS_DIR / ("files_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "brand": args.brand,
            "judge_model": args.judge_model, "judge_enabled": not args.no_judge, "source": "score-files"}
    write_results(out_dir, meta, items)
    write_report(out_dir, json.loads((out_dir / "results.json").read_text(encoding="utf-8")))
    print(f"Saved: {out_dir / 'results.json'}")


def cmd_compare(args: argparse.Namespace) -> None:
    a = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    b = json.loads(Path(args.new).read_text(encoding="utf-8"))
    ma, mb = a["metrics"], b["metrics"]

    def line(name: str, x: Any, y: Any) -> None:
        delta = f"{y - x:+.3f}" if isinstance(x, (int, float)) and isinstance(y, (int, float)) else ""
        print(f"{name:34s} {str(x):>8s} -> {str(y):>8s}  {delta}")

    print(f"{'metric':34s} {'before':>8s}    {'after':>8s}")
    for key in ("mean_score", "mean_det", "mean_judge", "crashed", "pipeline_validator_pass_rate",
                "distinct_primary_recipes", "title_unique_rate", "mean_seconds"):
        line(key, ma.get(key), mb.get(key))
    print("\n-- deterministic checks (pass rate)")
    for k in sorted(set(ma["check_rates"]) | set(mb["check_rates"])):
        line(k, ma["check_rates"].get(k), mb["check_rates"].get(k))
    print("\n-- judge questions (yes rate)")
    for k in sorted(set(ma["judge_rates"]) | set(mb["judge_rates"])):
        line(k, ma["judge_rates"].get(k), mb["judge_rates"].get(k))

    before = {i["id"]: i["score"] for i in a["items"]}
    regress = [(i["id"], before[i["id"]], i["score"]) for i in b["items"]
               if i["id"] in before and i["score"] < before[i["id"]] - 0.1]
    print("\n-- regressions (score dropped by more than 0.1)")
    print("\n".join(f"{r[0]}: {r[1]} -> {r[2]}" for r in regress) or "none")


def cmd_calibrate(args: argparse.Namespace) -> None:
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if args.init:
        out = Path(args.labels or EVAL_DIR / "human_labels.json")
        template = {
            i["id"]: {"_idea": f"{i['title']}: {i['core_idea']}", "_captions": i["captions"],
                      **{qid: None for qid, _ in CHECKLIST}}
            for i in results["items"] if not i["error"]
        }
        out.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Template written to {out}. Fill each question with true/false by hand, then rerun without --init.")
        return

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    stats: dict[str, dict[str, int]] = {}
    for item in results["items"]:
        human = labels.get(item["id"], {})
        for j in item["judge"]:
            h = human.get(j["id"])
            if h is None or j["answer"] not in ("yes", "no"):
                continue
            s = stats.setdefault(j["id"], {"n": 0, "agree": 0, "judge_yes_human_no": 0, "judge_no_human_yes": 0})
            s["n"] += 1
            jy = j["answer"] == "yes"
            s["agree"] += int(jy == h)
            s["judge_yes_human_no"] += int(jy and not h)
            s["judge_no_human_yes"] += int((not jy) and h)
    print(f"{'question':24s} {'n':>3s} {'agree':>6s} {'too_lenient':>12s} {'too_harsh':>10s}")
    for q, s in stats.items():
        print(f"{q:24s} {s['n']:>3d} {s['agree'] / s['n']:>6.0%} {s['judge_yes_human_no']:>12d} {s['judge_no_human_yes']:>10d}")
    print("\nRule of thumb: below ~75% agreement, rewrite the question or use a bigger judge model before trusting it.")


# --------------------------------------------------------------------------- entry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--brand", default="go-native")
    r.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    r.add_argument("--only", help="comma-separated prompt ids")
    r.add_argument("--limit", type=int)
    r.add_argument("--no-judge", action="store_true")
    r.add_argument("--judge-model", default=OLLAMA_MODEL)
    r.add_argument("--resume", help="existing run directory to continue")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score-files")
    s.add_argument("files", nargs="+")
    s.add_argument("--brand", default="go-native")
    s.add_argument("--prompt", help="the prompt these blueprints were generated from")
    s.add_argument("--no-judge", action="store_true")
    s.add_argument("--judge-model", default=OLLAMA_MODEL)
    s.set_defaults(fn=cmd_score_files)

    c = sub.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("new")
    c.set_defaults(fn=cmd_compare)

    k = sub.add_parser("calibrate")
    k.add_argument("results")
    k.add_argument("labels", nargs="?")
    k.add_argument("--init", action="store_true")
    k.set_defaults(fn=cmd_calibrate)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()