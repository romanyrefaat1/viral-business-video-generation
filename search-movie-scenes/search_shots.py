from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from text_metadata_index import (
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDING_MODEL,
    search_text_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CLIPS_DIR = PROJECT_ROOT / "data" / "shot_clips"
MANIFESTS_DIR = PROJECT_ROOT / "data" / "shots"
SHOT_METADATA_DIR = PROJECT_ROOT / "data" / "shot_metadata"
LAST_SEARCH_FILE = Path.home() / ".sentrysearch" / "last_search.json"
SENTRYSEARCH_BIN = os.environ.get("SENTRYSEARCH_BIN", "sentrysearch")

# SentrySearch writes every search to one shared receipt file. This lock prevents
# two threads in this Python process from reading each other's search receipt.
_SEARCH_LOCK = threading.Lock()


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _require_positive_finite_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _find_sentrysearch() -> str:
    executable = shutil.which(SENTRYSEARCH_BIN)
    if executable:
        return executable

    configured_path = Path(SENTRYSEARCH_BIN).expanduser()
    if configured_path.is_file() and os.access(configured_path, os.X_OK):
        return str(configured_path.resolve())

    raise FileNotFoundError(
        "Could not find the 'sentrysearch' executable. Add its uv tool directory to PATH "
        "or set SENTRYSEARCH_BIN to its full path."
    )


def _normalize_manifest_record(
    record: dict[str, Any], movie_id: str, manifest_path: Path
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"Invalid shot record in {manifest_path}: {record!r}")

    normalized = dict(record)
    if "source_file" not in normalized and "source" in normalized:
        normalized["source_file"] = normalized["source"]

    normalized.setdefault("movie_id", movie_id)
    if "movie_name" not in normalized:
        source = normalized.get("source_file") or ""
        normalized["movie_name"] = Path(source).stem if source else movie_id

    required = {"movie_id", "movie_name", "source_file", "shot_id", "start", "end"}
    missing = required - normalized.keys()
    if missing:
        raise ValueError(
            f"Shot record in {manifest_path} is missing fields: {sorted(missing)}"
        )

    if normalized["movie_id"] != movie_id:
        raise ValueError(
            f"movie_id mismatch in {manifest_path}: {normalized['movie_id']!r}"
        )

    return normalized


def _load_manifest(
    movie_id: str,
    cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    if movie_id in cache:
        return cache[movie_id]

    manifest_path = MANIFESTS_DIR / f"{movie_id}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found for movie_id={movie_id!r}: {manifest_path}"
        )

    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {manifest_path}")

    by_shot_id: dict[str, dict[str, Any]] = {}
    for raw_record in records:
        record = _normalize_manifest_record(raw_record, movie_id, manifest_path)
        shot_id = str(record["shot_id"])

        if shot_id in by_shot_id:
            raise ValueError(f"Duplicate shot_id={shot_id!r} in {manifest_path}")

        by_shot_id[shot_id] = record

    cache[movie_id] = by_shot_id
    return by_shot_id


def _load_metadata(
    movie_id: str,
    cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    if movie_id in cache:
        return cache[movie_id]

    metadata_path = SHOT_METADATA_DIR / f"{movie_id}.json"
    if not metadata_path.is_file():
        cache[movie_id] = {}
        return cache[movie_id]

    records = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(records, dict):
        raise ValueError(f"Expected a JSON object in {metadata_path}")

    cache[movie_id] = {
        str(key): value
        for key, value in records.items()
        if isinstance(value, dict)
    }
    return cache[movie_id]


def _hydrate_result(
    movie_id: str,
    shot_id: str,
    *,
    manifest_cache: dict[str, dict[str, dict[str, Any]]],
    metadata_cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any] | None:
    manifest_record = _load_manifest(movie_id, manifest_cache).get(shot_id)
    if manifest_record is None:
        return None

    metadata_record = _load_metadata(movie_id, metadata_cache).get(shot_id, {})
    clip_path = (CLIPS_DIR / movie_id / f"{shot_id}.mp4").resolve()
    if not clip_path.is_file():
        return None

    # Manifest fields and VLM metadata are combined so downstream compatibility
    # checks can access subjects, clothing, actions, expressions, setting, shot
    # type, visual_description, timestamps, and the actual clip path.
    return {
        **manifest_record,
        **metadata_record,
        "movie_id": movie_id,
        "shot_id": shot_id,
        "clip_path": str(clip_path),
    }


def search_visual_shots(
    query: str,
    limit: int = 20,
    *,
    dedupe_threshold: float = 1.0,
    timeout_seconds: int = 600,
) -> list[dict[str, Any]]:
    """Search indexed shot clips through SentrySearch's visual retrieval channel."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    _require_positive_int("limit", limit)
    _require_positive_int("timeout_seconds", timeout_seconds)

    if (
        isinstance(dedupe_threshold, bool)
        or not isinstance(dedupe_threshold, (int, float))
        or not math.isfinite(dedupe_threshold)
        or not 0.0 <= dedupe_threshold <= 1.0
    ):
        raise ValueError("dedupe_threshold must be between 0.0 and 1.0")

    command = [
        _find_sentrysearch(),
        "search",
        query.strip(),
        "--backend",
        "mlx",
        "--results",
        str(limit),
        "--dedupe",
        str(dedupe_threshold),
        "--no-trim",
    ]

    with _SEARCH_LOCK:
        previous_mtime_ns = (
            LAST_SEARCH_FILE.stat().st_mtime_ns if LAST_SEARCH_FILE.exists() else None
        )

        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "SentrySearch failed"
                + (f":\n{detail[-4000:]}" if detail else ".")
            )

        if not LAST_SEARCH_FILE.is_file():
            raise RuntimeError(
                "SentrySearch completed but did not create last_search.json"
            )

        current_mtime_ns = LAST_SEARCH_FILE.stat().st_mtime_ns
        if (
            previous_mtime_ns is not None
            and current_mtime_ns == previous_mtime_ns
        ):
            raise RuntimeError(
                "SentrySearch did not update last_search.json; refusing stale results"
            )

        try:
            receipt = json.loads(LAST_SEARCH_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read SentrySearch results: {exc}") from exc

    if not isinstance(receipt, dict):
        raise RuntimeError("SentrySearch receipt must be a JSON object")

    if receipt.get("query") != query.strip():
        raise RuntimeError(
            "Saved SentrySearch query does not match this request; "
            "possible concurrent search"
        )

    raw_results = receipt.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("SentrySearch receipt has an invalid 'results' field")

    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    metadata_cache: dict[str, dict[str, dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []
    clips_root = CLIPS_DIR.resolve()

    for raw in raw_results:
        if not isinstance(raw, dict):
            raise RuntimeError(f"Invalid SentrySearch result: {raw!r}")

        try:
            source_path = Path(raw["source_file"]).expanduser()
            if not source_path.is_absolute():
                source_path = PROJECT_ROOT / source_path
            indexed_clip = source_path.resolve()
            score = float(raw["similarity_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid SentrySearch result: {raw!r}") from exc

        try:
            relative_clip = indexed_clip.relative_to(clips_root)
        except ValueError as exc:
            raise ValueError(
                f"SentrySearch returned a clip outside {clips_root}: {indexed_clip}"
            ) from exc

        if len(relative_clip.parts) != 2 or indexed_clip.suffix.lower() != ".mp4":
            raise ValueError(
                f"Unexpected shot clip layout: {relative_clip.as_posix()}"
            )

        movie_id = relative_clip.parts[0]
        shot_id = indexed_clip.stem

        hydrated = _hydrate_result(
            movie_id,
            shot_id,
            manifest_cache=manifest_cache,
            metadata_cache=metadata_cache,
        )
        if hydrated is None:
            continue

        hydrated.update(
            similarity_score=score,
            visual_similarity_score=score,
            retrieval_sources=["visual"],
        )
        results.append(hydrated)

    return results


def search_text_shots(
    query: str,
    limit: int = 20,
    *,
    model: str = DEFAULT_EMBEDDING_MODEL,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Search VLM-generated text metadata and attach manifest/clip information."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    _require_positive_int("limit", limit)

    raw_results = search_text_metadata(
        query,
        limit=limit,
        model=model,
        db_path=db_path,
    )

    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    metadata_cache: dict[str, dict[str, dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []

    for raw in raw_results:
        movie_id = str(raw.get("movie_id") or "")
        shot_id = str(raw.get("shot_id") or "")

        hydrated = _hydrate_result(
            movie_id,
            shot_id,
            manifest_cache=manifest_cache,
            metadata_cache=metadata_cache,
        )
        if hydrated is None:
            continue

        try:
            score = float(raw["text_similarity_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid text-search result: {raw!r}") from exc

        hydrated.update(
            similarity_score=score,
            text_similarity_score=score,
            retrieval_sources=["text"],
            document_text=raw.get("document_text", ""),
        )
        results.append(hydrated)

    return results


def search_shots(
    query: str,
    limit: int = 5,
    *,
    dedupe_threshold: float = 1.0,
    timeout_seconds: int = 600,
    visual_limit: int | None = None,
    text_limit: int | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    text_db_path: Path = DEFAULT_DB_PATH,
    rrf_k: int = 60,
    visual_weight: float = 2.0,
    text_weight: float = 1.0,
    use_visual: bool = True,
    use_text: bool = True,
) -> list[dict[str, Any]]:
    """Run visual/text retrieval and combine rankings with weighted RRF.

    By default, visual results receive twice the contribution of text results.
    Raw visual and text similarity scores are not compared because their scales
    are not necessarily calibrated against each other.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    _require_positive_int("limit", limit)
    _require_positive_int("rrf_k", rrf_k)
    _require_positive_int("timeout_seconds", timeout_seconds)
    _require_positive_finite_number("visual_weight", visual_weight)
    _require_positive_finite_number("text_weight", text_weight)

    if not use_visual and not use_text:
        raise ValueError("At least one retrieval channel must be enabled")

    if visual_limit is None:
        visual_limit = max(limit * 4, 20)
    else:
        _require_positive_int("visual_limit", visual_limit)

    if text_limit is None:
        text_limit = max(limit * 4, 20)
    else:
        _require_positive_int("text_limit", text_limit)

    ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
    errors: list[str] = []

    if use_visual:
        try:
            visual_results = search_visual_shots(
                query,
                visual_limit,
                dedupe_threshold=dedupe_threshold,
                timeout_seconds=timeout_seconds,
            )
            ranked_lists.append(("visual", visual_results))
        except Exception as exc:
            errors.append(f"visual search: {exc}")
            print(
                f"[Hybrid Search] Visual channel unavailable: {exc}",
                file=sys.stderr,
            )

    if use_text:
        try:
            text_results = search_text_shots(
                query,
                text_limit,
                model=embedding_model,
                db_path=text_db_path,
            )
            ranked_lists.append(("text", text_results))
        except Exception as exc:
            errors.append(f"text search: {exc}")
            print(
                f"[Hybrid Search] Text channel unavailable: {exc}",
                file=sys.stderr,
            )

    merged: dict[tuple[str, str], dict[str, Any]] = {}

    for channel, ranked_results in ranked_lists:
        channel_weight = visual_weight if channel == "visual" else text_weight

        for rank, result in enumerate(ranked_results, start=1):
            key = (str(result["movie_id"]), str(result["shot_id"]))
            current = merged.get(key)

            if current is None:
                current = dict(result)
                current["retrieval_sources"] = []
                current["rrf_score"] = 0.0
                merged[key] = current

            # Weighted Reciprocal Rank Fusion:
            # visual contributes 2x as much as text with the default weights.
            current["rrf_score"] += channel_weight / (rrf_k + rank)

            if channel not in current["retrieval_sources"]:
                current["retrieval_sources"].append(channel)

            if channel == "visual":
                current["visual_similarity_score"] = float(
                    result.get("visual_similarity_score", result["similarity_score"])
                )
            else:
                current["text_similarity_score"] = float(
                    result.get("text_similarity_score", result["similarity_score"])
                )
                current["document_text"] = result.get("document_text", "")

    if not merged:
        if errors:
            raise RuntimeError("No candidates returned. " + " | ".join(errors))
        return []

    # Rank exclusively by weighted RRF. Do not use raw visual/text scores as a
    # tie-breaker because the two models' similarity scales are incomparable.
    results = sorted(
        merged.values(),
        key=lambda item: float(item["rrf_score"]),
        reverse=True,
    )

    # Preserve a legacy similarity_score field for existing consumers. Prefer
    # the visual score when available; use the text score for text-only results.
    # Ranking itself always uses rrf_score, never this compatibility field.
    for result in results:
        if "visual_similarity_score" in result:
            result["similarity_score"] = result["visual_similarity_score"]
        elif "text_similarity_score" in result:
            result["similarity_score"] = result["text_similarity_score"]

    return results[:limit]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hybrid search across visual clips and textual shot metadata"
    )
    parser.add_argument(
        "query",
        help="Natural-language description of the desired shot",
    )
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--mode",
        choices=("hybrid", "visual", "text"),
        default="hybrid",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
    )

    # Hybrid-search controls. Defaults give visual retrieval twice the weight.
    parser.add_argument("--visual-weight", type=float, default=2.0)
    parser.add_argument("--text-weight", type=float, default=1.0)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--visual-limit", type=int, default=None)
    parser.add_argument("--text-limit", type=int, default=None)
    parser.add_argument("--dedupe-threshold", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=int, default=600)

    return parser


def main() -> int:
    args = _build_parser().parse_args()

    if args.mode == "visual":
        results = search_visual_shots(
            args.query,
            args.limit,
            dedupe_threshold=args.dedupe_threshold,
            timeout_seconds=args.timeout_seconds,
        )
    elif args.mode == "text":
        results = search_text_shots(
            args.query,
            args.limit,
            model=args.embedding_model,
        )
    else:
        results = search_shots(
            args.query,
            args.limit,
            dedupe_threshold=args.dedupe_threshold,
            timeout_seconds=args.timeout_seconds,
            visual_limit=args.visual_limit,
            text_limit=args.text_limit,
            embedding_model=args.embedding_model,
            rrf_k=args.rrf_k,
            visual_weight=args.visual_weight,
            text_weight=args.text_weight,
        )

    if not results:
        print("No matching shots found.")
        return 0

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. [RRF={result.get('rrf_score', 0):.5f}] "
            f"[visual={result.get('visual_similarity_score', 0):.3f}] "
            f"[text={result.get('text_similarity_score', 0):.3f}] "
            f"[{','.join(result.get('retrieval_sources', []))}] "
            f"{result['movie_name']} / {result['shot_id']} "
            f"({float(result['start']):.2f}s–{float(result['end']):.2f}s)"
        )
        print(f"   Clip: {result['clip_path']}")
        if result.get("visual_description"):
            print(f"   {result['visual_description']}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
