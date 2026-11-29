from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
CLIPS_DIR = PROJECT_ROOT / "data" / "shot_clips"
MANIFESTS_DIR = PROJECT_ROOT / "data" / "shots"
LAST_SEARCH_FILE = Path.home() / ".sentrysearch" / "last_search.json"
SENTRYSEARCH_BIN = os.environ.get("SENTRYSEARCH_BIN", "sentrysearch")

# SentrySearch writes each search to one shared last_search.json file. Serialize
# calls made through this module so two agent requests cannot read each other's
# results. Do not mix these calls with direct SentrySearch searches concurrently.
_SEARCH_LOCK = threading.Lock()


def _find_sentrysearch() -> str:
    """Resolve the SentrySearch executable or raise a useful error."""
    executable = shutil.which(SENTRYSEARCH_BIN)
    if executable:
        return executable

    configured_path = Path(SENTRYSEARCH_BIN).expanduser()
    if configured_path.is_file() and os.access(configured_path, os.X_OK):
        return str(configured_path.resolve())

    raise FileNotFoundError(
        "Could not find the 'sentrysearch' executable. Make sure its uv tool "
        "directory is on PATH, or set SENTRYSEARCH_BIN to the full executable path."
    )


def _normalize_manifest_record(
    record: dict[str, Any], movie_id: str, manifest_path: Path
) -> dict[str, Any]:
    """Normalize both the canonical 6-field schema and the legacy 'test' manifest schema."""
    if not isinstance(record, dict):
        raise ValueError(f"Invalid shot record in {manifest_path}: {record!r}")

    normalized = dict(record)

    # Handle legacy/test schema: uses 'source' instead of 'source_file', and omits 'movie_id' / 'movie_name'
    if "source_file" not in normalized and "source" in normalized:
        normalized["source_file"] = normalized["source"]

    if "movie_id" not in normalized:
        normalized["movie_id"] = movie_id

    if "movie_name" not in normalized:
        source_val = normalized.get("source_file") or ""
        normalized["movie_name"] = Path(source_val).stem if source_val else movie_id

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


def _load_manifest(movie_id: str, cache: dict[str, dict[str, dict[str, Any]]]):
    """Load one movie manifest and index its records by shot_id."""
    if movie_id in cache:
        return cache[movie_id]

    manifest_path = MANIFESTS_DIR / f"{movie_id}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found for movie_id={movie_id!r}: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {manifest_path}")

    by_shot_id: dict[str, dict[str, Any]] = {}
    for raw_record in records:
        record = _normalize_manifest_record(raw_record, movie_id, manifest_path)
        shot_id = record["shot_id"]
        if shot_id in by_shot_id:
            raise ValueError(f"Duplicate shot_id={shot_id!r} in {manifest_path}")
        by_shot_id[shot_id] = record

    cache[movie_id] = by_shot_id
    return by_shot_id


def search_shots(
    query: str,
    limit: int = 5,
    *,
    dedupe_threshold: float = 1.0,
    timeout_seconds: int = 600,
) -> list[dict[str, Any]]:
    """Search indexed shots and return agent-friendly, structured matches."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if not 0.0 <= dedupe_threshold <= 1.0:
        raise ValueError("dedupe_threshold must be between 0.0 and 1.0")
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive")

    executable = _find_sentrysearch()
    command = [
        executable,
        "search",
        query.strip(),
        "--backend", "mlx",
        "--results", str(limit),
        "--dedupe", str(dedupe_threshold),
        "--no-trim",
    ]

    with _SEARCH_LOCK:
        previous_mtime_ns = (
            LAST_SEARCH_FILE.stat().st_mtime_ns
            if LAST_SEARCH_FILE.exists()
            else None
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
                "SentrySearch completed but did not create last_search.json. "
                "Check the installed SentrySearch version."
            )

        current_mtime_ns = LAST_SEARCH_FILE.stat().st_mtime_ns
        if previous_mtime_ns is not None and current_mtime_ns == previous_mtime_ns:
            raise RuntimeError(
                "SentrySearch did not update last_search.json; refusing to return "
                "potentially stale results."
            )

        try:
            with LAST_SEARCH_FILE.open("r", encoding="utf-8") as file:
                search_receipt = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read SentrySearch results: {exc}") from exc

    if search_receipt.get("query") != query.strip():
        raise RuntimeError(
            "The saved SentrySearch query does not match this request. "
            "Another search may have run at the same time."
        )

    raw_results = search_receipt.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("SentrySearch receipt has an invalid 'results' field")

    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    structured_results: list[dict[str, Any]] = []
    clips_root = CLIPS_DIR.resolve()

    for result in raw_results:
        try:
            indexed_clip = Path(result["source_file"]).expanduser().resolve()
            score = float(result["similarity_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid result returned by SentrySearch: {result!r}") from exc

        if not indexed_clip.is_file():
            raise FileNotFoundError(
                f"Indexed shot clip is missing: {indexed_clip}. "
                "The clip may have been moved or renamed after indexing."
            )

        try:
            relative_clip = indexed_clip.relative_to(clips_root)
        except ValueError as exc:
            raise ValueError(
                f"SentrySearch returned a clip outside the project's shot clip folder: "
                f"{indexed_clip}"
            ) from exc

        if len(relative_clip.parts) != 2:
            raise ValueError(
                "Unexpected shot clip layout. Expected "
                "data/shot_clips/<movie_id>/<shot_id>.mp4, got: "
                f"{relative_clip.as_posix()}"
            )

        movie_id = relative_clip.parts[0]
        shot_id = indexed_clip.stem
        movie_shots = _load_manifest(movie_id, manifest_cache)
        shot = movie_shots.get(shot_id)

        if shot is None:
            raise KeyError(
                f"No manifest record found for movie_id={movie_id!r}, "
                f"shot_id={shot_id!r}"
            )

        structured_results.append({
            **shot,
            "similarity_score": score,
            "clip_path": str(indexed_clip),
        })

    return structured_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search the indexed movie shots")
    parser.add_argument("query", help="Natural-language description of the shot")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    for rank, result in enumerate(search_shots(args.query, limit=args.limit), start=1):
        print(f"{rank}. [{result['similarity_score']:.3f}] "
              f"{result['movie_name']} / {result['shot_id']} "
              f"({result['start']:.2f}s–{result['end']:.2f}s)")
        print(f"   Clip: {result['clip_path']}")