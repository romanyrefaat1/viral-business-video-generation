from __future__ import annotations

import json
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

# SentrySearch writes every search to one shared receipt file. Keep access serialized.
_SEARCH_LOCK = threading.Lock()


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
        raise ValueError(f"Shot record in {manifest_path} is missing fields: {sorted(missing)}")
    if normalized["movie_id"] != movie_id:
        raise ValueError(f"movie_id mismatch in {manifest_path}: {normalized['movie_id']!r}")
    return normalized


def _load_manifest(movie_id: str, cache: dict[str, dict[str, dict[str, Any]]]):
    if movie_id in cache:
        return cache[movie_id]
    manifest_path = MANIFESTS_DIR / f"{movie_id}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found for movie_id={movie_id!r}: {manifest_path}")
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


def _load_metadata(movie_id: str, cache: dict[str, dict[str, dict[str, Any]]]):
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
        str(key): value for key, value in records.items() if isinstance(value, dict)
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
    # Metadata is merged so the compatibility checker receives subjects, clothing,
    # actions, expressions, setting, shot type, and visual_description.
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
    """Search actual footage through SentrySearch (visual retrieval channel)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if not 0.0 <= dedupe_threshold <= 1.0:
        raise ValueError("dedupe_threshold must be between 0.0 and 1.0")
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive")

    command = [
        _find_sentrysearch(), "search", query.strip(),
        "--backend", "mlx",
        "--results", str(limit),
        "--dedupe", str(dedupe_threshold),
        "--no-trim",
    ]

    with _SEARCH_LOCK:
        previous_mtime_ns = LAST_SEARCH_FILE.stat().st_mtime_ns if LAST_SEARCH_FILE.exists() else None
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
            raise RuntimeError("SentrySearch failed" + (f":\n{detail[-4000:]}" if detail else "."))
        if not LAST_SEARCH_FILE.is_file():
            raise RuntimeError("SentrySearch completed but did not create last_search.json")
        current_mtime_ns = LAST_SEARCH_FILE.stat().st_mtime_ns
        if previous_mtime_ns is not None and current_mtime_ns == previous_mtime_ns:
            raise RuntimeError("SentrySearch did not update last_search.json; refusing stale results")
        try:
            receipt = json.loads(LAST_SEARCH_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read SentrySearch results: {exc}") from exc

    if receipt.get("query") != query.strip():
        raise RuntimeError("Saved SentrySearch query does not match this request; possible concurrent search")
    raw_results = receipt.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("SentrySearch receipt has an invalid 'results' field")

    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    metadata_cache: dict[str, dict[str, dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []
    clips_root = CLIPS_DIR.resolve()

    for raw in raw_results:
        try:
            indexed_clip = Path(raw["source_file"]).expanduser().resolve()
            score = float(raw["similarity_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid SentrySearch result: {raw!r}") from exc
        try:
            relative_clip = indexed_clip.relative_to(clips_root)
        except ValueError as exc:
            raise ValueError(f"SentrySearch returned a clip outside {clips_root}: {indexed_clip}") from exc
        if len(relative_clip.parts) != 2:
            raise ValueError(f"Unexpected shot clip layout: {relative_clip.as_posix()}")
        movie_id, shot_id = relative_clip.parts[0], indexed_clip.stem
        hydrated = _hydrate_result(
            movie_id, shot_id,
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
    """Search the textual VLM-generated metadata index and attach clip/manifest data."""
    raw_results = search_text_metadata(query, limit=limit, model=model, db_path=db_path)
    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    metadata_cache: dict[str, dict[str, dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []

    for raw in raw_results:
        movie_id = str(raw.get("movie_id") or "")
        shot_id = str(raw.get("shot_id") or "")
        hydrated = _hydrate_result(
            movie_id, shot_id,
            manifest_cache=manifest_cache,
            metadata_cache=metadata_cache,
        )
        if hydrated is None:
            continue
        score = float(raw["text_similarity_score"])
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
    use_visual: bool = True,
    use_text: bool = True,
) -> list[dict[str, Any]]:
    """Agent-facing hybrid search. Existing callers of search_shots() now get both channels.

    Candidates are combined with Reciprocal Rank Fusion, not by comparing the raw
    visual and text similarity values (their scales are not calibrated together).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if limit < 1 or rrf_k < 1:
        raise ValueError("limit and rrf_k must be positive")
    if not use_visual and not use_text:
        raise ValueError("At least one retrieval channel must be enabled")

    candidate_limit = max(limit * 4, 20)
    visual_limit = visual_limit or candidate_limit
    text_limit = text_limit or candidate_limit

    ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
    errors: list[str] = []

    if use_visual:
        try:
            ranked_lists.append(("visual", search_visual_shots(
                query, visual_limit,
                dedupe_threshold=dedupe_threshold,
                timeout_seconds=timeout_seconds,
            )))
        except Exception as exc:
            errors.append(f"visual search: {exc}")
            print(f"[Hybrid Search] Visual channel unavailable: {exc}", file=sys.stderr)

    if use_text:
        try:
            ranked_lists.append(("text", search_text_shots(
                query, text_limit, model=embedding_model, db_path=text_db_path
            )))
        except Exception as exc:
            errors.append(f"text search: {exc}")
            print(f"[Hybrid Search] Text channel unavailable: {exc}", file=sys.stderr)

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for channel, ranked_results in ranked_lists:
        for rank, result in enumerate(ranked_results, start=1):
            key = (str(result["movie_id"]), str(result["shot_id"]))
            current = merged.get(key)
            if current is None:
                current = dict(result)
                current["retrieval_sources"] = []
                current["rrf_score"] = 0.0
                merged[key] = current
            current["rrf_score"] += 1.0 / (rrf_k + rank)
            if channel not in current["retrieval_sources"]:
                current["retrieval_sources"].append(channel)
            if channel == "visual":
                current["visual_similarity_score"] = float(result.get("visual_similarity_score", result["similarity_score"]))
            else:
                current["text_similarity_score"] = float(result.get("text_similarity_score", result["similarity_score"]))
                current["document_text"] = result.get("document_text", "")
            # Retain compatibility with callers that still expect similarity_score.
            current["similarity_score"] = max(
                float(current.get("visual_similarity_score", -1.0)),
                float(current.get("text_similarity_score", -1.0)),
            )

    if not merged:
        if errors:
            raise RuntimeError("No candidates returned. " + " | ".join(errors))
        return []

    results = sorted(
        merged.values(),
        key=lambda item: (float(item["rrf_score"]), float(item.get("similarity_score", -1))),
        reverse=True,
    )
    return results[:limit]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hybrid search across visual clips and textual shot metadata")
    parser.add_argument("query", help="Natural-language description of the desired shot")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--mode", choices=("hybrid", "visual", "text"), default="hybrid")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    if args.mode == "visual":
        results = search_visual_shots(args.query, args.limit)
    elif args.mode == "text":
        results = search_text_shots(args.query, args.limit, model=args.embedding_model)
    else:
        results = search_shots(args.query, args.limit, embedding_model=args.embedding_model)

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. [RRF={result.get('rrf_score', 0):.5f}] "
            f"[visual={result.get('visual_similarity_score', 0):.3f}] "
            f"[text={result.get('text_similarity_score', 0):.3f}] "
            f"[{','.join(result.get('retrieval_sources', []))}] "
            f"{result['movie_name']} / {result['shot_id']} "
            f"({result['start']:.2f}s–{result['end']:.2f}s)"
        )
        print(f"   Clip: {result['clip_path']}")
        if result.get("visual_description"):
            print(f"   {result['visual_description']}")
