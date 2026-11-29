"""Retrieve, verify, and compile movie shots for a video blueprint.

Public API retained:
    retrieve_shots_for_blueprint(blueprint, results_per_query=5, model=...)
    compile_render_plan(blueprint, candidates, max_retries=2, model=...)

Retrieval flow:
1. Generate concise visual queries from the blueprint and mandatory visual requirement.
2. Call the project's search_shots() function. With the hybrid search module this
   performs visual SentrySearch + textual metadata retrieval and returns RRF-ranked hits.
3. Aggregate results across queries using a second rank-fusion layer. Raw CLIP and text
   embedding scores are never compared with one another.
4. Verify compatibility using deterministic checks for clear contradictions, then an
   LLM audit for ambiguous cases. Missing metadata is unverified, never an automatic pass.
5. Rewrite queries when the retrieved candidates fail compatibility, not by applying an
   arbitrary threshold to incomparable visual/text/RRF score scales.
6. Compile a RenderPlan using only compatible candidates, unique candidate references,
   hard clip-duration bounds, exact clip-count validation, and enforced caption layout.

Notes:
- ShotCandidate and RenderPlan are kept compatible with the project's existing Pydantic
  schemas. Retrieval diagnostics are maintained internally and added to the compiler's
  prompt payload rather than requiring new ShotCandidate fields.
- If the same shot_id exists in multiple movies, the compiler receives a namespaced ID
  (movie_id::shot_id) for the ambiguous candidates. The selected segment always receives
  the authoritative clip_path from its candidate.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import ollama
from pydantic import BaseModel, Field

from src.ai.creative_director import VideoBlueprint
from src.config import BASE_DIR, OLLAMA_MODEL, SEARCH_SCENES_SCRIPT
from src.video.schemas import RenderPlan, ShotCandidate


_SEARCH_MODULE: ModuleType | None = None
_METADATA_CACHE: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}

# Diagnostics are keyed by (movie_id, shot_id), never shot_id alone.
_CANDIDATE_DIAGNOSTICS: ContextVar[dict[tuple[str, str], dict[str, Any]] | None] = ContextVar(
    "shot_matcher_candidate_diagnostics", default=None
)


def _diagnostics_store() -> dict[tuple[str, str], dict[str, Any]]:
    """Return diagnostics scoped to the current request/context (safe for concurrency)."""
    store = _CANDIDATE_DIAGNOSTICS.get()
    if store is None:
        store = {}
        _CANDIDATE_DIAGNOSTICS.set(store)
    return store

SHOT_METADATA_DIR = BASE_DIR / "search-movie-scenes" / "data" / "shot_metadata"

DEFAULT_QUERY_REWRITE_ROUNDS = 2
DEFAULT_MAX_CANDIDATES = 24
DEFAULT_RRF_K = 60
MAX_MULTI_SHOT_DURATION = 4.0
MAX_SINGLE_SHOT_DURATION = 10.0
MIN_RENDERABLE_DURATION = 0.05
AUDIT_BATCH_SIZE = 12


class NoCompatibleShotsError(RuntimeError):
    """Raised when retrieval finds no footage that satisfies the visual requirement."""


# ---------------------------------------------------------------------------
# Search module and metadata loading
# ---------------------------------------------------------------------------


def _load_search_module() -> ModuleType:
    """Load search-movie-scenes/search_shots.py, including its sibling imports."""
    global _SEARCH_MODULE
    if _SEARCH_MODULE is not None:
        return _SEARCH_MODULE

    search_path = Path(SEARCH_SCENES_SCRIPT).expanduser().resolve()
    if not search_path.is_file():
        raise FileNotFoundError(f"Could not find search_shots.py at {search_path}")

    # search_shots.py imports text_metadata_index as a sibling module. Ensure its
    # directory is importable even when this module is loaded from the backend package.
    search_dir = str(search_path.parent)
    if search_dir not in sys.path:
        sys.path.insert(0, search_dir)

    spec = importlib.util.spec_from_file_location("project_search_shots", search_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load search module spec for {search_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise

    if not callable(getattr(module, "search_shots", None)):
        raise ImportError(
            f"{search_path} does not expose the required search_shots(query, limit=...) function"
        )

    _SEARCH_MODULE = module
    return module


def _load_shot_metadata_for_movie(movie_id: str) -> dict[str, dict[str, Any]]:
    """Load sidecar VLM metadata, refreshing the cache when the file changes."""
    metadata_path = SHOT_METADATA_DIR / f"{movie_id}.json"
    if not metadata_path.is_file():
        _METADATA_CACHE.pop(movie_id, None)
        return {}

    try:
        mtime_ns = metadata_path.stat().st_mtime_ns
    except OSError:
        return {}

    cached = _METADATA_CACHE.get(movie_id)
    if cached and cached[0] == mtime_ns:
        return cached[1]

    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  [Metadata] Could not read {metadata_path}: {exc}")
        _METADATA_CACHE[movie_id] = (mtime_ns, {})
        return {}

    if not isinstance(raw, dict):
        print(f"  [Metadata] Expected an object keyed by shot_id in {metadata_path}")
        _METADATA_CACHE[movie_id] = (mtime_ns, {})
        return {}

    records = {str(key): value for key, value in raw.items() if isinstance(value, dict)}
    _METADATA_CACHE[movie_id] = (mtime_ns, records)
    return records


def clear_metadata_cache() -> None:
    """Clear metadata and retrieval diagnostics caches."""
    _METADATA_CACHE.clear()
    _CANDIDATE_DIAGNOSTICS.set({})


# ---------------------------------------------------------------------------
# Structured LLM outputs
# ---------------------------------------------------------------------------


class VisualSearchQueries(BaseModel):
    queries: list[str] = Field(
        min_length=1,
        max_length=4,
        description="One to four distinct, concrete 3-to-6-word visual search queries.",
    )


class ShotCompatibilityDecision(BaseModel):
    candidate_ref: str
    status: Literal["compatible", "incompatible", "unverified"]
    reason: str = Field(description="Brief evidence-based justification.")


class CompatibilityBatchResult(BaseModel):
    decisions: list[ShotCompatibilityDecision]


QUERY_GEN_SYSTEM_PROMPT = """You are a senior footage researcher for a short-form video editing agent.

Translate the supplied creative blueprint and target visual requirement into up to
FOUR distinct searches for a library of existing movie shots. Search for things a
camera could literally capture, not marketing concepts or text overlays.

The target_visual_requirement is mandatory. Preserve explicit constraints such as
woman/man, clothing type, expression, and action. Do not weaken or silently remove
them just to get more search results.

Read the concept and all scene fields: visual, on_screen_text, action, purpose,
and reasoning. Use them as context for the intended joke/story, but do not search
for captions, logos, brands, editing effects, or items that will be added later.

For a single-shot video, generate 2-4 variations of the same required visual.
For multi-shot videos, generate complementary searches only when they still satisfy
the target visual requirement. Do not drift into unrelated product/message shots.

Translate abstract ideas into visible analogies while preserving mandatory details:
- premium quality -> tailored clothing, careful garment details, luxury-looking fabric
- oversized fit -> baggy clothes, loose-fitting jacket, wide silhouette
- confidence -> confident walking, standing, or posing
- jealousy -> staring, surprise, or a visibly envious reaction

Good examples:
- "woman wearing dark business suit"
- "woman in tailored business jacket"
- "woman looking confused at camera"
- "close up of formal jacket"
- "shocked woman staring forward"

Bad examples:
- "premium brand positioning"
- "fashion competition between friends"
- "woman reading text overlay"
- "Go Native wins"

Every query must contain 3-6 words, use ordinary concrete visual language, and
describe one frame-level visual idea. Return valid JSON matching the schema only."""


QUERY_REWRITE_SYSTEM_PROMPT = """You are improving searches for a movie-footage retrieval engine.

Previous searches did not retrieve enough footage that passed a strict compatibility
audit. Produce simpler alternative visual descriptions that may be easier to find.

Preserve every mandatory part of target_visual_requirement, especially subject type,
gender, clothing, and required action/expression. Do not turn a woman into a man,
a suit into generic clothing, or a required action into an unrelated reaction.

Do not repeat previously tried queries. Prefer familiar objects, clothing terms,
physical actions, and clear expressions. Keep each query between 3 and 6 words.
Return one replacement query per weak query, in the same order, up to four total.
Return valid JSON only."""


COMPATIBILITY_AUDIT_SYSTEM_PROMPT = """You are a strict movie-footage compatibility auditor.

For each candidate, compare the target_visual_requirement against its actual VLM
metadata: visual_description, subjects, clothing, actions, expressions, setting,
and shot_type.

Choose exactly one status:
- compatible: the available metadata provides positive evidence for the required
  subject and all mandatory visual attributes.
- incompatible: the metadata explicitly contradicts a mandatory requirement.
- unverified: the metadata is missing, incomplete, or too ambiguous to establish
  compatibility.

Examples:
- Requirement "woman wearing a suit" + subjects ["man"] -> incompatible.
- Requirement "woman wearing a suit" + subjects ["woman"], clothing ["dark business suit"]
  -> compatible.
- Requirement "woman wearing a suit" + subjects ["woman"], clothing ["brown blazer"]
  -> unverified; a blazer alone does not prove a complete suit.
- Empty metadata -> unverified. A matched query or similarity score is NOT proof.

Do not infer unseen clothing, people, actions, or expressions. A high retrieval score
never overrides contradictory or insufficient metadata. Return every supplied
candidate_ref exactly once and produce valid JSON only."""


PLAN_COMPILER_SYSTEM_PROMPT = """You are the footage-aware video edit-plan compiler.

Given a VideoBlueprint and candidate_shots, produce a valid RenderPlan.

Rules:
1. Use ONLY shot_id values supplied in candidate_shots. They are candidate references;
   they may be namespaced as movie_id::shot_id when separate movies contain the same
   original shot_id. Never invent an ID or clip path.
2. Obey structural constraints:
   - single_shot or exact_clip_count == 1 -> exactly one segment.
   - Otherwise, if exact_clip_count is set, produce exactly that many segments.
   - Do not repeat a candidate when enough distinct candidates are available.
3. Obey caption_layout exactly. top_only means top_caption has the text and
   bottom_caption is empty. bottom_only means the reverse. Use both only for
   top_and_bottom.
4. Match each scene to the candidate's actual visual_description and metadata.
   Never write a caption that contradicts the footage.
5. Candidate retrieval_rank_score is a ranking signal generated from rank fusion.
   Higher means stronger retrieval consensus, NOT probability or compatibility.
   All candidates supplied here have already passed compatibility verification.
6. Keep each segment within its source clip duration. For multi-shot edits, aim for
   2.0-3.5 seconds per segment where the source footage permits. For single_shot,
   use as much of the requested duration as the source clip permits, up to the
   configured maximum. Never request footage beyond the clip's duration.
7. Avoid reusing a shot unless there are not enough distinct compatible candidates.
8. Return valid JSON matching the RenderPlan schema only."""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    return str(value).strip()


def _as_string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _build_blueprint_search_context(blueprint: VideoBlueprint) -> dict[str, Any]:
    concept = blueprint.concept
    scenes: list[dict[str, Any]] = []

    for scene in blueprint.video.scenes:
        values = {
            "timestamp": _safe_text(getattr(scene, "timestamp", "")),
            "visual": _safe_text(getattr(scene, "visual", "")),
            "on_screen_text": _safe_text(getattr(scene, "on_screen_text", "")),
            "action": _safe_text(getattr(scene, "action", "")),
            "purpose": _safe_text(getattr(scene, "purpose", "")),
            "reasoning": _safe_text(getattr(scene, "reasoning", "")),
        }
        scenes.append({key: value for key, value in values.items() if value})

    concept_data = {
        "title": _safe_text(getattr(concept, "title", "")),
        "core_idea": _safe_text(getattr(concept, "core_idea", "")),
        "target_audience": _safe_text(getattr(concept, "target_audience", "")),
        "why_it_works": _safe_text(getattr(concept, "why_it_works", "")),
        "product_integration_strategy": _safe_text(
            getattr(concept, "product_integration_strategy", "")
        ),
    }
    constraints = blueprint.constraints.model_dump()
    return {
        "constraints": constraints,
        "concept": {key: value for key, value in concept_data.items() if value},
        "scenes": scenes,
        "target_duration_seconds": float(blueprint.video.duration_seconds),
    }


def _sanitize_visual_query(raw_query: Any, min_words: int = 3, max_words: int = 6) -> str:
    if not isinstance(raw_query, str):
        return ""
    first_clause = re.split(r"[,;\n]", raw_query, maxsplit=1)[0]
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", first_clause).strip().lower()
    words = cleaned.split()
    if len(words) < min_words:
        return ""
    return " ".join(words[:max_words])


def _call_query_llm(
    *, model: str, user_payload: dict[str, Any], system_prompt: str
) -> list[str]:
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
        ],
        format=VisualSearchQueries.model_json_schema(),
        think=False,
        options={"temperature": 0.15},
    )
    content = response.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError("Ollama returned an empty visual-query response.")

    parsed = VisualSearchQueries.model_validate_json(content)
    unique: list[str] = []
    seen: set[str] = set()
    for raw in parsed.queries:
        query = _sanitize_visual_query(raw)
        if query and query not in seen:
            unique.append(query)
            seen.add(query)
    return unique


def _parse_timestamp_duration(timestamp: str, fallback: float = 3.0) -> float:
    try:
        start_str, end_str = timestamp.split("-", maxsplit=1)

        def to_seconds(value: str) -> float:
            parts = [float(part) for part in value.strip().split(":")]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            return parts[0]

        duration = to_seconds(end_str) - to_seconds(start_str)
        return round(duration, 2) if duration > 0 else fallback
    except (ValueError, TypeError, IndexError):
        return fallback


def _candidate_key(candidate: ShotCandidate) -> tuple[str, str]:
    return (str(candidate.movie_id), str(candidate.shot_id))


def _get_candidate_ref_map(
    candidates: list[ShotCandidate],
) -> tuple[dict[str, ShotCandidate], dict[tuple[str, str], str]]:
    """Create unique plan IDs while preserving original IDs when they are unambiguous."""
    counts = Counter(str(candidate.shot_id) for candidate in candidates)
    by_ref: dict[str, ShotCandidate] = {}
    ref_by_key: dict[tuple[str, str], str] = {}

    for candidate in candidates:
        key = _candidate_key(candidate)
        original_id = str(candidate.shot_id)
        ref = original_id if counts[original_id] == 1 else f"{candidate.movie_id}::{original_id}"
        if ref in by_ref and _candidate_key(by_ref[ref]) != key:
            raise ValueError(f"Candidate reference collision: {ref!r}")
        by_ref[ref] = candidate
        ref_by_key[key] = ref
    return by_ref, ref_by_key


# ---------------------------------------------------------------------------
# Candidate construction and cross-query rank fusion
# ---------------------------------------------------------------------------


@dataclass
class _CandidateRecord:
    candidate: ShotCandidate
    key: tuple[str, str]
    rank_score: float = 0.0
    inner_rrf_scores: list[float] = field(default_factory=list)
    visual_scores: list[float] = field(default_factory=list)
    text_scores: list[float] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)
    matched_queries: list[str] = field(default_factory=list)
    extra_metadata: dict[str, str] = field(default_factory=dict)


def _metadata_for_hit(hit: dict[str, Any]) -> dict[str, Any]:
    movie_id = str(hit.get("movie_id") or "")
    shot_id = str(hit.get("shot_id") or "")
    sidecar = _load_shot_metadata_for_movie(movie_id).get(shot_id, {})

    # The sidecar is the canonical VLM source. Use hydrated result fields when the
    # sidecar lacks a value, which also supports the legacy search module.
    merged = dict(hit)
    for field_name in (
        "visual_description", "subjects", "clothing", "actions", "expressions",
        "setting", "shot_type",
    ):
        sidecar_value = sidecar.get(field_name)
        hit_value = hit.get(field_name)
        if sidecar_value not in (None, "", []):
            merged[field_name] = sidecar_value
        elif hit_value is not None:
            merged[field_name] = hit_value
    return merged


def _candidate_from_hit(
    hit: dict[str, Any], matched_query: str
) -> tuple[ShotCandidate, dict[str, Any]]:
    required = ("movie_id", "shot_id", "movie_name", "clip_path", "start", "end")
    missing = [name for name in required if hit.get(name) is None]
    if missing:
        raise ValueError(f"Search hit missing required fields: {missing}")

    hydrated = _metadata_for_hit(hit)
    movie_id = str(hydrated["movie_id"])
    shot_id = str(hydrated["shot_id"])
    start = float(hydrated["start"])
    end = float(hydrated["end"])
    duration = end - start
    if duration <= 0:
        raise ValueError(f"Invalid shot duration for {movie_id}/{shot_id}: {duration}")

    # Keep the original ShotCandidate schema unchanged. `similarity_score` remains
    # the legacy score for callers; fused ranking and channel scores live in diagnostics.
    legacy_score = float(hydrated.get("similarity_score", 0.0) or 0.0)
    candidate = ShotCandidate(
        shot_id=shot_id,
        movie_id=movie_id,
        movie_name=str(hydrated["movie_name"]),
        clip_path=str(hydrated["clip_path"]),
        start=start,
        end=end,
        duration_seconds=duration,
        similarity_score=legacy_score,
        matched_query=matched_query,
        visual_description=_safe_text(hydrated.get("visual_description", "")),
        subjects=_as_string_list(hydrated.get("subjects")),
        clothing=_as_string_list(hydrated.get("clothing")),
        actions=_as_string_list(hydrated.get("actions")),
        expressions=_as_string_list(hydrated.get("expressions")),
    )

    diagnostics = {
        "visual_similarity_score": _optional_float(hydrated.get("visual_similarity_score")),
        "text_similarity_score": _optional_float(hydrated.get("text_similarity_score")),
        "inner_rrf_score": _optional_float(hydrated.get("rrf_score")),
        "retrieval_sources": _as_string_list(hydrated.get("retrieval_sources")),
        "document_text": _safe_text(hydrated.get("document_text", "")),
        # Retain useful sidecar fields even when the project's ShotCandidate schema
        # does not declare them as model fields.
        "setting": _safe_text(hydrated.get("setting", "")),
        "shot_type": _safe_text(hydrated.get("shot_type", "")),
    }
    return candidate, diagnostics


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None  # reject NaN


def _rank_score(candidate: ShotCandidate) -> float:
    diagnostics = _diagnostics_store().get(_candidate_key(candidate), {})
    return float(diagnostics.get("query_rank_score", 0.0))


def _candidate_sort_key(candidate: ShotCandidate) -> tuple[float, float]:
    # Rank score is consensus across search queries. Legacy similarity_score is only
    # a deterministic tie-breaker and is never compared across visual/text channels.
    return (_rank_score(candidate), float(candidate.similarity_score))


def _merge_search_hits(
    records: dict[tuple[str, str], _CandidateRecord],
    hits: list[dict[str, Any]],
    query: str,
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> set[tuple[str, str]]:
    seen_this_query: set[tuple[str, str]] = set()

    for rank, hit in enumerate(hits, start=1):
        try:
            candidate, channel_data = _candidate_from_hit(hit, query)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"    [Shot Search] Skipping malformed hit: {exc}")
            continue

        key = _candidate_key(candidate)
        if key in seen_this_query:
            continue
        seen_this_query.add(key)

        # The search_shots() results are already hybrid-ranked (inner RRF). Rank-fuse
        # across query variants as well. This avoids adding incomparable raw scores.
        contribution = 1.0 / (rrf_k + rank)
        record = records.get(key)
        if record is None:
            record = _CandidateRecord(candidate=candidate, key=key)
            records[key] = record
        record.rank_score += contribution

        inner_rrf = channel_data["inner_rrf_score"]
        if inner_rrf is not None:
            record.inner_rrf_scores.append(inner_rrf)
        visual_score = channel_data["visual_similarity_score"]
        if visual_score is not None:
            record.visual_scores.append(visual_score)
        text_score = channel_data["text_similarity_score"]
        if text_score is not None:
            record.text_scores.append(text_score)
        record.sources.update(channel_data["retrieval_sources"])
        for metadata_name in ("setting", "shot_type"):
            if channel_data.get(metadata_name) and not record.extra_metadata.get(metadata_name):
                record.extra_metadata[metadata_name] = channel_data[metadata_name]
        if query not in record.matched_queries:
            record.matched_queries.append(query)

        _diagnostics_store()[key] = {
            "query_rank_score": record.rank_score,
            "inner_rrf_scores": list(record.inner_rrf_scores),
            "visual_similarity_scores": list(record.visual_scores),
            "text_similarity_scores": list(record.text_scores),
            "retrieval_sources": sorted(record.sources),
            "matched_queries": list(record.matched_queries),
            **record.extra_metadata,
            "compatibility_status": "unverified",
            "compatibility_reason": "Not audited yet.",
        }

    return seen_this_query


# ---------------------------------------------------------------------------
# Compatibility verification
# ---------------------------------------------------------------------------


def _required_gender(requirement: str) -> str | None:
    text = requirement.lower()
    if re.search(r"\b(woman|women|female|girl|lady|ladies)\b", text):
        return "female"
    if re.search(r"\b(man|men|male|boy|gentleman|gentlemen)\b", text):
        return "male"
    return None


def _metadata_subject_gender(candidate: ShotCandidate) -> tuple[set[str], bool]:
    subject_text = " ".join(candidate.subjects).lower()
    description = candidate.visual_description.lower()
    combined = f"{subject_text} {description}"
    genders: set[str] = set()
    if re.search(r"\b(woman|women|female|girl|lady|ladies)\b", combined):
        genders.add("female")
    if re.search(r"\b(man|men|male|boy|gentleman|gentlemen)\b", combined):
        genders.add("male")
    has_subject_evidence = bool(candidate.subjects or re.search(r"\b(person|people|woman|man|female|male|girl|boy)\b", description))
    return genders, has_subject_evidence


def _deterministic_compatibility(
    candidate: ShotCandidate, requirement: str
) -> tuple[str | None, str]:
    """Return a decisive contradiction when metadata explicitly disproves a requirement."""
    required_gender = _required_gender(requirement)
    if required_gender:
        detected_genders, has_evidence = _metadata_subject_gender(candidate)
        if has_evidence and detected_genders and required_gender not in detected_genders:
            opposite = "man/male" if required_gender == "female" else "woman/female"
            return (
                "incompatible",
                f"Metadata identifies {opposite}, not the required {'woman' if required_gender == 'female' else 'man'}.",
            )

    return None, ""


def _candidate_audit_item(candidate: ShotCandidate, candidate_ref: str) -> dict[str, Any]:
    diagnostics = _diagnostics_store().get(_candidate_key(candidate), {})
    return {
        "candidate_ref": candidate_ref,
        "movie_name": candidate.movie_name,
        "visual_description": candidate.visual_description,
        "subjects": candidate.subjects,
        "clothing": candidate.clothing,
        "actions": candidate.actions,
        "expressions": candidate.expressions,
        "setting": _safe_text(diagnostics.get("setting", _get_optional(candidate, "setting", ""))),
        "shot_type": _safe_text(diagnostics.get("shot_type", _get_optional(candidate, "shot_type", ""))),
        "matched_query": candidate.matched_query,
    }


def _get_optional(model: Any, field_name: str, default: Any = None) -> Any:
    return getattr(model, field_name, default)


def _audit_ambiguous_candidates(
    candidates: list[ShotCandidate],
    requirement: str,
    model: str,
) -> dict[tuple[str, str], tuple[str, str]]:
    """LLM-audit only candidates not already rejected deterministically.

    Returns status/reason by composite movie/shot key. Missing metadata and LLM
    failures remain unverified, so they cannot silently pass mandatory constraints.
    """
    if not candidates:
        return {}

    by_ref, ref_by_key = _get_candidate_ref_map(candidates)
    outcomes: dict[tuple[str, str], tuple[str, str]] = {}
    to_audit: list[tuple[ShotCandidate, str]] = []

    for candidate in candidates:
        key = _candidate_key(candidate)
        description_present = bool(candidate.visual_description.strip())
        structured_present = any((candidate.subjects, candidate.clothing, candidate.actions, candidate.expressions))
        if not description_present and not structured_present:
            outcomes[key] = (
                "unverified",
                "No enriched visual metadata is available; retrieval similarity cannot prove compatibility.",
            )
            continue

        deterministic_status, reason = _deterministic_compatibility(candidate, requirement)
        if deterministic_status:
            outcomes[key] = (deterministic_status, reason)
            continue

        to_audit.append((candidate, ref_by_key[key]))

    for offset in range(0, len(to_audit), AUDIT_BATCH_SIZE):
        batch = to_audit[offset : offset + AUDIT_BATCH_SIZE]
        payload = {
            "target_visual_requirement": requirement,
            "candidates": [
                _candidate_audit_item(candidate, candidate_ref)
                for candidate, candidate_ref in batch
            ],
        }
        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": COMPATIBILITY_AUDIT_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ],
                format=CompatibilityBatchResult.model_json_schema(),
                think=False,
                options={"temperature": 0.0},
            )
            content = response.get("message", {}).get("content", "")
            if not content:
                raise RuntimeError("Ollama returned an empty compatibility audit.")
            parsed = CompatibilityBatchResult.model_validate_json(content)
            expected_refs = {candidate_ref for _, candidate_ref in batch}
            received_refs = {decision.candidate_ref for decision in parsed.decisions}
            if received_refs != expected_refs or len(parsed.decisions) != len(expected_refs):
                raise ValueError(
                    "Compatibility audit candidate references did not match the submitted batch. "
                    f"Missing={sorted(expected_refs - received_refs)}, "
                    f"unexpected={sorted(received_refs - expected_refs)}"
                )

            by_ref_result = {item.candidate_ref: item for item in parsed.decisions}
            for candidate, candidate_ref in batch:
                decision = by_ref_result[candidate_ref]
                outcomes[_candidate_key(candidate)] = (decision.status, decision.reason)
        except Exception as exc:
            print(f"  [Compatibility] Audit failed; affected candidates remain unverified: {exc}")
            for candidate, _ in batch:
                outcomes[_candidate_key(candidate)] = (
                    "unverified",
                    f"Compatibility audit failed: {exc}",
                )

    for candidate in candidates:
        key = _candidate_key(candidate)
        status, reason = outcomes.get(
            key, ("unverified", "No compatibility decision was produced.")
        )
        diagnostics = _diagnostics_store().setdefault(key, {})
        diagnostics["compatibility_status"] = status
        diagnostics["compatibility_reason"] = reason
        print(f"    [Compatibility {status.upper()}] {candidate.movie_id}/{candidate.shot_id}: {reason}")

    return outcomes


def _filter_compatible_candidates(
    candidates: list[ShotCandidate],
    visual_requirement: str,
    model: str,
) -> list[ShotCandidate]:
    """Return only candidates explicitly verified as compatible."""
    outcomes = _audit_ambiguous_candidates(candidates, visual_requirement, model)
    return [
        candidate
        for candidate in candidates
        if outcomes.get(_candidate_key(candidate), ("unverified", ""))[0] == "compatible"
    ]


# ---------------------------------------------------------------------------
# Query generation, hybrid retrieval, auditing, and compatibility-driven rewriting
# ---------------------------------------------------------------------------


def _desired_compatible_count(blueprint: VideoBlueprint, max_candidates: int) -> int:
    constraints = blueprint.constraints
    if constraints.structure_mode == "single_shot" or constraints.exact_clip_count == 1:
        return 1
    if constraints.exact_clip_count is not None:
        return min(max_candidates, max(1, int(constraints.exact_clip_count)))
    scene_count = len(blueprint.video.scenes)
    return min(max_candidates, max(1, scene_count))


def _search_for_requirement(
    *,
    requirement: str,
    search_context: dict[str, Any],
    search_mod: ModuleType,
    results_per_query: int,
    max_query_rewrite_rounds: int,
    model: str,
    desired_count: int,
) -> list[ShotCandidate]:
    """Search, audit, and rewrite based on compatibility rather than raw score thresholds."""
    initial_queries = _call_query_llm(
        model=model,
        system_prompt=QUERY_GEN_SYSTEM_PROMPT,
        user_payload={
            "task": "Find movie footage satisfying the mandatory visual requirement.",
            "target_visual_requirement": requirement,
            "blueprint": search_context,
        },
    )

    direct_query = _sanitize_visual_query(requirement)
    if direct_query and direct_query not in initial_queries:
        initial_queries.insert(0, direct_query)
    initial_queries = initial_queries[:4]
    if not initial_queries:
        raise RuntimeError("The query generator did not produce any usable visual queries.")

    records: dict[tuple[str, str], _CandidateRecord] = {}
    attempted_queries: list[str] = []
    searched: set[str] = set()
    query_result_keys: dict[str, set[tuple[str, str]]] = {}

    def run_query(query: str) -> None:
        query = _sanitize_visual_query(query)
        if not query or query in searched:
            return
        searched.add(query)
        attempted_queries.append(query)
        print(f"  [Shot Search] Querying: '{query}'...")
        try:
            hits = search_mod.search_shots(query, limit=results_per_query) or []
        except Exception as exc:
            print(f"  [Shot Search] Query failed for '{query}': {exc}")
            query_result_keys[query] = set()
            return

        keys = _merge_search_hits(records, hits, query)
        query_result_keys[query] = keys
        print(f"  [Shot Search] {len(keys)} unique hits; hybrid ranking fused across query variants.")

    def current_candidates() -> list[ShotCandidate]:
        return sorted(
            (record.candidate for record in records.values()),
            key=_candidate_sort_key,
            reverse=True,
        )

    def audit_current() -> list[ShotCandidate]:
        ranked = current_candidates()
        # Audit a generous but bounded pool, rather than an arbitrary first ten.
        audit_pool = ranked[: max(20, desired_count * 4)]
        return _filter_compatible_candidates(audit_pool, requirement, model)

    for query in initial_queries:
        run_query(query)

    compatible = audit_current()
    if len(compatible) >= desired_count:
        return compatible

    for rewrite_round in range(1, max_query_rewrite_rounds + 1):
        # Rewrite queries that did not yield any compatible candidate. Query-level
        # similarity thresholds are intentionally not used: visual, text, and RRF
        # scores are not calibrated confidence probabilities.
        compatible_keys = {_candidate_key(candidate) for candidate in compatible}
        weak_queries = [
            query for query in attempted_queries
            if not (query_result_keys.get(query, set()) & compatible_keys)
        ]
        if not weak_queries:
            # All current queries found at least one compatible clip, but the requested
            # candidate count is not met. Generate new variations from the full failure context.
            weak_queries = attempted_queries[-4:]
        weak_queries = weak_queries[:4]
        if not weak_queries:
            break

        rejected_summary = []
        for candidate in current_candidates()[:12]:
            diag = _diagnostics_store().get(_candidate_key(candidate), {})
            status = diag.get("compatibility_status", "unverified")
            if status != "compatible":
                rejected_summary.append({
                    "movie": candidate.movie_name,
                    "shot_id": candidate.shot_id,
                    "status": status,
                    "reason": diag.get("compatibility_reason", ""),
                    "description": candidate.visual_description[:240],
                    "clothing": candidate.clothing,
                    "subjects": candidate.subjects,
                })

        print(
            f"  [Shot Search] {len(weak_queries)} query idea(s) did not produce enough "
            f"verified footage; generating alternatives (round {rewrite_round})."
        )
        replacements = _call_query_llm(
            model=model,
            system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
            user_payload={
                "target_visual_requirement": requirement,
                "blueprint_context": search_context,
                "weak_queries": weak_queries,
                "previously_tried_queries": attempted_queries,
                "candidate_audit_feedback": rejected_summary,
                "task": "Return one new visual query per weak query, preserving all mandatory attributes.",
            },
        )

        if not replacements:
            print("  [Shot Search] No valid replacement queries were generated.")
            break

        added = 0
        for replacement in replacements:
            if replacement in searched:
                continue
            run_query(replacement)
            added += 1
        if added == 0:
            print("  [Shot Search] All replacement queries were duplicates; stopping rewrites.")
            break

        compatible = audit_current()
        if len(compatible) >= desired_count:
            return compatible

    return compatible


# ---------------------------------------------------------------------------
# Continuity preference and public retrieval API
# ---------------------------------------------------------------------------


def _prefer_single_movie_continuity(
    candidates: list[ShotCandidate], structure_mode: str
) -> list[ShotCandidate]:
    """Prefer a coherent source movie without allowing continuity to beat relevance."""
    if structure_mode == "single_shot" or len(candidates) <= 2:
        return sorted(candidates, key=_candidate_sort_key, reverse=True)

    ranked = sorted(candidates, key=_candidate_sort_key, reverse=True)
    scores_by_movie: dict[str, list[float]] = defaultdict(list)
    for candidate in ranked:
        scores_by_movie[str(candidate.movie_id)].append(_rank_score(candidate))

    # Select the movie with the strongest aggregate rank-fusion evidence. This is a
    # gentle preference only; candidates from other movies remain available afterward.
    movie_strength = {
        movie_id: (sum(scores), len(scores), max(scores))
        for movie_id, scores in scores_by_movie.items()
    }
    dominant_movie = max(movie_strength, key=movie_strength.get)
    dominant = [candidate for candidate in ranked if str(candidate.movie_id) == dominant_movie]
    others = [candidate for candidate in ranked if str(candidate.movie_id) != dominant_movie]

    # Avoid pulling a weak continuity candidate ahead of a materially stronger result.
    if dominant and others:
        best_dominant = _rank_score(dominant[0])
        best_other = _rank_score(others[0])
        if best_other > best_dominant * 1.5:
            return ranked
    return dominant + others


def retrieve_shots_for_blueprint(
    blueprint: VideoBlueprint,
    results_per_query: int = 5,
    model: str = OLLAMA_MODEL,
    min_similarity_score: float | None = None,
    max_query_rewrite_rounds: int = DEFAULT_QUERY_REWRITE_ROUNDS,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[ShotCandidate]:
    """Retrieve hybrid-ranked shots and return only footage verified for the requirement.

    `min_similarity_score` remains in the signature for backward compatibility. It is
    intentionally deprecated because raw visual/text similarities and RRF ranks are not
    calibrated to a common confidence scale. Rewrites are now driven by compatibility.
    """
    if results_per_query < 1:
        raise ValueError("results_per_query must be at least 1")
    if max_query_rewrite_rounds < 0:
        raise ValueError("max_query_rewrite_rounds cannot be negative")
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")
    if min_similarity_score is not None:
        print(
            "  [Shot Search] min_similarity_score is deprecated and ignored; "
            "hybrid retrieval is ranked by RRF and compatibility is audited separately."
        )

    _CANDIDATE_DIAGNOSTICS.set({})
    search_mod = _load_search_module()
    search_context = _build_blueprint_search_context(blueprint)
    constraints = blueprint.constraints

    primary_req = _safe_text(getattr(constraints, "primary_visual_requirement", ""))
    fallback_req = _safe_text(getattr(constraints, "fallback_visual_requirement", ""))
    if not primary_req:
        raise ValueError("The blueprint must provide primary_visual_requirement.")

    desired_count = _desired_compatible_count(blueprint, max_candidates)
    print(f"  [Primary Search] Requirement: '{primary_req}'")
    primary_compatible = _search_for_requirement(
        requirement=primary_req,
        search_context=search_context,
        search_mod=search_mod,
        results_per_query=results_per_query,
        max_query_rewrite_rounds=max_query_rewrite_rounds,
        model=model,
        desired_count=desired_count,
    )

    if primary_compatible:
        ordered = _prefer_single_movie_continuity(
            primary_compatible, str(constraints.structure_mode)
        )
        selected = ordered[:max_candidates]
        print(f"  [Shot Search] Returning {len(selected)} verified primary candidate(s).")
        return selected

    if fallback_req:
        print(
            f"  [Fallback Search] No primary candidates passed compatibility. "
            f"Trying fallback: '{fallback_req}'"
        )
        fallback_compatible = _search_for_requirement(
            requirement=fallback_req,
            search_context=search_context,
            search_mod=search_mod,
            results_per_query=results_per_query,
            max_query_rewrite_rounds=max_query_rewrite_rounds,
            model=model,
            desired_count=desired_count,
        )
        if fallback_compatible:
            ordered = _prefer_single_movie_continuity(
                fallback_compatible, str(constraints.structure_mode)
            )
            selected = ordered[:max_candidates]
            for candidate in selected:
                diag = _diagnostics_store().setdefault(_candidate_key(candidate), {})
                diag["used_fallback_requirement"] = True
            print(f"  [Shot Search] Returning {len(selected)} verified fallback candidate(s).")
            return selected

    raise NoCompatibleShotsError(
        "No movie shots could be verified as compatible with the primary visual "
        f"requirement ({primary_req!r})"
        + (f" or fallback requirement ({fallback_req!r})." if fallback_req else ".")
        + " No rejected or unverified candidates were returned for rendering. "
        "Check movie metadata coverage, indexing, or revise the visual requirement."
    )


# ---------------------------------------------------------------------------
# Render-plan compilation and deterministic enforcement
# ---------------------------------------------------------------------------


def _expected_clip_count(blueprint: VideoBlueprint) -> int | None:
    constraints = blueprint.constraints
    if constraints.structure_mode == "single_shot" or constraints.exact_clip_count == 1:
        return 1
    if constraints.exact_clip_count is not None:
        return int(constraints.exact_clip_count)
    return None


def _caption_layout(blueprint: VideoBlueprint) -> str:
    value = _safe_text(getattr(blueprint.constraints, "caption_layout", "top_only"))
    return value or "top_only"


def _apply_hard_pacing_and_layout(
    plan: RenderPlan,
    blueprint: VideoBlueprint,
    allowed_by_ref: dict[str, ShotCandidate],
) -> RenderPlan:
    """Apply hard count/layout/duration rules without extending source footage."""
    constraints = blueprint.constraints
    layout = _caption_layout(blueprint)
    if layout not in {"top_only", "bottom_only", "top_and_bottom"}:
        raise ValueError(f"Unsupported caption_layout: {layout!r}")
    plan.caption_layout = layout

    expected_count = _expected_clip_count(blueprint)
    if expected_count is not None and len(plan.segments) != expected_count:
        raise ValueError(
            f"RenderPlan must contain exactly {expected_count} segment(s); "
            f"model returned {len(plan.segments)}."
        )

    if not plan.segments:
        raise ValueError("RenderPlan contains no segments.")

    is_single = len(plan.segments) == 1
    configured_max = _optional_float(getattr(constraints, "max_duration_seconds", None))
    if is_single:
        max_segment_duration = min(
            configured_max if configured_max and configured_max > 0 else MAX_SINGLE_SHOT_DURATION,
            MAX_SINGLE_SHOT_DURATION,
        )
    else:
        max_segment_duration = MAX_MULTI_SHOT_DURATION

    seen_refs: set[str] = set()
    for index, segment in enumerate(plan.segments, start=1):
        segment.segment_index = index
        candidate_ref = str(segment.shot_id)
        candidate = allowed_by_ref.get(candidate_ref)
        if candidate is None:
            raise ValueError(f"RenderPlan selected unknown candidate reference {candidate_ref!r}.")

        segment.clip_path = candidate.clip_path
        source_duration = float(candidate.duration_seconds)
        proposed_duration = _optional_float(getattr(segment, "duration_seconds", None))
        if proposed_duration is None or proposed_duration <= 0:
            raise ValueError(f"Segment {index} has an invalid duration: {proposed_duration!r}")

        # Never extend a source clip. This prevents the previous 1.5s minimum from
        # creating a render request longer than the actual source footage.
        target_duration = min(proposed_duration, max_segment_duration, source_duration)
        target_duration = round(target_duration, 3)
        if target_duration < MIN_RENDERABLE_DURATION:
            raise ValueError(
                f"Selected shot {candidate.movie_id}/{candidate.shot_id} is too short "
                f"to render ({source_duration:.3f}s)."
            )
        segment.duration_seconds = target_duration

        if source_duration > target_duration + 0.001:
            segment.trim_start = round((source_duration - target_duration) / 2.0, 3)
        else:
            segment.trim_start = 0.0

        # Final safety assertion: trim + duration must remain inside the source clip.
        if float(segment.trim_start) + target_duration > source_duration + 0.01:
            raise ValueError(
                f"Segment {index} exceeds source bounds: trim={segment.trim_start}, "
                f"duration={target_duration}, source={source_duration}."
            )

        if layout == "top_only":
            if not _safe_text(segment.top_caption) and _safe_text(segment.bottom_caption):
                segment.top_caption = _safe_text(segment.bottom_caption)
            segment.bottom_caption = ""
        elif layout == "bottom_only":
            if not _safe_text(segment.bottom_caption) and _safe_text(segment.top_caption):
                segment.bottom_caption = _safe_text(segment.top_caption)
            segment.top_caption = ""
        # top_and_bottom is intentionally left as authored by the compiler.

        if candidate_ref in seen_refs and len(allowed_by_ref) >= len(plan.segments):
            raise ValueError(f"RenderPlan unnecessarily reuses candidate {candidate_ref!r}.")
        seen_refs.add(candidate_ref)

        if layout == "top_only" and not _safe_text(segment.top_caption):
            raise ValueError(f"Segment {index} has no top caption under top_only layout.")
        if layout == "bottom_only" and not _safe_text(segment.bottom_caption):
            raise ValueError(f"Segment {index} has no bottom caption under bottom_only layout.")
        if layout == "top_and_bottom" and not (
            _safe_text(segment.top_caption) and _safe_text(segment.bottom_caption)
        ):
            raise ValueError(
                f"Segment {index} must contain both top and bottom captions under top_and_bottom layout."
            )

    return plan


def _candidate_payload(
    candidate: ShotCandidate,
    candidate_ref: str,
) -> dict[str, Any]:
    payload = candidate.model_dump()
    # Replace ambiguous shot IDs only in the compiler-facing payload. The RenderPlan
    # returns this reference, which is resolved back to the exact candidate/clip path.
    payload["shot_id"] = candidate_ref
    payload["candidate_ref"] = candidate_ref
    payload["original_shot_id"] = str(candidate.shot_id)
    diagnostics = _diagnostics_store().get(_candidate_key(candidate), {})
    payload["retrieval_rank_score"] = float(diagnostics.get("query_rank_score", 0.0))
    if diagnostics.get("setting"):
        payload["setting"] = diagnostics["setting"]
    if diagnostics.get("shot_type"):
        payload["shot_type"] = diagnostics["shot_type"]
    payload["retrieval"] = {
        "visual_similarity_scores": diagnostics.get("visual_similarity_scores", []),
        "text_similarity_scores": diagnostics.get("text_similarity_scores", []),
        "inner_rrf_scores": diagnostics.get("inner_rrf_scores", []),
        "retrieval_sources": diagnostics.get("retrieval_sources", []),
        "matched_queries": diagnostics.get("matched_queries", [candidate.matched_query]),
        "compatibility_status": diagnostics.get("compatibility_status", "unverified"),
        "compatibility_reason": diagnostics.get("compatibility_reason", ""),
        "used_fallback_requirement": diagnostics.get("used_fallback_requirement", False),
    }
    return payload


def compile_render_plan(
    blueprint: VideoBlueprint,
    candidates: list[ShotCandidate],
    max_retries: int = 2,
    model: str = OLLAMA_MODEL,
) -> RenderPlan:
    """Compile a RenderPlan using only supplied candidates and verified source paths."""
    if not candidates:
        raise ValueError("Cannot compile a render plan without candidate shots.")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")

    expected_count = _expected_clip_count(blueprint)
    if expected_count is not None and len(candidates) < expected_count:
        raise ValueError(
            f"The blueprint requires {expected_count} distinct clip(s), but only "
            f"{len(candidates)} compatible candidate(s) were retrieved. Refusing to reuse "
            "or invent footage."
        )

    allowed_by_ref, ref_by_key = _get_candidate_ref_map(candidates)
    if len(allowed_by_ref) != len(candidates):
        raise ValueError("Candidate references are not unique; cannot safely compile a RenderPlan.")

    scene_specs: list[dict[str, Any]] = []
    for scene in blueprint.video.scenes:
        scene_specs.append({
            "timestamp": _safe_text(getattr(scene, "timestamp", "")),
            "suggested_duration_sec": _parse_timestamp_duration(
                _safe_text(getattr(scene, "timestamp", ""))
            ),
            "visual": _safe_text(getattr(scene, "visual", "")),
            "on_screen_text": _safe_text(getattr(scene, "on_screen_text", "")),
            "action": _safe_text(getattr(scene, "action", "")),
            "purpose": _safe_text(getattr(scene, "purpose", "")),
            "reasoning": _safe_text(getattr(scene, "reasoning", "")),
        })

    ranked_candidates = sorted(candidates, key=_candidate_sort_key, reverse=True)
    candidate_payloads = [
        _candidate_payload(candidate, ref_by_key[_candidate_key(candidate)])
        for candidate in ranked_candidates
    ]
    payload: dict[str, Any] = {
        "constraints": blueprint.constraints.model_dump(),
        "concept_title": _safe_text(getattr(blueprint.concept, "title", "")),
        "core_idea": _safe_text(getattr(blueprint.concept, "core_idea", "")),
        "target_duration_seconds": float(blueprint.video.duration_seconds),
        "scenes": scene_specs,
        "candidate_shots": candidate_payloads,
    }

    last_errors: list[str] = []
    for attempt in range(1, max_retries + 2):
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": PLAN_COMPILER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
            ],
            format=RenderPlan.model_json_schema(),
            think=False,
            options={"temperature": 0.1},
        )
        content = response.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("Ollama returned an empty RenderPlan response.")

        plan = RenderPlan.model_validate_json(content)
        errors: list[str] = []

        expected = _expected_clip_count(blueprint)
        if expected is not None and len(plan.segments) != expected:
            errors.append(
                f"Expected exactly {expected} segment(s), got {len(plan.segments)}."
            )
        if not plan.segments:
            errors.append("RenderPlan must contain at least one segment.")

        selected_refs = [str(segment.shot_id) for segment in plan.segments]
        for segment in plan.segments:
            candidate_ref = str(segment.shot_id)
            candidate = allowed_by_ref.get(candidate_ref)
            if candidate is None:
                errors.append(
                    f"Unknown candidate_ref {candidate_ref!r}; choose only IDs from candidate_shots."
                )
                continue
            segment.clip_path = candidate.clip_path
            if not Path(candidate.clip_path).is_file():
                errors.append(f"Clip file missing on disk: {candidate.clip_path}")
            if not _safe_text(segment.top_caption) and not _safe_text(segment.bottom_caption):
                errors.append(f"Segment {segment.segment_index} has neither top nor bottom caption.")
            duration = _optional_float(segment.duration_seconds)
            if duration is None or duration <= 0:
                errors.append(f"Segment {segment.segment_index} has invalid duration {duration!r}.")

        if len(selected_refs) != len(set(selected_refs)) and len(allowed_by_ref) >= len(plan.segments):
            errors.append("The plan reuses a shot even though enough distinct candidates are available.")

        if not errors:
            try:
                return _apply_hard_pacing_and_layout(plan, blueprint, allowed_by_ref)
            except (ValueError, KeyError, AttributeError) as exc:
                errors.append(str(exc))

        last_errors = errors
        payload["FIX_THESE_ERRORS"] = errors
        print(
            f"  [Render Plan] Validation failed on attempt {attempt}: "
            + " | ".join(errors)
        )

    raise ValueError(
        f"Failed to compile a valid RenderPlan after {max_retries + 1} attempts: {last_errors}"
    )
