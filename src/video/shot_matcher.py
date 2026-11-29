"""Retrieve and compile movie shots for a video blueprint.

This module keeps the existing public API:
    retrieve_shots_for_blueprint(blueprint, results_per_query=3, model=...)
    compile_render_plan(blueprint, candidates, max_retries=2, model=...)

The retrieval flow is:
1. Read the full creative intent and visible scene descriptions.
2. Generate a small set of distinct, concrete visual queries.
3. Search the existing CLIP/vector index for each query.
4. Inspect the returned similarity scores.
5. For low-confidence queries, ask the LLM for a simpler visual analogy
   that preserves the original idea, then search again.
6. Deduplicate candidates by shot ID, keeping the strongest match.

No changes to search_shots.py or the vector index are required.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL, SEARCH_SCENES_SCRIPT
from src.ai.creative_director import VideoBlueprint
from src.video.schemas import RenderPlan, ShotCandidate

_SEARCH_MODULE: ModuleType | None = None


def _read_float_env(name: str, default: float) -> float:
    """Read a float environment variable without breaking module import."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# CLIP similarity scales vary by implementation. This default assumes a
# cosine-like score in the 0..1 range. Override it after inspecting real scores:
# SHOT_SEARCH_MIN_SIMILARITY=0.28
DEFAULT_MIN_SIMILARITY = _read_float_env("SHOT_SEARCH_MIN_SIMILARITY", 0.25)
DEFAULT_QUERY_REWRITE_ROUNDS = 2
DEFAULT_MAX_CANDIDATES = 24


# ---------------------------------------------------------------------------
# Search-module loading
# ---------------------------------------------------------------------------


def _load_search_module() -> ModuleType:
    """Dynamically load search-movie-scenes/search_shots.py."""
    global _SEARCH_MODULE
    if _SEARCH_MODULE is not None:
        return _SEARCH_MODULE

    if not SEARCH_SCENES_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Could not find search_shots.py at {SEARCH_SCENES_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "search_shots_mod", SEARCH_SCENES_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {SEARCH_SCENES_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _SEARCH_MODULE = module
    return module


# ---------------------------------------------------------------------------
# LLM output schemas and prompts
# ---------------------------------------------------------------------------


class VisualSearchQueries(BaseModel):
    """A compact set of independent visual search queries."""

    queries: list[str] = Field(
        min_length=1,
        max_length=4,
        description=(
            "One to four distinct 3-to-6 word visual search queries. "
            "Each query describes a visible subject, object, clothing item, "
            "physical action, or facial expression."
        ),
    )


QUERY_GEN_SYSTEM_PROMPT = """You are a senior footage researcher for a short-form video editing agent.

You translate a creative video blueprint into up to FOUR high-value queries for a
CLIP-based visual search engine over an EXISTING movie-footage library.

Your job is not to rewrite the script. Your job is to find visual material that
communicates the same ideas as the script.

## Understand the message before searching

Read the concept and every scene's:
- visual: what the scene should look like;
- on_screen_text: what the viewer should understand;
- action: what happens;
- purpose and reasoning: why the moment exists in the video.

Treat on_screen_text and the concept's product_integration_strategy as semantic
clues. Translate their meaning into things a camera could actually capture.
Do not search for the text itself.

Example:
Message: "Oversized fit. Premium details. Perfect silhouette."
Useful visual searches:
- "man wearing oversized clothes"
- "man wearing tailored business suit"
- "close up of tailored jacket"
Not useful:
- "man reading fashion text overlay"
- "man holding product detail overlay"
- "premium fashion brand positioning"

## Choose complementary query roles

Select up to four queries that cover different needs, prioritizing:
1. PRODUCT / MESSAGE ANALOGY: a visible representation of the most important
   product quality or claim (e.g. oversized clothes, tailored suit, close-up of
   fabric, distinctive outfit).
2. SECOND MESSAGE ANALOGY: another distinct visible representation of a
   different product quality or claim.
3. STORY / CONTEXT: an actual interaction, object, or setting that explains
   the video's situation (e.g. men comparing business cards).
4. REACTION / PAYOFF: a visible expression or action that supports the joke
   (e.g. shocked businessman examining a card).

Do not force all four roles if the blueprint does not need them. Do not generate
four variations of the same idea. Each query should retrieve a different useful
kind of footage.

## Translate abstract claims into visual analogies

Some messages are not directly visible. Translate them into the closest simple,
recognizable visual analogy:
- "premium quality" -> tailored clothing, careful garment details, luxury-looking
  material, or a well-dressed person;
- "oversized fit" -> baggy clothes, loose-fitting jacket, wide silhouette;
- "confidence" -> person standing confidently, walking confidently, or posing;
- "competition" -> people comparing objects, presenting items, or reacting to
  another person's item;
- "jealousy" -> a person staring at someone or reacting with visible surprise.

Choose an analogy likely to exist in the source movie. Do not invent an exact
product shot when the source footage is from an unrelated film. When the exact
visual is unlikely to exist, use the closest understandable visual equivalent.

## Query wording

Every query must:
- contain 3 to 6 words;
- describe one visual idea, not a whole scene or story;
- use concrete, ordinary words that CLIP can understand;
- describe visible people, clothing, objects, actions, or expressions;
- be useful as a caption for an individual movie frame.

Good:
- "man wearing oversized clothes"
- "man wearing tailored business suit"
- "close up of formal jacket"
- "men comparing business cards"
- "businessman presenting white business card"
- "shocked businessman examining card"

Bad:
- "fashion competition between friends"
- "Patrick loses the fashion competition"
- "Go Native wins"
- "man reading fashion text overlay"
- "man holding product detail overlay"
- "premium brand positioning"

Never include brand names, SKU names, captions, logos, editing transitions,
CGI effects, or items that will be added during editing.

## Source-footage discipline

Search for what could appear in a movie frame. The library may not contain the
exact product or action from the blueprint. Do not pretend that it does. Search
for a close visual analogy that preserves the meaning of the scene.

Do not overfocus on the literal action field if it only describes editing or
caption placement. Use the visual and message fields to infer the footage the
editor actually needs.

Return valid JSON matching the requested schema. Return queries only; no
explanation or Markdown."""


LOW_CONFIDENCE_REWRITE_PROMPT = """You are improving weak queries for a CLIP-based movie-footage search engine.

The previous queries received LOW similarity scores. This means the search
engine did not find convincing visual matches for those wordings.

Your task is to preserve the underlying idea of each weak query, but express it
as a simpler, more recognizable visual analogy that is likely to appear in a
movie frame.

IMPORTANT:
- Do not merely rearrange the same words.
- Do not change the underlying message or product quality being represented.
- Use a different, easier-to-recognize visual description.
- Prefer common objects, clothing terms, physical actions, and obvious
  appearances over abstract marketing language.
- If an exact item is unlikely to appear, use a nearby visual equivalent.
- Do not search for overlays, text, logos, brands, or editing effects.
- Every replacement must contain 3–6 words.
- Return exactly one replacement query for each weak query, in the same order.
- Never repeat an attempted query supplied in the input.

Examples of useful analogy changes:
- "man wearing oversized clothes" -> "man wearing baggy clothes"
- "premium clothing details" -> "close up of tailored jacket"
- "expensive fashion outfit" -> "man wearing formal suit"
- "fashion competition" -> "men comparing business cards"
- "man showing superiority" -> "confident businessman standing"

The score information is feedback about retrieval quality, not a request to
change the creative idea. Preserve the same idea and find another simple way
to show it.

Return valid JSON matching the requested schema. No explanations or Markdown."""


PLAN_COMPILER_SYSTEM_PROMPT = """You are the Video Edit Plan Compiler.

Given a VideoBlueprint and retrieved Candidate Shots, produce a valid JSON
RenderPlan. Each segment must pair a suitable retrieved background clip with
short top and bottom captions.

Selection rules:
1. ONLY use shot_id values present in candidate_shots. Never invent IDs or paths.
2. Match each candidate to the scene's visual content, on_screen_text, action,
   and purpose. Prefer a shot that communicates the scene's meaning, not merely
   one that shares a generic subject such as "man" or "office".
3. Use similarity_score as a relevance signal. Prefer stronger matches when
   multiple candidates fit. A high score alone does not override an obvious
   mismatch with the scene.
4. Avoid reusing the same shot unless there are not enough suitable candidates.
5. Keep top_caption (setup/context hook) and bottom_caption (punchline/reaction/
   CTA) sharp, readable, and native to short-form meme videos. Each should be
   approximately 60 characters or fewer.
6. Match the target duration closely. Use the suggested scene durations as a
   guide; do not create unnecessary segments.
7. Return valid JSON matching the requested schema."""


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------


def _safe_text(value: Any) -> str:
    """Convert optional blueprint fields into clean strings for the LLM."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    return str(value).strip()


def _build_blueprint_search_context(blueprint: VideoBlueprint) -> dict[str, Any]:
    """Keep the message, intended visuals, and scene context available to the LLM."""
    concept = blueprint.concept
    scenes: list[dict[str, Any]] = []

    for scene in blueprint.video.scenes:
        scene_data = {
            "timestamp": _safe_text(getattr(scene, "timestamp", "")),
            "visual": _safe_text(getattr(scene, "visual", "")),
            "on_screen_text": _safe_text(getattr(scene, "on_screen_text", "")),
            "action": _safe_text(getattr(scene, "action", "")),
            "purpose": _safe_text(getattr(scene, "purpose", "")),
            "reasoning": _safe_text(getattr(scene, "reasoning", "")),
        }
        # Avoid sending empty fields, but retain all meaningful visual guidance.
        scenes.append({key: value for key, value in scene_data.items() if value})

    concept_data = {
        "title": _safe_text(getattr(concept, "title", "")),
        "core_idea": _safe_text(getattr(concept, "core_idea", "")),
        "target_audience": _safe_text(getattr(concept, "target_audience", "")),
        "why_it_works": _safe_text(getattr(concept, "why_it_works", "")),
        "product_integration_strategy": _safe_text(
            getattr(concept, "product_integration_strategy", "")
        ),
    }

    return {
        "concept": {key: value for key, value in concept_data.items() if value},
        "scenes": scenes,
        "target_duration_seconds": blueprint.video.duration_seconds,
    }


def _sanitize_clip_query(raw_query: str, min_words: int = 3, max_words: int = 6) -> str:
    """Normalize a query and enforce the word-count expected by CLIP search."""
    if not isinstance(raw_query, str):
        return ""

    # Remove quoted explanations and keep only the first compact clause.
    first_clause = re.split(r"[,;\n]", raw_query, maxsplit=1)[0]
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", first_clause).strip().lower()
    words = cleaned.split()

    if len(words) > max_words:
        words = words[:max_words]
    if len(words) < min_words:
        return ""
    return " ".join(words)


def _call_query_llm(
    *,
    model: str,
    user_payload: dict[str, Any],
    system_prompt: str,
) -> list[str]:
    """Call Ollama and validate the response against the query schema."""
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, indent=2)},
        ],
        format=VisualSearchQueries.model_json_schema(),
        think=False,
        options={"temperature": 0.15},
    )

    content = response.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError("Ollama returned an empty response while generating search queries.")

    parsed = VisualSearchQueries.model_validate_json(content)
    cleaned_queries: list[str] = []
    seen: set[str] = set()
    for raw_query in parsed.queries:
        query = _sanitize_clip_query(raw_query)
        if query and query not in seen:
            cleaned_queries.append(query)
            seen.add(query)

    return cleaned_queries


def _parse_timestamp_duration(timestamp: str, fallback: float = 3.0) -> float:
    """Parse timestamps such as '0:00-0:03' into a duration in seconds."""
    try:
        start_str, end_str = timestamp.split("-", maxsplit=1)

        def to_sec(value: str) -> float:
            parts = [float(part) for part in value.strip().split(":")]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            return parts[0]

        duration = round(to_sec(end_str) - to_sec(start_str), 2)
        return duration if duration > 0.5 else fallback
    except (ValueError, TypeError, IndexError):
        return fallback


# ---------------------------------------------------------------------------
# Retrieval and confidence-guided query rewriting
# ---------------------------------------------------------------------------


@dataclass
class _QueryAttempt:
    query: str
    scores: list[float]

    @property
    def best_score(self) -> float | None:
        return max(self.scores) if self.scores else None

    @property
    def mean_score(self) -> float | None:
        return sum(self.scores) / len(self.scores) if self.scores else None


@dataclass
class _QuerySlot:
    """One intended visual idea and the successive queries used to find it."""

    original_query: str
    attempts: list[_QueryAttempt]

    @property
    def latest(self) -> _QueryAttempt:
        return self.attempts[-1]



def _effective_threshold(threshold: float, observed_scores: list[float]) -> float:
    """Support indexes returning either 0..1 similarities or 0..100 scores."""
    if observed_scores and max(abs(score) for score in observed_scores) > 1.0:
        return threshold * 100.0
    return threshold


def _is_low_confidence(attempt: _QueryAttempt, threshold: float) -> bool:
    """A query is weak when it has no hits or its best hit is below threshold."""
    return attempt.best_score is None or attempt.best_score < threshold


def _candidate_from_hit(hit: dict[str, Any], matched_query: str) -> ShotCandidate:
    """Convert a search_shots result into the existing candidate schema."""
    start = float(hit["start"])
    end = float(hit["end"])
    duration = max(0.5, round(end - start, 2))

    return ShotCandidate(
        shot_id=str(hit["shot_id"]),
        movie_id=str(hit["movie_id"]),
        movie_name=str(hit["movie_name"]),
        clip_path=str(hit["clip_path"]),
        start=start,
        end=end,
        duration_seconds=duration,
        similarity_score=float(hit["similarity_score"]),
        matched_query=matched_query,
    )


def retrieve_shots_for_blueprint(
    blueprint: VideoBlueprint,
    results_per_query: int = 5,
    model: str = OLLAMA_MODEL,
    min_similarity_score: float | None = None,
    max_query_rewrite_rounds: int = DEFAULT_QUERY_REWRITE_ROUNDS,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[ShotCandidate]:
    """Generate visual queries, retrieve shots, and rewrite low-confidence queries.

    The extra arguments are optional, so existing calls remain compatible.

    Args:
        blueprint: Validated creative blueprint.
        results_per_query: Number of vector-search hits requested per query.
        model: Ollama model used for query generation and rewriting.
        min_similarity_score: Minimum acceptable best-hit similarity. Defaults
            to SHOT_SEARCH_MIN_SIMILARITY (0.25). Calibrate this to the scores
            produced by your own index.
        max_query_rewrite_rounds: Number of times to ask for simpler analogies
            when a query's best result is below the confidence threshold.
        max_candidates: Maximum number of unique candidates returned.

    Returns:
        Unique ShotCandidate objects, ordered by descending similarity score.
    """
    if results_per_query < 1:
        raise ValueError("results_per_query must be at least 1")
    if max_query_rewrite_rounds < 0:
        raise ValueError("max_query_rewrite_rounds cannot be negative")
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")

    search_mod = _load_search_module()
    threshold = (
        DEFAULT_MIN_SIMILARITY
        if min_similarity_score is None
        else float(min_similarity_score)
    )
    search_context = _build_blueprint_search_context(blueprint)

    # Step 1: Generate queries from the complete message + visual blueprint.
    initial_queries = _call_query_llm(
        model=model,
        system_prompt=QUERY_GEN_SYSTEM_PROMPT,
        user_payload={
            "task": "Generate complementary visual searches for this video blueprint.",
            "blueprint": search_context,
        },
    )
    if not initial_queries:
        raise RuntimeError("The LLM did not produce any valid visual search queries.")

    query_slots = [_QuerySlot(original_query=query, attempts=[]) for query in initial_queries]
    candidates_by_id: dict[str, ShotCandidate] = {}
    all_observed_scores: list[float] = []
    searched_queries: set[str] = set()
    attempts_by_query: dict[str, _QueryAttempt] = {}

    def run_search(query: str) -> _QueryAttempt:
        """Search once, retain the strongest version of duplicate shot hits."""
        clean_query = _sanitize_clip_query(query)
        if not clean_query:
            return _QueryAttempt(query=query, scores=[])

        if clean_query in searched_queries:
            # Reuse the actual evidence instead of treating a duplicate query
            # as a zero-result search.
            previous_attempt = attempts_by_query.get(clean_query)
            if previous_attempt is not None:
                return previous_attempt
            return _QueryAttempt(query=clean_query, scores=[])

        searched_queries.add(clean_query)
        print(f"  [Shot Search] Querying: '{clean_query}'...")
        raw_hits = search_mod.search_shots(clean_query, limit=results_per_query) or []

        query_candidates: list[ShotCandidate] = []
        scores: list[float] = []
        for hit in raw_hits:
            try:
                candidate = _candidate_from_hit(hit, clean_query)
            except (KeyError, TypeError, ValueError) as exc:
                print(f"  [Shot Search] Skipping malformed hit: {exc}")
                continue

            scores.append(candidate.similarity_score)
            all_observed_scores.append(candidate.similarity_score)
            query_candidates.append(candidate)

            previous = candidates_by_id.get(candidate.shot_id)
            if (
                previous is None
                or candidate.similarity_score > previous.similarity_score
            ):
                candidates_by_id[candidate.shot_id] = candidate

        attempt = _QueryAttempt(query=clean_query, scores=scores)
        score_text = (
            f"best={attempt.best_score:.4f}, mean={attempt.mean_score:.4f}"
            if attempt.best_score is not None and attempt.mean_score is not None
            else "no results"
        )
        print(f"  [Shot Search] {len(query_candidates)} hits; {score_text}")
        attempts_by_query[clean_query] = attempt
        return attempt

    # Search each initial idea once.
    for slot in query_slots:
        slot.attempts.append(run_search(slot.original_query))

    # Step 2: Rephrase only weak queries, preserving the same underlying idea.
    for rewrite_round in range(1, max_query_rewrite_rounds + 1):
        effective_threshold = _effective_threshold(threshold, all_observed_scores)
        weak_slots = [
            slot for slot in query_slots
            if _is_low_confidence(slot.latest, effective_threshold)
        ]
        if not weak_slots:
            break

        weak_payload = [
            {
                "underlying_idea_to_preserve": slot.original_query,
                "previous_query": slot.latest.query,
                "best_similarity_score": slot.latest.best_score,
                "mean_similarity_score": slot.latest.mean_score,
                "result_count": len(slot.latest.scores),
                "previously_tried_queries": [attempt.query for attempt in slot.attempts],
            }
            for slot in weak_slots
        ]

        print(
            f"  [Shot Search] {len(weak_slots)} low-confidence quer{'y' if len(weak_slots) == 1 else 'ies'}; "
            f"asking the LLM for simpler visual analogies (round {rewrite_round})."
        )

        replacement_queries = _call_query_llm(
            model=model,
            system_prompt=LOW_CONFIDENCE_REWRITE_PROMPT,
            user_payload={
                "task": (
                    "The previous search confidence is low. For each weak query, "
                    "find another easy-to-understand visual analogy for the same idea. "
                    "Return one replacement per item, in the same order."
                ),
                "blueprint_context": search_context,
                "low_confidence_queries": weak_payload,
                "similarity_threshold": effective_threshold,
            },
        )

        # The model is instructed to return one replacement per weak query.
        # zip keeps replacements aligned with their original ideas if it returns fewer.
        if not replacement_queries:
            print("  [Shot Search] LLM returned no usable alternative queries.")
            break

        for slot, replacement in zip(weak_slots, replacement_queries):
            replacement = _sanitize_clip_query(replacement)
            attempted = {attempt.query for attempt in slot.attempts}
            if not replacement or replacement in attempted:
                print(
                    f"  [Shot Search] Skipping repeated/invalid alternative for "
                    f"'{slot.original_query}'."
                )
                continue

            new_attempt = run_search(replacement)
            slot.attempts.append(new_attempt)

    if not candidates_by_id:
        raise RuntimeError(
            "No shot clips returned from search_shots(). Ensure movies are indexed "
            "and that the search queries match the indexed footage."
        )

    # Final confidence report helps calibrate the threshold against real data.
    effective_threshold = _effective_threshold(threshold, all_observed_scores)
    unresolved = [
        slot for slot in query_slots
        if _is_low_confidence(slot.latest, effective_threshold)
    ]
    if unresolved:
        print(
            f"  [Shot Search] Warning: {len(unresolved)} visual idea(s) still have "
            f"low-confidence matches after {max_query_rewrite_rounds} rewrite round(s)."
        )
        for slot in unresolved:
            print(
                f"    - '{slot.original_query}' -> '{slot.latest.query}' "
                f"(best={slot.latest.best_score})"
            )

    ranked_candidates = sorted(
        candidates_by_id.values(),
        key=lambda candidate: candidate.similarity_score,
        reverse=True,
    )
    return ranked_candidates[:max_candidates]


# ---------------------------------------------------------------------------
# Render-plan compilation
# ---------------------------------------------------------------------------


def compile_render_plan(
    blueprint: VideoBlueprint,
    candidates: list[ShotCandidate],
    max_retries: int = 2,
    model: str = OLLAMA_MODEL,
) -> RenderPlan:
    """Map retrieved clips to blueprint scenes and validate the resulting plan."""
    if not candidates:
        raise ValueError("Cannot compile a render plan without candidate shots.")

    allowed_by_id = {candidate.shot_id: candidate for candidate in candidates}

    scene_specs = []
    for scene in blueprint.video.scenes:
        scene_specs.append(
            {
                "timestamp": scene.timestamp,
                "suggested_duration_sec": _parse_timestamp_duration(scene.timestamp),
                "visual": _safe_text(getattr(scene, "visual", "")),
                "on_screen_text": _safe_text(getattr(scene, "on_screen_text", "")),
                "action": _safe_text(getattr(scene, "action", "")),
                "purpose": _safe_text(getattr(scene, "purpose", "")),
                "reasoning": _safe_text(getattr(scene, "reasoning", "")),
            }
        )

    ranked_candidates = sorted(
        candidates,
        key=lambda candidate: candidate.similarity_score,
        reverse=True,
    )
    payload: dict[str, Any] = {
        "concept_title": blueprint.concept.title,
        "core_idea": blueprint.concept.core_idea,
        "target_duration_seconds": blueprint.video.duration_seconds,
        "scenes": scene_specs,
        "candidate_shots": [candidate.model_dump() for candidate in ranked_candidates],
    }

    errors: list[str] = []
    for attempt in range(1, max_retries + 2):
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": PLAN_COMPILER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, indent=2)},
            ],
            format=RenderPlan.model_json_schema(),
            think=False,
            options={"temperature": 0.15},
        )

        content = response.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("Ollama returned an empty RenderPlan response.")

        plan = RenderPlan.model_validate_json(content)
        errors = []

        for segment in plan.segments:
            candidate = allowed_by_id.get(segment.shot_id)
            if candidate is None:
                errors.append(
                    f"Unknown shot_id '{segment.shot_id}'. "
                    "It must come from candidate_shots."
                )
                continue

            segment.clip_path = candidate.clip_path
            if not Path(candidate.clip_path).is_file():
                errors.append(f"Clip file missing on disk: {candidate.clip_path}")
            if not segment.top_caption.strip() and not segment.bottom_caption.strip():
                errors.append(
                    f"Segment {segment.segment_index} has neither top_caption "
                    "nor bottom_caption."
                )

        if not errors:
            return plan

        payload["FIX_THESE_ERRORS"] = errors
        print(
            f"  [Render Plan] Validation failed on attempt {attempt}; "
            "asking the compiler to correct the plan."
        )

    raise ValueError(
        f"Failed to compile a valid RenderPlan after {max_retries + 1} attempts: {errors}"
    )
