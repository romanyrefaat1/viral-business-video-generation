"""Recipe-first creative planning for the TCI video-generation stage.

This module deliberately keeps the planning schema independent of
VideoBlueprint so older saved blueprints remain readable. The planner selects
one dominant recipe, maps its canonical invariants to concrete beats, and
checks explicit production constraints before the detailed storyboard call.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal, Optional

import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL


ChangedAxis = Literal[
    "situation",
    "characters_or_relationship",
    "comedic_set_piece",
    "twist_or_punchline",
    "garment_role",
]
StructureMode = Literal["single_shot", "multi_shot_meme", "montage", "narrative"]


class StrategyBeat(BaseModel):
    beat: str = Field(description="Short beat name, e.g. setup, escalation, reveal, payoff.")
    function: str = Field(description="What this beat must accomplish in the joke/story.")
    execution: str = Field(description="Concrete visible action, caption, or audio event.")


class InvariantCoverage(BaseModel):
    invariant: str = Field(description="Copy one canonical required invariant verbatim from the recipe contract.")
    preserved_by: str = Field(description="The exact beat/action/caption/audio element that preserves it.")


class CreativeStrategyPlan(BaseModel):
    """Compact pre-production plan, intentionally included in the final blueprint."""

    primary_format_id: str
    primary_recipe_id: str
    supporting_format_id: Optional[str] = None
    supporting_role: Optional[str] = None
    audience_moment: str
    concept_premise: str = Field(description="One sentence describing the original concept, not the source video.")
    central_mechanism: str
    beat_map: list[StrategyBeat] = Field(min_length=3, max_length=6)
    invariant_coverage: list[InvariantCoverage]
    product_connection: str = Field(description="Explain the product's genuine role, or why it should not be forced.")
    changed_axes: list[ChangedAxis] = Field(min_length=3, max_length=5)
    language_register: str = Field(description="Natural spoken/caption language and register for this brand's audience.")
    structure_mode: StructureMode
    planned_scene_count: int = Field(ge=1, le=10)
    planned_duration_seconds: int = Field(ge=4, le=30)
    rejected_alternatives: list[str] = Field(default_factory=list, max_length=3)


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump()
    return {}


def _clean_strings(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    return [str(item).strip() for item in values if str(item).strip()]


def _selected_contexts(context: Any) -> list[Any]:
    selected = list(getattr(context, "selected_format_contexts", []) or [])
    return sorted(selected, key=lambda item: int(getattr(item, "rank", 999)))


def build_recipe_execution_contract(context: Any) -> dict[str, Any]:
    """Build a compact, explicit recipe contract from the selected Layer 3 records."""
    selected = _selected_contexts(context)
    if not selected:
        raise ValueError("Creative planning requires at least one selected format context.")

    formats: list[dict[str, Any]] = []
    for position, item in enumerate(selected):
        recipe = _as_dict(getattr(item, "recipe_blueprint", None))
        summary = _as_dict(getattr(item, "creative_summary", None))
        invariants = _clean_strings(recipe.get("invariants")) or _clean_strings(summary.get("essential_elements"))
        replaceable = _clean_strings(recipe.get("replaceable_variables")) or _clean_strings(recipe.get("replaceable"))
        invalidators = _clean_strings(recipe.get("failure_conditions")) or _clean_strings(recipe.get("invalidators")) or _clean_strings(summary.get("failure_conditions"))
        shot_guide = recipe.get("shot_count_guide", recipe.get("production", {}))
        shot_guide_text = shot_guide if isinstance(shot_guide, str) else json.dumps(shot_guide, ensure_ascii=False)
        single_shot_required = bool(re.search(r"\b(?:one|single)\s+(?:uncut\s+)?(?:shot|take|clip)\b", shot_guide_text.lower()))

        formats.append({
            "priority": "PRIMARY" if position == 0 else "OPTIONAL_SUPPORT_ONLY",
            "format_id": getattr(item, "format_id", None),
            "recipe_id": getattr(item, "recipe_id", None),
            "format_name": getattr(item, "format_name", None),
            "selector_fit_reason": getattr(item, "selector_fit_reason", ""),
            "source_post_ids": list(getattr(item, "source_post_ids", []) or []),
            "core_principle": summary.get("core_principle", ""),
            "hook_formula": recipe.get("hook_formula", recipe.get("hook", "")),
            "narrative_skeleton": recipe.get("narrative_skeleton", recipe.get("narrative", [])),
            "required_invariants": invariants,
            "replaceable_variables": replaceable,
            "invalidating_changes": invalidators,
            "shot_count_guide": shot_guide,
            "single_shot_required": single_shot_required,
            "text_architecture": recipe.get("text_architecture", ""),
            "audio_architecture": recipe.get("audio_architecture", ""),
            "product_integration": recipe.get("product_integration", ""),
            "required_assets": recipe.get("assets_required", recipe.get("assets", [])),
            "essential_elements_fallback": _clean_strings(summary.get("essential_elements")),
            "product_fit": _as_dict(getattr(item, "product_fit", None)),
            "production_profile": _as_dict(getattr(item, "production_profile", None)),
            "rights_and_constraints": _as_dict(getattr(item, "rights_and_constraints", None)),
            "evidence_limitations": list(getattr(item, "evidence_limitations", []) or []),
        })

    primary = formats[0]
    if not primary.get("format_id") or not primary.get("recipe_id"):
        raise ValueError("The primary selected format must have a verified format_id and recipe_id.")
    if not primary["required_invariants"]:
        raise ValueError(
            f"Primary recipe {primary['recipe_id']} has no canonical invariants in the selected context; "
            "refusing to invent recipe requirements."
        )

    taxonomy = _as_dict(getattr(context, "taxonomy_contract", None))
    operating_rules = taxonomy.get("operating_rules", {}) if isinstance(taxonomy, dict) else {}
    return {
        "primary_rule": "Use the PRIMARY recipe as the only dominant comedic/narrative engine.",
        "support_rule": "Use at most one lower-ranked format, and only as a subordinate reveal/visual block; do not add a second equal engine.",
        "selected_formats": formats,
        "global_operating_rules": operating_rules,
    }


def _explicit_single_shot(user_prompt: str) -> bool:
    prompt = (user_prompt or "").lower()
    patterns = (
        r"\b(?:1|one|single)\s*(?:shot|take|clip)\b",
        r"\bone continuous (?:shot|take|clip)\b",
        r"\bno cuts?\b",
        r"لقطة واحدة",
        r"شوت واحد",
        r"مشهد واحد",
        r"من غير قطع",
    )
    return any(re.search(pattern, prompt) for pattern in patterns)


def validate_creative_strategy_plan(plan: CreativeStrategyPlan, context: Any) -> None:
    """Fail closed when the strategic plan drifts from retrieved recipes or hard constraints."""
    selected = _selected_contexts(context)
    primary = selected[0]
    expected_format = getattr(primary, "format_id", None)
    expected_recipe = getattr(primary, "recipe_id", None)
    if plan.primary_format_id != expected_format or plan.primary_recipe_id != expected_recipe:
        raise ValueError(
            "Creative strategy changed the primary selected format/recipe: "
            f"expected {expected_format}/{expected_recipe}, got "
            f"{plan.primary_format_id}/{plan.primary_recipe_id}."
        )

    allowed_support = {getattr(x, "format_id", None) for x in selected[1:]}
    if plan.supporting_format_id and plan.supporting_format_id not in allowed_support:
        raise ValueError("Creative strategy selected an unranked/unretrieved supporting format.")
    if plan.supporting_format_id and not (plan.supporting_role or "").strip():
        raise ValueError("A supporting format must have an explicit subordinate role.")

    contract = build_recipe_execution_contract(context)
    required = set(contract["selected_formats"][0]["required_invariants"])
    mapped = [item.invariant for item in plan.invariant_coverage]
    mapped_set = set(mapped)
    missing = sorted(required - mapped_set)
    invented = sorted(mapped_set - required)
    if missing or invented:
        details = []
        if missing:
            details.append(f"missing invariant mappings: {missing}")
        if invented:
            details.append(f"non-canonical invariant mappings: {invented}")
        raise ValueError("Recipe invariant coverage failed: " + "; ".join(details))
    if len(mapped) != len(set(mapped)):
        raise ValueError("Each canonical recipe invariant must be mapped exactly once.")

    recipe_requires_single_shot = bool(contract["selected_formats"][0]["single_shot_required"])
    user_requires_single_shot = _explicit_single_shot(getattr(context, "user_prompt", ""))
    if recipe_requires_single_shot or user_requires_single_shot:
        if plan.structure_mode != "single_shot" or plan.planned_scene_count != 1:
            source = "The selected recipe requires one uncut take" if recipe_requires_single_shot else "User explicitly requested one shot"
            raise ValueError(f"{source}; strategy must use single_shot and exactly one scene.")

    max_duration = None
    for phrase in re.findall(r"(?:under|maximum|max|no more than|at most)\s*(\d{1,2})\s*(?:s|sec|seconds)", getattr(context, "user_prompt", "").lower()):
        max_duration = min(max_duration or int(phrase), int(phrase))
    if max_duration is not None and plan.planned_duration_seconds > max_duration:
        raise ValueError(
            f"Planned duration {plan.planned_duration_seconds}s exceeds the user's stated {max_duration}s limit."
        )

    if len(set(plan.changed_axes)) < 3:
        raise ValueError("Originality plan must change at least three distinct creative axes.")


def validate_blueprint_against_strategy(blueprint: Any, plan: CreativeStrategyPlan, context: Any) -> None:
    """Check that the detailed storyboard actually follows the accepted strategy plan."""
    selected = _selected_contexts(context)
    refs = blueprint.references
    selected_by_id = {getattr(item, "format_id", None): item for item in selected}
    expected_format_ids = {plan.primary_format_id}
    if plan.supporting_format_id:
        expected_format_ids.add(plan.supporting_format_id)
    missing_selected = expected_format_ids - set(selected_by_id)
    if missing_selected:
        raise ValueError(f"Accepted strategy references formats not in selected context: {sorted(missing_selected)}")
    expected_recipe_ids = {
        getattr(selected_by_id[format_id], "recipe_id", None)
        for format_id in expected_format_ids
    }
    expected_recipe_ids.discard(None)

    actual_format_ids = list(refs.format_ids or [])
    if set(actual_format_ids) != expected_format_ids:
        raise ValueError(
            "Generated blueprint format references mismatch: "
            f"expected={sorted(expected_format_ids)!r}, actual={actual_format_ids!r}, "
            f"primary={plan.primary_format_id!r}, support={plan.supporting_format_id!r}."
        )
    actual_recipe_ids = list(refs.recipe_ids or [])
    if set(actual_recipe_ids) != expected_recipe_ids:
        raise ValueError(
            "Generated blueprint recipe references mismatch: "
            f"expected={sorted(expected_recipe_ids)!r}, actual={actual_recipe_ids!r}."
        )

    cited_format_posts = {
        post_id
        for format_id in expected_format_ids
        for post_id in (getattr(selected_by_id[format_id], "source_post_ids", []) or [])
    }
    if set(refs.source_post_ids) - cited_format_posts:
        raise ValueError("Generated blueprint cites a source post outside the formats used by its strategy.")
    primary_posts = set(getattr(selected_by_id[plan.primary_format_id], "source_post_ids", []) or [])
    if primary_posts and not (set(refs.source_post_ids) & primary_posts):
        raise ValueError("Generated blueprint must cite at least one source post for its primary format.")

    actual_scenes = len(blueprint.video.scenes)
    if actual_scenes != plan.planned_scene_count:
        raise ValueError(
            f"Storyboard has {actual_scenes} scenes but the accepted strategy planned "
            f"{plan.planned_scene_count}."
        )
    if blueprint.constraints.structure_mode != plan.structure_mode:
        raise ValueError(
            f"Storyboard structure_mode={blueprint.constraints.structure_mode!r} does not match "
            f"the accepted plan ({plan.structure_mode!r})."
        )
    if plan.structure_mode == "single_shot":
        if actual_scenes != 1 or blueprint.constraints.exact_clip_count != 1:
            raise ValueError("Single-shot strategy must produce one scene and exact_clip_count=1.")
    if blueprint.video.duration_seconds > plan.planned_duration_seconds:
        raise ValueError(
            f"Storyboard duration {blueprint.video.duration_seconds}s exceeds accepted strategy duration "
            f"{plan.planned_duration_seconds}s."
        )



def canonicalize_blueprint_references(blueprint: Any, plan: CreativeStrategyPlan, context: Any) -> None:
    """Set format/recipe provenance from the accepted strategy, not model guesses.

    Layer 3 format IDs and FRxx recipe IDs are separate namespaces. These
    references are deterministic metadata because the accepted strategy has
    already selected the exact format/recipe pair(s).
    """
    selected = _selected_contexts(context)
    selected_by_id = {getattr(item, "format_id", None): item for item in selected}

    expected_format_ids = {plan.primary_format_id}
    if plan.supporting_format_id:
        expected_format_ids.add(plan.supporting_format_id)

    missing = expected_format_ids - set(selected_by_id)
    if missing:
        raise ValueError(
            "Accepted strategy references formats not in selected context: "
            f"{sorted(missing)!r}."
        )

    expected_recipe_ids = {
        getattr(selected_by_id[format_id], "recipe_id", None)
        for format_id in expected_format_ids
    }
    expected_recipe_ids.discard(None)
    if len(expected_recipe_ids) != len(expected_format_ids):
        raise ValueError("Every accepted format must map to a verified recipe_id.")

    # These fields are provenance, not creative prose. Derive them from the
    # validated strategy so the model cannot swap FRxx IDs into format_ids.
    blueprint.references.format_ids = sorted(expected_format_ids)
    blueprint.references.recipe_ids = sorted(expected_recipe_ids)


def _plan_system_prompt() -> str:
    return """You are the Creative Strategist. Produce a short, concrete strategy BEFORE any storyboard is written.

The user request, brand profile, and retrieved recipe execution contract are the only sources of truth.

HARD RULES:
1. The highest-ranked selected format is the PRIMARY format. Use its exact format_id and recipe_id. Never substitute IDs.
2. The primary recipe is the one dominant story/comedy engine. A lower-ranked format may be included only as a subordinate support/reveal block, never as a second equal engine. Omit support when it is not necessary.
3. Copy every primary recipe required_invariant EXACTLY into invariant_coverage. Map each one to a specific beat/action/caption/audio event. Do not invent, omit, or merge invariants.
4. Treat replaceable_variables as safe adaptation dimensions; treat invalidating_changes as things the concept must avoid.
5. Create a genuinely new audience situation. Change at least three distinct axes: situation, characters/relationship, comedic set-piece, twist/punchline, garment role. Do not merely swap names, garments, or location in the source.
6. Product integration must be truthful. Use the actual profile and selected product fit; never invent product benefits or force the product into an unrelated joke.
7. Make the language/register natural for the actual audience and brand location. Do not use generic translated marketing copy. Use the local dialect only when appropriate to the brand and audience.
8. Respect explicit user constraints before recipe preferences. If the request says one shot/one take/one clip (including Arabic equivalents), use structure_mode='single_shot' and planned_scene_count=1. Respect any stated duration cap.
9. Preserve original footage/audio rights boundaries and consent/safety constraints in the contract.
10. Prefer a simple, filmable idea over a complicated sequence of explanatory beats.

Return only JSON matching the supplied schema. Do not write a full storyboard."""


def create_creative_strategy_plan(context: Any, model: str = OLLAMA_MODEL) -> CreativeStrategyPlan:
    """Run a focused, schema-constrained planning pass against the retrieved recipe contract."""
    contract = build_recipe_execution_contract(context)
    profile = getattr(context, "business_profile", None)
    profile_data = profile.model_dump() if callable(getattr(profile, "model_dump", None)) else _as_dict(profile)
    payload = {
        "user_prompt": getattr(context, "user_prompt", ""),
        "business_profile": profile_data,
        "recipe_execution_contract": contract,
    }
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": _plan_system_prompt()},
            {"role": "user", "content": json.dumps(payload, indent=2, ensure_ascii=False)},
        ],
        format=CreativeStrategyPlan.model_json_schema(),
        think=False,
        options={"temperature": 0.15, "seed": 17},
    )
    raw = response.get("message", {}).get("content", "")
    if not raw:
        raise RuntimeError("Ollama returned an empty creative strategy plan.")
    plan = CreativeStrategyPlan.model_validate_json(raw)
    validate_creative_strategy_plan(plan, context)
    return plan
