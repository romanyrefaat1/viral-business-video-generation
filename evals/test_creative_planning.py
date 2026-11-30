"""Focused tests for the recipe-first creative planning stage.

Run in the backend repository with:
    python -m pytest evals/test_creative_planning.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.ai.creative_planning import (
    CreativeStrategyPlan,
    build_recipe_execution_contract,
    canonicalize_blueprint_references,
    validate_blueprint_against_strategy,
    validate_creative_strategy_plan,
)


INVARIANTS = ["visible abundance", "plausible redefinition", "twist shorter than proof"]


def make_context(prompt="Make a funny video about having too many hoodies."):
    primary = SimpleNamespace(
        rank=1,
        format_id="fmt-01",
        recipe_id="FR01",
        format_name="Redefinition Skit",
        selector_fit_reason="Wardrobe complaint maps to contradiction/redefinition.",
        source_post_ids=["P01"],
        recipe_blueprint={
            "invariants": INVARIANTS,
            "replaceable_variables": ["relationship", "claim", "redefinition"],
            "failure_conditions": ["explained twist"],
            "narrative_skeleton": ["claim", "proof", "redefinition", "button"],
        },
        creative_summary={"core_principle": "Visible abundance contradicts a scarcity claim.", "essential_elements": INVARIANTS},
        product_fit={"categories": ["hoodies"], "do_not_force_product": True},
        production_profile={"shot_count": 5},
        rights_and_constraints={"reuse_original_footage": False, "reuse_original_audio": False},
        evidence_limitations=[],
    )
    supporting = SimpleNamespace(
        rank=2,
        format_id="fmt-02",
        recipe_id="FR10",
        format_name="Collection Montage",
        selector_fit_reason="Could support a product reveal.",
        source_post_ids=["P12"],
        recipe_blueprint={"invariants": ["constant framing", "8-12 distinct garments"]},
        creative_summary={"essential_elements": ["constant framing"]},
        product_fit={}, production_profile={}, rights_and_constraints={}, evidence_limitations=[],
    )
    return SimpleNamespace(
        user_prompt=prompt,
        business_profile=SimpleNamespace(model_dump=lambda: {"brand_name": "Test Brand", "audience": {"description": "Young adults in Egypt"}}),
        taxonomy_contract={"operating_rules": {"originality": "preserve mechanism"}},
        selected_format_contexts=[primary, supporting],
    )


def make_plan(**overrides):
    data = {
        "primary_format_id": "fmt-01",
        "primary_recipe_id": "FR01",
        "audience_moment": "A student says they have no hoodie while their chair is covered in hoodies.",
        "concept_premise": "A student rejects every clean hoodie because none is the one they planned to wear.",
        "central_mechanism": "Visible abundance makes the complaint self-contradictory; the final redefinition reveals the real desire.",
        "beat_map": [
            {"beat": "claim", "function": "Establish the contradiction", "execution": "Student says there is nothing to wear."},
            {"beat": "proof", "function": "Make abundance unmistakable", "execution": "Camera reveals several hoodies on a chair."},
            {"beat": "redefinition", "function": "Deliver the twist", "execution": "Student says they meant the one still in the laundry."},
        ],
        "invariant_coverage": [
            {"invariant": "visible abundance", "preserved_by": "The chair is visibly covered in hoodies."},
            {"invariant": "plausible redefinition", "preserved_by": "The missing hoodie is a specific intended outfit, not an arbitrary excuse."},
            {"invariant": "twist shorter than proof", "preserved_by": "The final redefinition is one short line after the visual proof."},
        ],
        "product_connection": "Use one actual stocked hoodie among the visible options; do not claim the entire pile is a specific SKU.",
        "changed_axes": ["situation", "characters_or_relationship", "comedic_set_piece"],
        "language_register": "Natural Egyptian Arabic captions/dialogue for an Egyptian university-age audience.",
        "structure_mode": "multi_shot_meme",
        "planned_scene_count": 3,
        "planned_duration_seconds": 9,
    }
    data.update(overrides)
    return CreativeStrategyPlan.model_validate(data)


def test_contract_exposes_invariants_replaceables_and_invalidators():
    contract = build_recipe_execution_contract(make_context())
    primary = contract["selected_formats"][0]
    assert primary["priority"] == "PRIMARY"
    assert primary["required_invariants"] == INVARIANTS
    assert primary["replaceable_variables"] == ["relationship", "claim", "redefinition"]
    assert primary["invalidating_changes"] == ["explained twist"]
    assert contract["selected_formats"][1]["priority"] == "OPTIONAL_SUPPORT_ONLY"


def test_valid_plan_covers_all_invariants_and_uses_primary_recipe():
    validate_creative_strategy_plan(make_plan(), make_context())


def test_rejects_wrong_primary_recipe():
    with pytest.raises(ValueError, match="primary selected format/recipe"):
        validate_creative_strategy_plan(make_plan(primary_recipe_id="FR04"), make_context())


def test_rejects_missing_invariant_mapping():
    plan = make_plan(invariant_coverage=make_plan().invariant_coverage[:-1])
    with pytest.raises(ValueError, match="missing invariant mappings"):
        validate_creative_strategy_plan(plan, make_context())


def test_rejects_invented_invariant_mapping():
    mappings = list(make_plan().invariant_coverage)
    mappings[-1] = {"invariant": "a cinematic transition", "preserved_by": "A zoom"}
    plan = make_plan(invariant_coverage=mappings)
    with pytest.raises(ValueError, match="non-canonical invariant mappings"):
        validate_creative_strategy_plan(plan, make_context())


def test_rejects_unretrieved_supporting_format():
    plan = make_plan(supporting_format_id="fmt-unknown", supporting_role="logo reveal")
    with pytest.raises(ValueError, match="unranked/unretrieved"):
        validate_creative_strategy_plan(plan, make_context())


def test_supporting_format_requires_subordinate_role():
    plan = make_plan(supporting_format_id="fmt-02", supporting_role=None)
    with pytest.raises(ValueError, match="explicit subordinate role"):
        validate_creative_strategy_plan(plan, make_context())


def test_one_shot_prompt_requires_exactly_one_planned_scene():
    context = make_context("Make a funny one shot video about the hoodie.")
    plan = make_plan(structure_mode="single_shot", planned_scene_count=2)
    with pytest.raises(ValueError, match="exactly one scene"):
        validate_creative_strategy_plan(plan, context)


def test_one_shot_prompt_accepts_single_shot_plan():
    context = make_context("عايز فيديو لقطة واحدة عن الهودي")
    plan = make_plan(structure_mode="single_shot", planned_scene_count=1)
    validate_creative_strategy_plan(plan, context)


def test_respects_explicit_duration_limit():
    context = make_context("Make a video under 8 seconds about our hoodie.")
    with pytest.raises(ValueError, match="exceeds the user's stated 8s limit"):
        validate_creative_strategy_plan(make_plan(planned_duration_seconds=9), context)


def test_rejects_less_than_three_distinct_originality_axes():
    plan = make_plan(changed_axes=["situation", "situation", "situation"])
    with pytest.raises(ValueError, match="three distinct creative axes"):
        validate_creative_strategy_plan(plan, make_context())


def make_blueprint_for_plan(plan, *, scene_count=None, structure_mode=None, duration=None,
                            format_ids=None, recipe_ids=None, source_post_ids=None,
                            exact_clip_count=None):
    count = plan.planned_scene_count if scene_count is None else scene_count
    mode = plan.structure_mode if structure_mode is None else structure_mode
    return SimpleNamespace(
        references=SimpleNamespace(
            format_ids=["fmt-01"] if format_ids is None else format_ids,
            recipe_ids=["FR01"] if recipe_ids is None else recipe_ids,
            source_post_ids=["P01"] if source_post_ids is None else source_post_ids,
        ),
        constraints=SimpleNamespace(
            structure_mode=mode,
            exact_clip_count=(1 if mode == "single_shot" else None)
            if exact_clip_count is None else exact_clip_count,
        ),
        video=SimpleNamespace(
            scenes=[object() for _ in range(count)],
            duration_seconds=plan.planned_duration_seconds if duration is None else duration,
        ),
    )


def test_canonicalizes_format_and_recipe_reference_namespaces():
    plan = make_plan()
    blueprint = make_blueprint_for_plan(
        plan, format_ids=["FR01"], recipe_ids=["fmt-01"]
    )

    canonicalize_blueprint_references(blueprint, plan, make_context())

    assert blueprint.references.format_ids == ["fmt-01"]
    assert blueprint.references.recipe_ids == ["FR01"]
    validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_blueprint_must_cite_approved_primary_recipe_and_format():
    plan = make_plan()
    blueprint = make_blueprint_for_plan(plan, recipe_ids=["FR10"])
    with pytest.raises(ValueError, match="Generated blueprint recipe references mismatch"):
        validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_blueprint_cannot_cite_unselected_source_post():
    plan = make_plan()
    blueprint = make_blueprint_for_plan(plan, source_post_ids=["P13"])
    with pytest.raises(ValueError, match="outside the formats used by its strategy"):
        validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_blueprint_scene_count_must_match_strategy_plan():
    plan = make_plan()
    blueprint = make_blueprint_for_plan(plan, scene_count=4)
    with pytest.raises(ValueError, match="(?i)accepted strategy planned"):
        validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_blueprint_structure_mode_must_match_strategy_plan():
    plan = make_plan()
    blueprint = make_blueprint_for_plan(plan, structure_mode="montage")
    with pytest.raises(ValueError, match="does not match the accepted plan"):
        validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_blueprint_duration_must_not_exceed_planned_duration():
    plan = make_plan(planned_duration_seconds=8)
    blueprint = make_blueprint_for_plan(plan, duration=9)
    with pytest.raises(ValueError, match="exceeds accepted strategy duration"):
        validate_blueprint_against_strategy(blueprint, plan, make_context())


def test_single_shot_blueprint_requires_exact_clip_count_one():
    context = make_context("Make a one shot video.")
    plan = make_plan(structure_mode="single_shot", planned_scene_count=1)
    blueprint = make_blueprint_for_plan(plan)
    blueprint.constraints.exact_clip_count = None
    with pytest.raises(ValueError, match="exact_clip_count=1"):
        validate_blueprint_against_strategy(blueprint, plan, context)


def test_recipe_that_requires_one_uncut_take_enforces_single_shot():
    context = make_context()
    context.selected_format_contexts[0].recipe_blueprint["shot_count_guide"] = "One uncut take, under 8 seconds."
    plan = make_plan(structure_mode="multi_shot_meme", planned_scene_count=3)
    with pytest.raises(ValueError, match="selected recipe requires one uncut take"):
        validate_creative_strategy_plan(plan, context)


def test_recipe_single_take_requirement_accepts_one_scene():
    context = make_context()
    context.selected_format_contexts[0].recipe_blueprint["shot_count_guide"] = "One uncut take, under 8 seconds."
    plan = make_plan(structure_mode="single_shot", planned_scene_count=1)
    validate_creative_strategy_plan(plan, context)
