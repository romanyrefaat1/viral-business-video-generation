#!/usr/bin/env python3
"""Apply the Step 4 recipe-first creative-generation patch to the backend repo."""
from __future__ import annotations

import shutil
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = PATCH_DIR.parent


def replace_once(source: str, old: str, new: str, label: str) -> tuple[str, str]:
    if new in source:
        return source, f"Already applied: {label}"
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Cannot apply {label}: expected exactly one anchor, found {count}. "
            "Your source may have changed; inspect it rather than forcing the patch."
        )
    return source.replace(old, new, 1), f"Applied: {label}"


def main() -> None:
    creative_path = REPO_ROOT / "src" / "ai" / "creative_director.py"
    eval_path = REPO_ROOT / "evals" / "run_eval.py"
    pipeline_path = REPO_ROOT / "src" / "pipeline.py"
    planning_source = PATCH_DIR / "src" / "ai" / "creative_planning.py"
    planning_target = REPO_ROOT / "src" / "ai" / "creative_planning.py"

    for required in (creative_path, eval_path, pipeline_path, planning_source):
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")

    # Transform all existing files in memory first. A stale source file causes
    # a clean failure before any repository file is written.
    creative = creative_path.read_text(encoding="utf-8")
    eval_source = eval_path.read_text(encoding="utf-8")
    pipeline_source = pipeline_path.read_text(encoding="utf-8")
    messages: list[str] = []

    creative, message = replace_once(
        creative,
        "from src.knowledge.resolver import CreativeDirectorContext\n",
        "from src.knowledge.resolver import CreativeDirectorContext\n"
        "from src.ai.creative_planning import (\n"
        "    CreativeStrategyPlan,\n"
        "    build_recipe_execution_contract,\n"
        "    create_creative_strategy_plan,\n"
        "    validate_blueprint_against_strategy,\n"
        "    validate_creative_strategy_plan,\n"
        ")\n",
        "creative-planning imports",
    )
    messages.append(message)

    creative, message = replace_once(
        creative,
        "    production: ProductionPlan\n\n\nDIRECTOR_SYSTEM_PROMPT",
        "    production: ProductionPlan\n"
        "    creative_strategy: Optional[CreativeStrategyPlan] = Field(\n"
        "        default=None,\n"
        "        description=(\n"
        '            "Accepted recipe-first strategy plan used to create this blueprint. "\n'
        '            "Newly generated blueprints must include it; optional only for legacy saved files."\n'
        "        ),\n"
        "    )\n\n\nDIRECTOR_SYSTEM_PROMPT",
        "backward-compatible creative_strategy blueprint field",
    )
    messages.append(message)

    creative, message = replace_once(
        creative,
        '6. Return valid JSON matching the requested schema."""',
        '6. Return valid JSON matching the requested schema.\n'
        '7. RECIPE-FIRST EXECUTION (mandatory): use the supplied `approved_creative_strategy` as the binding creative plan. `creative_strategy` in the output must reproduce that approved plan, not create a different one.\n'
        '   - `primary_recipe_id` is the one dominant narrative/comedy engine. Cite it and its matching format in `references`; do not blend in a second equal engine.\n'
        '   - Every canonical invariant in `invariant_coverage` must appear in the actual scene sequence, caption, action, or audio. The `preserved_by` note is a plan, not proof: implement it visibly.\n'
        '   - Do not add an element listed under `invalidating_changes` or its equivalent.\n'
        '   - A supporting format is optional and subordinate. Do not use it if it competes with the primary joke.\n'
        '8. LOCALIZED, AUDIENCE-SPECIFIC EXECUTION: translate the strategy into the audience\'s natural speech and behavior. When the audience is Egyptian and the brand voice supports it, use natural Egyptian Arabic for captions/dialogue rather than generic English meme copy. Avoid caricature and forced slang.\n'
        '9. SIMPLE FILMABLE PAYOFF: one central joke, one clear setup, and a legible payoff. Do not add unrelated falls, reaction shots, captions that explain the joke, or decorative production details unless they serve the selected recipe.\n'
        '10. The blueprint\'s `creative_strategy` field must equal the accepted plan supplied in the payload."""',
        "recipe-first and audience-specific director instructions",
    )
    messages.append(message)

    creative, message = replace_once(
        creative,
        'def generate_video_blueprint(\n'
        '    context: CreativeDirectorContext,\n'
        '    revision_feedback: Optional[list[str]] = None,\n'
        '    model: str = OLLAMA_MODEL,\n'
        ') -> VideoBlueprint:\n'
        '    """Generate a TCI-compliant VideoBlueprint."""\n'
        '    payload: dict = {',
        'def generate_video_blueprint(\n'
        '    context: CreativeDirectorContext,\n'
        '    revision_feedback: Optional[list[str]] = None,\n'
        '    model: str = OLLAMA_MODEL,\n'
        '    strategy_plan: Optional[CreativeStrategyPlan] = None,\n'
        ') -> VideoBlueprint:\n'
        '    """Plan once per concept, then generate or revise its full VideoBlueprint."""\n'
        '    if strategy_plan is None:\n'
        '        strategy_plan = create_creative_strategy_plan(context=context, model=model)\n'
        '    else:\n'
        '        validate_creative_strategy_plan(strategy_plan, context)\n'
        '    recipe_contract = build_recipe_execution_contract(context)\n\n'
        '    payload: dict = {',
        "strategy-first generation call with revision-plan reuse",
    )
    messages.append(message)

    creative, message = replace_once(
        creative,
        '            c.model_dump() for c in context.selected_format_contexts\n'
        '        ],\n'
        '    }',
        '            c.model_dump() for c in context.selected_format_contexts\n'
        '        ],\n'
        '        "recipe_execution_contract": recipe_contract,\n'
        '        "approved_creative_strategy": strategy_plan.model_dump(),\n'
        '    }',
        "approved strategy and canonical recipe contract in generation payload",
    )
    messages.append(message)

    creative, message = replace_once(
        creative,
        '    raw_content = response["message"]["content"]\n'
        '    return VideoBlueprint.model_validate_json(raw_content)',
        '    raw_content = response["message"]["content"]\n'
        '    blueprint = VideoBlueprint.model_validate_json(raw_content)\n\n'
        '    # Keep the validated planner output authoritative even if the final generation\n'
        '    # model omits or paraphrases the optional metadata field.\n'
        '    validate_blueprint_against_strategy(blueprint, strategy_plan, context)\n'
        '    blueprint.creative_strategy = strategy_plan\n'
        '    return blueprint',
        "attach and verify the accepted strategy against the generated blueprint",
    )
    messages.append(message)

    eval_source, message = replace_once(
        eval_source,
        '        "recipe_ids": blueprint.references.recipe_ids,\n',
        '        "recipe_ids": blueprint.references.recipe_ids,\n'
        '        "creative_strategy": (\n'
        '            blueprint.creative_strategy.model_dump()\n'
        '            if getattr(blueprint, "creative_strategy", None) is not None\n'
        '            else None\n'
        '        ),\n',
        "persist creative strategy in evaluation results",
    )
    messages.append(message)

    pipeline_source, message = replace_once(
        pipeline_source,
        "    feedback: list[str] | None = None\n"
        "    blueprint: VideoBlueprint | None = None\n"
        "    audit: CreativeAuditResult | None = None\n\n"
        "    for attempt in range(1, max_revisions + 2):\n"
        "        blueprint = generate_video_blueprint(\n"
        "            context=director_context,\n"
        "            revision_feedback=feedback,\n"
        "        )",
        "    feedback: list[str] | None = None\n"
        "    blueprint: VideoBlueprint | None = None\n"
        "    audit: CreativeAuditResult | None = None\n"
        "    strategy_plan = None  # plan once; keep it fixed across validator revisions\n\n"
        "    for attempt in range(1, max_revisions + 2):\n"
        "        blueprint = generate_video_blueprint(\n"
        "            context=director_context,\n"
        "            revision_feedback=feedback,\n"
        "            strategy_plan=strategy_plan,\n"
        "        )\n"
        "        strategy_plan = blueprint.creative_strategy",
        "reuse one accepted strategy throughout the validator revision loop",
    )
    messages.append(message)

    if planning_target.exists() and planning_target.read_bytes() != planning_source.read_bytes():
        raise RuntimeError(
            "src/ai/creative_planning.py already exists with different content. "
            "Compare it manually; the installer will not overwrite it."
        )

    # All anchors are valid. Only now write changes.
    if not planning_target.exists():
        shutil.copy2(planning_source, planning_target)
        messages.insert(0, "Added: src/ai/creative_planning.py")
    else:
        messages.insert(0, "Already present: src/ai/creative_planning.py")
    creative_path.write_text(creative, encoding="utf-8")
    eval_path.write_text(eval_source, encoding="utf-8")
    pipeline_path.write_text(pipeline_source, encoding="utf-8")

    print("\n".join(messages))
    print("\nStep 4 patch applied. Run the tests listed in README.md.")


if __name__ == "__main__":
    main()
