#!/usr/bin/env python3
"""Fix Step 4's format_id vs recipe_id namespace mix-up.

Run from the backend repository root:
    python /path/to/fix_reference_namespaces.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path.cwd()
PLANNING = ROOT / "src/ai/creative_planning.py"
DIRECTOR = ROOT / "src/ai/creative_director.py"
TESTS = ROOT / "evals/test_creative_planning.py"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    if new in source:
        return source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one insertion point, found {count}; no files were changed")
    return source.replace(old, new, 1)


def backup(path: Path) -> None:
    backup_path = path.with_name(path.name + ".before-reference-namespace-fix.bak")
    if not backup_path.exists():
        backup_path.write_bytes(path.read_bytes())


def main() -> None:
    for path in (PLANNING, DIRECTOR, TESTS):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    planning = PLANNING.read_text(encoding="utf-8")
    director = DIRECTOR.read_text(encoding="utf-8")
    tests = TESTS.read_text(encoding="utf-8")

    helper = '''\n\ndef canonicalize_blueprint_references(blueprint: Any, plan: CreativeStrategyPlan, context: Any) -> None:\n    """Set format/recipe provenance from the accepted strategy, not model guesses.\n\n    Layer 3 format IDs and FRxx recipe IDs are separate namespaces. These\n    references are deterministic metadata because the accepted strategy has\n    already selected the exact format/recipe pair(s).\n    """\n    selected = _selected_contexts(context)\n    selected_by_id = {getattr(item, "format_id", None): item for item in selected}\n\n    expected_format_ids = {plan.primary_format_id}\n    if plan.supporting_format_id:\n        expected_format_ids.add(plan.supporting_format_id)\n\n    missing = expected_format_ids - set(selected_by_id)\n    if missing:\n        raise ValueError(\n            "Accepted strategy references formats not in selected context: "\n            f"{sorted(missing)!r}."\n        )\n\n    expected_recipe_ids = {\n        getattr(selected_by_id[format_id], "recipe_id", None)\n        for format_id in expected_format_ids\n    }\n    expected_recipe_ids.discard(None)\n    if len(expected_recipe_ids) != len(expected_format_ids):\n        raise ValueError("Every accepted format must map to a verified recipe_id.")\n\n    # These fields are provenance, not creative prose. Derive them from the\n    # validated strategy so the model cannot swap FRxx IDs into format_ids.\n    blueprint.references.format_ids = sorted(expected_format_ids)\n    blueprint.references.recipe_ids = sorted(expected_recipe_ids)\n'''
    planning = replace_once(
        planning,
        "\ndef _plan_system_prompt() -> str:\n",
        helper + "\n\ndef _plan_system_prompt() -> str:\n",
        "reference canonicalizer helper",
    )

    director = replace_once(
        director,
        "    build_recipe_execution_contract,\n",
        "    build_recipe_execution_contract,\n    canonicalize_blueprint_references,\n",
        "canonicalizer import",
    )
    director = replace_once(
        director,
        "    blueprint = VideoBlueprint.model_validate_json(raw_content)\n\n    # Keep the validated planner output authoritative",
        "    blueprint = VideoBlueprint.model_validate_json(raw_content)\n\n"
        "    # References are deterministic provenance from the accepted strategy.\n"
        "    canonicalize_blueprint_references(blueprint, strategy_plan, context)\n\n"
        "    # Keep the validated planner output authoritative",
        "canonicalize references before strategy validation",
    )
    director = replace_once(
        director,
        "10. The blueprint's `creative_strategy` field must equal the accepted plan supplied in the payload.",
        "10. The blueprint's `creative_strategy` field must equal the accepted plan supplied in the payload.\n"
        "11. REFERENCE FIELD NAMESPACES: `references.format_ids` must contain only exact Layer 3 `format_id` slugs; `references.recipe_ids` must contain only the matching recipe IDs such as `FR07`. Never put an `FRxx` value in `format_ids`.",
        "director prompt reference namespace rule",
    )

    tests = replace_once(
        tests,
        "    build_recipe_execution_contract,\n",
        "    build_recipe_execution_contract,\n    canonicalize_blueprint_references,\n",
        "test import",
    )
    new_test = '''def test_canonicalizes_format_and_recipe_reference_namespaces():\n    plan = make_plan()\n    blueprint = make_blueprint_for_plan(\n        plan, format_ids=["FR01"], recipe_ids=["fmt-01"]\n    )\n\n    canonicalize_blueprint_references(blueprint, plan, make_context())\n\n    assert blueprint.references.format_ids == ["fmt-01"]\n    assert blueprint.references.recipe_ids == ["FR01"]\n    validate_blueprint_against_strategy(blueprint, plan, make_context())\n\n\n'''
    tests = replace_once(
        tests,
        "def test_blueprint_must_cite_approved_primary_recipe_and_format():\n",
        new_test + "def test_blueprint_must_cite_approved_primary_recipe_and_format():\n",
        "namespace regression test",
    )

    # All anchors were checked in memory. Back up first, then write.
    for path in (PLANNING, DIRECTOR, TESTS):
        backup(path)
    PLANNING.write_text(planning, encoding="utf-8")
    DIRECTOR.write_text(director, encoding="utf-8")
    TESTS.write_text(tests, encoding="utf-8")

    print("Applied format_id/recipe_id namespace fix.")
    print("Backups: *.before-reference-namespace-fix.bak")
    print("Next: python -m pytest evals/test_creative_planning.py -q")


if __name__ == "__main__":
    main()
