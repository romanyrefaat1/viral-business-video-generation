import json
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import BusinessProfile
from src.ai.creative_director import VideoBlueprint


class CreativeAuditResult(BaseModel):
    passed: bool
    originality_ok: bool
    brand_consistency_ok: bool
    product_facts_verified_ok: bool
    narrative_complete_ok: bool
    production_feasible_ok: bool
    rights_compliant_ok: bool
    issues: list[str] = Field(default_factory=list)


VALIDATOR_SYSTEM_PROMPT = """You are Phase 6: Creative Validator for a TikTok video blueprint generator.
Review the generated VideoBlueprint against the Business Profile and Reference Constraints.

Check strictly for:
1. Originality: Does it adapt the abstract mechanism into a fresh scenario rather than copying the reference video scene-for-scene?
2. Brand consistency: Does it match the brand's personality, tone, and target audience?
3. Product verification: Are all product claims grounded in the Business Profile's verified product features (no invented fabric/tech/fit claims)?
4. Narrative completeness: Do the scenes flow logically from hook to payoff?
5. Production feasibility: Can a creator actually film/produce what is described in `production`?
6. Rights compliance: Does it avoid reusing original TikTok audio, film clips, or copyrighted characters?

If ANY check fails, set `passed` to false and list clear, actionable fixes in `issues`.
Return valid JSON matching the requested schema."""


def run_deterministic_checks(
    loader: KnowledgeLoader,
    blueprint: VideoBlueprint,
) -> list[str]:
    """Fast code-level checks for reference integrity, structural constraints, and IP reuse."""
    issues: list[str] = []
    index = loader.load_format_index()
    valid_format_ids = {f.format_id for f in index.formats}
    valid_post_ids = {pid for f in index.formats for pid in f.source_post_ids}

    # 1. Reference validation
    for fid in blueprint.references.format_ids:
        if fid not in valid_format_ids:
            issues.append(f"Invalid format_id in references: '{fid}'")

    for pid in blueprint.references.source_post_ids:
        if pid not in valid_post_ids:
            issues.append(f"Invalid source_post_id in references: '{pid}'")

    # 2. Structural constraint validation
    constraints = blueprint.constraints
    actual_scene_count = len(blueprint.video.scenes)

    if constraints.structure_mode == "single_shot" and actual_scene_count != 1:
        issues.append(
            f"Constraint violation: structure_mode is 'single_shot' (1 clip), "
            f"but video.scenes has {actual_scene_count} scenes. Collapse into 1 single scene."
        )

    if constraints.exact_clip_count is not None and actual_scene_count != constraints.exact_clip_count:
        issues.append(
            f"Constraint violation: exact_clip_count={constraints.exact_clip_count}, "
            f"but video.scenes has {actual_scene_count} scenes."
        )

    if blueprint.video.duration_seconds > constraints.max_duration_seconds:
        issues.append(
            f"Duration {blueprint.video.duration_seconds}s exceeds max_duration_seconds={constraints.max_duration_seconds}s."
        )

    # 3. Reasoning completeness check
    for idx, scene in enumerate(blueprint.video.scenes, start=1):
        if len(scene.reasoning.strip()) < 15:
            issues.append(f"Scene {idx} ({scene.timestamp}) lacks sufficient reasoning.")

    # 4. Rights / IP keyword guardrails
    full_text = blueprint.model_dump_json().lower()
    banned_phrases = ["zoolander", "valentino", "reuse original footage", "reuse original audio"]
    for phrase in banned_phrases:
        if phrase in full_text:
            issues.append(
                f"Rights risk: Blueprint mentions restricted reference term '{phrase}'. Must use original/cleared assets."
            )

    return issues

def validate_blueprint(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    blueprint: VideoBlueprint,
    model: str = OLLAMA_MODEL,
) -> CreativeAuditResult:
    """
    Phase 6: Combine deterministic checks + qwen3:8b creative review.
    """
    det_issues = run_deterministic_checks(loader, blueprint)
    if det_issues:
        return CreativeAuditResult(
            passed=False,
            originality_ok=False,
            brand_consistency_ok=True,
            product_facts_verified_ok=True,
            narrative_complete_ok=True,
            production_feasible_ok=True,
            rights_compliant_ok=False,
            issues=det_issues,
        )

    audit_payload = {
        "business_profile": profile.model_dump(),
        "generated_blueprint": blueprint.model_dump(),
    }

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(audit_payload, indent=2)},
        ],
        format=CreativeAuditResult.model_json_schema(),
        think=False,
        options={"temperature": 0.1},
    )

    result = CreativeAuditResult.model_validate_json(response["message"]["content"])

    # Enforce consistency: if any boolean check is False, passed must be False
    all_ok = (
        result.originality_ok
        and result.brand_consistency_ok
        and result.product_facts_verified_ok
        and result.narrative_complete_ok
        and result.production_feasible_ok
        and result.rights_compliant_ok
    )
    if not all_ok:
        result.passed = False

    return result