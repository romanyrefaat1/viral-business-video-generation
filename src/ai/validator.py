import json
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.loader import KnowledgeLoader
from src.models.business import BusinessProfile
from src.ai.creative_director import VideoBlueprint


class CreativeAuditResult(BaseModel):
    passed: bool
    originality_ok: bool
    brand_consistency_ok: bool
    product_facts_verified_ok: bool
    narrative_complete_ok: bool
    production_feasible_ok: bool
    rights_and_safety_ok: bool
    evidence_honesty_ok: bool
    issues: list[str] = Field(default_factory=list)


VALIDATOR_SYSTEM_PROMPT = """You are Phase 6: Creative Validator for a TikTok Clothing-Brand Creative Intelligence Engine (TCI v1.0).
Audit the generated VideoBlueprint against the Business Profile and TCI §13 (Originality), §9 (Product Integration), and §16.3-16.4 (Safety, Rights & Checklist).

Check strictly for:
1. Originality (§13.4 Concept-Distance Test):
  - Target level is L2 or L3 (never L0 copying or L1 noun-swapped re-skins).
  - Differs from every cited source post on at least 3 of 5 axes (situation, characters/relationship, comedic set-piece, exact twist/punchline, garment role).
  - `concept.core_idea` is a single sentence that makes sense WITHOUT referencing any source post.
  - Zero borrowed IP characters, scenes, third-party logos, or creator captions/footage (`SF08`).
2. Brand consistency & Tone:
  - Matches brand personality, audience (`AU`), and social frame; stays affectionate rather than shaming or mocking (`SF05`, `SF06`, `SF12`).
3. Product verification (§9.2 & `SF11`):
  - Every product claim in `product_role.claimed` and `video.scenes` is strictly grounded in the Business Profile's verified facts (no invented fabrics, fit specs, discounts, or scarcity).
  - Shoppable garments use real footage rather than AI generation (`SF10`).
4. Narrative & Retention coherence (§7, §10 CV11):
  - Hook establishes premise in <=2s; muted legibility matches actual reliance on dialogue/audio pivots.
  - Setup -> progression -> payoff is coherent; for `M05` (Reversal), the twist is shorter/quieter than the setup.
  - No forbidden CV11 combinations (e.g., two equal comedic engines in <=15s, deadpan + winking camp register).
5. Production feasibility:
  - Assets, cast, location, and difficulty match a creator's realistic resources.
6. Rights & Safety (`SF01`-`SF12`):
  - Adult consenting performers only (`SF02`), no actual/implied nudity (`SF03`), no non-consensual covert filming (`SF04`), no family-abandonment/theft/weapon jokes (`SF07`), original/cleared audio (`SF09`), and transparent brand discoverability for delayed reveals (`SF01`).
7. Evidence honesty (§16.2):
  - Every claim has an appropriate label (`OBS`, `SUP`, `INF`, `HYP`, `UNK`), observed effects are not stated as proven creator intent, and weak evidence (`M10`, `M15`, `M21`, `P02`, `P09`) is disclosed.

If ANY check fails, set `passed` to false and list clear, actionable fixes in `issues`.
Return valid JSON matching the requested schema."""


def run_deterministic_checks(
    loader: KnowledgeLoader,
    blueprint: VideoBlueprint,
) -> list[str]:
    """Deterministic checks against Layer 3 index codebook, structural constraints, and TCI SF01-SF12 rules."""
    issues: list[str] = []
    index = loader.load_format_index()
    codebook = index.taxonomy_codebook or {}

    valid_format_ids = {f.format_id for f in index.formats}
    valid_post_ids = {pid for f in index.formats for pid in f.source_post_ids}
    valid_recipe_ids = {r.recipe_id for r in index.reusable_format_recipes}
    valid_mechanism_ids = set(codebook.get("mechanisms", {}).keys())
    valid_topic_ids = set(codebook.get("topics", {}).keys())
    valid_frame_ids = set(codebook.get("social_frames", {}).keys())
    valid_emotion_ids = set(codebook.get("emotions", {}).keys())
    valid_role_ids = set(codebook.get("marketing_roles", {}).keys())
    valid_audience_ids = set(codebook.get("audience_segments", {}).keys())
    valid_hook_ids = set(codebook.get("hook_principles", {}).keys())
    valid_safety_ids = set(codebook.get("safety_rules", {}).keys())

    refs = blueprint.references

    # 1. Layer 3 Taxonomy & Reference ID validation
    for fid in refs.format_ids:
        if fid not in valid_format_ids:
            issues.append(f"Invalid format_id in references: '{fid}'")

    for rid in refs.recipe_ids:
        if valid_recipe_ids and rid not in valid_recipe_ids:
            issues.append(f"Invalid recipe_id in references: '{rid}'")

    for pid in refs.source_post_ids:
        if pid not in valid_post_ids:
            issues.append(f"Invalid source_post_id in references: '{pid}'")

    for mid in refs.mechanism_ids:
        if valid_mechanism_ids and mid not in valid_mechanism_ids:
            issues.append(f"Invalid mechanism_id in references: '{mid}'")

    for tid in refs.topic_ids:
        if valid_topic_ids and tid not in valid_topic_ids:
            issues.append(f"Invalid topic_id in references: '{tid}'")

    for sid in refs.social_frame_ids:
        if valid_frame_ids and sid not in valid_frame_ids:
            issues.append(f"Invalid social_frame_id in references: '{sid}'")

    for eid in refs.emotion_ids:
        if valid_emotion_ids and eid not in valid_emotion_ids:
            issues.append(f"Invalid emotion_id in references: '{eid}'")

    for r_id in refs.marketing_role_ids:
        if valid_role_ids and r_id not in valid_role_ids:
            issues.append(f"Invalid marketing_role_id in references: '{r_id}'")

    for aid in refs.audience_ids:
        if valid_audience_ids and aid not in valid_audience_ids:
            issues.append(f"Invalid audience_id in references: '{aid}'")

    for hid in blueprint.video.hook.hook_principle_ids:
        if valid_hook_ids and hid not in valid_hook_ids:
            issues.append(f"Invalid hook_principle_id in video.hook: '{hid}'")

    for sfid in refs.safety_rule_ids:
        if valid_safety_ids and sfid not in valid_safety_ids:
            issues.append(f"Invalid safety_rule_id in references: '{sfid}'")

    # 2. Weak-evidence disclosure check (§14 Step 9 / §16.2)
    mechs_cb = codebook.get("mechanisms", {})
    single_source_used = [
        mid
        for mid in refs.mechanism_ids
        if isinstance(mechs_cb.get(mid), dict) and mechs_cb[mid].get("single_source")
    ]
    incomplete_posts_used = [pid for pid in refs.source_post_ids if pid in {"P02", "P09"}]
    if (single_source_used or incomplete_posts_used) and not refs.weak_evidence_notes:
        issues.append(
            f"Epistemic check: Blueprint cites single-source mechanisms {single_source_used} or "
            f"incomplete records {incomplete_posts_used} without disclosing limits in `references.weak_evidence_notes`."
        )

    # 3. Structural constraint validation
    constraints = blueprint.constraints
    actual_scene_count = len(blueprint.video.scenes)

    if constraints.use_existing_footage:
        issues.append(
            "Rights violation (SF08): `constraints.use_existing_footage` must be False; never reuse third-party clips."
        )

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

    # 4. Originality & Concept-Distance deterministic checks (§13.4)
    if blueprint.originality.axes_changed_count < 3 or not blueprint.originality.red_flag_check_passed:
        issues.append(
            "Originality violation (§13.4): Blueprint must change >=3 of 5 axes from source posts and pass red-flag checks."
        )

    # 5. Reasoning completeness check
    for idx, scene in enumerate(blueprint.video.scenes, start=1):
        if len(scene.reasoning.strip()) < 15:
            issues.append(f"Scene {idx} ({scene.timestamp}) lacks sufficient causal reasoning.")

    # 6. Rights / IP & Safety keyword guardrails on creative output ONLY (exclude `references` metadata)
    creative_output_text = json.dumps(
        {
            "concept": blueprint.concept.model_dump(),
            "video": blueprint.video.model_dump(),
            "production": blueprint.production.model_dump(),
        }
    ).lower()
    banned_phrases = [
        "zoolander",
        "valentino",
        "shrek",
        "hades",
        "hercules",
        "air-herc",
        "kung fu panda",
        "tai lung",
        "sex and the city",
        "ralph lauren",
        "puma",
        "reuse original footage",
        "reuse original audio",
        "my dad just left me",
    ]
    for phrase in banned_phrases:
        if phrase in creative_output_text:
            issues.append(
                f"Rights/Safety risk (SF07/SF08): Creative script mentions restricted IP/unsafe term '{phrase}'. "
                f"Use original/cleared assets and functions (§13.6)."
            )

    return issues


def validate_blueprint(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    blueprint: VideoBlueprint,
    model: str = OLLAMA_MODEL,
) -> CreativeAuditResult:
    """
    Phase 6: Combine deterministic Layer 3 checks + LLM creative/safety review.
    """
    det_issues = run_deterministic_checks(loader, blueprint)
    if det_issues:
        has_orig = any("Originality" in i for i in det_issues)
        has_safety = any("Rights" in i or "SF" in i for i in det_issues)
        has_evidence = any("Epistemic" in i or "Invalid" in i for i in det_issues)
        has_narrative = any("Constraint" in i or "Duration" in i or "Scene" in i for i in det_issues)
        return CreativeAuditResult(
            passed=False,
            originality_ok=not has_orig,
            brand_consistency_ok=True,
            product_facts_verified_ok=True,
            narrative_complete_ok=not has_narrative,
            production_feasible_ok=not has_narrative,
            rights_and_safety_ok=not has_safety,
            evidence_honesty_ok=not has_evidence,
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

    all_ok = (
        result.originality_ok
        and result.brand_consistency_ok
        and result.product_facts_verified_ok
        and result.narrative_complete_ok
        and result.production_feasible_ok
        and result.rights_and_safety_ok
        and result.evidence_honesty_ok
    )
    if not all_ok:
        result.passed = False

    return result