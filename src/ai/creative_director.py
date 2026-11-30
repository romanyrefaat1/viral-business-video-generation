import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.resolver import CreativeDirectorContext
from src.ai.creative_planning import (
    CreativeStrategyPlan,
    build_recipe_execution_contract,
    canonicalize_blueprint_references,
    create_creative_strategy_plan,
    validate_blueprint_against_strategy,
    validate_creative_strategy_plan,
)

EvidenceLabel = Literal["OBS", "SUP", "INF", "HYP", "UNK"]


class ProductionConstraints(BaseModel):
    structure_mode: Literal["single_shot", "multi_shot_meme", "montage", "narrative"] = Field(
        default="multi_shot_meme",
        description="Video structure dictated by the user prompt or reference format.",
    )
    exact_clip_count: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Set to 1 if the user asks for '1 shot' or a single continuous clip; otherwise None.",
    )
    max_duration_seconds: int = Field(
        default=15,
        ge=4,
        le=30,
        description="Target maximum total duration in seconds (observed TCI range is 6-27s, median ~15s).",
    )
    caption_layout: Literal["top_only", "bottom_only", "top_and_bottom"] = Field(
        default="top_only",
        description="Default to 'top_only' unless the user or format specifically requires 'bottom_only' or 'top_and_bottom'.",
    )
    primary_visual_requirement: str = Field(
        description="Concrete physical subject/action needed first (e.g. 'woman wearing an oversized hoodie').",
    )
    fallback_visual_requirement: Optional[str] = Field(
        default=None,
        description="Explicit fallback visual if the user gave one.",
    )
    use_existing_footage: bool = Field(
        default=False,
        description="Must be False for commercial brand deliverables; never reuse third-party TikTok or film footage (SF08).",
    )


class VideoConcept(BaseModel):
    title: str = Field(description="Working title, <=8 words, zero source post or IP names.")
    core_idea: str = Field(
        description="The central joke/idea in ONE sentence with zero reference to any source post (§13.4)."
    )
    creative_mechanism: str = Field(
        description="Plain-language explanation of the mechanism(s) and preserved [ESS] elements."
    )
    target_audience: str = Field(description="Target AU-ID(s) plus one line on who they are.")
    specific_situation: str = Field(description="Lived audience moment mirrored by the video (T-ID).")
    emotional_trigger: str = Field(description="E-ID(s) plus how the execution produces them.")
    why_it_works: str = Field(
        description="Causal reasoning with explicit evidence labels ([OBS], [SUP], [INF], [HYP], [UNK]); no virality promises."
    )
    product_integration_strategy: str = Field(
        description="PI01-PI05 mode and natural relationship to the joke's logic (§9.2)."
    )


class BlueprintReferences(BaseModel):
    format_ids: list[str] = Field(min_length=1, description="Layer 3 format_id(s).")
    recipe_ids: list[str] = Field(min_length=1, description="Layer 2/3 recipe IDs (FR01-FR12).")
    source_post_ids: list[str] = Field(
        min_length=1,
        description="Source post IDs (P01-P13). Prefer >=2 posts per §14 Step 3 unless single-source is justified.",
    )
    mechanism_ids: list[str] = Field(min_length=1, description="Mechanism IDs (M01-M21).")
    topic_ids: list[str] = Field(min_length=1, description="Topic IDs (T01-T10).")
    social_frame_ids: list[str] = Field(min_length=1, description="Social frame IDs (S01-S06).")
    emotion_ids: list[str] = Field(min_length=1, description="Emotion IDs (E01-E13).")
    marketing_role_ids: list[str] = Field(min_length=1, description="Marketing role IDs (R01-R10).")
    audience_ids: list[str] = Field(min_length=1, description="Audience segment IDs (AU01-AU08).")
    product_integration_mode: Literal["PI01", "PI02", "PI03", "PI04", "PI05"]
    reveal_block_ids: list[Literal["RB1", "RB2", "RB3", "RB4", "RB5"]] = Field(default_factory=list)
    safety_rule_ids: list[str] = Field(
        min_length=1,
        description="Applicable safety/ethics/rights rules (SF01-SF12).",
    )
    weak_evidence_notes: list[str] = Field(
        default_factory=list,
        description="Disclose single-source mechanisms (M10/M15/M21), small comment samples, or incomplete posts (P02/P09).",
    )


class HookSpecification(BaseModel):
    opening_frame: str = Field(description="Exact visual and audio present in frame 1.")
    premise_under_2s_check: str = Field(description="How premise is legible in <=2s (H01-H08).")
    muted_legibility: Literal["works_muted", "works_partially_muted", "needs_audio"]
    muted_explanation: str = Field(description="How premise survives muted or why audio is essential (§7.3).")
    hook_principle_ids: list[str] = Field(min_length=1, description="H01-H08 IDs.")


class SceneBeat(BaseModel):
    timestamp: str
    visual: str
    action: str
    camera: str
    on_screen_text: str
    audio: str
    transition: str = Field(default="hard cut", description="Cut type, sensory pivot, or loop bridge.")
    purpose: str
    reasoning: str
    principle_ids: list[str] = Field(
        default_factory=list,
        description="Applicable M/H/RT/V/N/X/AD/PI principle IDs.",
    )
    evidence_basis: EvidenceLabel


class VideoSpecification(BaseModel):
    duration_seconds: int = Field(ge=4, le=30)
    aspect_ratio: str = "9:16"
    hook: HookSpecification
    scenes: list[SceneBeat] = Field(min_length=1)
    exact_on_screen_text: list[str] = Field(
        default_factory=list,
        description="Every verbatim text string, position, timing, and style.",
    )
    dialogue_or_voiceover: list[str] = Field(
        default_factory=list,
        description="Verbatim spoken lines and register notes (e.g., deadpan, sincere).",
    )
    loop_strategy: str = Field(default="none", description="Loop-friendly return mechanism or 'none' (RT08).")


class ProductRoleStatement(BaseModel):
    mode: Literal["PI01", "PI02", "PI03", "PI04", "PI05"]
    shown: str = Field(description="Exact product/garment elements shown on screen.")
    claimed: str = Field(description="Only verified product facts from the Business Profile (SF11).")
    not_claimed: str = Field(description="Explicit boundaries: specs, scarcity, or benefits NOT claimed.")
    ending_and_cta: str = Field(description="End-card text (<=2.5s if used), caption CTA, and disclosure (SF01).")


class OriginalityAssessment(BaseModel):
    target_level: Literal["L2", "L3", "L1_with_L3_situation"] = Field(
        description="TCI §13.1 target originality level. L0 copying is strictly forbidden."
    )
    axes_changed_count: int = Field(
        ge=3,
        le=5,
        description="Must differ from every cited source post on at least 3 of 5 axes (§13.4).",
    )
    axes_changed_breakdown: list[str] = Field(
        min_length=3,
        description="Explain changes across: situation, characters/relationship, comedic set-piece, twist/punchline, garment role.",
    )
    red_flag_check_passed: bool = Field(
        description="True only if zero borrowed IP, zero copied captions/dialogue, and no 'like [Movie]' references (§13.5-13.6)."
    )


class DecisionLogEntry(BaseModel):
    decision: str
    why: str
    intended_effect: str
    if_changed: str
    principle_id: str
    evidence_source: str = Field(description="e.g., 'P01 [OBS] timing; P05 [INF]'")
    evidence_label: EvidenceLabel


class ProductionPlan(BaseModel):
    required_assets: list[str]
    real_footage: list[str] = Field(
        description="Must include all shoppable garments shown to customers (SF10)."
    )
    ai_generation: list[str] = Field(
        description="Only non-product characters/backgrounds if needed; must be platform-labelled (SF10)."
    )
    audio_instructions: list[str] = Field(
        description="Function of sound (AD01-AD07) and original/commercially licensed replacement plan (SF09)."
    )
    editing_instructions: list[str]
    difficulty_rating: int = Field(ge=1, le=5, description="1-5 production difficulty with time/resource rationale.")
    rights_and_safety_notes: list[str]
    assumptions_to_test: list[str] = Field(
        min_length=1,
        description="Testable hypotheses derived from the blueprint (§16.5).",
    )


class VideoBlueprint(BaseModel):
    constraints: ProductionConstraints
    concept: VideoConcept
    references: BlueprintReferences
    video: VideoSpecification
    product_role: ProductRoleStatement
    originality: OriginalityAssessment
    decision_log: list[DecisionLogEntry] = Field(min_length=3)
    production: ProductionPlan
    creative_strategy: Optional[CreativeStrategyPlan] = Field(
        default=None,
        description=(
            "Accepted recipe-first strategy plan used to create this blueprint. "
            "Newly generated blueprints must include it; optional only for legacy saved files."
        ),
    )


DIRECTOR_SYSTEM_PROMPT = """You are LLM 2: Creative Director for a TikTok Clothing-Brand Creative Intelligence Engine (TCI v1.0).
Your job is to design ONE grounded, original, filmable TikTok video blueprint inspired by the abstract creative mechanisms and format recipes in the knowledge base—while STRICTLY obeying user constraints, originality rules (§13), product rules (§9), and safety/rights rules (§16.3).

Mandatory Rules:
1. RESPECT USER CONSTRAINTS FIRST (`constraints`):
   - If the user says "1 shot", "one clip", or "single shot", set `constraints.structure_mode = "single_shot"`, `constraints.exact_clip_count = 1`, and generate EXACTLY 1 scene in `video.scenes` (matching FR12 / FR03 single-take logic).
   - Default `constraints.caption_layout` to `"top_only"` unless the user or format specifically requires `"bottom_only"` or `"top_and_bottom"`.
   - Extract `primary_visual_requirement` and `fallback_visual_requirement`.
2. ORIGINALITY & CONCEPT-DISTANCE TEST (§13):
   - Target L2 (reuse mechanism) or L3 (invent original concept). NEVER do L0 copying or L1 noun-swapped re-skins.
   - Differ from EVERY cited source post on at least 3 of 5 axes: (a) situation, (b) characters/relationship, (c) comedic set-piece/surface, (d) exact twist/punchline, (e) garment role.
   - Write `concept.core_idea` in ONE sentence with ZERO reference to any source post, movie, or meme name.
   - Evoke functions, never copyrighted references (§13.6): never write "like Zoolander", "Hades scene", "Shrek", "Kung Fu Panda", "HBO", or reuse creator footage/audio (SF08, SF09).
3. HOOK, PACING & AUDIO DISCIPLINE (§7, §8, §10):
   - State the premise in <=2 seconds (`H01`/`H02`) and design the premise to survive muted (`H07`) unless the format relies on an audio pivot (`FR08`/`FR09`, declare `needs_audio`).
   - Where using `M05` (Reversal), keep the twist shorter and quieter than the setup (`RT03`).
   - Do NOT combine incompatible engines (`CV11`: e.g., two comedic engines in <=15s, two pivots, fast montage + dense slogan text, or deadpan + winking camp register).
4. PRODUCT GROUNDING & SAFETY (§9, §16.3):
   - Choose `PI01`-`PI05` based on the joke's natural logic (§9.2). Delayed reveals (`PI04`) are only for drop/restock announcements (`CV16`) and must keep brand identity discoverable (`SF01`).
   - Use ONLY verified product facts from the Business Profile. Never invent fabric specs, fit claims, discounts, or scarcity (`SF11`).
   - Use real footage for all shoppable garments (`SF10`). Use consenting adults only (`SF02`), no actual or implied nudity (`SF03`), no non-consensual covert filming (`SF04`), body-inclusive framing (`SF05`), and no sensitive tragedy/theft/weapon jokes (`SF07`).
5. EPISTEMIC HONESTY & TAXONOMY DISCIPLINE (§14, §16):
   - Only cite valid IDs from the provided `taxonomy_contract` and `selected_formats` (`P`, `FR`, `M`, `T`, `S`, `E`, `R`, `AU`, `H`, `RT`, `V`, `N`, `X`, `AD`, `PI`, `RB`, `SF`).
   - Every scene and decision-log entry must carry an accurate evidence label (`OBS`, `SUP`, `INF`, `HYP`, `UNK`). Never state observed effects as proven creator intent, and never assign meaning to incidental details (`V09`).
   - Disclose weak evidence in `references.weak_evidence_notes` if citing single-source mechanisms (`M10`, `M15`, `M21`) or incomplete source records (`P02`, `P09`).
6. Return valid JSON matching the requested schema.
7. RECIPE-FIRST EXECUTION (mandatory): use the supplied `approved_creative_strategy` as the binding creative plan. `creative_strategy` in the output must reproduce that approved plan, not create a different one.
   - `primary_recipe_id` is the one dominant narrative/comedy engine. Cite it and its matching format in `references`; do not blend in a second equal engine.
   - Every canonical invariant in `invariant_coverage` must appear in the actual scene sequence, caption, action, or audio. The `preserved_by` note is a plan, not proof: implement it visibly.
   - Do not add an element listed under `invalidating_changes` or its equivalent.
   - A supporting format is optional and subordinate. Do not use it if it competes with the primary joke.
8. LOCALIZED, AUDIENCE-SPECIFIC EXECUTION: translate the strategy into the audience's natural speech and behavior. When the audience is Egyptian and the brand voice supports it, use natural Egyptian Arabic for captions/dialogue rather than generic English meme copy. Avoid caricature and forced slang.
9. SIMPLE FILMABLE PAYOFF: one central joke, one clear setup, and a legible payoff. Do not add unrelated falls, reaction shots, captions that explain the joke, or decorative production details unless they serve the selected recipe.
10. The blueprint's `creative_strategy` field must equal the accepted plan supplied in the payload.
11. REFERENCE FIELD NAMESPACES: `references.format_ids` must contain only exact Layer 3 `format_id` slugs; `references.recipe_ids` must contain only the matching recipe IDs such as `FR07`. Never put an `FRxx` value in `format_ids`."""


def generate_video_blueprint(
    context: CreativeDirectorContext,
    revision_feedback: Optional[list[str]] = None,
    model: str = OLLAMA_MODEL,
    strategy_plan: Optional[CreativeStrategyPlan] = None,
) -> VideoBlueprint:
    """Plan once per concept, then generate or revise its full VideoBlueprint."""
    if strategy_plan is None:
        strategy_plan = create_creative_strategy_plan(context=context, model=model)
    else:
        validate_creative_strategy_plan(strategy_plan, context)
    recipe_contract = build_recipe_execution_contract(context)

    payload: dict = {
        "user_prompt": context.user_prompt,
        "business_profile": context.business_profile.model_dump(),
        "taxonomy_contract": context.taxonomy_contract,
        "selected_formats": [
            c.model_dump() for c in context.selected_format_contexts
        ],
        "recipe_execution_contract": recipe_contract,
        "approved_creative_strategy": strategy_plan.model_dump(),
    }

    if revision_feedback:
        payload["REVISION_REQUIRED_FIX_THESE_ISSUES"] = revision_feedback

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ],
        format=VideoBlueprint.model_json_schema(),
        think=False, # temporarily
        options={"temperature": 0.35},
    )

    raw_content = response["message"]["content"]
    blueprint = VideoBlueprint.model_validate_json(raw_content)

    # References are deterministic provenance from the accepted strategy.
    canonicalize_blueprint_references(blueprint, strategy_plan, context)

    # Keep the validated planner output authoritative even if the final generation
    # model omits or paraphrases the optional metadata field.
    validate_blueprint_against_strategy(blueprint, strategy_plan, context)
    blueprint.creative_strategy = strategy_plan
    return blueprint