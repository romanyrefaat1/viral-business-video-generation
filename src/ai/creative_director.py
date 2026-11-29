import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.resolver import CreativeDirectorContext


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
        le=60,
        description="Target maximum total duration in seconds.",
    )
    caption_layout: Literal["top_only", "bottom_only", "top_and_bottom"] = Field(
        default="top_only",
        description="Default to 'top_only' unless the user or format specifically requires 'bottom_only' or 'top_and_bottom'.",
    )
    primary_visual_requirement: str = Field(
        description="Concrete physical subject/action needed first (e.g. 'woman wearing a formal suit').",
    )
    fallback_visual_requirement: Optional[str] = Field(
        default=None,
        description="Explicit fallback visual if the user gave one (e.g. 'woman making a funny confused face').",
    )
    use_existing_footage: bool = Field(
        default=True,
        description="True when assembling from existing movie/b-roll clips rather than shooting new live-action scenes.",
    )


class VideoConcept(BaseModel):
    title: str
    core_idea: str
    creative_mechanism: str
    target_audience: str
    why_it_works: str
    product_integration_strategy: str


class BlueprintReferences(BaseModel):
    format_ids: list[str] = Field(min_length=1)
    source_post_ids: list[str] = Field(min_length=1)
    mechanism_ids: list[str] = Field(min_length=1)


class SceneBeat(BaseModel):
    timestamp: str
    visual: str
    action: str
    camera: str
    on_screen_text: str
    audio: str
    purpose: str
    reasoning: str
    evidence_basis: Literal["OBS", "SUP", "INF", "HYP"]


class VideoSpecification(BaseModel):
    duration_seconds: int = Field(ge=4, le=60)
    aspect_ratio: str = "9:16"
    scenes: list[SceneBeat] = Field(min_length=1)


class ProductionPlan(BaseModel):
    required_assets: list[str]
    real_footage: list[str]
    ai_generation: list[str]
    editing_instructions: list[str]
    rights_and_safety_notes: list[str]


class VideoBlueprint(BaseModel):
    constraints: ProductionConstraints
    concept: VideoConcept
    references: BlueprintReferences
    video: VideoSpecification
    production: ProductionPlan


DIRECTOR_SYSTEM_PROMPT = """You are LLM 2: Creative Director for a TikTok creative intelligence engine.
Your job is to create a grounded, filmable or editable TikTok video blueprint inspired by the abstract creative mechanisms in the research—while STRICTLY obeying the user's structural and visual constraints.

Mandatory Rules:
1. RESPECT USER CONSTRAINTS FIRST (`constraints`):
   - If the user says "1 shot", "one clip", or "single shot", set `constraints.structure_mode = "single_shot"`, `constraints.exact_clip_count = 1`, and generate EXACTLY 1 scene in `video.scenes`. Do NOT invent extra narrative scenes, rooms, or characters.
   - Default `constraints.caption_layout` to `"top_only"` unless the user explicitly asks for `"bottom_only"` or `"top_and_bottom"`.
   - Extract `primary_visual_requirement` (what to look for first) and `fallback_visual_requirement` (if the user provided an "if you can't find X, use Y" fallback).
2. ORIGINALITY & RIGHTS: Never reuse copyrighted character names or original TikTok audio. Adapt the abstract creative mechanism cleanly.
3. PRODUCT GROUNDING: Only reference verified product features from the Business Profile. Do NOT invent unverified product claims.
4. EXPLAIN EVERY DECISION: Every scene must include `purpose`, `reasoning`, and `evidence_basis` ("OBS", "SUP", "INF", or "HYP").
5. TAXONOMY DISCIPLINE: Only reference `format_ids`, `source_post_ids`, and `mechanism_ids` provided in the context.
6. Return valid JSON matching the requested schema."""


def generate_video_blueprint(
    context: CreativeDirectorContext,
    revision_feedback: Optional[list[str]] = None,
    model: str = OLLAMA_MODEL,
) -> VideoBlueprint:
    """Generate a constraint-compliant VideoBlueprint using qwen3:8b."""
    payload: dict = {
        "user_prompt": context.user_prompt,
        "business_profile": context.business_profile.model_dump(),
        "taxonomy_contract": context.taxonomy_contract,
        "selected_formats": [
            c.model_dump() for c in context.selected_format_contexts
        ],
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
        think=True,
        options={"temperature": 0.35},
    )

    raw_content = response["message"]["content"]
    return VideoBlueprint.model_validate_json(raw_content)