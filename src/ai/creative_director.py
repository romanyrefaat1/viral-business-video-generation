import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.resolver import CreativeDirectorContext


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
    duration_seconds: int = Field(ge=5, le=60)
    aspect_ratio: str = "9:16"
    scenes: list[SceneBeat] = Field(min_length=3)


class ProductionPlan(BaseModel):
    required_assets: list[str]
    real_footage: list[str]
    ai_generation: list[str]
    editing_instructions: list[str]
    rights_and_safety_notes: list[str]


class VideoBlueprint(BaseModel):
    concept: VideoConcept
    references: BlueprintReferences
    video: VideoSpecification
    production: ProductionPlan


DIRECTOR_SYSTEM_PROMPT = """You are LLM 2: Creative Director for a TikTok creative intelligence engine.
Your job is to invent a completely ORIGINAL, filmable TikTok video blueprint inspired by the abstract creative mechanisms in the provided research—WITHOUT copying original characters, footage, audio, or copyrighted IP.

Mandatory Rules:
1. ORIGINALITY & RIGHTS: Never reuse original creator footage, audio, or copyrighted characters (e.g., no Zoolander/Valentino clips, no third-party cartoons). Adapt the abstract creative recipe to original live-action or original assets.
2. PRODUCT GROUNDING: Only reference verified product features from the Business Profile. Do NOT invent unverified product claims or force the product before the comedic/narrative setup works.
3. EXPLAIN EVERY DECISION: Every scene must include `purpose`, `reasoning` (why this shot, timing, text, or reaction works), and `evidence_basis` ("OBS" = observed in research, "SUP" = supported interpretation, "INF" = reasonable inference, "HYP" = creative hypothesis).
4. TAXONOMY DISCIPLINE: Only reference `format_ids`, `source_post_ids`, and `mechanism_ids` provided in the context. Never invent definitions for unresolved opaque IDs.
5. PRODUCTION CLARITY: Write scenes with enough concrete visual, camera, action, text, and audio detail that a creator can film the video without watching the reference clips.
6. Return valid JSON matching the requested schema."""


def generate_video_blueprint(
    context: CreativeDirectorContext,
    revision_feedback: Optional[list[str]] = None,
    model: str = OLLAMA_MODEL,
) -> VideoBlueprint:
    """
    Phase 5: Generate an original, reasoned VideoBlueprint using qwen3:8b.
    If `revision_feedback` is provided from Phase 6 validation, revise the concept accordingly.
    """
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
        think=True,  # Enable reasoning for deeper creative adaptation
        options={"temperature": 0.4},
    )

    raw_content = response["message"]["content"]
    return VideoBlueprint.model_validate_json(raw_content)