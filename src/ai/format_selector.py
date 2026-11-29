import json
from typing import Literal
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import BusinessProfile, CompactCandidate


class SelectedFormat(BaseModel):
    format_id: str
    rank: int = Field(ge=1)
    fit_reason: str
    audience_relevance: Literal["High", "Medium", "Low"]
    product_relevance: Literal["High", "Medium", "Low"]
    confidence: Literal["high", "medium", "low"]


class FormatSelectionResponse(BaseModel):
    selected_formats: list[SelectedFormat] = Field(min_length=1, max_length=3)


SELECTOR_SYSTEM_PROMPT = """You are LLM 1: Format Selector for a TikTok creative intelligence engine.
Your ONLY job is to evaluate candidate creative formats against a Business Profile and User Prompt, and rank the top formats (up to 3).

Rules:
1. ONLY select format_ids present in the provided candidates list. Never invent IDs.
2. Evaluate audience relevance, brand compatibility, product compatibility, marketing objective, and production feasibility.
3. Do NOT write a script or storyboard. Only rank and explain fit.
4. Return valid JSON matching the requested schema."""


def select_formats(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    candidates: list[CompactCandidate],
    model: str = OLLAMA_MODEL,
) -> FormatSelectionResponse:
    """
    Phase 3: Use qwen3:8b to rank and select up to 3 formats from compact candidates,
    then strictly validate returned format_ids against the Layer 3 index.
    """
    allowed_ids = {c.format_id for c in candidates}

    user_payload = {
        "user_prompt": user_prompt,
        "business_profile": profile.model_dump(),
        "candidates": [c.model_dump() for c in candidates],
    }

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, indent=2)},
        ],
        format=FormatSelectionResponse.model_json_schema(),
        think=False,  # Disable thinking for fast, clean structured selection
        options={"temperature": 0.1},
    )

    raw_content = response["message"]["content"]
    parsed = FormatSelectionResponse.model_validate_json(raw_content)

    # Security & Grounding Gate: reject or filter any format_id not in the trusted index
    verified_selections: list[SelectedFormat] = []
    for item in parsed.selected_formats:
        if item.format_id not in allowed_ids:
            raise ValueError(
                f"LLM 1 returned unverified or non-candidate format_id: '{item.format_id}'"
            )
        # Confirm it resolves in the index
        loader.get_format_by_id(item.format_id)
        verified_selections.append(item)

    parsed.selected_formats = verified_selections
    return parsed