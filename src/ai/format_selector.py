import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import BusinessProfile, CompactCandidate


class SelectedFormat(BaseModel):
    format_id: str
    recipe_id: str = Field(description="Matching Layer 2/3 recipe ID (FR01-FR12) for this format.")
    rank: int = Field(ge=1, le=3)
    matched_intent: str = Field(
        description="Aligned TCI §0.2 / §14 Step 2 intent (e.g., 'drop/restock launch', 'relatable wardrobe humour')."
    )
    fit_reason: str = Field(
        description="Mechanism-level fit explanation referencing M-IDs, T-IDs, AU-IDs, and production feasibility."
    )
    audience_relevance: Literal["High", "Medium", "Low"]
    product_relevance: Literal["High", "Medium", "Low"]
    combination_note: Optional[str] = Field(
        default=None,
        description="If selecting >1 format, note compatible CV10 pairing or warn against CV11 conflicts.",
    )
    confidence: Literal["high", "medium", "low"]


class FormatSelectionResponse(BaseModel):
    selected_formats: list[SelectedFormat] = Field(min_length=1, max_length=3)


SELECTOR_SYSTEM_PROMPT = """You are LLM 1: Format Selector for a TikTok Clothing-Brand Creative Intelligence Engine (TCI v1.0).
Your ONLY job is to evaluate candidate creative formats against a Business Profile and User Prompt, and rank the top formats (1 to 3).

Rules:
1. ONLY select `format_id` and `recipe_id` values present in the provided candidates list. Never invent IDs.
2. Distinguish vehicle from engine (TCI §3.3 / §10 CV05): select by underlying mechanism (M01-M21), marketing role (R01-R10), audience segment (AU01-AU08), and real product fit—NOT merely because a reference video happened to show the same garment type.
3. Map the user's objective via TCI §0.2 / §14 Step 2:
   - Relatable top-of-funnel wardrobe humour -> FR01, FR03 (M03, M05, M07, M08)
   - Couple/partner 'send this to them' -> FR02, FR11, FR12 (M14, M17, M18)
   - Drop / restock / launch announcement -> FR07, FR08, FR09 (M04, M13, M16, M21)
   - Product showcase without lookbook feel -> FR06, FR10 (M10, M12, M19)
   - Graphic/slogan garment-as-joke -> FR05 (M05, M08)
   - Delivery / new-clothes hype -> FR04 (M06, M18)
4. Respect user structural constraints (e.g., if the user requests '1 shot' or a single still, prioritize 1-shot recipes like FR12 or FR03) and production feasibility.
5. If selecting multiple formats, check TCI CV10/CV11: prefer compatible combinations (e.g., FR08/FR09 + FR10/FR06 reveal blocks) and flag incompatible engines (e.g., combining two equal comedic engines in <=15s, or deadpan M06 with camp/wink register).
6. Do NOT write a script or storyboard. Only rank and explain fit.
7. Return valid JSON matching the requested schema."""


def select_formats(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    candidates: list[CompactCandidate],
    model: str = OLLAMA_MODEL,
) -> FormatSelectionResponse:
    """
    Phase 3: Rank and select up to 3 formats from compact candidates,
    then strictly validate returned format_ids and recipe_ids against the Layer 3 index.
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
        think=False,
        options={"temperature": 0.1},
    )

    raw_content = response["message"]["content"]
    parsed = FormatSelectionResponse.model_validate_json(raw_content)

    # Security & Grounding Gate: verify format_id and matching recipe_id in Layer 3 index
    verified_selections: list[SelectedFormat] = []
    for item in parsed.selected_formats:
        if item.format_id not in allowed_ids:
            raise ValueError(
                f"LLM 1 returned unverified or non-candidate format_id: '{item.format_id}'"
            )
        fmt_record = loader.get_format_by_id(item.format_id)
        if fmt_record.recipe_id != item.recipe_id:
            raise ValueError(
                f"LLM 1 returned mismatched recipe_id '{item.recipe_id}' for format '{item.format_id}' "
                f"(expected '{fmt_record.recipe_id}')"
            )
        verified_selections.append(item)

    parsed.selected_formats = verified_selections
    return parsed