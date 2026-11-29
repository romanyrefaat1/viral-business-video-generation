import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, Field

from src.config import OLLAMA_MODEL
from src.models.business import (
    AudienceProfile,
    BrandIdentity,
    BusinessProfile,
    OnboardingFormInput,
    ProductItem,
    WebsiteBrandAnalysis,
)
from src.onboarding.extractor import ExtractedPageSummary


class SynthesizedProfileDraft(BaseModel):
    description: str
    website_brand_analysis: Optional[WebsiteBrandAnalysis] = None
    products: list[ProductItem] = Field(default_factory=list)
    audience: AudienceProfile
    brand_identity: BrandIdentity
    audit_notes: list[str] = Field(default_factory=list)


SYNTHESIZER_SYSTEM_PROMPT = """You are the Business Profile & Brand Analyst for a TikTok creative intelligence engine.
Your job is to merge a user's Onboarding Form with extracted pages from their official website into a rich, factual BusinessProfile JSON.

Strict Analysis & Evidence Rules:
1. DEEP BRAND ANALYSIS (`website_brand_analysis`): Analyze the website's About page, homepage headlines, and product copy to summarize:
   - `brand_story_and_positioning`: What the brand stands for, its identity, and market niche.
   - `aesthetic_and_visual_vibe`: Visual/style cues observed in copy and product naming (e.g., streetwear, Y2K graphic, minimalist essentials, local Egyptian culture).
   - `price_positioning`: Observed price range and currency (clean any stray HTML symbols like '>' or '<' from prices).
   - `core_product_categories`: Main categories sold.
   - `key_differentiators`: Specific USPs stated on the website (cuts, local production, unisex sizing, drops).
   - `brand_voice_observed`: How the brand writes to its customers.
2. ENRICHED DESCRIPTION & PERSONALITY:
   - Write `description` as a clear, accurate 1–2 sentence brand summary combining verified website facts with the user's form intent (do NOT just copy-paste vague placeholder text from the form).
   - Populate `brand_identity.personality` with 3–5 concrete adjectives supported by the website and form (never leave empty if website copy exists).
3. VERIFIED PRODUCT FACTS (`source = "WEB_OBS"`):
   - Extract real products observed in `json_ld_products` or `clean_text`.
   - Extract concrete `features` (fabric, fit, cut, print style, unisex/gender) ONLY when explicitly stated on the page. Clean stray symbols like '>' from prices.
4. AUDIENCE & PROVENANCE:
   - Use `"WEB_OBS"` for directly stated site facts, `"WEB_INF"` for reasonable inferences from site copy, and `"FORM"` for user-supplied form claims.
5. CONFLICT DETECTION (`audit_notes`):
   - Note any mismatch between the form and the website (e.g., currency, audience age, positioning, or vague form inputs enriched by the site).
6. Return valid JSON matching the requested schema."""


def synthesize_business_profile(
    form: OnboardingFormInput,
    extracted_pages: list[ExtractedPageSummary],
    brand_slug: str,
    discovery_method: Literal["sitemap", "link_crawl", "form_only"],
    model: str = OLLAMA_MODEL,
) -> BusinessProfile:
    """Use qwen3:8b to merge onboarding form data with deep website brand analysis."""
    payload = {
        "onboarding_form": form.model_dump(),
        "website_pages": [p.model_dump() for p in extracted_pages],
    }

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ],
        format=SynthesizedProfileDraft.model_json_schema(),
        think=False,
        options={"temperature": 0.1},
    )

    draft = SynthesizedProfileDraft.model_validate_json(response["message"]["content"])

    return BusinessProfile(
        brand_slug=brand_slug,
        brand_name=form.brand_name,
        website_url=form.website_url,
        website_verified=len(extracted_pages) > 0,
        discovery_method=discovery_method,
        scraped_urls=[p.url for p in extracted_pages],
        description=draft.description,
        website_brand_analysis=draft.website_brand_analysis,
        products=draft.products,
        audience=draft.audience,
        brand_identity=draft.brand_identity,
        audit_notes=draft.audit_notes,
    )