from typing import Literal, Optional
from pydantic import BaseModel, Field

ProvenanceTag = Literal["FORM", "WEB_OBS", "WEB_INF"]


class ProductItem(BaseModel):
    name: str
    category: str
    features: list[str] = Field(default_factory=list)
    price: Optional[str] = None
    source: ProvenanceTag = "FORM"


class AudienceProfile(BaseModel):
    description: str
    interests: list[str] = Field(default_factory=list)
    source: ProvenanceTag = "FORM"


class BrandIdentity(BaseModel):
    personality: list[str] = Field(default_factory=list)
    tone: str = "casual"
    source: ProvenanceTag = "FORM"


class WebsiteBrandAnalysis(BaseModel):
    brand_story_and_positioning: str = Field(
        description="Summary of who the brand is, its mission, origin, and market positioning based on the site."
    )
    aesthetic_and_visual_vibe: list[str] = Field(
        default_factory=list,
        description="Observed visual/design cues (e.g. minimalist, streetwear, graphic-heavy, editorial).",
    )
    price_positioning: str = Field(
        default="unknown",
        description="Observed pricing tier and currency from storefront (e.g. mid-range local streetwear in EGP).",
    )
    core_product_categories: list[str] = Field(default_factory=list)
    key_differentiators: list[str] = Field(
        default_factory=list,
        description="Unique selling points stated on the site (e.g. local Egyptian manufacturing, unisex cuts, limited drops).",
    )
    brand_voice_observed: str = Field(
        default="",
        description="How the website speaks to customers in headlines, about copy, and product descriptions.",
    )
    source: ProvenanceTag = "WEB_OBS"


class OnboardingFormInput(BaseModel):
    brand_name: str = Field(min_length=1)
    website_url: Optional[str] = None
    description: str = Field(min_length=1)
    primary_products_summary: Optional[str] = None
    target_audience: str = Field(min_length=1)
    brand_tone: str = "casual"
    brand_personality: list[str] = Field(default_factory=list)


class BusinessProfile(BaseModel):
    brand_slug: str = ""
    brand_name: str
    website_url: Optional[str] = None
    website_verified: bool = False
    discovery_method: Literal["sitemap", "link_crawl", "form_only"] = "form_only"
    scraped_urls: list[str] = Field(default_factory=list)
    description: str
    website_brand_analysis: Optional[WebsiteBrandAnalysis] = None
    products: list[ProductItem] = Field(default_factory=list)
    audience: AudienceProfile
    brand_identity: BrandIdentity = Field(default_factory=BrandIdentity)
    audit_notes: list[str] = Field(default_factory=list)