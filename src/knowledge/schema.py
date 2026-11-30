from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_validator

EvidenceTag = Literal["OBS", "SUP", "INF", "HYP", "UNK"]
ElementRole = Literal["ESS", "FUN", "STY", "INC"]


class SourceReference(BaseModel):
    document_id: Literal["SRC-A", "SRC-B"]
    file_name: str
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    url: Optional[str] = None
    creator: Optional[str] = None
    username: Optional[str] = None
    published_date: Optional[str] = None


class DeepAnalysisReference(BaseModel):
    file_name: str
    post_id: str
    section: Optional[str] = None
    anchor: str


class MechanismReference(BaseModel):
    id: str
    label: Optional[str] = None
    role: Optional[Literal["primary", "secondary"]] = None
    single_source: Optional[bool] = None


class PerformanceMetrics(BaseModel):
    views: Optional[int] = None
    likes: Optional[int] = None
    comments: Optional[int] = None
    shares: Optional[int] = None
    saves: Optional[int] = None
    save_to_like_ratio: Optional[float] = None
    comment_to_like_ratio: Optional[float] = None
    share_to_like_ratio: Optional[float] = None
    ratio_basis: Optional[Literal["per_like", "per_view"]] = None
    note: Optional[str] = None


class Classification(BaseModel):
    topic_ids: list[str]
    topic_tags: list[str]
    situation_tags: list[str]
    social_frame_ids: list[str] = Field(default_factory=list)
    format_family_ids: list[str]
    format_tags: list[str]
    mechanisms: list[MechanismReference]
    emotion_ids: list[str]
    emotion_tags: list[str]
    marketing_role_ids: list[str]
    marketing_role_tags: list[str]
    audience_ids: list[str] = Field(default_factory=list)
    audience_tags: list[str]
    hook_principle_ids: list[str] = Field(default_factory=list)
    retention_principle_ids: list[str] = Field(default_factory=list)
    visual_principle_ids: list[str] = Field(default_factory=list)
    narrative_pattern_ids: list[str] = Field(default_factory=list)
    text_pattern_ids: list[str] = Field(default_factory=list)
    audio_principle_ids: list[str] = Field(default_factory=list)
    product_integration_mode: Optional[str] = None
    visual_source: str
    product_presence: str
    works_muted: Optional[str] = None


class CreativeSummary(BaseModel):
    core_principle: str
    hook_type: list[str]
    narrative_pattern: list[str]
    essential_elements: list[str]
    replaceable_variables: list[str]
    failure_conditions: list[str]


class ProductFit(BaseModel):
    categories: list[str]
    excluded_categories: list[str] = Field(default_factory=list)
    integration_opportunities: list[str]
    integration_status: Literal[
        "observed",
        "observed_in_source",
        "inferred_opportunity_not_observed",
        "unknown",
    ]
    do_not_force_product: bool
    claims_must_be_verified_against_actual_products: Optional[bool] = None


class ProductionDifficulty(BaseModel):
    live_action: Optional[int] = None
    ai_animation: Optional[int] = None
    live_action_or_image: Optional[int] = None
    minimum: Optional[int] = None
    maximum: Optional[int] = None
    scale: Literal["1_to_5"]
    basis: str


class ProductionProfile(BaseModel):
    source_duration_seconds: Optional[float] = None
    shot_count: Optional[int] = None
    source_visual_style: str
    source_production_difficulty: Optional[ProductionDifficulty] = None
    real_footage_preferred_for_actual_skus: bool


class RightsAndConstraints(BaseModel):
    reuse_original_footage: bool
    reuse_original_audio: bool
    safety_rules: list[str] = Field(default_factory=list)
    risk_notes: list[str]
    consent_required_for_recreated_people: bool


class EvidenceQuality(BaseModel):
    comment_sample_size: Optional[int] = None
    total_comments: Optional[int] = None
    comment_sample_is_representative: bool
    dq_flags: list[str] = Field(default_factory=list)
    limitations: list[str]
    confidence: str


class RetrievalMetadata(BaseModel):
    keywords: list[str]
    use_when: list[str]
    avoid_when: list[str]
    candidate_selection_summary: str


class ReusableFormatRecipe(BaseModel):
    recipe_id: str
    recipe_name: str
    source_post_ids: list[str]
    related_post_ids: list[str] = Field(default_factory=list)
    topic_ids: list[str] = Field(default_factory=list)
    mechanism_ids: list[str] = Field(default_factory=list)
    audience_ids: list[str] = Field(default_factory=list)
    hook_formula: str
    narrative_skeleton: list[str]
    shot_count_guide: str
    text_architecture: str
    audio_architecture: str
    product_integration: str
    assets_required: list[str]
    complexity_score: dict[str, Any]
    invariants: list[str]
    replaceable_variables: list[str]
    failure_conditions: list[str]
    original_application_seeds: list[str] = Field(default_factory=list)


class CreativeIndexRecord(BaseModel):
    format_id: str = Field(min_length=1)
    format_id_origin: str
    recipe_id: Optional[str] = None
    format_name: str
    source_post_ids: list[str] = Field(min_length=1)
    source_refs: list[SourceReference] = Field(min_length=1)
    deep_analysis_refs: list[DeepAnalysisReference] = Field(min_length=1)
    short_description: str
    classification: Classification
    creative_summary: CreativeSummary
    product_fit: ProductFit
    production_profile: ProductionProfile
    performance: PerformanceMetrics
    rights_and_constraints: RightsAndConstraints
    evidence_quality: EvidenceQuality
    retrieval: RetrievalMetadata
    record_status: Literal[
        "mock_seed_from_claude_sample",
        "verified_from_layer2_v1",
        "final",
        "needs_review",
    ]


class CreativeIndex(BaseModel):
    schema_version: str
    dataset_name: str
    layer: Literal[3]
    status: str
    description: Optional[str] = None
    mock_data: bool
    source_documents: dict[str, dict[str, Any]]
    deep_analysis_document: dict[str, str]
    taxonomy_contract: dict[str, Any]
    taxonomy_codebook: dict[str, Any] = Field(default_factory=dict)
    originality_and_operating_rules: dict[str, Any] = Field(default_factory=dict)
    reusable_format_recipes: list[ReusableFormatRecipe] = Field(default_factory=list)
    index_notes: list[str]
    formats: list[CreativeIndexRecord]

    @model_validator(mode="after")
    def check_unique_format_ids(self) -> "CreativeIndex":
        seen = set()
        for fmt in self.formats:
            if fmt.format_id in seen:
                raise ValueError(f"Duplicate format_id detected: {fmt.format_id}")
            seen.add(fmt.format_id)
        return self