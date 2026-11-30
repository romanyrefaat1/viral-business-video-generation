from pydantic import BaseModel

from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import (
    BusinessProfile,
    CompactCandidate,
    retrieve_candidate_formats,
)
from src.knowledge.resolver import assemble_creative_director_context
from src.ai.format_selector import SelectedFormat, select_formats
from src.ai.creative_director import VideoBlueprint, generate_video_blueprint
from src.ai.validator import CreativeAuditResult, validate_blueprint


class GenerationPipelineResult(BaseModel):
    candidates: list[CompactCandidate]
    selected_formats: list[SelectedFormat]
    blueprint: VideoBlueprint
    validation: CreativeAuditResult
    attempts: int


def run_creative_pipeline(
    profile: BusinessProfile,
    user_prompt: str,
    top_k_candidates: int = 5,
    select_top_n: int = 2,
    max_revisions: int = 2,
) -> GenerationPipelineResult:
    """
    End-to-end MVP pipeline:
    Phase 1 (Load) -> Phase 2 (Retrieve) -> Phase 3 (Select) ->
    Phase 4 (Resolve Deep Context) -> Phase 5 (Generate) -> Phase 6 (Validate & Revise).
    """
    loader = KnowledgeLoader()

    # Phase 2: Compact retrieval over Layer 3 only
    candidates = retrieve_candidate_formats(
        loader=loader,
        profile=profile,
        user_prompt=user_prompt,
        top_k=top_k_candidates,
    )

    # Phase 3: LLM 1 ranks and selects formats
    selection_response = select_formats(
        loader=loader,
        profile=profile,
        user_prompt=user_prompt,
        candidates=candidates,
    )
    chosen_formats = selection_response.selected_formats[:select_top_n]

    # Phase 4: Selectively load Layer 2 analyses ONLY for chosen formats
    director_context = assemble_creative_director_context(
        loader=loader,
        profile=profile,
        user_prompt=user_prompt,
        selections=chosen_formats,
    )

    # Phases 5 & 6: Generate blueprint and run validation/revision loop
    feedback: list[str] | None = None
    blueprint: VideoBlueprint | None = None
    audit: CreativeAuditResult | None = None
    strategy_plan = None  # plan once; keep it fixed across validator revisions

    for attempt in range(1, max_revisions + 2):
        blueprint = generate_video_blueprint(
            context=director_context,
            revision_feedback=feedback,
            strategy_plan=strategy_plan,
        )
        strategy_plan = blueprint.creative_strategy
        audit = validate_blueprint(
            loader=loader,
            profile=profile,
            blueprint=blueprint,
        )
        if audit.passed:
            return GenerationPipelineResult(
                candidates=candidates,
                selected_formats=chosen_formats,
                blueprint=blueprint,
                validation=audit,
                attempts=attempt,
            )
        feedback = audit.issues

    assert blueprint is not None and audit is not None
    return GenerationPipelineResult(
        candidates=candidates,
        selected_formats=chosen_formats,
        blueprint=blueprint,
        validation=audit,
        attempts=max_revisions + 1,
    )