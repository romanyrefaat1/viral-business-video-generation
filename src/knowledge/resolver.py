from pydantic import BaseModel
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.retrieval import BusinessProfile
from src.ai.format_selector import SelectedFormat


class AssembledFormatContext(BaseModel):
    format_id: str
    format_name: str
    rank: int
    selector_fit_reason: str
    source_post_ids: list[str]
    mechanisms: list[dict[str, str | None]]
    rights_and_constraints: dict
    evidence_limitations: list[str]
    deep_analyses: list[dict[str, str]]
    optional_source_excerpts: dict[str, str]


class CreativeDirectorContext(BaseModel):
    user_prompt: str
    business_profile: BusinessProfile
    taxonomy_contract: dict
    selected_format_contexts: list[AssembledFormatContext]


def get_mechanism_details(loader: KnowledgeLoader, format_id: str) -> list[dict[str, str | None]]:
    """
    Phase 4: Return resolved mechanism IDs and known labels without inventing definitions
    for opaque codes.
    """
    fmt = loader.get_format_by_id(format_id)
    return [
        {
            "id": m.id,
            "label": m.label if m.label else "UNRESOLVED_OPAQUE_ID (do not invent definition)",
        }
        for m in fmt.classification.mechanisms
    ]


def assemble_creative_director_context(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    selections: list[SelectedFormat],
    include_source_sections: list[str] | None = None,
) -> CreativeDirectorContext:
    """
    Phase 4: Selectively load Layer 2 deep analyses (and optional Layer 1 sections)
    ONLY for the formats chosen by LLM 1.
    """
    index = loader.load_format_index()
    contexts: list[AssembledFormatContext] = []

    for sel in selections:
        fmt = loader.get_format_by_id(sel.format_id)
        deep_analyses = loader.get_deep_analysis(sel.format_id)
        mechanisms = get_mechanism_details(loader, sel.format_id)

        source_excerpts: dict[str, str] = {}
        if include_source_sections:
            for post_id in fmt.source_post_ids:
                for sec in include_source_sections:
                    key = f"{post_id}:{sec}"
                    source_excerpts[key] = loader.get_source_section(post_id, sec)

        contexts.append(
            AssembledFormatContext(
                format_id=fmt.format_id,
                format_name=fmt.format_name,
                rank=sel.rank,
                selector_fit_reason=sel.fit_reason,
                source_post_ids=fmt.source_post_ids,
                mechanisms=mechanisms,
                rights_and_constraints=fmt.rights_and_constraints.model_dump(),
                evidence_limitations=fmt.evidence_quality.limitations,
                deep_analyses=deep_analyses,
                optional_source_excerpts=source_excerpts,
            )
        )

    return CreativeDirectorContext(
        user_prompt=user_prompt,
        business_profile=profile,
        taxonomy_contract=index.taxonomy_contract,
        selected_format_contexts=contexts,
    )