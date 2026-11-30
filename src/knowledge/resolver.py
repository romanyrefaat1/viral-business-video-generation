from typing import Any, Optional
from pydantic import BaseModel
from src.knowledge.loader import KnowledgeLoader
from src.models.business import BusinessProfile
from src.ai.format_selector import SelectedFormat


class AssembledFormatContext(BaseModel):
    format_id: str
    recipe_id: Optional[str] = None
    format_name: str
    rank: int
    selector_fit_reason: str
    source_post_ids: list[str]
    mechanisms: list[dict[str, Any]]
    recipe_blueprint: Optional[dict[str, Any]] = None
    creative_summary: dict[str, Any]
    product_fit: dict[str, Any]
    production_profile: dict[str, Any]
    rights_and_constraints: dict[str, Any]
    evidence_limitations: list[str]
    deep_analyses: list[dict[str, str]]
    optional_source_excerpts: dict[str, str]


class CreativeDirectorContext(BaseModel):
    user_prompt: str
    business_profile: BusinessProfile
    taxonomy_contract: dict[str, Any]
    selected_format_contexts: list[AssembledFormatContext]


def get_mechanism_details(loader: KnowledgeLoader, format_id: str) -> list[dict[str, Any]]:
    """
    Phase 4: Resolve mechanism IDs against `taxonomy_codebook.mechanisms` in Layer 3,
    preserving `role` and `single_source` flags without inventing definitions.
    """
    index = loader.load_format_index()
    fmt = loader.get_format_by_id(format_id)
    mech_codebook = (index.taxonomy_codebook or {}).get("mechanisms", {})

    resolved: list[dict[str, Any]] = []
    for m in fmt.classification.mechanisms:
        cb_entry = mech_codebook.get(m.id, {})
        label = m.label or cb_entry.get("name")
        resolved.append(
            {
                "id": m.id,
                "label": label if label else "UNRESOLVED_OPAQUE_ID (do not invent definition)",
                "role": m.role,
                "definition": cb_entry.get("definition"),
                "essential": cb_entry.get("essential"),
                "single_source": (
                    m.single_source
                    if m.single_source is not None
                    else cb_entry.get("single_source", False)
                ),
            }
        )
    return resolved


def assemble_creative_director_context(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    selections: list[SelectedFormat],
    include_source_sections: list[str] | None = None,
) -> CreativeDirectorContext:
    """
    Phase 4: Selectively load Layer 2 deep analyses (and optional Layer 1 sections)
    ONLY for the formats chosen by LLM 1, enriched with Layer 3's `reusable_format_recipes`
    and full `taxonomy_codebook`.
    """
    contexts: list[AssembledFormatContext] = []

    for sel in selections:
        fmt = loader.get_format_by_id(sel.format_id)
        recipe = loader.get_recipe_by_id(fmt.recipe_id) if fmt.recipe_id else None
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
                recipe_id=fmt.recipe_id,
                format_name=fmt.format_name,
                rank=sel.rank,
                selector_fit_reason=sel.fit_reason,
                source_post_ids=fmt.source_post_ids,
                mechanisms=mechanisms,
                recipe_blueprint=recipe.model_dump() if recipe else None,
                creative_summary=fmt.creative_summary.model_dump(),
                product_fit=fmt.product_fit.model_dump(),
                production_profile=fmt.production_profile.model_dump(),
                rights_and_constraints=fmt.rights_and_constraints.model_dump(),
                evidence_limitations=fmt.evidence_quality.limitations,
                deep_analyses=deep_analyses,
                optional_source_excerpts=source_excerpts,
            )
        )

    return CreativeDirectorContext(
        user_prompt=user_prompt,
        business_profile=profile,
        taxonomy_contract=loader.get_resolved_taxonomy_contract(),
        selected_format_contexts=contexts,
    )