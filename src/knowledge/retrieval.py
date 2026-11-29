import re
from pydantic import BaseModel
from src.knowledge.loader import KnowledgeLoader
from src.models.business import (
    AudienceProfile,
    BrandIdentity,
    BusinessProfile,
    ProductItem,
)


# --- Step 2.3: Compact Candidate Output ---

class CompactCandidate(BaseModel):
    format_id: str
    name: str
    short_description: str
    mechanisms: list[str]
    product_categories: list[str]
    use_when: list[str]
    avoid_when: list[str]
    rights_summary: str
    reason_for_retrieval: str
    score: float


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_candidate_formats(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    top_k: int = 5,
) -> list[CompactCandidate]:
    """
    Phase 2: Search Layer 3 index using metadata & keyword overlap.
    Never opens Layer 2 or Layer 1 files.
    """
    index = loader.load_format_index()

    # Build weighted query token buckets from verified profile + prompt
    prompt_tokens = _tokenize(user_prompt)
    product_tokens = _tokenize(
        " ".join(
            f"{p.name} {p.category} {' '.join(p.features)}" for p in profile.products
        )
    )
    audience_tokens = _tokenize(
        f"{profile.audience.description} {' '.join(profile.audience.interests)}"
    )
    brand_tokens = _tokenize(
        f"{profile.description} {' '.join(profile.brand_identity.personality)} {profile.brand_identity.tone}"
    )

    scored_candidates: list[CompactCandidate] = []

    for fmt in index.formats:
        score = 0.0
        matched_reasons: list[str] = []

        # Build searchable text buckets from Layer 3 record
        keyword_text = " ".join(
            fmt.retrieval.keywords
            + fmt.classification.topic_tags
            + fmt.classification.situation_tags
        )
        keyword_tokens = _tokenize(keyword_text)

        category_tokens = _tokenize(" ".join(fmt.product_fit.categories))
        fmt_audience_tokens = _tokenize(" ".join(fmt.classification.audience_tags))
        use_when_tokens = _tokenize(" ".join(fmt.retrieval.use_when))
        desc_tokens = _tokenize(
            f"{fmt.short_description} {' '.join(fmt.classification.format_tags)}"
        )

        # 1. Prompt & Keyword overlap (highest weight)
        kw_hits = (prompt_tokens | product_tokens) & keyword_tokens
        if kw_hits:
            score += len(kw_hits) * 2.5
            matched_reasons.append(f"keyword match ({', '.join(sorted(kw_hits)[:3])})")

        # 2. Product category compatibility
        cat_hits = (prompt_tokens | product_tokens) & category_tokens
        if cat_hits:
            score += len(cat_hits) * 2.0
            matched_reasons.append(f"product fit ({', '.join(sorted(cat_hits)[:2])})")

        # 3. Audience alignment
        aud_hits = (prompt_tokens | audience_tokens) & fmt_audience_tokens
        if aud_hits:
            score += len(aud_hits) * 1.5
            matched_reasons.append(f"audience fit ({', '.join(sorted(aud_hits)[:2])})")

        # 4. General description / tone / use_when overlap
        general_hits = (prompt_tokens | brand_tokens) & (use_when_tokens | desc_tokens)
        if general_hits:
            score += len(general_hits) * 1.0

        # Ensure baseline inclusion when library is small (<= top_k)
        reason = (
            f"Matched on {'; '.join(matched_reasons)}."
            if matched_reasons
            else "Included as general clothing-vertical baseline candidate."
        )

        mech_labels = [
            f"{m.id}:{m.label}" if m.label else m.id
            for m in fmt.classification.mechanisms
        ]

        scored_candidates.append(
            CompactCandidate(
                format_id=fmt.format_id,
                name=fmt.format_name,
                short_description=fmt.short_description,
                mechanisms=mech_labels,
                product_categories=fmt.product_fit.categories,
                use_when=fmt.retrieval.use_when,
                avoid_when=fmt.retrieval.avoid_when,
                rights_summary=(
                    f"reuse_footage={fmt.rights_and_constraints.reuse_original_footage}, "
                    f"reuse_audio={fmt.rights_and_constraints.reuse_original_audio}"
                ),
                reason_for_retrieval=reason,
                score=round(score, 2),
            )
        )

    scored_candidates.sort(key=lambda c: c.score, reverse=True)
    return scored_candidates[:top_k]