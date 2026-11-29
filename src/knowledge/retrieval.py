import re
from pydantic import BaseModel
from src.knowledge.loader import KnowledgeLoader
from src.models.business import BusinessProfile


STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "in", "on", "of",
    "with", "is", "are", "that", "this", "it", "as", "by", "from", "be",
}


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


def _normalize_token(tok: str) -> str:
    if len(tok) > 4:
        if tok.endswith("ies"):
            return tok[:-3] + "y"
        if tok.endswith("es"):
            return tok[:-2]
        if tok.endswith(("ing", "ed")):
            return re.sub(r"(ing|ed)$", "", tok)
        if tok.endswith("s") and not tok.endswith("ss"):
            return tok[:-1]
    return tok


def _tokenize(text: str) -> set[str]:
    return {
        _normalize_token(tok)
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and tok not in STOPWORDS
    }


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
            f"{p.name} {p.category} {' '.join(p.features or [])}"
            for p in (profile.products or [])
        )
    )

    audience_tokens = (
        _tokenize(
            f"{profile.audience.description or ''} "
            f"{' '.join(profile.audience.interests or [])}"
        )
        if profile.audience
        else set()
    )

    brand_tokens = (
        _tokenize(
            f"{profile.description or ''} "
            f"{' '.join(profile.brand_identity.personality or [])} "
            f"{profile.brand_identity.tone or ''}"
        )
        if profile.brand_identity
        else _tokenize(profile.description or "")
    )

    query_core_tokens = prompt_tokens | product_tokens
    scored_candidates: list[CompactCandidate] = []

    for fmt in index.formats:
        score = 0.0
        matched_reasons: list[str] = []

        # Build searchable text buckets from Layer 3 record
        keyword_tokens = _tokenize(
            " ".join(
                fmt.retrieval.keywords
                + fmt.classification.topic_tags
                + fmt.classification.situation_tags
            )
        )
        category_tokens = _tokenize(" ".join(fmt.product_fit.categories))
        excluded_category_tokens = _tokenize(
            " ".join(getattr(fmt.product_fit, "excluded_categories", []) or [])
        )
        fmt_audience_tokens = _tokenize(" ".join(fmt.classification.audience_tags))
        use_when_tokens = _tokenize(" ".join(fmt.retrieval.use_when))
        avoid_when_tokens = _tokenize(" ".join(fmt.retrieval.avoid_when))
        desc_tokens = _tokenize(
            f"{fmt.short_description} {' '.join(fmt.classification.format_tags)}"
        )

        # 1a. Direct user prompt keyword overlap (highest weight)
        prompt_kw_hits = prompt_tokens & keyword_tokens
        if prompt_kw_hits:
            score += len(prompt_kw_hits) * 2.5
            matched_reasons.append(
                f"prompt keyword ({', '.join(sorted(prompt_kw_hits)[:3])})"
            )

        # 1b. Profile product keyword overlap (secondary weight)
        prod_kw_hits = (product_tokens - prompt_tokens) & keyword_tokens
        if prod_kw_hits:
            score += len(prod_kw_hits) * 1.25
            matched_reasons.append(
                f"catalog keyword ({', '.join(sorted(prod_kw_hits)[:2])})"
            )

        # 2. Product category compatibility
        prompt_cat_hits = prompt_tokens & category_tokens
        if prompt_cat_hits:
            score += len(prompt_cat_hits) * 2.0
            matched_reasons.append(
                f"prompt category ({', '.join(sorted(prompt_cat_hits)[:2])})"
            )

        prod_cat_hits = (product_tokens - prompt_tokens) & category_tokens
        if prod_cat_hits:
            score += len(prod_cat_hits) * 1.0
            matched_reasons.append(
                f"catalog category ({', '.join(sorted(prod_cat_hits)[:2])})"
            )

        # 3. Audience alignment
        aud_hits = (prompt_tokens | audience_tokens) & fmt_audience_tokens
        if aud_hits:
            score += len(aud_hits) * 1.5
            matched_reasons.append(
                f"audience fit ({', '.join(sorted(aud_hits)[:2])})"
            )

        # 4. General description / tone / use_when overlap
        general_hits = (prompt_tokens | brand_tokens) & (use_when_tokens | desc_tokens)
        if general_hits:
            score += len(general_hits) * 1.0
            matched_reasons.append(
                f"context fit ({', '.join(sorted(general_hits)[:2])})"
            )

        # 5. Penalties for avoid_when & excluded_categories conflicts
        avoid_hits = query_core_tokens & (avoid_when_tokens | excluded_category_tokens)
        if avoid_hits:
            score -= len(avoid_hits) * 3.0
            matched_reasons.append(
                f"penalty: avoid_when ({', '.join(sorted(avoid_hits)[:2])})"
            )

        reason = (
            f"Matched on {'; '.join(matched_reasons)}."
            if matched_reasons
            else "Included as general baseline candidate."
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