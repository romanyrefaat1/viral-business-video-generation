import re
from typing import Optional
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
    recipe_id: Optional[str] = None
    name: str
    short_description: str
    mechanisms: list[str]
    product_integration_mode: Optional[str] = None
    works_muted: Optional[str] = None
    shot_count: Optional[int] = None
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


def _detect_tci_intent_recipes(user_prompt: str) -> tuple[set[str], bool]:
    """
    Match user prompt against TCI §0.2 intent_router recipes (FR01-FR12)
    and detect single-shot constraints.
    """
    p = user_prompt.lower()
    boosted: set[str] = set()
    single_shot = bool(
        re.search(r"\b(1\s*shot|one\s*shot|single\s*shot|one\s*clip|1\s*clip)\b", p)
    )
    if single_shot:
        boosted.update({"FR03", "FR12"})
    if re.search(r"\b(drop|restock|launch|coming\s*soon|release|new\s*collection)\b", p):
        boosted.update({"FR07", "FR08", "FR09"})
    if re.search(r"\b(couple|boyfriend|girlfriend|partner|husband|wife|relationship)\b", p):
        boosted.update({"FR02", "FR11", "FR12"})
    if re.search(r"\b(slogan|graphic|quote\s*tee|text\s*on\s*shirt|printed\s*tee)\b", p):
        boosted.add("FR05")
    if re.search(r"\b(delivery|unboxing|package|parcel|order\s*arrived|mail|arrival)\b", p):
        boosted.add("FR04")
    if re.search(r"\b(collection|colourway|colorway|montage|try[\s-]*on|lookbook|catalogue)\b", p):
        boosted.update({"FR06", "FR10"})
    return boosted, single_shot


def retrieve_candidate_formats(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    top_k: int = 5,
) -> list[CompactCandidate]:
    """
    Phase 2: Search Layer 3 index using metadata, codebook labels, and TCI intent routing.
    Never opens Layer 2 or Layer 1 files.
    """
    index = loader.load_format_index()
    codebook = index.taxonomy_codebook or {}
    topics_cb = codebook.get("topics", {})
    audiences_cb = codebook.get("audience_segments", {})

    boosted_recipes, single_shot_requested = _detect_tci_intent_recipes(user_prompt)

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

        # Enrich keyword tokens with resolved codebook topic labels
        cb_topic_text = " ".join(
            topics_cb.get(tid, {}).get("label", "")
            for tid in fmt.classification.topic_ids
            if isinstance(topics_cb.get(tid), dict)
        )
        keyword_tokens = _tokenize(
            " ".join(
                fmt.retrieval.keywords
                + fmt.classification.topic_tags
                + fmt.classification.situation_tags
                + [cb_topic_text]
            )
        )
        category_tokens = _tokenize(" ".join(fmt.product_fit.categories))
        excluded_category_tokens = _tokenize(
            " ".join(fmt.product_fit.excluded_categories or [])
        )
        cb_aud_text = " ".join(
            audiences_cb.get(aid, {}).get("label", "")
            for aid in fmt.classification.audience_ids
            if isinstance(audiences_cb.get(aid), dict)
        )
        fmt_audience_tokens = _tokenize(
            " ".join(fmt.classification.audience_tags + [cb_aud_text])
        )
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

        # 5. TCI §0.2 Recipe & Single-Shot routing
        if fmt.recipe_id and fmt.recipe_id in boosted_recipes:
            score += 3.0
            matched_reasons.append(f"TCI recipe ({fmt.recipe_id})")

        if single_shot_requested:
            if fmt.production_profile.shot_count == 1:
                score += 4.5
                matched_reasons.append("single-shot match (shot_count=1)")
            elif (fmt.production_profile.shot_count or 0) > 1:
                score -= 2.5
                matched_reasons.append("penalty: multi-shot")

        # 6. Penalties for avoid_when & excluded_categories conflicts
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
                recipe_id=fmt.recipe_id,
                name=fmt.format_name,
                short_description=fmt.short_description,
                mechanisms=mech_labels,
                product_integration_mode=fmt.classification.product_integration_mode,
                works_muted=fmt.classification.works_muted,
                shot_count=fmt.production_profile.shot_count,
                product_categories=fmt.product_fit.categories,
                use_when=fmt.retrieval.use_when,
                avoid_when=fmt.retrieval.avoid_when,
                rights_summary=(
                    f"reuse_footage={fmt.rights_and_constraints.reuse_original_footage}, "
                    f"reuse_audio={fmt.rights_and_constraints.reuse_original_audio}, "
                    f"safety={','.join(fmt.rights_and_constraints.safety_rules)}"
                ),
                reason_for_retrieval=reason,
                score=round(score, 2),
            )
        )

    scored_candidates.sort(key=lambda c: c.score, reverse=True)
    return scored_candidates[:top_k]