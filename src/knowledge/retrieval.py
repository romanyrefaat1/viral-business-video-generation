"""Deterministic retrieval of creative formats from the Layer 3 index.

Retrieval responsibilities:
- Match user intent to the recipe routes in ``routing_matrix.json``.
- Rank formats using prompt, audience, brand, product, and use-case evidence.
- Enforce explicit structural constraints (for example, one shot means no
  known multi-shot format can be returned).
- Keep the candidate list diverse by avoiding duplicate recipe IDs where possible.

This module does not call an LLM. The LLM format selector receives the compact,
evidence-backed candidates after this stage.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.knowledge.loader import KnowledgeLoader
from src.models.business import BusinessProfile

ROUTING_MATRIX_PATH = Path(__file__).with_name("routing_matrix.json")

ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "in", "on", "of", "with",
    "is", "are", "that", "this", "it", "as", "by", "from", "be", "i", "we",
    "our", "my", "me", "you", "your", "they", "their", "them", "he", "she",
    "his", "her", "was", "were", "will", "would", "can", "could", "should",
    "make", "create", "video", "tiktok", "reel", "reels", "please", "just",
}
ARABIC_STOPWORDS = {
    "في", "من", "على", "إلى", "الى", "عن", "مع", "ده", "دي", "دا", "دول",
    "هو", "هي", "هم", "احنا", "انا", "أنا", "انت", "انتي", "انتوا", "كان",
    "كانت", "يكون", "تكون", "اللي", "الذي", "التي", "و", "او", "أو", "بس",
    "كل", "عند", "عندي", "عندنا", "ده", "دي", "دا", "عايز", "عايزة", "عاوز",
    "عاوزة", "محتاج", "محتاجة", "اعمل", "اعمللي", "فيديو",
}
STOPWORDS = ENGLISH_STOPWORDS | ARABIC_STOPWORDS

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_TRANSLATION = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و",
})


class RetrievalConstraintError(ValueError):
    """Raised when the index has no format compatible with a hard user constraint."""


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
    intent_matches: list[str] = Field(default_factory=list)
    routing_role: Optional[str] = None
    constraint_notes: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class IntentRouteMatch:
    route_id: str
    intent: str
    recipes: tuple[str, ...]
    supporting: tuple[str, ...]
    matched_strong: tuple[str, ...]
    matched_weak: tuple[str, ...]

    @property
    def strength(self) -> float:
        # A clear creative objective should outrank incidental product-keyword overlap.
        return min(11.0, 9.0 + 0.75 * (len(self.matched_strong) - 1)) if self.matched_strong else 3.5


@dataclass(frozen=True)
class RetrievalConstraints:
    max_shots: Optional[int] = None
    single_shot: bool = False


def _normalize_text(text: str) -> str:
    """Normalize English and Arabic text for phrase matching and tokenization."""
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = _ARABIC_DIACRITICS.sub("", value).translate(_ARABIC_TRANSLATION)
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _normalize_token(token: str) -> str:
    # Lightweight English suffix normalization; Arabic tokens are left intact.
    if not token.isascii() or len(token) <= 4:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        stem = token[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("es") and len(token) > 5:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> set[str]:
    normalized = _normalize_text(text)
    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    return {
        _normalize_token(token)
        for token in tokens
        if len(token) > 1 and token not in STOPWORDS
    }


def _contains_phrase(normalized_text: str, phrase: str) -> bool:
    normalized_text = _normalize_text(normalized_text)
    normalized_phrase = _normalize_text(phrase)
    if not normalized_phrase:
        return False
    return bool(re.search(
        rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)",
        normalized_text,
        flags=re.UNICODE,
    ))


@lru_cache(maxsize=4)
def _load_route_data(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(
            f"Intent routing file not found: {path}. Keep routing_matrix.json next to retrieval.py."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    routes = data.get("routes")
    if not isinstance(routes, list) or not routes:
        raise ValueError(f"Invalid routing matrix at {path}: 'routes' must be a non-empty list")
    for route in routes:
        if not isinstance(route, dict) or not route.get("id") or not route.get("intent"):
            raise ValueError(f"Invalid route entry in {path}: every route needs id and intent")
        if not isinstance(route.get("recipes", []), list) or not isinstance(route.get("supporting", []), list):
            raise ValueError(f"Invalid recipe lists in route {route.get('id')} at {path}")
    return data


def _get_routes() -> list[dict[str, Any]]:
    data = _load_route_data(str(ROUTING_MATRIX_PATH.resolve()))
    return data["routes"]


def _detect_intent_routes(user_prompt: str) -> list[IntentRouteMatch]:
    normalized_prompt = _normalize_text(user_prompt)
    matches: list[IntentRouteMatch] = []

    for route in _get_routes():
        triggers = route.get("triggers", {}) or {}
        strong = tuple(
            phrase for phrase in triggers.get("strong", [])
            if _contains_phrase(normalized_prompt, phrase)
        )
        weak = tuple(
            phrase for phrase in triggers.get("weak", [])
            if _contains_phrase(normalized_prompt, phrase)
        )
        # One exact strong phrase or one explicit category term is enough to route.
        if strong or weak:
            matches.append(IntentRouteMatch(
                route_id=route["id"],
                intent=route["intent"],
                recipes=tuple(route.get("recipes", [])),
                supporting=tuple(route.get("supporting", [])),
                matched_strong=strong,
                matched_weak=weak,
            ))
    # Generic "collection" mentions should not turn a launch teaser into a
    # collection-showcase request (or a try-on montage into a launch request).
    strong_routes = {match.route_id for match in matches if match.matched_strong}
    filtered: list[IntentRouteMatch] = []
    for match in matches:
        if (
            match.route_id == "product_showcase"
            and not match.matched_strong
            and set(match.matched_weak).issubset({"collection", "pieces"})
            and "drop_launch_restock" in strong_routes
        ):
            continue
        if (
            match.route_id == "drop_launch_restock"
            and not match.matched_strong
            and set(match.matched_weak).issubset({"drop", "new collection", "launch"})
            and "product_showcase" in strong_routes
        ):
            continue
        filtered.append(match)
    return filtered


def _detect_retrieval_constraints(user_prompt: str) -> RetrievalConstraints:
    prompt = _normalize_text(user_prompt)
    single_shot_patterns = (
        r"\b(?:one|1|single)\s+(?:continuous\s+)?(?:shot|take|clip)\b",
        r"\b(?:one|1)\s+uninterrupted\s+(?:shot|take)\b",
        r"لقطة واحدة", r"مشهد واحد", r"كليب واحد", r"تصويره واحده",
    )
    single_shot = any(re.search(pattern, prompt, flags=re.UNICODE) for pattern in single_shot_patterns)
    max_shots: Optional[int] = 1 if single_shot else None

    if max_shots is None:
        match = re.search(
            r"\b(?:at most|no more than|maximum|max)\s+(\d+)\s+(?:shots?|takes?|clips?)\b",
            prompt,
        )
        if match:
            max_shots = int(match.group(1))

    return RetrievalConstraints(max_shots=max_shots, single_shot=single_shot)


def _detect_tci_intent_recipes(user_prompt: str) -> tuple[set[str], bool]:
    """Backward-compatible wrapper used by older callers/tests."""
    recipes: set[str] = set()
    for route in _detect_intent_routes(user_prompt):
        recipes.update(route.recipes)
        recipes.update(route.supporting)
    constraints = _detect_retrieval_constraints(user_prompt)
    if constraints.single_shot:
        recipes.update({"FR03", "FR12"})
    return recipes, constraints.single_shot


def _join_profile_products(profile: BusinessProfile) -> tuple[str, str]:
    names: list[str] = []
    categories: list[str] = []
    for product in getattr(profile, "products", None) or []:
        names.extend([
            getattr(product, "name", "") or "",
            " ".join(getattr(product, "features", None) or []),
        ])
        categories.append(getattr(product, "category", "") or "")
    return " ".join(names), " ".join(categories)


def _profile_text(profile: BusinessProfile) -> tuple[str, str, str, str]:
    product_text, category_text = _join_profile_products(profile)
    audience = getattr(profile, "audience", None)
    audience_text = " ".join([
        getattr(audience, "description", "") or "",
        " ".join(getattr(audience, "interests", None) or []),
    ]) if audience else ""
    identity = getattr(profile, "brand_identity", None)
    brand_text = " ".join([
        getattr(profile, "description", "") or "",
        " ".join(getattr(identity, "personality", None) or []) if identity else "",
        getattr(identity, "tone", "") or "" if identity else "",
    ])
    return product_text, category_text, audience_text, brand_text


def _coverage(query_tokens: set[str], target_tokens: set[str]) -> float:
    if not query_tokens or not target_tokens:
        return 0.0
    return len(query_tokens & target_tokens) / len(query_tokens)


def _codebook_labels(codebook: dict[str, Any], group: str, ids: list[str]) -> str:
    entries = codebook.get(group, {}) if isinstance(codebook, dict) else {}
    if not isinstance(entries, dict):
        return ""
    labels: list[str] = []
    for item_id in ids:
        entry = entries.get(item_id)
        if isinstance(entry, dict):
            labels.append(str(entry.get("label") or entry.get("name") or ""))
    return " ".join(labels)


def _score_format(
    fmt: Any,
    *,
    prompt_tokens: set[str],
    product_tokens: set[str],
    product_category_tokens: set[str],
    audience_tokens: set[str],
    brand_tokens: set[str],
    route_matches: list[IntentRouteMatch],
    constraints: RetrievalConstraints,
    codebook: dict[str, Any],
) -> Optional[CompactCandidate]:
    shot_count = fmt.production_profile.shot_count
    constraint_notes: list[str] = []

    # Explicit structure is a hard constraint, not a weak ranking preference.
    # Unknown shot count is not evidence of compatibility, so it is excluded too.
    if constraints.max_shots is not None:
        if shot_count is None or shot_count > constraints.max_shots:
            return None

    topics = _codebook_labels(codebook, "topics", fmt.classification.topic_ids)
    audiences = _codebook_labels(codebook, "audience_segments", fmt.classification.audience_ids)
    mechanisms = [
        f"{m.id}:{m.label}" if getattr(m, "label", None) else m.id
        for m in fmt.classification.mechanisms
    ]

    keyword_text = " ".join(
        list(fmt.retrieval.keywords)
        + list(fmt.classification.topic_tags)
        + list(fmt.classification.situation_tags)
        + [topics]
    )
    keyword_tokens = _tokenize(keyword_text)
    category_tokens = _tokenize(" ".join(fmt.product_fit.categories))
    excluded_category_tokens = _tokenize(" ".join(fmt.product_fit.excluded_categories or []))
    audience_target_tokens = _tokenize(
        " ".join(fmt.classification.audience_tags) + " " + audiences
    )
    use_when_tokens = _tokenize(" ".join(fmt.retrieval.use_when))
    avoid_when_tokens = _tokenize(" ".join(fmt.retrieval.avoid_when))
    description_tokens = _tokenize(
        f"{fmt.short_description} {' '.join(fmt.classification.format_tags)}"
    )
    integration_tokens = _tokenize(" ".join(fmt.product_fit.integration_opportunities or []))

    score = 0.0
    reasons: list[str] = []
    matched_intents: list[str] = []
    routing_role: Optional[str] = None

    # Intent routes are the strongest signal, and the route matrix owns these mappings.
    for route in route_matches:
        if fmt.recipe_id and fmt.recipe_id in route.recipes:
            score += route.strength
            matched_intents.append(route.intent)
            routing_role = "primary"
            reasons.append(f"primary intent route: {route.route_id} -> {fmt.recipe_id}")
        elif fmt.recipe_id and fmt.recipe_id in route.supporting:
            score += 2.5
            matched_intents.append(route.intent)
            routing_role = routing_role or "supporting"
            reasons.append(f"supporting intent route: {route.route_id} -> {fmt.recipe_id}")

    # Query relevance compares the user's words to searchable knowledge, not to
    # every arbitrary field in the record. Coverage ratios reduce length bias.
    prompt_keyword_fit = _coverage(prompt_tokens, keyword_tokens)
    if prompt_keyword_fit:
        value = 8.0 * prompt_keyword_fit
        score += value
        hits = sorted(prompt_tokens & keyword_tokens)
        reasons.append(f"prompt terms: {', '.join(hits[:4])} (+{value:.1f})")

    use_case_fit = _coverage(prompt_tokens, use_when_tokens)
    if use_case_fit:
        value = 5.0 * use_case_fit
        score += value
        hits = sorted(prompt_tokens & use_when_tokens)
        reasons.append(f"use-case fit: {', '.join(hits[:3])} (+{value:.1f})")

    description_fit = _coverage(prompt_tokens, description_tokens)
    if description_fit:
        value = 2.0 * description_fit
        score += value
        reasons.append(f"description fit (+{value:.1f})")

    audience_fit = _coverage(audience_tokens, audience_target_tokens)
    if audience_fit:
        value = 3.0 * audience_fit
        score += value
        reasons.append(f"audience alignment (+{value:.1f})")

    product_category_fit = _coverage(product_category_tokens, category_tokens)
    if product_category_fit:
        value = 3.0 * product_category_fit
        score += value
        reasons.append(f"product category fit (+{value:.1f})")

    product_keyword_hits = product_tokens & (keyword_tokens | integration_tokens)
    if product_keyword_hits:
        value = min(2.5, 0.8 * len(product_keyword_hits))
        score += value
        reasons.append(f"catalog fit: {', '.join(sorted(product_keyword_hits)[:3])} (+{value:.1f})")

    brand_context_fit = _coverage(brand_tokens, use_when_tokens | description_tokens)
    if brand_context_fit:
        value = 1.5 * brand_context_fit
        score += value
        reasons.append(f"brand context (+{value:.1f})")

    # Penalize explicit incompatibilities; do not treat one broad token as proof
    # that a format is unsuitable.
    excluded_hits = product_category_tokens & excluded_category_tokens
    if excluded_hits:
        penalty = min(8.0, 5.0 * len(excluded_hits))
        score -= penalty
        reasons.append(f"excluded product category: {', '.join(sorted(excluded_hits))} (-{penalty:.1f})")

    avoid_hits = (prompt_tokens | product_tokens | product_category_tokens) & avoid_when_tokens
    if len(avoid_hits) >= 2:
        penalty = min(5.0, 1.5 * len(avoid_hits))
        score -= penalty
        reasons.append(f"avoid-when conflict: {', '.join(sorted(avoid_hits)[:3])} (-{penalty:.1f})")

    if constraints.max_shots is not None:
        score += 4.0
        reasons.append(f"shot constraint satisfied: {shot_count} <= {constraints.max_shots} (+4.0)")

    if not reasons:
        reasons.append("no strong lexical or intent signal; retained as a fallback candidate")

    reason = "; ".join(reasons) + "."
    return CompactCandidate(
        format_id=fmt.format_id,
        recipe_id=fmt.recipe_id,
        name=fmt.format_name,
        short_description=fmt.short_description,
        mechanisms=mechanisms,
        product_integration_mode=fmt.classification.product_integration_mode,
        works_muted=fmt.classification.works_muted,
        shot_count=shot_count,
        product_categories=fmt.product_fit.categories,
        use_when=fmt.retrieval.use_when,
        avoid_when=fmt.retrieval.avoid_when,
        rights_summary=(
            f"reuse_footage={fmt.rights_and_constraints.reuse_original_footage}, "
            f"reuse_audio={fmt.rights_and_constraints.reuse_original_audio}, "
            f"safety={','.join(fmt.rights_and_constraints.safety_rules)}"
        ),
        reason_for_retrieval=reason,
        score=round(score, 3),
        intent_matches=matched_intents,
        routing_role=routing_role,
        constraint_notes=constraint_notes,
    )


def _diverse_top_k(candidates: list[CompactCandidate], top_k: int) -> list[CompactCandidate]:
    """Prefer one candidate per recipe, then fill remaining slots if needed."""
    selected: list[CompactCandidate] = []
    deferred: list[CompactCandidate] = []
    seen_recipes: set[str] = set()

    for candidate in candidates:
        recipe = candidate.recipe_id
        if recipe and recipe in seen_recipes:
            deferred.append(candidate)
            continue
        selected.append(candidate)
        if recipe:
            seen_recipes.add(recipe)
        if len(selected) >= top_k:
            return selected

    for candidate in deferred:
        if len(selected) >= top_k:
            break
        selected.append(candidate)
    return selected


def retrieve_candidate_formats(
    loader: KnowledgeLoader,
    profile: BusinessProfile,
    user_prompt: str,
    top_k: int = 5,
) -> list[CompactCandidate]:
    """Retrieve and rank compact Layer 3 candidates for the LLM selector.

    The route matrix supplies intent-to-recipe relationships. Layer 3 metadata
    supplies product, audience, use-case, production, and rights evidence. Layer 2
    and Layer 1 are deliberately not opened during this stage.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    index = loader.load_format_index()
    if not index.formats:
        raise ValueError("Layer 3 index contains no format records; retrieval cannot produce candidates.")
    codebook = index.taxonomy_codebook or {}
    route_matches = _detect_intent_routes(user_prompt)
    constraints = _detect_retrieval_constraints(user_prompt)

    product_text, product_category_text, audience_text, brand_text = _profile_text(profile)
    prompt_tokens = _tokenize(user_prompt)
    product_tokens = _tokenize(product_text)
    product_category_tokens = _tokenize(product_category_text)
    audience_tokens = _tokenize(audience_text)
    brand_tokens = _tokenize(brand_text)

    scored: list[CompactCandidate] = []
    for fmt in index.formats:
        candidate = _score_format(
            fmt,
            prompt_tokens=prompt_tokens,
            product_tokens=product_tokens,
            product_category_tokens=product_category_tokens,
            audience_tokens=audience_tokens,
            brand_tokens=brand_tokens,
            route_matches=route_matches,
            constraints=constraints,
            codebook=codebook,
        )
        if candidate is not None:
            scored.append(candidate)

    if not scored and constraints.max_shots is not None:
        constraint_name = "one shot" if constraints.single_shot else f"at most {constraints.max_shots} shots"
        raise RetrievalConstraintError(
            f"No format in the Layer 3 index satisfies the explicit {constraint_name} constraint. "
            "Add a compatible format or relax the prompt; the selector was not given incompatible candidates."
        )

    # Stable tie-breaks make repeated retrieval runs reproducible.
    scored.sort(key=lambda item: (-item.score, item.format_id))
    return _diverse_top_k(scored, top_k)
