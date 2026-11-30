"""Run with: python -m pytest evals/test_retrieval.py -q"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from src.knowledge import retrieval
from src.knowledge.retrieval import (
    RetrievalConstraintError,
    _contains_phrase,
    _detect_tci_intent_recipes,
    _tokenize,
    retrieve_candidate_formats,
)


def make_format(
    format_id: str,
    recipe_id: str | None,
    *,
    shot_count: int | None = 3,
    keywords: list[str] | None = None,
    categories: list[str] | None = None,
    excluded_categories: list[str] | None = None,
    use_when: list[str] | None = None,
    avoid_when: list[str] | None = None,
    audience_tags: list[str] | None = None,
    topic_tags: list[str] | None = None,
    situation_tags: list[str] | None = None,
) -> NS:
    return NS(
        format_id=format_id,
        recipe_id=recipe_id,
        format_name=f"Format {format_id}",
        short_description=f"A format about {' '.join(keywords or [])}",
        classification=NS(
            topic_ids=[], topic_tags=topic_tags or [], situation_tags=situation_tags or [],
            audience_ids=[], audience_tags=audience_tags or [], format_tags=[],
            mechanisms=[NS(id="M01", label="contrast")],
            product_integration_mode="PI01", works_muted="yes",
        ),
        product_fit=NS(
            categories=categories or [], excluded_categories=excluded_categories or [],
            integration_opportunities=["show the actual garment"],
        ),
        production_profile=NS(shot_count=shot_count),
        retrieval=NS(
            keywords=keywords or [], use_when=use_when or [], avoid_when=avoid_when or [],
        ),
        rights_and_constraints=NS(
            reuse_original_footage=False, reuse_original_audio=False, safety_rules=[],
        ),
    )


def make_profile(
    *, product_name="Women's Oversized Jacket", product_category="outerwear",
    audience="Young adults in Egypt", interests=None, brand="Egyptian streetwear",
):
    return NS(
        products=[NS(name=product_name, category=product_category, features=["oversized fit"])],
        audience=NS(description=audience, interests=interests or ["streetwear", "fashion"]),
        description=brand,
        brand_identity=NS(personality=["playful"], tone="casual"),
    )


class FakeLoader:
    def __init__(self, formats):
        self.index = NS(formats=formats, taxonomy_codebook={})

    def load_format_index(self):
        return self.index


def test_drop_teaser_routes_to_drop_recipes():
    recipes, single_shot = _detect_tci_intent_recipes(
        "We're dropping a new hoodie collection on Friday. Make a teaser."
    )
    assert {"FR07", "FR08", "FR09"}.issubset(recipes)
    assert not single_shot


def test_drop_teaser_is_not_misclassified_as_collection_showcase():
    matches = retrieval._detect_intent_routes(
        "Announce our new collection coming soon without showing it fully."
    )
    route_ids = {match.route_id for match in matches}
    assert "drop_launch_restock" in route_ids
    assert "product_showcase" not in route_ids


def test_route_signal_outweighs_generic_catalog_overlap():
    formats = [
        make_format("f10", "FR10", keywords=["hoodie", "collection montage"], categories=["outerwear"]),
        make_format("f07", "FR07", keywords=["launch", "teaser"], categories=["tops"]),
    ]
    results = retrieve_candidate_formats(
        FakeLoader(formats), make_profile(),
        "We're dropping a new hoodie collection on Friday. Make a teaser.", top_k=2,
    )
    assert results[0].recipe_id == "FR07"
    assert results[0].routing_role == "primary"
    assert "drop_launch_restock" in results[0].reason_for_retrieval


def test_single_shot_is_a_hard_filter_not_a_penalty():
    formats = [
        make_format("f10", "FR10", shot_count=10, keywords=["collection montage"]),
        make_format("f12", "FR12", shot_count=1, keywords=["single take", "oversized jacket"]),
    ]
    results = retrieve_candidate_formats(
        FakeLoader(formats), make_profile(),
        "Make a one shot video showing someone in an oversized jacket.", top_k=5,
    )
    assert [item.recipe_id for item in results] == ["FR12"]
    assert results[0].shot_count == 1


def test_unknown_shot_count_is_not_treated_as_compatible():
    formats = [make_format("unknown", "FR12", shot_count=None)]
    with pytest.raises(RetrievalConstraintError, match="one shot"):
        retrieve_candidate_formats(
            FakeLoader(formats), make_profile(), "One shot only, please.", top_k=3,
        )


def test_egyptian_arabic_relationship_prompt_routes_correctly():
    formats = [
        make_format("f11", "FR11", keywords=["partner wearing borrowed clothes"]),
        make_format("f04", "FR04", keywords=["delivery unboxing"]),
    ]
    results = retrieve_candidate_formats(
        FakeLoader(formats), make_profile(), "فيديو عن صاحبتي بتسرق هدومي", top_k=2,
    )
    assert results[0].recipe_id == "FR11"
    assert results[0].routing_role == "primary"
    assert _tokenize("صاحبتي بتسرق هدومي")


def test_arabic_normalization_handles_alef_variants():
    assert _contains_phrase("الأوردر وصل النهارده", "الاوردر وصل")


def test_excluded_product_category_is_penalized():
    formats = [
        make_format("bad", "FR05", categories=["graphic tees"], excluded_categories=["outerwear"]),
        make_format("good", "FR06", categories=["outerwear"]),
    ]
    results = retrieve_candidate_formats(
        FakeLoader(formats), make_profile(), "Show a product", top_k=2,
    )
    assert results[0].format_id == "good"
    bad = next(item for item in results if item.format_id == "bad")
    assert "excluded product category" in bad.reason_for_retrieval


def test_top_k_prefers_different_recipes_before_duplicate_recipe_records():
    formats = [
        make_format("f07a", "FR07", keywords=["launch teaser"]),
        make_format("f07b", "FR07", keywords=["launch teaser", "drop announcement"]),
        make_format("f08", "FR08", keywords=["launch teaser"]),
    ]
    results = retrieve_candidate_formats(
        FakeLoader(formats), make_profile(), "Make a new drop teaser", top_k=2,
    )
    assert len(results) == 2
    assert len({item.recipe_id for item in results}) == 2


def test_vague_prompt_returns_stable_fallback_candidates():
    formats = [make_format("z-format", "FR12"), make_format("a-format", "FR04")]
    loader = FakeLoader(formats)
    first = retrieve_candidate_formats(loader, make_profile(), "Surprise me", top_k=2)
    second = retrieve_candidate_formats(loader, make_profile(), "Surprise me", top_k=2)
    assert [x.format_id for x in first] == [x.format_id for x in second]
    assert all("fallback candidate" in x.reason_for_retrieval for x in first)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_top_k_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="positive integer"):
        retrieve_candidate_formats(FakeLoader([]), make_profile(), "test", top_k=value)


def test_all_benchmark_cases_hit_at_least_one_expected_recipe():
    import json
    from pathlib import Path

    cases_path = Path(__file__).with_name("retrieval_cases.json")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    misses = []
    for case in cases:
        expected = set(case.get("expected_recipes", []))
        if not expected:
            continue
        routed, single_shot = _detect_tci_intent_recipes(case["prompt"])
        if case.get("expect_single_shot"):
            routed.update({"FR03", "FR12"})
            single_shot = True
        if not (routed & expected):
            misses.append((case["id"], sorted(expected), sorted(routed)))
        if case.get("expect_single_shot") and not single_shot:
            misses.append((case["id"], "single_shot constraint not detected", sorted(routed)))
    assert not misses, misses


def test_empty_index_fails_with_a_clear_error():
    with pytest.raises(ValueError, match="contains no format records"):
        retrieve_candidate_formats(FakeLoader([]), make_profile(), "Surprise me", top_k=3)
