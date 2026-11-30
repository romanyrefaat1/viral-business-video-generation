"""Run with:  python -m pytest evals/test_checks.py -q"""
import json

from src.ai.creative_director import VideoBlueprint
from src.models.business import AudienceProfile, BrandIdentity, BusinessProfile, ProductItem

from evals import run_eval
from evals.checks import run_checks


def make_profile() -> BusinessProfile:
    return BusinessProfile(
        brand_name="Go Native",
        description="Local Egyptian streetwear with unisex cuts.",
        products=[ProductItem(name="Women's Oversized Jacket", category="outerwear", features=["oversized fit"])],
        audience=AudienceProfile(description="Young adults in Egypt", interests=["streetwear"]),
        brand_identity=BrandIdentity(personality=["modern"], tone="casual"),
    )


def scene(ts, visual="woman in oversized jacket in living room", action="walks", text="", audio="beat",
          reasoning="Contrast between grand walk and mundane room.", purpose="setup"):
    return dict(timestamp=ts, visual=visual, action=action, camera="fixed", on_screen_text=text, audio=audio,
                purpose=purpose, reasoning=reasoning, evidence_basis="INF")


def make_blueprint(scenes, duration=9, exact=None, dialogue=None, claimed="oversized fit",
                   format_ids=("f1",), recipe_ids=("FR04",)) -> VideoBlueprint:
    return VideoBlueprint.model_validate({
        "constraints": {"primary_visual_requirement": "woman in jacket"},
        "concept": {"title": "T", "core_idea": "c", "creative_mechanism": "m", "target_audience": "a",
                    "specific_situation": "s", "emotional_trigger": "e", "why_it_works": "w",
                    "product_integration_strategy": "p"},
        "references": {"format_ids": list(format_ids), "recipe_ids": list(recipe_ids), "source_post_ids": ["P02"],
                       "mechanism_ids": ["M18"], "topic_ids": ["T06"], "social_frame_ids": ["S02"],
                       "emotion_ids": ["E01"], "marketing_role_ids": ["R02"], "audience_ids": ["AU01"],
                       "product_integration_mode": "PI02", "safety_rule_ids": ["SF02"]},
        "video": {"duration_seconds": duration,
                  "hook": {"opening_frame": "o", "premise_under_2s_check": "p", "muted_legibility": "works_muted",
                           "muted_explanation": "m", "hook_principle_ids": ["H01"]},
                  "scenes": scenes, "exact_on_screen_text": exact or [], "dialogue_or_voiceover": dialogue or []},
        "product_role": {"mode": "PI02", "shown": "oversized jacket", "claimed": claimed, "not_claimed": "n",
                         "ending_and_cta": "e"},
        "originality": {"target_level": "L3", "axes_changed_count": 3,
                        "axes_changed_breakdown": ["a", "b", "c"], "red_flag_check_passed": True},
        "decision_log": [{"decision": "d", "why": "w", "intended_effect": "i", "if_changed": "x",
                          "principle_id": "FR04", "evidence_source": "P02 [OBS]", "evidence_label": "OBS"}] * 3,
        "production": {"required_assets": ["a"], "real_footage": ["r"], "ai_generation": [],
                       "audio_instructions": [], "editing_instructions": [], "difficulty_rating": 2,
                       "rights_and_safety_notes": [], "assumptions_to_test": ["t"]},
    })


def by_id(results):
    return {r.id: r for r in results}


def test_flawed_blueprint_fails_expected_checks():
    bp = make_blueprint(
        scenes=[
            scene("0:00.00", text="When my sister sees my new suit collection"),
            scene("0:02.00", text="She's ready to strut her stuff!"),
            scene("0:05.00", text="When my sister sees my new suit collection",
                  reasoning="Creates suspense like P04 and (SF08)."),
            scene("0:09.00", text="Still the queen of the runway."),
        ],
        duration=9,
        exact=["When my sister sees my new suit collection"],
        dialogue=["What... are... those?"],
        claimed="Egyptian-inspired heritage design",
        format_ids=("f1", "f2"),
    )
    r = by_id(run_checks(bp, make_profile()))
    assert not r["timeline_fits_duration"].passed          # last scene starts at 9s of 9s
    assert not r["caption_not_repeated"].passed
    assert not r["text_list_consistent"].passed            # other captions missing from exact list
    assert not r["dialogue_in_scenes"].passed
    assert not r["reasoning_not_rule_ids"].passed
    assert not r["cited_posts_declared"].passed            # P04 not declared
    assert not r["product_claims_grounded"].passed
    assert not r["single_format_reference"].passed
    assert r["product_on_screen"].passed


def test_clean_blueprint_passes_everything():
    bp = make_blueprint(
        scenes=[
            scene("0:00-0:02", text="My sister every time I wear it"),
            scene("0:02-0:06", text="", action="she strides across the living room"),
            scene("0:06-0:08", text="", action="she sits down without looking up", audio="beat drops"),
        ],
        duration=8,
        exact=["My sister every time I wear it"],
    )
    results = run_checks(bp, make_profile(), {"recipes": ["FR04", "FR05"]})
    failed = [r for r in results if not r.passed]
    assert not failed, [(f.id, f.detail) for f in failed]


def test_single_shot_expectation():
    bp = make_blueprint([scene("0:00-0:02"), scene("0:02-0:04")], duration=4)
    r = by_id(run_checks(bp, make_profile(), {"single_shot": True}))
    assert not r["single_shot_respected"].passed


def test_aggregate_and_compare(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "judge_blueprint", lambda *a, **k: [
        {"id": "punchline", "answer": "yes", "evidence": "x"},
        {"id": "consistent", "answer": "no", "evidence": "y"},
        {"id": "relatable", "answer": "error", "evidence": "boom"},
    ])
    profile = make_profile()
    good = make_blueprint([scene("0:00-0:04", text="Short caption"), scene("0:04-0:08")], duration=8,
                          exact=["Short caption"])
    item = {"id": "a", "prompt": "p", "tags": [], "expect": {}}
    rec = run_eval.evaluate_blueprint(item=item, blueprint=good, profile=profile, use_judge=True,
                                      judge_model="x", validator_passed=True, attempts=1, seconds=2.0)
    assert rec["judge_score"] == 0.5            # error answer excluded
    crash = run_eval.failed_item({"id": "b", "prompt": "p", "tags": [], "expect": {}}, "boom", 1.0)
    items = [rec, crash]
    m = run_eval.aggregate(items)
    assert m["crashed"] == 1 and m["mean_score"] == round((rec["score"] + 0) / 2, 3)

    run_eval.write_results(tmp_path / "a", {"created": "t"}, items)
    run_eval.write_results(tmp_path / "b", {"created": "t"}, [rec])
    args = type("A", (), {"baseline": str(tmp_path / "a" / "results.json"),
                          "new": str(tmp_path / "b" / "results.json")})
    run_eval.cmd_compare(args)
    out = capsys.readouterr().out
    assert "mean_score" in out and "regressions" in out
    run_eval.write_report(tmp_path / "b", json.loads((tmp_path / "b" / "results.json").read_text()))
    assert (tmp_path / "b" / "report.md").exists()