"""Deterministic checks on a VideoBlueprint (no LLM involved).

Each check returns a CheckResult. Checks that need prompt expectations (single
shot, expected recipe family) are skipped when the expectation is absent.
Several checks are expected to FAIL on the current pipeline; they are the
baseline that later steps (3 retrieval, 4 creative, 5 validator) must improve.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Optional

from src.ai.creative_director import VideoBlueprint
from src.models.business import BusinessProfile

TIME_RE = re.compile(r"(\d+):(\d+(?:\.\d+)?)")
MAX_CAPTION_WORDS = 10
MIN_SECONDS_PER_SCENE = 1.5
CLAIM_GROUNDED_RATIO = 0.7

STOPWORDS = {
    "with", "that", "this", "from", "have", "your", "their", "them", "they", "into",
    "only", "also", "than", "then", "when", "where", "while", "which", "will", "would",
    "does", "show", "shown", "shows", "such", "very", "more", "most", "some", "each",
    "close", "shot", "text", "overlay", "claim", "claims", "specific", "details",
}
BRAND_WORDS = {"native"}


@dataclass
class CheckResult:
    id: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"^\s*(text|caption|on-screen text)\s*:\s*", "", t)
    t = re.sub(r"\(optional\)", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _tokens(text: str, min_len: int = 4) -> set[str]:
    out = set()
    for tok in re.findall(r"[a-z]+", (text or "").lower()):
        if len(tok) < min_len or tok in STOPWORDS or tok in BRAND_WORDS:
            continue
        out.add(tok[:-1] if tok.endswith("s") and len(tok) > 4 else tok)
    return out


def _scene_caption(scene: Any) -> str:
    return _norm(scene.on_screen_text)


def _scene_times(blueprint: VideoBlueprint) -> list[list[float]]:
    return [
        [int(m) * 60 + float(s) for m, s in TIME_RE.findall(scene.timestamp)]
        for scene in blueprint.video.scenes
    ]


def check_timeline(bp: VideoBlueprint) -> CheckResult:
    duration = float(bp.video.duration_seconds)
    rows = _scene_times(bp)
    if any(not r for r in rows):
        return CheckResult("timeline_fits_duration", False, "unparseable scene timestamp")

    starts = [r[0] for r in rows]
    ends: list[float] = []
    for i, r in enumerate(rows):
        if len(r) > 1:
            ends.append(r[1])
        elif i + 1 < len(rows):
            ends.append(starts[i + 1])
        else:
            ends.append(duration)

    problems: list[str] = []
    for i, s in enumerate(starts):
        if s >= duration - 0.5:
            problems.append(f"scene {i + 1} starts at {s:g}s but video is {duration:g}s")
        if i and s < starts[i - 1]:
            problems.append(f"scene {i + 1} starts before scene {i}")
    for i in range(len(rows) - 1):
        if abs(ends[i] - starts[i + 1]) > 0.5:
            problems.append(f"gap/overlap between scene {i + 1} and {i + 2}")
    if abs(ends[-1] - duration) > 1.0:
        problems.append(f"last scene ends at {ends[-1]:g}s, video is {duration:g}s")
    return CheckResult("timeline_fits_duration", not problems, "; ".join(problems[:3]))


def check_pacing(bp: VideoBlueprint) -> CheckResult:
    n = len(bp.video.scenes)
    per = bp.video.duration_seconds / max(n, 1)
    ok = per >= MIN_SECONDS_PER_SCENE
    return CheckResult("scene_pacing", ok, f"{n} scenes in {bp.video.duration_seconds}s = {per:.1f}s each")


def check_caption_repeats(bp: VideoBlueprint) -> CheckResult:
    caps = [c for c in (_scene_caption(s) for s in bp.video.scenes) if c]
    dups = sorted({c for c in caps if caps.count(c) > 1})
    return CheckResult("caption_not_repeated", not dups, f"repeated: {dups}" if dups else "")


def check_caption_length(bp: VideoBlueprint) -> CheckResult:
    long_ones = [
        f"scene {i}: {len(c.split())} words"
        for i, c in enumerate((_scene_caption(s) for s in bp.video.scenes), start=1)
        if len(c.split()) > MAX_CAPTION_WORDS
    ]
    return CheckResult("caption_length", not long_ones, "; ".join(long_ones))


def check_text_list_consistent(bp: VideoBlueprint) -> CheckResult:
    caps = [c for c in (_scene_caption(s) for s in bp.video.scenes) if c]
    listed = [e for e in (_norm(x) for x in bp.video.exact_on_screen_text) if e]

    def match(a: str, b: str) -> bool:
        return a == b or a in b or b in a

    missing_in_list = [c for c in caps if not any(match(c, e) for e in listed)]
    missing_in_scenes = [e for e in listed if not any(match(e, c) for c in caps)]
    problems = []
    if missing_in_list:
        problems.append(f"scene text not in exact_on_screen_text: {missing_in_list[:2]}")
    if missing_in_scenes:
        problems.append(f"listed text not in any scene: {missing_in_scenes[:2]}")
    return CheckResult("text_list_consistent", not problems, "; ".join(problems))


def check_dialogue_in_scenes(bp: VideoBlueprint) -> CheckResult:
    corpus = " | ".join(
        _norm(" ".join([s.audio, s.action, s.on_screen_text, s.visual]))
        for s in bp.video.scenes
    )
    orphans = []
    for line in bp.video.dialogue_or_voiceover:
        words = _norm(line).split()
        if not words:
            continue
        probe = " ".join(words[: min(5, len(words))])
        if probe not in corpus:
            orphans.append(line[:50])
    return CheckResult("dialogue_in_scenes", not orphans, f"not in any scene: {orphans[:2]}" if orphans else "")


def check_reasoning_evidence(bp: VideoBlueprint) -> CheckResult:
    bad = [
        f"scene {i}"
        for i, s in enumerate(bp.video.scenes, start=1)
        if re.search(r"\bSF\d{2}\b", f"{s.reasoning} {s.purpose}")
    ]
    return CheckResult("reasoning_not_rule_ids", not bad, f"safety rule IDs used as creative reasoning in {bad}" if bad else "")


def check_cited_posts(bp: VideoBlueprint) -> CheckResult:
    texts = [f"{s.reasoning} {s.purpose}" for s in bp.video.scenes]
    texts += [f"{d.why} {d.evidence_source}" for d in bp.decision_log]
    cited = set(re.findall(r"\bP\d{2}\b", " ".join(texts)))
    undeclared = sorted(cited - set(bp.references.source_post_ids))
    return CheckResult("cited_posts_declared", not undeclared, f"cited but not in references: {undeclared}" if undeclared else "")


def _profile_corpus(profile: BusinessProfile) -> str:
    parts = [profile.description, profile.brand_name]
    for p in profile.products:
        parts += [p.name, p.category, p.price or "", *p.features]
    a = profile.website_brand_analysis
    if a:
        parts += [a.brand_story_and_positioning, a.price_positioning, *a.aesthetic_and_visual_vibe,
                  *a.core_product_categories, *a.key_differentiators, a.brand_voice_observed]
    parts += [profile.audience.description, *profile.audience.interests]
    return " ".join(parts)


def check_product_on_screen(bp: VideoBlueprint, profile: BusinessProfile) -> CheckResult:
    product_tokens = set()
    for p in profile.products:
        product_tokens |= _tokens(f"{p.name} {p.category}")
    if not product_tokens:
        return CheckResult("product_on_screen", True, "profile has no products; skipped")
    if not bp.product_role.shown.strip():
        return CheckResult("product_on_screen", False, "product_role.shown is empty")
    visual_tokens = set()
    for s in bp.video.scenes:
        visual_tokens |= _tokens(f"{s.visual} {s.action}")
    hit = product_tokens & visual_tokens
    return CheckResult("product_on_screen", bool(hit), "" if hit else "no product word in any scene visual/action")


def check_claims_grounded(bp: VideoBlueprint, profile: BusinessProfile) -> CheckResult:
    claimed = _tokens(bp.product_role.claimed)
    if not claimed:
        return CheckResult("product_claims_grounded", True, "no claims")
    known = _tokens(_profile_corpus(profile))
    ungrounded = sorted(claimed - known)
    ratio = 1 - len(ungrounded) / len(claimed)
    return CheckResult(
        "product_claims_grounded",
        ratio >= CLAIM_GROUNDED_RATIO,
        f"words not found in brand profile: {ungrounded}" if ungrounded else "",
    )


def check_single_format(bp: VideoBlueprint) -> CheckResult:
    n = len(bp.references.format_ids)
    return CheckResult("single_format_reference", n == 1, f"{n} formats cited")


def check_single_shot(bp: VideoBlueprint) -> CheckResult:
    n = len(bp.video.scenes)
    return CheckResult("single_shot_respected", n == 1, f"{n} scenes")


def check_expected_family(bp: VideoBlueprint, expected: list[str]) -> CheckResult:
    got = set(bp.references.recipe_ids)
    return CheckResult("expected_format_family", bool(got & set(expected)), f"got {sorted(got)}, wanted one of {expected}")


def run_checks(
    blueprint: VideoBlueprint,
    profile: BusinessProfile,
    expect: Optional[dict[str, Any]] = None,
) -> list[CheckResult]:
    expect = expect or {}
    results = [
        check_timeline(blueprint),
        check_pacing(blueprint),
        check_caption_repeats(blueprint),
        check_caption_length(blueprint),
        check_text_list_consistent(blueprint),
        check_dialogue_in_scenes(blueprint),
        check_reasoning_evidence(blueprint),
        check_cited_posts(blueprint),
        check_product_on_screen(blueprint, profile),
        check_claims_grounded(blueprint, profile),
        check_single_format(blueprint),
    ]
    if expect.get("single_shot"):
        results.append(check_single_shot(blueprint))
    if expect.get("recipes"):
        results.append(check_expected_family(blueprint, expect["recipes"]))
    return results