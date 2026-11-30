"""Checklist judge using a local Ollama model.

One tiny yes/no call per question (small models are far more reliable on
narrow questions than on "rate this 1-10"). The model must quote evidence
BEFORE answering, and is told to say "no" when unsure. Calibrate it against
your own labels with `python -m evals.run_eval calibrate` before trusting it.
"""
from __future__ import annotations

import json
from typing import Any, Literal

import ollama
from pydantic import BaseModel, Field

from src.ai.creative_director import VideoBlueprint
from src.config import OLLAMA_MODEL
from src.models.business import BusinessProfile

CHECKLIST: list[tuple[str, str]] = [
    (
        "punchline",
        "Does the video have a clear punchline (a surprise, reversal or contrast) that can be "
        "stated in one sentence and is NOT just a description of the product or of someone wearing it?",
    ),
    (
        "setup_fast",
        "Would a viewer understand the situation within 2 seconds from the first caption and "
        "first visual alone?",
    ),
    (
        "captions_dont_narrate",
        "Are the on-screen captions free of text that explains or narrates the joke or praises "
        "the performer (for example 'she is ready to strut' or 'still the queen')? Answer yes only "
        "if every caption just sets up or labels the situation.",
    ),
    (
        "relatable",
        "Is the situation a specific everyday moment that a young adult in the target audience "
        "would recognise from their own life?",
    ),
    (
        "product_in_joke",
        "Is the product part of WHY the joke works, rather than just being worn or shown while an "
        "unrelated joke plays?",
    ),
    (
        "consistent",
        "Are scenes, captions, dialogue and audio consistent with each other: no line spoken by "
        "someone who is not in the scene, and no scene that contradicts the previous one?",
    ),
]

JUDGE_SYSTEM = """You are a strict editor of short-form comedy and marketing videos.
You will be given a compact video plan and ONE yes/no question about it.
Rules:
- Use only the text provided. Do not assume anything that is not written.
- First write 'evidence': one or two sentences quoting or pointing at the exact plan text that decides the answer.
- Then write 'answer': 'yes' only if the evidence clearly supports it. If unsure, answer 'no'.
Return JSON only."""


class JudgeAnswer(BaseModel):
    evidence: str = Field(description="Quote or point at the plan text that decides the answer.")
    answer: Literal["yes", "no"]


def compact_plan(blueprint: VideoBlueprint, profile: BusinessProfile, user_prompt: str) -> dict[str, Any]:
    """Only the creative content, never the 60-field bookkeeping."""
    return {
        "brand": {
            "name": profile.brand_name,
            "audience": profile.audience.description,
            "tone": profile.brand_identity.tone,
        },
        "request": user_prompt,
        "idea": {
            "title": blueprint.concept.title,
            "core_idea": blueprint.concept.core_idea,
            "situation": blueprint.concept.specific_situation,
        },
        "duration_seconds": blueprint.video.duration_seconds,
        "scenes": [
            {
                "time": s.timestamp,
                "visual": s.visual,
                "action": s.action,
                "caption": s.on_screen_text,
                "audio": s.audio,
            }
            for s in blueprint.video.scenes
        ],
        "dialogue": blueprint.video.dialogue_or_voiceover,
        "product": {
            "shown": blueprint.product_role.shown,
            "ending": blueprint.product_role.ending_and_cta,
        },
    }


def judge_blueprint(
    blueprint: VideoBlueprint,
    profile: BusinessProfile,
    user_prompt: str,
    model: str = OLLAMA_MODEL,
) -> list[dict[str, str]]:
    plan = compact_plan(blueprint, profile, user_prompt)
    out: list[dict[str, str]] = []
    for qid, question in CHECKLIST:
        payload = {"plan": plan, "question": question}
        try:
            resp = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": json.dumps(payload, indent=2, ensure_ascii=False)},
                ],
                format=JudgeAnswer.model_json_schema(),
                think=False,
                options={"temperature": 0, "seed": 7},
            )
            parsed = JudgeAnswer.model_validate_json(resp["message"]["content"])
            out.append({"id": qid, "answer": parsed.answer, "evidence": parsed.evidence})
        except Exception as exc:  # keep the run going; error answers are excluded from the score
            out.append({"id": qid, "answer": "error", "evidence": str(exc)[:200]})
    return out