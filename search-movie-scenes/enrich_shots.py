from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import ollama
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SHOTS_MANIFEST_DIR = ROOT / "data" / "shots"
SHOT_CLIPS_DIR = ROOT / "data" / "shot_clips"
SHOT_METADATA_DIR = ROOT / "data" / "shot_metadata"

DEFAULT_VISION_MODEL = "qwen2.5vl:7b"


class ShotVisualMetadata(BaseModel):
    visual_description: str = Field(
        ...,
        description="1-2 concrete sentences describing exactly what is visible in the frame(s).",
    )
    subjects: list[str] = Field(
        ...,
        description="Required list of observable people/subjects (e.g. ['man'], ['woman', 'man'], or [] ONLY if no people appear).",
    )
    clothing: list[str] = Field(
        ...,
        description="Required list of visible garments/accessories (e.g. ['dark business suit', 'purple dress'], or [] ONLY if none appear).",
    )
    actions: list[str] = Field(
        ...,
        description="Required list of observable physical actions (e.g. ['holding menu', 'talking'], or [] ONLY if static).",
    )
    expressions: list[str] = Field(
        ...,
        description="Required list of facial expressions/emotions (e.g. ['confused', 'smiling', 'serious'], or [] ONLY if faces are not visible).",
    )
    setting: str = Field(
        ...,
        description="Required brief physical location (e.g. 'restaurant', 'office boardroom', 'title screen').",
    )
    shot_type: str = Field(
        ...,
        description="Required camera framing (e.g. 'close-up', 'medium shot', 'wide shot', 'over-the-shoulder').",
    )


VISION_SYSTEM_PROMPT = """You are a precise film-shot visual tagger for a video-editing retrieval engine.
Inspect the provided keyframe(s) from a single movie shot and populate EVERY field in the JSON schema based ONLY on what is literally visible.

Rules:
1. NEVER leave `subjects`, `clothing`, `actions`, `expressions`, `setting`, or `shot_type` empty when people, clothes, actions, or a setting are visible in the frame.
2. Only use `[]` for `subjects`, `clothing`, `actions`, or `expressions` when the shot is purely a blank screen, title text, or an inanimate close-up (such as a plate of food).
3. Do NOT guess actor or character names that are not visually obvious.
4. Example output for a restaurant shot with a man and woman:
{
  "visual_description": "A woman in a purple dress and a man in a dark suit are seated at a restaurant table looking at a menu.",
  "subjects": ["woman", "man"],
  "clothing": ["purple dress", "dark suit"],
  "actions": ["sitting", "holding menu", "looking at menu"],
  "expressions": ["confused", "neutral"],
  "setting": "restaurant",
  "shot_type": "medium shot"
}
5. Return valid JSON matching the requested schema."""


def _ensure_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("ffmpeg was not found on PATH. Install it with: brew install ffmpeg")
    return ffmpeg_bin


def _normalize_manifest_records(manifest_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Read either canonical movie manifests (movie_1.json) or legacy 'test' manifest into a uniform list."""
    movie_id = manifest_path.stem
    raw_records = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list):
        raise ValueError(f"Expected JSON list in {manifest_path}")

    normalized: list[dict[str, Any]] = []
    for rec in raw_records:
        shot_id = str(rec["shot_id"])
        start = float(rec["start"])
        end = float(rec["end"])
        source_file = str(rec.get("source_file") or rec.get("source") or "")
        # Canonical path: search-movie-scenes/data/shot_clips/<movie_id>/<shot_id>.mp4
        clip_path = rec.get("clip_path") or str(
            (SHOT_CLIPS_DIR / movie_id / f"{shot_id}.mp4").resolve()
        )
        normalized.append(
            {
                "movie_id": str(rec.get("movie_id") or movie_id),
                "movie_name": str(rec.get("movie_name") or Path(source_file).stem or movie_id),
                "shot_id": shot_id,
                "start": start,
                "end": end,
                "duration": round(max(0.1, end - start), 3),
                "clip_path": clip_path,
                "source_file": source_file,
            }
        )
    return movie_id, normalized



def _extract_keyframes(
    ffmpeg_bin: str,
    shot: dict[str, Any],
    work_dir: Path,
) -> list[Path]:
    """Extract a midpoint frame or a two-frame contact sheet from one shot."""
    clip_file = Path(shot["clip_path"])
    duration = float(shot["duration"])
    out_jpg = work_dir / f"{shot['shot_id']}_sheet.jpg"

    if clip_file.is_file():
        video_input = str(clip_file)
        source_start = 0.0
    else:
        src_path = Path(shot["source_file"])
        if not src_path.is_absolute():
            src_path = (ROOT / src_path).resolve()

        if not src_path.is_file():
            raise FileNotFoundError(
                f"Neither clip nor source file found for {shot['shot_id']}"
            )

        video_input = str(src_path)
        source_start = float(shot["start"])

    out_jpg.unlink(missing_ok=True)

    if duration <= 3.5:
        # One midpoint frame.
        midpoint = source_start + duration * 0.5

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-ss", f"{max(0.0, midpoint):.3f}",
            "-i", video_input,
            "-map", "0:v:0",
            "-vf", "scale=640:-2",
            "-frames:v", "1",
            "-q:v", "4",
            str(out_jpg),
        ]

    else:
        # Two independently sought frames at 25% and 75%.
        t1 = source_start + duration * 0.25
        t2 = source_start + duration * 0.75

        vf = (
            "[0:v]select='eq(n,0)',setpts=PTS-STARTPTS,"
            "scale=640:-2[a];"
            "[1:v]select='eq(n,0)',setpts=PTS-STARTPTS,"
            "scale=640:-2[b];"
            "[a][b]hstack=inputs=2[out]"
        )

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel", "error",
            "-y",

            # First frame: 25%
            "-ss", f"{max(0.0, t1):.3f}",
            "-i", video_input,

            # Second frame: 75%
            "-ss", f"{max(0.0, t2):.3f}",
            "-i", video_input,

            "-filter_complex", vf,
            "-map", "[out]",
            "-frames:v", "1",
            "-an",
            "-q:v", "4",
            str(out_jpg),
        ]

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )

    if (
        res.returncode != 0
        or not out_jpg.is_file()
        or out_jpg.stat().st_size == 0
    ):
        raise RuntimeError(
            f"FFmpeg failed to extract keyframes for {shot['shot_id']}:\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr: {res.stderr[-2000:]}"
        )

    return [out_jpg]


def _describe_shot_with_vlm(
    frame_paths: list[Path],
    movie_name: str,
    model: str,
) -> ShotVisualMetadata:
    """Call local Ollama vision model to produce structured visual metadata."""
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Source film: '{movie_name}'. If the image shows two side-by-side panels, "
                    "they represent the start (left) and end (right) of the same continuous shot. "
                    "Describe what is visible and populate subjects, clothing, actions, expressions, setting, and shot_type."
                ),
                "images": [str(p) for p in frame_paths],
            },
        ],
        format=ShotVisualMetadata.model_json_schema(),
        options={"temperature": 0.1},
    )
    return ShotVisualMetadata.model_validate_json(response["message"]["content"])


def _has_incomplete_tags(record: dict[str, Any]) -> bool:
    """Detect older cached records where visual_description exists but structured lists/fields were left empty."""
    desc = str(record.get("visual_description") or "").lower()
    if not desc:
        return True
    has_no_tags = (
        not record.get("subjects")
        and not record.get("clothing")
        and not record.get("actions")
        and not record.get("expressions")
    )
    mentions_person_or_scene = any(
        word in desc
        for word in ("man", "woman", "person", "people", "waiter", "crowd", "suit", "dress", "tuxedo", "shirt", "plate", "room", "table")
    )
    return has_no_tags and mentions_person_or_scene


def enrich_manifest(
    manifest_path: Path,
    model: str = DEFAULT_VISION_MODEL,
    force: bool = False,
    limit: int | None = None,
) -> Path:
    """Enrich all shots in one manifest JSON and save sidecar metadata JSON."""
    ffmpeg_bin = _ensure_ffmpeg()
    SHOT_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    movie_id, shots = _normalize_manifest_records(manifest_path)
    out_path = SHOT_METADATA_DIR / f"{movie_id}.json"

    existing_by_id: dict[str, dict[str, Any]] = {}
    if out_path.is_file() and not force:
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_by_id = loaded
        except json.JSONDecodeError:
            existing_by_id = {}

    to_process = shots[:limit] if limit else shots
    total = len(to_process)
    newly_enriched = 0

    print(f"\n=== Enriching '{movie_id}' ({total} shots | cached: {len(existing_by_id)}) ===")

    with tempfile.TemporaryDirectory(prefix=f"enrich_{movie_id}_") as tmp:
        work_dir = Path(tmp)

        for idx, shot in enumerate(to_process, start=1):
            sid = shot["shot_id"]
            cached_rec = existing_by_id.get(sid)
            if cached_rec is not None and not force and not _has_incomplete_tags(cached_rec):
                continue

            try:
                frames = _extract_keyframes(ffmpeg_bin, shot, work_dir)
                meta = _describe_shot_with_vlm(frames, shot["movie_name"], model=model)
                existing_by_id[sid] = {
                    "shot_id": sid,
                    "movie_id": movie_id,
                    "movie_name": shot["movie_name"],
                    **meta.model_dump(),
                }
                newly_enriched += 1
                print(
                    f"  [{idx}/{total}] {sid}: subjects={meta.subjects} | clothing={meta.clothing} | {meta.visual_description[:70]}..."
                )

                # Incremental checkpoint after every shot
                out_path.write_text(
                    json.dumps(existing_by_id, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception as exc:
                print(f"  [{idx}/{total}] {sid} FAILED: {exc}")

    print(f"Saved {len(existing_by_id)} enriched shot records to {out_path} (+{newly_enriched} updated)")
    return out_path


def enrich_all_manifests(
    movie_id: str | None = None,
    model: str = DEFAULT_VISION_MODEL,
    force: bool = False,
    limit: int | None = None,
) -> list[Path]:
    """Enrich either one specific movie_id or every manifest in data/shots/."""
    if not SHOTS_MANIFEST_DIR.is_dir():
        raise FileNotFoundError(f"Manifests directory not found: {SHOTS_MANIFEST_DIR}")

    if movie_id:
        target = SHOTS_MANIFEST_DIR / f"{movie_id}.json"
        if not target.is_file():
            raise FileNotFoundError(f"Manifest not found: {target}")
        return [enrich_manifest(target, model=model, force=force, limit=limit)]

    manifests = sorted(SHOTS_MANIFEST_DIR.glob("*.json"))
    if not manifests:
        raise FileNotFoundError(f"No manifest JSON files found in {SHOTS_MANIFEST_DIR}")

    outputs: list[Path] = []
    for manifest_path in manifests:
        outputs.append(enrich_manifest(manifest_path, model=model, force=force, limit=limit))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich indexed movie shots with VLM visual metadata")
    parser.add_argument("--movie-id", type=str, default=None, help="Specific movie_id manifest to enrich (e.g. movie_1)")
    parser.add_argument("--model", type=str, default=DEFAULT_VISION_MODEL, help="Ollama vision model name")
    parser.add_argument("--force", action="store_true", help="Re-enrich shots even if already cached")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N shots")
    args = parser.parse_args()

    enrich_all_manifests(
        movie_id=args.movie_id,
        model=args.model,
        force=args.force,
        limit=args.limit,
    )