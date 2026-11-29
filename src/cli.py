from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.ai.creative_director import VideoBlueprint
from src.config import OUTPUTS_DIR
from src.onboarding.service import load_saved_business_profile
from src.pipeline import run_creative_pipeline
from src.video.renderer import render_video_from_plan
from src.video.shot_matcher import compile_render_plan, retrieve_shots_for_blueprint


def _find_latest_blueprint() -> Path | None:
    """Return the most recently modified saved blueprint, if one exists."""
    if not OUTPUTS_DIR.is_dir():
        return None

    files = sorted(
        OUTPUTS_DIR.glob("*_blueprint.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def _read_multiline_prompt(default_prompt: str) -> str:
    """Read a pasted multi-line prompt until the user enters END on its own line.

    This avoids input() consuming only the first line of a pasted prompt and
    leaving the remaining lines to be interpreted by the shell after the CLI exits.
    Blank lines inside the prompt are preserved.
    """
    print(
        "\nEnter your video prompt. You can paste multiple lines.\n"
        "When finished, type END on a line by itself and press Enter.\n"
        "(Leave the prompt empty and type END to use the default.)\n"
    )

    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            # Accept any text already entered if stdin closes (e.g. Ctrl-D).
            print("\nInput ended.")
            break
        except KeyboardInterrupt:
            print("\nPrompt cancelled.")
            raise SystemExit(130)

        if line.strip().casefold() == "end":
            break
        lines.append(line)

    prompt = "\n".join(lines).strip()
    return prompt if prompt else default_prompt


def _load_saved_blueprint(path: Path) -> VideoBlueprint:
    """Load and validate a previously saved blueprint."""
    try:
        return VideoBlueprint.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Could not load blueprint {path}: {exc}") from exc


def main() -> None:
    brand_slug = input("Enter saved brand slug (default: go-native): ").strip() or "go-native"
    latest_bp = _find_latest_blueprint()

    blueprint: VideoBlueprint | None = None

    if latest_bp is not None:
        # Deliberately default to NO. An accidental Enter must not reuse an old,
        # possibly unrelated blueprint from a previous test.
        use_saved = input(
            f"\nLoad existing blueprint ({latest_bp.name}) and skip Step 1? [y/N]: "
        ).strip().lower()
        if use_saved in ("y", "yes"):
            blueprint = _load_saved_blueprint(latest_bp)
            print(f"Loaded blueprint: {blueprint.concept.title}")

    if blueprint is None:
        profile = load_saved_business_profile(brand_slug)
        print(f"\nLoaded brand: {profile.brand_name} ({profile.website_url})")

        default_prompt = (
            "Create an entertaining TikTok promoting Go Native as the go-to spot for "
            "local Egyptian streetwear, highlighting our unisex pieces."
        )
        user_prompt = _read_multiline_prompt(default_prompt)

        print("\n=== USER PROMPT RECEIVED ===")
        print(user_prompt)

        print("\n[1/3] Running Creative Intelligence Engine (Phases 1–6)...")
        result = run_creative_pipeline(profile=profile, user_prompt=user_prompt)
        blueprint = result.blueprint

        print("\n=== GENERATED BLUEPRINT ===")
        print(json.dumps(blueprint.model_dump(), indent=2, ensure_ascii=False))
        print(
            f"\nValidation Passed: {result.validation.passed} "
            f"(Attempts: {result.attempts})"
        )

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        blueprint_path = OUTPUTS_DIR / f"{brand_slug}_{timestamp}_blueprint.json"
        blueprint_path.write_text(
            blueprint.model_dump_json(indent=2),
            encoding="utf-8",
        )
        print(f"Blueprint saved to: {blueprint_path}")

        if not result.validation.passed:
            print(
                "\nBlueprint validation failed. The blueprint was saved for inspection, "
                "but generation has been stopped. Fix the blueprint or the validation "
                "issues before rendering."
            )
            return

        approve = input("\nApprove blueprint and generate video now? [y/N]: ").strip().lower()
        if approve not in ("y", "yes"):
            print("Video generation skipped. Exiting.")
            return

    print("\n[2/3] Searching indexed movie/b-roll shots...")
    candidates = retrieve_shots_for_blueprint(blueprint)
    if not candidates:
        raise RuntimeError("Shot retrieval returned no candidates; refusing to render.")
    print(f"  Retrieved {len(candidates)} candidate shot clips.")

    print("\n[3/3] Compiling RenderPlan & rendering 9:16 video with FFmpeg...")
    render_plan = compile_render_plan(blueprint, candidates)
    print("\n=== RENDER PLAN ===")
    print(json.dumps(render_plan.model_dump(), indent=2, ensure_ascii=False))

    video_path = render_video_from_plan(render_plan, brand_slug=brand_slug)
    print(f"\nDONE! Final video rendered at:\n  {video_path}")


if __name__ == "__main__":
    main()
