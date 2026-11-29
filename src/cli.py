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
    if not OUTPUTS_DIR.is_dir():
        return None
    files = sorted(
        OUTPUTS_DIR.glob("*_blueprint.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def main() -> None:
    brand_slug = input("Enter saved brand slug (default: go-native): ").strip() or "go-native"
    latest_bp = _find_latest_blueprint()

    blueprint: VideoBlueprint | None = None

    if latest_bp is not None:
        use_saved = input(
            f"\nLoad existing blueprint ({latest_bp.name}) and skip Step 1? [Y/n]: "
        ).strip().lower()
        if use_saved in ("", "y", "yes"):
            blueprint = VideoBlueprint.model_validate_json(
                latest_bp.read_text(encoding="utf-8")
            )
            print(f"Loaded blueprint: {blueprint.concept.title}")

    if blueprint is None:
        profile = load_saved_business_profile(brand_slug)
        print(f"\nLoaded brand: {profile.brand_name} ({profile.website_url})")

        default_prompt = (
            "Create an entertaining TikTok promoting Go Native as the go-to spot for "
            "local Egyptian streetwear, highlighting our unisex pieces."
        )
        user_prompt = (
            input("\nEnter video prompt (or press Enter for default):\n> ").strip()
            or default_prompt
        )

        print("\n[1/3] Running Creative Intelligence Engine (Phases 1–6)...")
        result = run_creative_pipeline(profile=profile, user_prompt=user_prompt)
        blueprint = result.blueprint

        print("\n=== GENERATED BLUEPRINT ===")
        print(json.dumps(blueprint.model_dump(), indent=2))
        print(f"\nValidation Passed: {result.validation.passed} (Attempts: {result.attempts})")

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        blueprint_path = OUTPUTS_DIR / f"{brand_slug}_{ts}_blueprint.json"
        blueprint_path.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
        print(f"Blueprint saved to: {blueprint_path}")

        approve = input("\nApprove blueprint and generate video now? [y/N]: ").strip().lower()
        if approve != "y":
            print("Video generation skipped. Exiting.")
            return

    print("\n[2/3] Searching indexed movie/b-roll shots via SentrySearch...")
    candidates = retrieve_shots_for_blueprint(blueprint)
    print(f"  Retrieved {len(candidates)} candidate shot clips.")

    print("\n[3/3] Compiling RenderPlan & rendering 9:16 video with FFmpeg...")
    render_plan = compile_render_plan(blueprint, candidates)
    print("\n=== RENDER PLAN ===")
    print(json.dumps(render_plan.model_dump(), indent=2))

    video_path = render_video_from_plan(render_plan, brand_slug=brand_slug)
    print(f"\nDONE! Final video rendered at:\n  {video_path}")


if __name__ == "__main__":
    main()