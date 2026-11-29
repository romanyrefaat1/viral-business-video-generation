from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from scenedetect import detect, AdaptiveDetector

from enrich_shots import DEFAULT_VISION_MODEL, enrich_manifest
from text_metadata_index import (
    DEFAULT_EMBEDDING_MODEL,
    index_movie_metadata,
)


ROOT = Path(__file__).resolve().parent
BACKEND = "mlx"
INDEX_CHUNK_DURATION = 3600


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect, extract, visually index, enrich, and text-index movie shots."
    )
    parser.add_argument("video", help="Movie path relative to project root, or absolute path")
    parser.add_argument("--movie-id", required=True, help="Stable movie ID, e.g. movie_0001")
    parser.add_argument("--movie-name", default=None, help="Human-readable movie name")
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-batch-size", type=int, default=12)
    parser.add_argument("--skip-enrich", action="store_true", help="Use existing metadata sidecar")
    parser.add_argument("--skip-text-index", action="store_true", help="Skip textual embedding indexing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.movie_id):
        raise ValueError("movie-id can only contain letters, numbers, underscores, and hyphens")
    if args.embedding_batch_size < 1:
        raise ValueError("embedding-batch-size must be at least 1")

    video = Path(args.video).expanduser()
    if not video.is_absolute():
        video = ROOT / video
    video = video.resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")

    movie_id = args.movie_id
    movie_name = args.movie_name or video.stem
    clips_dir = ROOT / "data" / "shot_clips" / movie_id
    manifest_path = ROOT / "data" / "shots" / f"{movie_id}.json"
    metadata_path = ROOT / "data" / "shot_metadata" / f"{movie_id}.json"

    ffmpeg = shutil.which("ffmpeg")
    sentrysearch = shutil.which("sentrysearch")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH. Install it with: brew install ffmpeg")
    if not sentrysearch:
        raise RuntimeError("sentrysearch was not found on PATH. Check that it is available in this terminal")

    try:
        source_file = video.relative_to(ROOT).as_posix()
    except ValueError:
        source_file = str(video)

    # 1. Detect shot boundaries.
    print("\n[1/5] Detecting shots...")
    detected_shots = detect(str(video), AdaptiveDetector())
    print(f"Detected {len(detected_shots)} shots")
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Extract one clip per detected shot and write the canonical manifest.
    print("\n[2/5] Extracting individual shots...")
    shots = []
    for index, (start, end) in enumerate(detected_shots):
        start_time = start.get_seconds()
        end_time = end.get_seconds()
        shot_id = f"shot_{index:04d}"
        clip_path = clips_dir / f"{shot_id}.mp4"
        print(f"  Extracting {shot_id}: {start_time:.2f}s - {end_time:.2f}s")
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", str(start_time), "-i", str(video),
            "-t", str(end_time - start_time),
            "-map", "0:v:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(clip_path),
        ]
        subprocess.run(command, check=True)
        shots.append({
            "movie_id": movie_id,
            "movie_name": movie_name,
            "source_file": source_file,
            "shot_id": shot_id,
            "start": round(start_time, 3),
            "end": round(end_time, 3),
        })

    manifest_path.write_text(json.dumps(shots, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {len(shots)} shots; manifest: {manifest_path}")

    # 3. Build the existing SentrySearch visual index.
    print("\n[3/5] Generating visual embeddings with SentrySearch...")
    subprocess.run([
        sentrysearch, "index", str(clips_dir),
        "--backend", BACKEND,
        "--chunk-duration", str(INDEX_CHUNK_DURATION),
        "--overlap", "0",
        "--no-skip-still",
    ], check=True)

    # 4. Generate/read VLM metadata. A pre-existing sidecar can be reused with --skip-enrich.
    if args.skip_enrich:
        print("\n[4/5] Skipping VLM enrichment; looking for existing metadata...")
    else:
        print("\n[4/5] Enriching shots with visual metadata...")
        metadata_path = enrich_manifest(manifest_path, model=args.vision_model)

    # 5. Embed every available metadata document into the separate textual index.
    text_indexed = 0
    if args.skip_text_index:
        print("\n[5/5] Skipping textual metadata indexing by request.")
    elif metadata_path.is_file():
        print(f"\n[5/5] Indexing shot metadata with {args.embedding_model}...")
        text_indexed = index_movie_metadata(
            metadata_path,
            model=args.embedding_model,
            batch_size=args.embedding_batch_size,
        )
    else:
        print(
            f"\n[5/5] No metadata sidecar found at {metadata_path}; "
            "text indexing skipped. Run without --skip-enrich to generate it."
        )

    print("\n===================================")
    print("SHOT INDEXING COMPLETED")
    print("===================================")
    print(f"Movie ID:          {movie_id}")
    print(f"Movie name:        {movie_name}")
    print(f"Original video:    {source_file}")
    print(f"Detected shots:    {len(shots)}")
    print(f"Shot clips:        {clips_dir}")
    print(f"Manifest:          {manifest_path}")
    if metadata_path.is_file():
        print(f"Visual metadata:   {metadata_path}")
    print(f"Text-indexed shots:{text_indexed}")
    print(f"Text index DB:     {ROOT / 'data' / 'text_metadata_index.sqlite3'}")


if __name__ == "__main__":
    main()
