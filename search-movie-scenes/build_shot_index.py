
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from scenedetect import detect, AdaptiveDetector


# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

BACKEND = "mlx"

# One extracted shot should produce one embedding.
INDEX_CHUNK_DURATION = 3600


# --------------------------------------------------
# Arguments
# --------------------------------------------------

parser = argparse.ArgumentParser(
    description="Detect, extract, and index movie shots."
)

parser.add_argument(
    "video",
    help="Movie path relative to the project root, or an absolute path."
)

parser.add_argument(
    "--movie-id",
    required=True,
    help="Stable movie ID, e.g. movie_0001."
)

parser.add_argument(
    "--movie-name",
    default=None,
    help="Human-readable movie name. Defaults to the filename."
)

args = parser.parse_args()

if not re.fullmatch(r"[A-Za-z0-9_-]+", args.movie_id):
    raise ValueError(
        "movie-id can only contain letters, numbers, underscores, and hyphens."
    )

VIDEO = Path(args.video).expanduser()

if not VIDEO.is_absolute():
    VIDEO = ROOT / VIDEO

VIDEO = VIDEO.resolve()

MOVIE_ID = args.movie_id
MOVIE_NAME = args.movie_name or VIDEO.stem

CLIPS_DIR = ROOT / "data" / "shot_clips" / MOVIE_ID
MANIFEST = ROOT / "data" / "shots" / f"{MOVIE_ID}.json"


# --------------------------------------------------
# Validate dependencies
# --------------------------------------------------

if not VIDEO.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO}")

FFMPEG = shutil.which("ffmpeg")
SENTRYSEARCH = shutil.which("sentrysearch")

if not FFMPEG:
    raise RuntimeError(
        "ffmpeg was not found on PATH. Install it with: brew install ffmpeg"
    )

if not SENTRYSEARCH:
    raise RuntimeError(
        "sentrysearch was not found on PATH. "
        "Check that the SentrySearch CLI is available in this terminal."
    )

# Store a relative path where possible.
try:
    SOURCE_FILE = VIDEO.relative_to(ROOT).as_posix()
except ValueError:
    SOURCE_FILE = str(VIDEO)


# --------------------------------------------------
# Step 1: Detect shots
# --------------------------------------------------

print("\n[1/3] Detecting shots...")

detected_shots = detect(
    str(VIDEO),
    AdaptiveDetector()
)

print(f"Detected {len(detected_shots)} shots")

CLIPS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Step 2: Extract shots and build canonical records
# --------------------------------------------------

print("\n[2/3] Extracting individual shots...")

shots = []

for index, (start, end) in enumerate(detected_shots):

    start_time = start.get_seconds()
    end_time = end.get_seconds()

    shot_id = f"shot_{index:04d}"

    clip_path = CLIPS_DIR / f"{shot_id}.mp4"

    print(
        f"  Extracting {shot_id}: "
        f"{start_time:.2f}s - {end_time:.2f}s"
    )

    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-ss", str(start_time),
        "-i", str(VIDEO),
        "-t", str(end_time - start_time),
        "-map", "0:v:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(clip_path),
    ]

    subprocess.run(command, check=True)

    # This is our canonical metadata schema.
    shots.append({
        "movie_id": MOVIE_ID,
        "movie_name": MOVIE_NAME,
        "source_file": SOURCE_FILE,
        "shot_id": shot_id,
        "start": round(start_time, 3),
        "end": round(end_time, 3),
    })


# Save manifest as a JSON array of shot records.

MANIFEST.write_text(
    json.dumps(shots, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"\nExtracted {len(shots)} shots")
print(f"Manifest saved: {MANIFEST}")


# --------------------------------------------------
# Step 3: Generate embeddings using SentrySearch
# --------------------------------------------------

print("\n[3/3] Generating shot embeddings with SentrySearch...")

command = [
    SENTRYSEARCH,
    "index",
    str(CLIPS_DIR),
    "--backend", BACKEND,
    "--chunk-duration", str(INDEX_CHUNK_DURATION),
    "--overlap", "0",
    "--no-skip-still",
]

subprocess.run(command, check=True)


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\n===================================")
print("SHOT INDEXING COMPLETED")
print("===================================")
print(f"Movie ID:       {MOVIE_ID}")
print(f"Movie name:     {MOVIE_NAME}")
print(f"Original video: {SOURCE_FILE}")
print(f"Detected shots: {len(shots)}")
print(f"Shot clips:     {CLIPS_DIR}")
print(f"Manifest:       {MANIFEST}")
