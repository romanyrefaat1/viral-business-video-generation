import shutil
import subprocess
import tempfile
import textwrap
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from src.config import OUTPUTS_DIR
from src.video.schemas import RenderPlan, RenderSegment

CANVAS_W = 1080
CANVAS_H = 1920


def _ensure_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError(
            "FFmpeg is not installed or not on PATH. Install it on macOS with: brew install ffmpeg"
        )
    return ffmpeg_bin


def _load_font(size: int = 54) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold system font on macOS/Linux with fallback to Pillow default."""
    candidate_paths = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidate_paths:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_caption_png(
    top_text: str,
    bottom_text: str,
    caption_layout: str,
    bg_mode: str,
    out_png: Path,
) -> None:
    """Render a transparent 1080x1920 PNG honoring caption_layout ('top_only' default)."""
    overlay = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(size=56)

    text_color = (255, 255, 255, 255) if bg_mode == "black" else (15, 15, 15, 255)
    stroke_color = (0, 0, 0, 255) if bg_mode == "black" else (255, 255, 255, 255)

    effective_top = top_text.strip() if caption_layout in ("top_only", "top_and_bottom") else ""
    effective_bottom = bottom_text.strip() if caption_layout in ("bottom_only", "top_and_bottom") else ""

    def draw_centered_block(text: str, center_y: int) -> None:
        if not text:
            return
        wrapped = textwrap.fill(text, width=26)
        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=14, align="center")
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (CANVAS_W - text_w) // 2
        y = center_y - (text_h // 2)
        draw.multiline_text(
            (x, y),
            wrapped,
            font=font,
            fill=text_color,
            spacing=14,
            align="center",
            stroke_width=3,
            stroke_fill=stroke_color,
        )

    draw_centered_block(effective_top, center_y=320)
    draw_centered_block(effective_bottom, center_y=1600)
    overlay.save(out_png, "PNG")

def _probe_has_audio(clip_path: str) -> bool:
    """Check if input clip has an audio stream so concat never fails on silent clips."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    res = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            clip_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(res.stdout.strip())


def _render_single_segment(
    ffmpeg_bin: str,
    segment: RenderSegment,
    caption_layout: str,
    bg_mode: str,
    keep_audio: bool,
    work_dir: Path,
) -> Path:
    """Render one 9:16 segment with trimmed background clip + caption overlay."""
    caption_png = work_dir / f"caption_{segment.segment_index:02d}.png"
    seg_mp4 = work_dir / f"seg_{segment.segment_index:02d}.mp4"

    _render_caption_png(
        top_text=segment.top_caption,
        bottom_text=segment.bottom_caption,
        caption_layout=caption_layout,
        bg_mode=bg_mode,
        out_png=caption_png,
    )

    bg_color = "black" if bg_mode == "black" else "white"
    dur = segment.duration_seconds
    trim_start = max(0.0, segment.trim_start)
    has_audio = keep_audio and _probe_has_audio(segment.clip_path)

    filter_complex = (
        f"[0:v]scale={CANVAS_W}:-2:force_original_aspect_ratio=decrease,"
        f"pad={CANVAS_W}:{CANVAS_H}:(ow-iw)/2:(oh-ih)/2:color={bg_color},"
        f"fps=30,format=yuv420p[bg];"
        f"[bg][1:v]overlay=0:0:format=auto[outv]"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", f"{trim_start:.2f}",
        "-stream_loop", "-1",
        "-i", segment.clip_path,
        "-loop", "1",
        "-i", str(caption_png),
    ]

    if not has_audio:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"])

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "0:a" if has_audio else "2:a",
        "-t", f"{dur:.2f}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-c:a", "aac",
        "-ar", "44100",
        "-ac", "2",
        "-shortest",
        str(seg_mp4),
    ])

    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"FFmpeg failed on segment {segment.segment_index}:\n{completed.stderr[-2000:]}")

    return seg_mp4

def render_video_from_plan(
    plan: RenderPlan,
    brand_slug: str,
    output_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Render all segments and concatenate them into a final 1080x1920 MP4."""
    ffmpeg_bin = _ensure_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_output = output_dir / f"{brand_slug}_{timestamp}.mp4"

    with tempfile.TemporaryDirectory(prefix="viral_vid_") as tmp:
        work_dir = Path(tmp)
        segment_files: list[Path] = []

        for seg in plan.segments:
            print(f"  [FFmpeg] Rendering segment {seg.segment_index}/{len(plan.segments)} ({seg.duration_seconds}s)...")
            seg_path = _render_single_segment(
                ffmpeg_bin=ffmpeg_bin,
                segment=seg,
                bg_mode=plan.canvas_background,
                keep_audio=plan.keep_clip_audio,
                work_dir=work_dir,
                caption_layout=plan.caption_layout
            )
            segment_files.append(seg_path)

        concat_list = work_dir / "concat.txt"
        concat_lines = [f"file '{p.resolve().as_posix()}'" for p in segment_files]
        concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

        concat_cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(final_output),
        ]
        completed = subprocess.run(concat_cmd, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"FFmpeg concat failed:\n{completed.stderr[-2000:]}")

    return final_output