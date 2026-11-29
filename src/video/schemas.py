from typing import Literal, Optional
from pydantic import BaseModel, Field

CaptionLayout = Literal["top_only", "bottom_only", "top_and_bottom"]


class ShotCandidate(BaseModel):
    shot_id: str
    movie_id: str
    movie_name: str
    clip_path: str
    start: float
    end: float
    duration_seconds: float
    similarity_score: float
    matched_query: str
    # Enriched sidecar metadata (populated when shot_metadata/{movie_id}.json exists)
    visual_description: str = ""
    subjects: list[str] = Field(default_factory=list)
    clothing: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    expressions: list[str] = Field(default_factory=list)


class RenderSegment(BaseModel):
    segment_index: int = Field(ge=1)
    shot_id: str
    clip_path: str
    trim_start: float = Field(default=0.0, ge=0.0, description="Offset in seconds inside the shot clip")
    duration_seconds: float = Field(gt=0.5, le=15.0)
    top_caption: str = Field(default="", description="Caption placed above the video frame")
    bottom_caption: str = Field(default="", description="Caption placed below the video frame")


class RenderPlan(BaseModel):
    title: str
    caption_layout: CaptionLayout = "top_only"
    canvas_background: Literal["black", "white"] = "black"
    keep_clip_audio: bool = True
    segments: list[RenderSegment] = Field(min_length=1)