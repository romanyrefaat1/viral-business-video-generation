from typing import Literal, Optional
from pydantic import BaseModel, Field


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


class RenderSegment(BaseModel):
    segment_index: int = Field(ge=1)
    shot_id: str
    clip_path: str
    duration_seconds: float = Field(gt=0.5, le=30.0)
    top_caption: str = Field(default="", description="Caption placed above the video frame")
    bottom_caption: str = Field(default="", description="Caption placed below the video frame")


class RenderPlan(BaseModel):
    title: str
    canvas_background: Literal["black", "white"] = "black"
    keep_clip_audio: bool = True
    segments: list[RenderSegment] = Field(min_length=1)