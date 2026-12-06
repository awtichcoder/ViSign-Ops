"""Pydantic schemas cho mọi đầu ra của công cụ và LLM."""

from backend.schemas.gloss import GlossPrediction
from backend.schemas.keypoint import KeypointFrame

__all__ = ["GlossPrediction", "KeypointFrame"]
