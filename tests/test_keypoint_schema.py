from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from backend.schemas.keypoint import KeypointFrame


def valid_kwargs(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "timestamp_ms": 100,
        "left_hand": [0.1] * 63,
        "right_hand": None,
        "pose": [0.2] * 75,
        "face": [0.0] * 93,
        "hands_detected": 1,
    }
    base.update(over)
    return base


def test_valid_frame() -> None:
    f = KeypointFrame(**valid_kwargs())
    assert f.hands_detected == 1 and len(f.pose) == 75


def test_face_optional() -> None:
    kw = valid_kwargs()
    kw.pop("face")
    assert KeypointFrame(**kw).face is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("left_hand", [0.1] * 62),          # thiếu chiều
        ("pose", [0.2] * 99),               # sai chiều (pose đủ 33 điểm)
        ("face", [0.0] * 1404),             # mặt chưa rút gọn
        ("left_hand", [math.nan] * 63),     # NaN
        ("pose", [math.inf] + [0.2] * 74),  # Inf
        ("pose", [50.0] * 75),              # vượt giới hạn ±10 độ rộng vai
        ("pose", [0.0] * 75),               # không phát hiện người
        ("left_hand", ["0.1"] * 63),        # chuỗi (strict)
        ("timestamp_ms", -1),
        ("hands_detected", 3),
    ],
)
def test_invalid_field(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as ei:
        KeypointFrame(**valid_kwargs(**{field: value}))
    assert ei.value.errors()[0]["loc"][0] == field


def test_hands_detected_must_match() -> None:
    with pytest.raises(ValidationError, match="hands_detected"):
        KeypointFrame(**valid_kwargs(hands_detected=2))


def test_extra_field_forbidden() -> None:
    with pytest.raises(ValidationError):
        KeypointFrame(**valid_kwargs(video_frame=b"..."))


def test_json_roundtrip() -> None:
    f = KeypointFrame(**valid_kwargs())
    assert KeypointFrame.model_validate_json(f.model_dump_json()) == f
