"""Bản tin keypoint từ trình duyệt (GĐ4): đúng số điểm, khối null -> 0 giống bản Python."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.keypoints.message import KeypointMessage
from backend.keypoints.normalize import RawParts, join_raw


def block(n_points: int, base: float = 0.3) -> list[float]:
    return [round(base + i * 1e-3, 5) for i in range(n_points * 3)]


def msg(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {"v": 1, "ts": 1000, "aspect": 16 / 9, "pose": block(25), "face": block(468),
                               "left_hand": block(21), "right_hand": None}
    return {**base, **kw}


def test_message_to_raw_matches_python_path() -> None:
    m = KeypointMessage.model_validate(msg())
    raw = join_raw(m.to_parts())
    expected = join_raw(RawParts(pose=np.array(block(25), np.float32).reshape(-1, 3),
                                 face=np.array(block(468), np.float32).reshape(-1, 3),
                                 left_hand=np.array(block(21), np.float32).reshape(-1, 3), right_hand=None))
    assert np.array_equal(raw, expected)
    assert not np.any(raw[L.RAW_RIGHT])            # khối null -> 0, giống _to_array -> None -> join_raw


@pytest.mark.parametrize("field, value", [
    ("face", block(478)),        # mặt chưa cắt 478 -> 468
    ("pose", block(33)),         # pose chưa cắt 33 -> 25
    ("left_hand", block(20)),
    ("pose", [float("nan")] * 75),
    ("left_hand", [50.0] * 63),
])
def test_wrong_blocks_rejected(field: str, value: list[float]) -> None:
    with pytest.raises(ValidationError) as ei:
        KeypointMessage.model_validate(msg(**{field: value}))
    assert ei.value.errors()[0]["loc"] == (field,)


def test_extra_fields_and_bad_meta_rejected() -> None:
    for bad in (msg(frame_jpeg="..."), msg(ts=-1), msg(aspect=0), msg(v=2)):
        with pytest.raises(ValidationError):
            KeypointMessage.model_validate(bad)
