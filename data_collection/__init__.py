"""GĐ1: thu dữ liệu ký hiệu (webcam) và trích keypoint (video)."""

import sys

# Console Windows mặc định dùng cp1258/cp1252 -> lỗi khi in tiếng Việt có dấu.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
