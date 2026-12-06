"""Gom gloss thành câu: chỉ gọi LLM khi KẾT THÚC câu, không gọi theo từng gloss (tiết kiệm token).

Câu kết thúc khi:
- người dùng dừng ký > idle_ms (mặc định 1500 ms) tính từ hoạt động cuối, gồm gloss cuối hoặc
  chuyển động tay cuối (mark_activity, backend GĐ4 gọi khi thấy tay đang chuyển động); hoặc
- người dùng bấm nút (flush); hoặc
- câu đã đủ max_glosses gloss (chặn prompt quá dài khi hệ thống bị kẹt).
"""

from __future__ import annotations

from backend.schemas.gloss import GlossPrediction

SENTENCE_IDLE_MS = 1500


class SentenceBuffer:
    def __init__(self, idle_ms: int = SENTENCE_IDLE_MS, max_glosses: int = 12) -> None:
        self.idle_ms = idle_ms
        self.max_glosses = max_glosses
        self._items: list[GlossPrediction] = []
        self._last_activity_ms: int | None = None

    def add(self, pred: GlossPrediction) -> list[GlossPrediction] | None:
        """Thêm gloss; trả câu nếu vừa đủ max_glosses."""
        self._items.append(pred)
        self.mark_activity(pred.window_end_ms)
        return self.flush() if len(self._items) >= self.max_glosses else None

    def mark_activity(self, now_ms: int) -> None:
        if self._last_activity_ms is None or now_ms > self._last_activity_ms:
            self._last_activity_ms = now_ms

    def poll(self, now_ms: int) -> list[GlossPrediction] | None:
        """Gọi định kỳ: trả câu nếu đã dừng ký > idle_ms, ngược lại None."""
        if self._items and self._last_activity_ms is not None and now_ms - self._last_activity_ms > self.idle_ms:
            return self.flush()
        return None

    def flush(self) -> list[GlossPrediction] | None:
        """Kết thúc câu ngay (nút bấm). None nếu đang rỗng."""
        if not self._items:
            return None
        out, self._items = self._items, []
        return out

    def __len__(self) -> int:
        return len(self._items)
