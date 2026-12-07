"""python -m backend.live : chạy máy chủ live trên 127.0.0.1 (LIVE_PORT, mặc định 8000)."""

from backend.live.server import run

if __name__ == "__main__":
    run()
