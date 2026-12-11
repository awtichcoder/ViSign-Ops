"""Chạy Arize Phoenix CỤC BỘ để xem trace của pipeline live (GĐ5).

    python -m tools.phoenix_local            # http://127.0.0.1:6006
    python -m tools.phoenix_local --check    # chỉ kiểm tra cài đặt và cổng

Phoenix cài trong môi trường riêng `.venv-phoenix` (nhiều phụ thuộc, tách khỏi .venv chính để không đụng MediaPipe):

    python -m venv .venv-phoenix
    .venv-phoenix\\Scripts\\python -m pip install arize-phoenix

Script luôn đặt các biến sau trước khi chạy (không phụ thuộc .env):
- PHOENIX_HOST=127.0.0.1: chỉ máy này mở được giao diện và gửi trace (HTTP 6006, gRPC 4317);
- PHOENIX_TELEMETRY_ENABLED=false và PHOENIX_ALLOW_EXTERNAL_RESOURCES=false: tắt FullStory/Scarf (mặc định Phoenix BẬT,
  có thể ghi lại phiên dùng giao diện, tức cả nội dung span) và không tự tải tài nguyên từ Internet;
- PHOENIX_WORKING_DIR=logs/phoenix: cơ sở dữ liệu trace nằm trong logs/ (không commit).
Cổng lấy từ OTEL_ENDPOINT (mặc định http://127.0.0.1:6006/v1/traces).
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from backend.config import LOOPBACK_HOSTS, ROOT, get_settings

PHOENIX_VENV = ROOT / ".venv-phoenix"
WORKING_DIR = ROOT / "logs" / "phoenix"


def phoenix_exe() -> Path:
    for p in (PHOENIX_VENV / "Scripts" / "phoenix.exe", PHOENIX_VENV / "bin" / "phoenix"):
        if p.exists():
            return p
    raise SystemExit("chưa cài Phoenix: python -m venv .venv-phoenix && "
                     ".venv-phoenix\\Scripts\\python -m pip install arize-phoenix")


def phoenix_env(endpoint: str, base: dict[str, str] | None = None) -> dict[str, str]:
    u = urlparse(endpoint)
    host = (u.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise SystemExit("OTEL_ENDPOINT phải là địa chỉ loopback")
    env = dict(os.environ if base is None else base)
    env.update({
        "PHOENIX_HOST": "127.0.0.1",
        "PHOENIX_PORT": str(u.port or 6006),
        "PHOENIX_GRPC_PORT": "4317",
        "PHOENIX_WORKING_DIR": str(WORKING_DIR),
        "PHOENIX_TELEMETRY_ENABLED": "false",
        "PHOENIX_ALLOW_EXTERNAL_RESOURCES": "false",
        "PHOENIX_DEFAULT_PROJECT": get_settings().otel_project,
    })
    env.pop("PHOENIX_SQL_DATABASE_URL", None)          # luôn dùng SQLite cục bộ trong logs/phoenix
    return env


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra, không chạy")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    endpoint = get_settings().otel_endpoint
    env = phoenix_env(endpoint)
    exe = phoenix_exe()
    port = int(env["PHOENIX_PORT"])
    if args.check:
        print(f"Phoenix: {exe}\nendpoint trace: {endpoint}\nđang chạy: {'có' if port_open(port) else 'không'}")
        return 0
    if port_open(port):
        print(f"Cổng {port} đã có tiến trình nghe (Phoenix đang chạy?): http://127.0.0.1:{port}/")
        return 0
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Phoenix: http://127.0.0.1:{port}/  (chỉ máy này; telemetry tắt; dữ liệu ở {WORKING_DIR})")
    return subprocess.call([str(exe), "serve"], env=env, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
