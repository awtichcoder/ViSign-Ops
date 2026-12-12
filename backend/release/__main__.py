"""Rollback / bật lại canary bằng dòng lệnh (GĐ6).

    python -m backend.release status
    python -m backend.release rollback --reason "pass lần đầu giảm sau khi đổi prompt"
    python -m backend.release resume --reason "đã sửa prompt"

Máy chủ live đang chạy: gọi API cục bộ (http://127.0.0.1:LIVE_PORT/api/release...), canary tắt ngay cho phiên MỚI và
lần rollback được ghi kèm chỉ số hai bên. Máy chủ không chạy: ghi thẳng vào RELEASE_STATE_PATH và ROLLBACK_LOG_PATH
(không có chỉ số), lần khởi động sau mọi phiên vào stable.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from backend.config import Settings, get_settings
from backend.release.config import load_release_config


def _url(s: Settings, path: str) -> str:
    host = "127.0.0.1" if s.live_host in ("127.0.0.1", "localhost") else "[::1]"
    return f"http://{host}:{s.live_port}{path}"


def call(s: Settings, method: str, path: str, body: dict[str, Any] | None = None,
         timeout: float = 3.0) -> tuple[int, dict[str, Any]] | None:
    """-> (mã HTTP, JSON) hoặc None nếu máy chủ không chạy."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(_url(s, path), data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 (chỉ loopback)
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def offline(s: Settings, action: str, reason: str) -> dict[str, Any]:
    """Máy chủ không chạy: ghi trạng thái để lần khởi động sau áp dụng."""
    cfg = load_release_config(s.release_config_path)
    spec = cfg.canary
    if spec is None:
        raise SystemExit("releases.toml không có canary đang bật: không có gì để " + action)
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    enabled = action == "resume"
    s.release_state_path.parent.mkdir(parents=True, exist_ok=True)
    s.release_state_path.write_text(json.dumps({"fingerprint": spec.fingerprint(), "canary_enabled": enabled,
                                                "reason": None if enabled else reason, "ts": now},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    rec = {"ts": now, "event": action, "kind": "manual-offline", "reason": reason,
           "versions": {n: f"{v.bundle}+prompt-{v.prompt}+schema-{v.schema_}" for n, v in cfg.versions.items()},
           "metrics": None}
    s.rollback_log_path.parent.mkdir(parents=True, exist_ok=True)
    with s.rollback_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    for name in ("rollback", "resume"):
        p = sub.add_parser(name)
        p.add_argument("--reason", required=True)
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    s = get_settings()
    if args.cmd == "status":
        res = call(s, "GET", "/api/release")
        if res is None:
            cfg = load_release_config(s.release_config_path)
            state = (json.loads(s.release_state_path.read_text("utf-8")) if s.release_state_path.exists() else {})
            print(json.dumps({"server": "không chạy", "config": cfg.model_dump(by_alias=True), "state": state},
                             ensure_ascii=False, indent=1))
            return 0
        st = res[1]
        print(json.dumps({k: st.get(k) for k in ("versions", "canary_enabled", "canary_percent", "sessions_total",
                                                 "checks")}, ensure_ascii=False, indent=1, default=str))
        return 0
    res = call(s, "POST", f"/api/release/{args.cmd}", {"reason": args.reason})
    if res is None:
        rec = offline(s, args.cmd, args.reason)
        print(f"Máy chủ không chạy: đã ghi trạng thái ({args.cmd}) vào {s.release_state_path}")
        print(json.dumps(rec, ensure_ascii=False))
        return 0
    code, body = res
    if code != 200:
        print(f"Lỗi {code}: {body.get('error')}", file=sys.stderr)
        return 1
    print(json.dumps(body["record"], ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
