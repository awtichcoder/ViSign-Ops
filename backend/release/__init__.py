"""GĐ6: phiên bản (gói mô hình + prompt + schema), canary theo phiên, rollback tự động/thủ công.

    python -m backend.release status
    python -m backend.release rollback --reason "..."
    python -m backend.release resume --reason "..."
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.release.config import ReleaseConfig, VersionSpec, load_release_config
from backend.release.manager import ReleaseManager, Version, bucket


def resolve_bundle(name: str) -> Path:
    """"latest:<arch>" -> gói mới nhất; tên thư mục -> models/recognizer/<tên>; còn lại là đường dẫn."""
    from backend.recognition.bundle import MODELS_DIR, find_bundle

    if name.startswith("latest:"):
        return find_bundle(name.split(":", 1)[1])
    p = Path(name)
    if p.is_absolute() or (p.parent != Path(".") and p.exists()):
        return p
    return MODELS_DIR / name


def build_release(settings: Any, telemetry: Any = None, predictor: Any = None, composer: Any = None,
                  cfg: ReleaseConfig | None = None, loader: Callable[[Path], Any] | None = None,
                  client: Any = None, manager_kwargs: dict[str, Any] | None = None) -> ReleaseManager:
    """Dựng stable (+ canary nếu bật). `predictor`/`composer` truyền vào (test) dùng cho stable.

    LIVE_BUNDLE (nếu đặt) thay gói của stable, để giữ cách chạy cũ."""
    from backend.compose.composer import SentenceComposer
    from backend.llm.client import LLMClient
    from backend.observability.tracing import NOOP
    from backend.recognition.bundle import load_bundle

    s = settings
    cfg = cfg or load_release_config(s.release_config_path)
    loader = loader or load_bundle
    tel = telemetry or NOOP
    preds: dict[str, Any] = {}

    def predictor_for(name: str, spec: VersionSpec) -> Any:
        if name == "stable" and predictor is not None:
            return predictor
        path = Path(s.live_bundle) if (name == "stable" and s.live_bundle) else resolve_bundle(spec.bundle)
        key = str(path.resolve()).lower()
        if key not in preds:
            preds[key] = loader(path)
        return preds[key]

    llm = composer.client if composer is not None else (client or LLMClient.from_settings(s))
    versions: dict[str, Version] = {}
    for name, spec in (("stable", cfg.versions["stable"]), ("canary", cfg.canary)):
        if spec is None:
            continue
        if name == "stable" and composer is not None:
            comp = composer
        else:
            comp = SentenceComposer(llm, s, prompt_version=spec.prompt, schema_version=spec.schema_, telemetry=tel)
        comp.telemetry = tel
        versions[name] = Version(name, spec, predictor_for(name, spec), comp)  # type: ignore[arg-type]
    return ReleaseManager(cfg, versions, s.release_state_path, s.rollback_log_path, **(manager_kwargs or {}))


__all__ = ["ReleaseConfig", "ReleaseManager", "Version", "VersionSpec", "bucket", "build_release",
           "load_release_config", "resolve_bundle"]
