"""Deployment readiness checks (paths, artifacts, no secrets in repo)."""

from __future__ import annotations

from pathlib import Path

from src.config import (
    DEFAULT_HYBRID_PRESET,
    FEATURED_PARQUET,
    PROJECT_ROOT,
    RAW_CSV_PATH,
    resolve_raw_csv_path,
)
from src.services import ensure_models_built, missing_artifact_paths


def validate_deploy() -> dict:
    issues: list[str] = []
    if not Path("app.py").exists():
        issues.append("Missing app.py entry point")
    if not Path("requirements.txt").exists():
        issues.append("Missing requirements.txt")
    if not FEATURED_PARQUET.exists():
        issues.append(f"Missing {FEATURED_PARQUET}")
    if not ensure_models_built():
        issues.extend(missing_artifact_paths())
    if not resolve_raw_csv_path().exists():
        issues.append("Raw CSV not found under data/")
    for secret in (PROJECT_ROOT / ".env", PROJECT_ROOT / ".streamlit" / "secrets.toml"):
        if secret.exists():
            issues.append(f"Local secret file present (must not be committed): {secret.name}")

    return {
        "ok": len(issues) == 0,
        "project_root": str(PROJECT_ROOT),
        "raw_csv": str(RAW_CSV_PATH),
        "hybrid_preset": DEFAULT_HYBRID_PRESET,
        "issues": issues,
    }


if __name__ == "__main__":
    result = validate_deploy()
    print(result)
    raise SystemExit(0 if result["ok"] else 1)
