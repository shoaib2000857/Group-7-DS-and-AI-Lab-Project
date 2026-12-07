"""TerraWatch Hugging Face Spaces entrypoint.

Boots the production FastAPI service (`api.main:app`) on port 7860 (or `$PORT`)
with optional SHA-256 verified checkpoint synchronization when
`TERRAWATCH_AUTO_DOWNLOAD=true`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import uvicorn

APP_ROOT = Path(__file__).resolve().parent
# Support running both from /home/user/app/app.py (inside HF Docker container)
# and directly from deployment/huggingface_spaces/app.py during local checks.
if not (APP_ROOT / "api").is_dir() and (APP_ROOT.parent.parent / "api").is_dir():
    PROJECT_ROOT = APP_ROOT.parent.parent
else:
    PROJECT_ROOT = APP_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _maybe_download_checkpoints() -> None:
    auto_dl = os.getenv("TERRAWATCH_AUTO_DOWNLOAD", "false").strip().lower()
    if auto_dl not in {"true", "1", "yes"}:
        return
    script = PROJECT_ROOT / "scripts" / "download_checkpoints.py"
    if not script.is_file():
        print("[terrawatch-hf] scripts/download_checkpoints.py not found; skipping download.")
        return
    checkpoints_dir = os.getenv(
        "TERRAWATCH_CHECKPOINTS_DIR",
        str(PROJECT_ROOT / "models" / "checkpoints"),
    )
    print(f"[terrawatch-hf] Syncing selected checkpoints into {checkpoints_dir}...")
    subprocess.run(
        [sys.executable, str(script), "--selected-only", "--out-dir", checkpoints_dir],
        cwd=str(PROJECT_ROOT),
        check=False,
    )


def main() -> None:
    port = int(os.getenv("PORT", os.getenv("TERRAWATCH_PORT", "7860")))
    os.environ.setdefault("PORT", str(port))
    os.environ.setdefault("TERRAWATCH_PORT", str(port))
    os.environ.setdefault("TERRAWATCH_DB_PATH", "/tmp/terrawatch_audit.sqlite3")
    os.environ.setdefault("TERRAWATCH_DEVICE", "auto")

    _maybe_download_checkpoints()

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=port,
        log_level=os.getenv("TERRAWATCH_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
