"""Stage and deploy the TerraWatch Gradio + ZeroGPU app to Hugging Face Spaces.

Requires Hugging Face PRO login (`huggingface-cli login`) for `zero-a10g` ZeroGPU hardware.

Usage:
    python deployment/huggingface_spaces/push_space.py --repo-id ShoaibSSM/terrawatch --hardware zero-a10g
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_DIR = REPO_ROOT / "deployment" / "huggingface_spaces"


def _ignore(_d: str, names: list[str]) -> list[str]:
    return [
        n
        for n in names
        if n in {"__pycache__", ".pytest_cache", ".DS_Store", ".git"}
        or n.endswith((".pyc", ".pyo", ".sqlite3"))
    ]


def stage_space(stage_dir: Path) -> None:
    for rel in ("src", "api", "configs"):
        shutil.copytree(REPO_ROOT / rel, stage_dir / rel, ignore=_ignore)

    (stage_dir / "scripts").mkdir(parents=True, exist_ok=True)
    for script_name in ("download_checkpoints.py", "train_captioner_full.py"):
        shutil.copy2(REPO_ROOT / "scripts" / script_name, stage_dir / "scripts" / script_name)

    shutil.copytree(REPO_ROOT / "data" / "samples", stage_dir / "data" / "samples", ignore=_ignore)
    shutil.copy2(HF_DIR / "README.md", stage_dir / "README.md")
    shutil.copy2(HF_DIR / "requirements.txt", stage_dir / "requirements.txt")
    shutil.copy2(HF_DIR / "gradio_app.py", stage_dir / "app.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push TerraWatch Gradio ZeroGPU Space to Hugging Face Hub.")
    parser.add_argument("--repo-id", default="ShoaibSSM/terrawatch", help="Target HF Space repo ID")
    parser.add_argument(
        "--hardware",
        default="zero-a10g",
        help="HF Space hardware slug (default: zero-a10g for ZeroGPU on HF PRO)",
    )
    parser.add_argument("--private", action="store_true", help="Create Space as private")
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally and verify without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="tw_hf_space_") as tmp:
        stage_dir = Path(tmp)
        stage_space(stage_dir)
        files = [p for p in stage_dir.rglob("*") if p.is_file()]
        total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
        print(f"Staged {len(files)} files ({total_mb:.2f} MiB) for Space {args.repo_id}")

        if args.dry_run:
            print("Dry-run complete (nothing uploaded).")
            return

        api = HfApi()
        me = api.whoami()
        print(f"Authenticated as {me['name']} (isPro={me.get('isPro')})")

        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=args.hardware,
            private=args.private,
            exist_ok=True,
        )
        try:
            api.request_space_hardware(repo_id=args.repo_id, hardware=args.hardware)
            print(f"Requested Space hardware: {args.hardware}")
        except Exception as exc:
            print(f"Note on hardware request ({args.hardware}): {exc}")

        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy TerraWatch 4-stage Gradio + ZeroGPU Space (D03 + pruned C06 + Qwen3-VL-4B)",
            delete_patterns=["*"],
        )
        print(f"Space uploaded: https://huggingface.co/spaces/{args.repo_id}")
        print(f"Commit: {commit_info}")


if __name__ == "__main__":
    main()
