#!/usr/bin/env python3
"""
Upload trained model weights to Hugging Face Hub (Wardrobe Vision Engine).

Prerequisites:
  pip install huggingface_hub
  huggingface-cli login   (or set HF_TOKEN)

Usage:
  python scripts/upload_weights_to_hf.py --repo YOUR_ORG/wardrobe-vision-weights [--private]

Searches for .pt files under the project / ~/runs and Seg_Models/.
"""
import argparse
import os
from pathlib import Path


def find_weights(project_root: Path) -> list[tuple[Path, str]]:
    """Return list of (local_path, hf_filename) tuples."""
    weights = []
    runs_root = Path(os.environ.get("WVE_RUNS_ROOT", os.environ.get("TGI_RUNS_ROOT", "~/runs"))).expanduser()
    search_dirs = [
        project_root / "runs" / "detect",
        project_root / "runs" / "segment",
        project_root / "Seg_Models",
        runs_root / "detect",
        runs_root / "segment",
    ]
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for best_pt in search_dir.rglob("weights/best.pt"):
            run_name = best_pt.parent.parent.name
            hf_name = f"weights/{run_name}/best.pt"
            weights.append((best_pt, hf_name))
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload weights to Hugging Face Hub")
    parser.add_argument("--repo", required=True, help="HF repo id, e.g. alice/wardrobe-vision-weights")
    parser.add_argument("--private", action="store_true", help="Create a private repo")
    parser.add_argument("--dry-run", action="store_true", help="List only")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print("Error: install huggingface_hub:  pip install huggingface_hub")
        return

    project_root = Path(__file__).resolve().parent.parent
    weights = find_weights(project_root)

    if not weights:
        print("No trained .pt files found. Train a model first.")
        return

    print(f"Found {len(weights)} weight file(s):")
    for local, hf_name in weights:
        print(f"  {local}  →  {args.repo}/{hf_name}")

    if args.dry_run:
        print("\nDry run — no upload.")
        return

    api = HfApi()
    create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)

    for local, hf_name in weights:
        print(f"Uploading {local.name} …")
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=hf_name,
            repo_id=args.repo,
            repo_type="model",
        )
        print(f"  OK {hf_name}")

    print(f"\nDone: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
