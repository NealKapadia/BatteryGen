# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Supporting  files/download_generator.py
# Purpose: Downloads the pretrained generator (best.pt + vocabulary files) from Hugging Face
#          into batterygen_artifacts/.
# Run:     python download_generator.py
# ======================================================================================
"""
Download the pretrained BatteryGen generative model into this project.

Place this file directly in:
    <BatteryGen-main>/download_generator.py

Then run once from Jupyter:
    %run download_generator.py

It downloads the pretrained SELFIES-VAE generator from:
    NealKapadia/BatteryGen

into:
    <BatteryGen-main>/batterygen_artifacts/

Expected result:
    batterygen_artifacts/
        checkpoints/
            best.pt
        processed/
            vocab.json
            descriptor_stats.json
            meta.json

The predictive model and your training artifacts are not modified.
"""

from pathlib import Path
import os
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = PROJECT_ROOT / "batterygen_artifacts"

CHECKPOINT_DIR = ARTIFACT_ROOT / "checkpoints"
PROCESSED_DIR = ARTIFACT_ROOT / "processed"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Keep BatteryGen pointed to the same project-local artifact directory.
os.environ["BATTERYGEN_ART_DIR"] = str(ARTIFACT_ROOT)

REPO_ID = "NealKapadia/BatteryGen"

REQUIRED = {
    "checkpoint": CHECKPOINT_DIR / "best.pt",
    "vocab": PROCESSED_DIR / "vocab.json",
    "descriptor_stats": PROCESSED_DIR / "descriptor_stats.json",
    "meta": PROCESSED_DIR / "meta.json",
}


def show_status(title):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Artifact root: {ARTIFACT_ROOT}")
    print(f"Hugging Face : {REPO_ID}")
    print("-" * 88)

    for label, path in REQUIRED.items():
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        size_mb = size / (1024 ** 2)

        if exists:
            print(f"{label:18s} OK       {path}  ({size_mb:.2f} MB)")
        else:
            print(f"{label:18s} MISSING  {path}")


show_status("BATTERYGEN PRETRAINED GENERATOR — BEFORE DOWNLOAD")

missing_before = [p for p in REQUIRED.values() if not p.exists()]

if not missing_before:
    print("\nAll required generator files are already present.")
    print("Nothing needs to be downloaded.")

else:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed.\n"
            "Install it once in Jupyter with:\n\n"
            "    %pip install huggingface_hub\n"
        ) from exc

    print("\nDownloading pretrained BatteryGen generator...")
    print("This is a one-time download.")

    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(ARTIFACT_ROOT),
        allow_patterns=[
            "checkpoints/best.pt",
            "processed/vocab.json",
            "processed/descriptor_stats.json",
            "processed/meta.json",
        ],
    )

show_status("BATTERYGEN PRETRAINED GENERATOR — AFTER DOWNLOAD")

missing_after = [
    (label, path)
    for label, path in REQUIRED.items()
    if not path.exists()
]

if missing_after:
    print("\nERROR: download finished but some required files are missing:")
    for label, path in missing_after:
        print(f"  {label}: {path}")

    raise FileNotFoundError(
        "BatteryGen pretrained generator installation is incomplete."
    )

print("\n" + "=" * 88)
print("GENERATOR READY")
print("=" * 88)
print("The pretrained BatteryGen generator is now stored locally.")
print("You do not need to download it again unless these files are deleted.")
print("\nNext run:")
print(
    "%run run_design.py --n 100 --rounds 1 "
    "--shortlist 20 --top 10 --out candidates_test.csv"
)
print("=" * 88)
