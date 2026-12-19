# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/tests/conftest.py
# Purpose: Shared pytest fixtures for the BatteryGen tests.
# Run:     pytest -q tests
# ======================================================================================
"""Shared pytest fixtures / markers for the BatteryGen test suite.

The lightweight tests need no model weights and run anywhere. Tests that need the
pretrained checkpoint are skipped automatically unless the artifacts are present
(point BATTERYGEN_ART_DIR at a folder containing checkpoints/best.pt + processed/*.json).
"""
import sys
from pathlib import Path

# Make the `batterygen` package importable when running pytest from inside the repo folder.
ROOT = Path(__file__).resolve().parent.parent          # .../batterygen
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

import pytest  # noqa: E402
from batterygen.core import config  # noqa: E402


def _weights_available() -> bool:
    return (config.CKPT_DIR / "best.pt").exists() and config.VOCAB_PATH.exists()


def _stats_available() -> bool:
    return config.DESC_STATS_PATH.exists() and config.VOCAB_PATH.exists()


requires_weights = pytest.mark.skipif(
    not _weights_available(),
    reason="model artifacts (checkpoints/best.pt + processed/vocab.json) not found; set BATTERYGEN_ART_DIR",
)

requires_stats = pytest.mark.skipif(
    not _stats_available(),
    reason="processed/descriptor_stats.json not found; set BATTERYGEN_ART_DIR",
)


@pytest.fixture(scope="session")
def vocab():
    from batterygen.core import data
    return data.Vocab.build()
