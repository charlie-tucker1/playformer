"""All on-disk locations used by the fantasy system.

Raw feeds, processed matrices, trained models and API caches live under
``data/ff`` (gitignored). Deliverables (draft boards, projections, backtest
reports) are written to ``ff_outputs/`` which *is* committed.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FF_DATA_DIR", REPO_ROOT / "data" / "ff"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"          # API snapshots (Sleeper/ESPN/FantasyPros)
OUTPUTS_DIR = REPO_ROOT / "ff_outputs"
CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_LEAGUE_YAML = CONFIGS_DIR / "league.yaml"
EXAMPLE_LEAGUE_YAML = CONFIGS_DIR / "league.example.yaml"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, CACHE_DIR, OUTPUTS_DIR, CONFIGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
