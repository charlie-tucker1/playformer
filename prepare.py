"""Cache datasets to disk so autoresearch runs skip the ~45s data pipeline."""

import json
from pathlib import Path

import torch

from config import CONFIG
from dataset import build_datasets

# Constants used by train.py during autoresearch
CACHE_DIR = Path("data/cached")
TIME_BUDGET = 1800  # 30 minutes wall-clock cap per experiment


def prepare(config: dict = CONFIG):
    """Build datasets and save to disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("Building datasets...")
    train_ds, val_ds, test_ds, train_df, val_df, test_df = build_datasets(config)

    # Save DriveDataset objects
    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        path = CACHE_DIR / f"{name}_ds.pt"
        torch.save(ds, path)
        print(f"  Saved {name}: {len(ds)} drives -> {path}")

    # Save metadata
    metadata = {
        "train_drives": len(train_ds),
        "val_drives": len(val_ds),
        "test_drives": len(test_ds),
        "train_plays": len(train_df),
        "val_plays": len(val_df),
        "test_plays": len(test_df),
        "class_distribution": {
            split_name: df["label"].value_counts(normalize=True).sort_index().to_dict()
            for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
    }
    meta_path = CACHE_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved metadata -> {meta_path}")

    print("\nDone! Cached datasets ready for autoresearch.")


if __name__ == "__main__":
    prepare()
