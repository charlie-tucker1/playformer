"""Score all test-set drives and export for the demo app.

Saves two files:
  - demo_drives.pt   — tensors (cat_feats, num_feats, padding_masks, seq_lens)
  - demo_drives.json — per-drive metadata (team, opponent, plays, accuracy, preds)
"""
import json
import numpy as np
import torch
from torch.amp import autocast
from config import CONFIG, PLAY_TYPE_NAMES, PLAY_TYPE_MAP
from dataset import build_datasets
from model import PlayFormer

DEMO_CONFIG = {**CONFIG, "n_layers": 3, "d_ff": 1024, "n_numerical": 25}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PlayFormer(DEMO_CONFIG).to(device)
model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device, weights_only=True))
model.eval()

print("Loading data...", flush=True)
train_ds, val_ds, test_ds, train_df, val_df, test_df = build_datasets()

# Build parallel list of raw drive DataFrames (same groupby order as DriveDataset)
raw_drives = []
for (game_id, team, drive_num), drive_df in test_df.groupby(
    ["game_id", "posteam", "drive"], observed=True
):
    drive_df = drive_df.sort_values("play_id")
    if len(drive_df) < CONFIG["min_drive_len"]:
        continue
    raw_drives.append(drive_df)

N = len(test_ds)
assert N == len(raw_drives), f"Drive count mismatch: {N} vs {len(raw_drives)}"
print(f"Scoring {N} test drives...", flush=True)

# Collect tensors for bulk save
all_cat = test_ds.cat_feats      # (N, T, 6) int64
all_num = test_ds.num_feats      # (N, T, 25) float32
all_pad = test_ds.padding_masks  # (N, T) bool
all_seq = test_ds.seq_lens       # (N,) int32

# Score every drive
metadata = []

with torch.no_grad():
    for idx in range(N):
        item = test_ds[idx]
        cat = item["cat_feats"].unsqueeze(0).to(device)
        num = item["num_feats"].unsqueeze(0).to(device)
        pad = item["padding_mask"].unsqueeze(0).to(device)
        labels = item["labels"].numpy()
        seq_len = item["seq_len"]

        with autocast(device_type="cuda", dtype=torch.float16):
            logits = model(cat, num, pad)

        probs = torch.softmax(logits[0, :seq_len].float(), dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        valid = labels[:seq_len] != -100
        n_valid = int(valid.sum())
        if n_valid == 0:
            accuracy = 0.0
            n_correct = 0
        else:
            valid_labels = labels[:seq_len][valid]
            valid_preds = preds[valid]
            n_correct = int((valid_labels == valid_preds).sum())
            accuracy = n_correct / n_valid

        unique_types = len(set(labels[:seq_len][valid].tolist())) if n_valid > 0 else 0

        # Extract human-readable play info from raw dataframe
        raw_df = raw_drives[idx]
        first = raw_df.iloc[0]

        plays = []
        for i, (_, row) in enumerate(raw_df.iterrows()):
            if i >= CONFIG["max_seq_len"]:
                break
            plays.append({
                "down": int(row["down"]),
                "distance": int(row["ydstogo"]),
                "yard_line": int(row["yardline_100"]),
                "score_diff": int(row.get("posteam_score", 0) - row.get("defteam_score", 0)),
                "quarter": int(row.get("qtr", 1)) - 1,
                "shotgun": int(row.get("formation_idx", 0) == 1),
                "no_huddle": int(row.get("no_huddle_idx", 0)),
                "result": row["play_type"],
                "yards_gained": int(row.get("yards_gained", 0)),
            })

        metadata.append({
            "team": first["posteam"],
            "opponent": first.get("defteam", "?"),
            "week": int(first.get("week", 0)),
            "accuracy": round(accuracy, 4),
            "n_correct": n_correct,
            "n_valid": n_valid,
            "n_plays": len(plays),
            "unique_types": unique_types,
            "plays": plays,
        })

        if (idx + 1) % 500 == 0:
            print(f"  {idx + 1}/{N}...", flush=True)

# Save tensors
torch.save({
    "cat_feats": torch.from_numpy(all_cat),
    "num_feats": torch.from_numpy(all_num),
    "padding_masks": torch.from_numpy(all_pad),
    "seq_lens": torch.from_numpy(all_seq),
}, "demo_drives.pt")

# Save metadata
with open("demo_drives.json", "w") as f:
    json.dump(metadata, f)

# Print summary stats
accuracies = [m["accuracy"] for m in metadata if m["n_valid"] >= 3]
print(f"\nExported {N} drives", flush=True)
print(f"  demo_drives.pt  — tensors ({all_cat.nbytes + all_num.nbytes + all_pad.nbytes:,} bytes)", flush=True)
print(f"  demo_drives.json — metadata", flush=True)
print(f"\nAccuracy distribution (drives with 3+ valid plays: {len(accuracies)}):", flush=True)
for threshold in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    count = sum(1 for a in accuracies if a >= threshold)
    print(f"  >= {threshold:.0%}: {count} drives ({count/len(accuracies):.0%})", flush=True)
