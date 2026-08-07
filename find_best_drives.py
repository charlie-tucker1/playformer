"""Build the demo drive pool for the Gradio app.

Exports demo_drives.json: per-drive metadata for every 2023 (val) and 2024 (test)
drive with >= min_drive_len plays, including an `is_exciting` flag so the app
can offer "Random Drive" and "Exciting Drive" preset pickers.

Excitement heuristic: a drive is tagged exciting when >= 2 of these hold:
  - A big play (|yards_gained| >= 20)
  - Reached the red zone (yard_line <= 20)
  - A 4th-down pass/run attempt (not a punt or field goal)
  - A play in Q4 with |score_diff| <= 7 (close-late moment)
"""
import json
import torch
from torch.amp import autocast
from config import CONFIG, PLAY_TYPE_NAMES, PLAY_TYPE_MAP
from dataset import build_datasets
from model import PlayFormer

DEMO_CONFIG = {**CONFIG, "n_layers": 3, "d_ff": 1024, "n_numerical": 25}

SEASONS = {"val": CONFIG["val_season"], "test": CONFIG["test_season"]}  # 2023, 2024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PlayFormer(DEMO_CONFIG).to(device)
model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device, weights_only=True))
model.eval()

print("Loading data...", flush=True)
train_ds, val_ds, test_ds, train_df, val_df, test_df = build_datasets()


def _flag_exciting(plays: list) -> bool:
    has_big_play = any(abs(p["yards_gained"]) >= 20 for p in plays)
    reached_red_zone = any(p["yard_line"] <= 20 for p in plays)
    fourth_down_go = any(p["down"] == 4 and p["result"] in ("pass", "run") for p in plays)
    late_close = any(p["quarter"] == 3 and abs(p["score_diff"]) <= 7 for p in plays)
    return sum([has_big_play, reached_red_zone, fourth_down_go, late_close]) >= 2


def _score_drive(ds, idx):
    item = ds[idx]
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
        return 0.0, 0, 0, 0
    valid_labels = labels[:seq_len][valid]
    valid_preds = preds[valid]
    n_correct = int((valid_labels == valid_preds).sum())
    unique_types = len(set(valid_labels.tolist()))
    return n_correct / n_valid, n_correct, n_valid, unique_types


def _raw_drives(df):
    out = []
    for _, drive_df in df.groupby(["game_id", "posteam", "drive"], observed=True):
        drive_df = drive_df.sort_values("play_id")
        if len(drive_df) < CONFIG["min_drive_len"]:
            continue
        out.append(drive_df)
    return out


metadata = []

for split_name, ds, df in [("val", val_ds, val_df), ("test", test_ds, test_df)]:
    raw = _raw_drives(df)
    assert len(ds) == len(raw), f"{split_name}: drive count mismatch ({len(ds)} vs {len(raw)})"
    season = SEASONS[split_name]
    print(f"Scoring {len(ds)} {season} ({split_name}) drives...", flush=True)

    with torch.no_grad():
        for idx in range(len(ds)):
            accuracy, n_correct, n_valid, unique_types = _score_drive(ds, idx)

            raw_df = raw[idx]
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
                    "half_seconds": int(row.get("half_seconds_remaining", 900) or 900),
                    "game_seconds": int(row.get("game_seconds_remaining", 1800) or 1800),
                    "shotgun": int(row.get("formation_idx", 0) == 1),
                    "no_huddle": int(row.get("no_huddle_idx", 0)),
                    "result": row["play_type"],
                    "yards_gained": int(row.get("yards_gained", 0)),
                })

            metadata.append({
                "season": season,
                "team": first["posteam"],
                "opponent": first.get("defteam", "?"),
                "week": int(first.get("week", 0)),
                "accuracy": round(accuracy, 4),
                "n_correct": n_correct,
                "n_valid": n_valid,
                "n_plays": len(plays),
                "unique_types": unique_types,
                "is_exciting": _flag_exciting(plays),
                "plays": plays,
            })

            if (idx + 1) % 500 == 0:
                print(f"  {split_name} {idx + 1}/{len(ds)}...", flush=True)

with open("demo_drives.json", "w") as f:
    json.dump(metadata, f)

n_total = len(metadata)
n_exciting = sum(1 for m in metadata if m["is_exciting"])
n_val = sum(1 for m in metadata if m["season"] == SEASONS["val"])
n_test = sum(1 for m in metadata if m["season"] == SEASONS["test"])

print(f"\nExported {n_total} drives -> demo_drives.json", flush=True)
print(f"  2023 (val):  {n_val}", flush=True)
print(f"  2024 (test): {n_test}", flush=True)
print(f"  exciting:    {n_exciting} ({n_exciting/n_total:.1%})", flush=True)

accuracies = [m["accuracy"] for m in metadata if m["n_valid"] >= 3]
print(f"\nAccuracy distribution (drives with 3+ valid plays: {len(accuracies)}):", flush=True)
for threshold in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    count = sum(1 for a in accuracies if a >= threshold)
    print(f"  >= {threshold:.0%}: {count} drives ({count/len(accuracies):.0%})", flush=True)
