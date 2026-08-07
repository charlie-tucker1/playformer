"""Automated hyperparameter search to beat F1=0.863.

Runs experiments sequentially, logs results, stops when target is beaten.
Uses cached 17-season datasets for fast iteration (~5s/epoch).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

TARGET_F1 = 0.863
RESULTS_FILE = Path("autoresearch_results.jsonl")

# Base config matching commit 056a596 (the best known result)
BASE = {
    "patience": 10,
    "train_seasons": list(range(2006, 2023)),
    "n_numerical": 25,
    "d_model": 256, "n_heads": 4, "d_ff": 1024, "head_hidden": 128,
    "n_layers": 3, "peak_lr": 2e-4, "betas": (0.9, 0.95),
    "gradient_accumulation_steps": 2,
    "warmup_steps": 200, "dropout": 0.30,
    "weight_decay": 1e-3,
    "focal_gamma": 0.0, "ema_decay": 0.9995, "label_smoothing": 0.0,
    "epochs": 100, "rdrop_alpha": 0.3,
    "drop_path_rate": 0.0,
    "play_head_lr_mult": 1.0, "action_head_lr_mult": 1.0,
}

# Experiments: (name, config_overrides)
EXPERIMENTS = [
    # Phase 1: Find working EMA + minority class combo
    ("no-ema-baseline", {"ema_decay": 0.0, "rdrop_alpha": 0.0, "patience": 15}),
    ("no-ema+rdrop0.3", {"ema_decay": 0.0, "rdrop_alpha": 0.3, "patience": 15}),
    ("ema0.999+rdrop0.3", {"ema_decay": 0.999, "rdrop_alpha": 0.3, "patience": 20}),
    ("ema0.9990+warmup500", {"ema_decay": 0.999, "warmup_steps": 500, "patience": 20}),
    ("ema0.9995+warmup500", {"ema_decay": 0.9995, "warmup_steps": 500, "patience": 20}),
    ("ema0.9995+warmup1000", {"ema_decay": 0.9995, "warmup_steps": 1000, "patience": 20}),
    ("ema0.9995+patience30", {"ema_decay": 0.9995, "patience": 30}),

    # Phase 2: Regularization tuning (if phase 1 doesn't hit target)
    ("no-ema+dropout0.20", {"ema_decay": 0.0, "dropout": 0.20, "patience": 15}),
    ("no-ema+dropout0.25", {"ema_decay": 0.0, "dropout": 0.25, "patience": 15}),
    ("no-ema+smooth0.05", {"ema_decay": 0.0, "label_smoothing": 0.05, "patience": 15}),
    ("no-ema+rdrop0.5", {"ema_decay": 0.0, "rdrop_alpha": 0.5, "patience": 15}),
    ("no-ema+focal2.0", {"ema_decay": 0.0, "focal_gamma": 2.0, "patience": 15}),

    # Phase 3: LR / schedule tuning
    ("no-ema+lr3e-4", {"ema_decay": 0.0, "peak_lr": 3e-4, "patience": 15}),
    ("no-ema+lr1e-4", {"ema_decay": 0.0, "peak_lr": 1e-4, "patience": 20}),
    ("no-ema+warmup1000", {"ema_decay": 0.0, "warmup_steps": 1000, "patience": 15}),
    ("no-ema+accum4", {"ema_decay": 0.0, "gradient_accumulation_steps": 4, "patience": 15}),

    # Phase 4: Combine best findings
    # (will be added dynamically based on earlier results)
]


def run_experiment(name: str, overrides: dict) -> dict:
    """Run a single training experiment and parse results."""
    config = {**BASE, **overrides}

    # Write config to a temp file for the training script
    config_path = Path("/tmp/autoresearch_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f)

    # Run training
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"Overrides: {overrides}")
    print(f"{'='*60}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-c", f"""
import json, sys
sys.path.insert(0, '.')
from config import CONFIG
from train import train

with open('{config_path}') as f:
    config = json.load(f)
# Ensure list types survive JSON roundtrip
config['betas'] = tuple(config['betas'])
config['train_seasons'] = list(config['train_seasons'])

model, metrics = train(config=config, use_cached=True)
"""],
        capture_output=True, text=True, timeout=1800,
    )
    elapsed = time.time() - t0

    # Parse SUMMARY from stdout
    stdout = result.stdout
    print(stdout[-2000:] if len(stdout) > 2000 else stdout)
    if result.returncode != 0:
        print(f"STDERR: {result.stderr[-500:]}")

    parsed = {"name": name, "overrides": overrides, "elapsed": elapsed, "returncode": result.returncode}
    for line in stdout.split("\n"):
        line = line.strip()
        if line.startswith("val_macro_f1:"):
            parsed["val_f1"] = float(line.split(":")[1])
        elif line.startswith("val_accuracy:"):
            parsed["val_acc"] = float(line.split(":")[1])
        elif line.startswith("val_punt_acc:"):
            parsed["val_punt"] = float(line.split(":")[1])
        elif line.startswith("val_field_goal_acc:"):
            parsed["val_fg"] = float(line.split(":")[1])
        elif line.startswith("val_pass_acc:"):
            parsed["val_pass"] = float(line.split(":")[1])
        elif line.startswith("val_run_acc:"):
            parsed["val_run"] = float(line.split(":")[1])
        elif line.startswith("epochs_completed:"):
            parsed["epochs"] = int(line.split(":")[1])

    return parsed


def main():
    print(f"Target: val_macro_f1 > {TARGET_F1}")
    print(f"Experiments queued: {len(EXPERIMENTS)}")

    for i, (name, overrides) in enumerate(EXPERIMENTS):
        print(f"\n[{i+1}/{len(EXPERIMENTS)}] Running: {name}")

        result = run_experiment(name, overrides)

        # Log result
        with open(RESULTS_FILE, "a") as f:
            f.write(json.dumps(result) + "\n")

        f1 = result.get("val_f1", 0)
        punt = result.get("val_punt", 0)
        fg = result.get("val_fg", 0)
        epochs = result.get("epochs", "?")
        print(f"\n>>> {name}: F1={f1:.4f}  punt={punt:.1%}  FG={fg:.1%}  epochs={epochs}")

        if f1 > TARGET_F1:
            print(f"\n{'*'*60}")
            print(f"TARGET BEATEN! F1={f1:.4f} > {TARGET_F1}")
            print(f"Config: {name}")
            print(f"{'*'*60}")
            break
    else:
        # Print summary of all results
        print(f"\n{'='*60}")
        print("ALL EXPERIMENTS COMPLETE — target not beaten")
        print(f"{'='*60}")
        if RESULTS_FILE.exists():
            with open(RESULTS_FILE) as f:
                results = [json.loads(line) for line in f]
            results.sort(key=lambda r: r.get("val_f1", 0), reverse=True)
            print("\nTop 5:")
            for r in results[:5]:
                print(f"  {r['name']}: F1={r.get('val_f1',0):.4f}  punt={r.get('val_punt',0):.1%}  FG={r.get('val_fg',0):.1%}")


if __name__ == "__main__":
    main()
