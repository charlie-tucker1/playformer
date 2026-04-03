"""PlayFormer evaluation — full test metrics + baselines."""

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)
from sklearn.linear_model import LogisticRegression

from config import CONFIG, PLAY_TYPE_MAP, PLAY_TYPE_NAMES
from dataset import build_datasets, CAT_COLS, NUM_COLS


# ---------------------------------------------------------------------------
# Full model evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def full_evaluation(
    model: nn.Module,
    loader: DataLoader,
    config: dict = CONFIG,
    device: torch.device = None,
) -> dict:
    """Comprehensive test evaluation with all metrics."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    all_logits = []
    all_labels = []

    for batch in loader:
        cat_feats = batch["cat_feats"].to(device, non_blocking=True)
        num_feats = batch["num_feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.float16):
            logits = model(cat_feats, num_feats, padding_mask)

        valid = labels.reshape(-1) != -100
        all_logits.append(logits.reshape(-1, config["n_classes"])[valid].float().cpu())
        all_labels.append(labels.reshape(-1)[valid].cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.softmax(all_logits, dim=-1).numpy()
    all_preds = all_logits.argmax(dim=-1).numpy()

    # --- Metrics ---
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Top-2 accuracy
    top2_preds = np.argsort(all_probs, axis=-1)[:, -2:]
    top2_acc = np.mean([all_labels[i] in top2_preds[i] for i in range(len(all_labels))])

    # McFadden's pseudo-R^2
    # R^2 = 1 - (log-lik model / log-lik null)
    eps = 1e-10
    log_lik_model = np.mean(
        np.log(all_probs[np.arange(len(all_labels)), all_labels] + eps)
    )
    # Null model: predict class proportions
    class_freq = np.bincount(all_labels, minlength=config["n_classes"]) / len(all_labels)
    log_lik_null = np.mean(np.log(class_freq[all_labels] + eps))
    pseudo_r2 = 1 - (log_lik_model / log_lik_null)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    target_names = [PLAY_TYPE_NAMES[i] for i in range(config["n_classes"])]

    # Print report
    print("=" * 60)
    print("PLAYFORMER — TEST EVALUATION")
    print("=" * 60)
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Macro F1:       {macro_f1:.4f}")
    print(f"Top-2 Accuracy: {top2_acc:.4f}")
    print(f"Pseudo-R²:      {pseudo_r2:.4f}")
    print()
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names, zero_division=0))
    print("Confusion Matrix:")
    print(cm)
    print()

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "top2_accuracy": top2_acc,
        "pseudo_r2": pseudo_r2,
        "confusion_matrix": cm,
        "all_preds": all_preds,
        "all_labels": all_labels,
        "all_probs": all_probs,
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def _flatten_features(df):
    """Extract flat feature vectors from a DataFrame for baseline models."""
    cat_vals = df[CAT_COLS].values.astype(np.float32)
    num_vals = df[NUM_COLS].values.astype(np.float32)
    X = np.concatenate([cat_vals, num_vals], axis=1)
    y = df["label"].values
    # Drop any NaN rows
    valid = ~np.isnan(X).any(axis=1)
    return X[valid], y[valid]


def build_majority_baseline(test_df) -> dict:
    """Always predict the most common class (pass)."""
    y_test = test_df["label"].values
    majority_class = 0  # pass
    preds = np.full_like(y_test, majority_class)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(f"Majority Baseline — Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "name": "Majority (always pass)"}


def build_lookup_baseline(train_df, test_df) -> dict:
    """P(play_type | down, yards_to_go_bucket) from training frequencies."""
    # Bucket yards to go
    train = train_df.copy()
    test = test_df.copy()
    train["ytg_bucket"] = train["ydstogo"].clip(1, 20).astype(int)
    test["ytg_bucket"] = test["ydstogo"].clip(1, 20).astype(int)

    # Build lookup table
    lookup = train.groupby(["down", "ytg_bucket"])["label"].apply(
        lambda x: x.value_counts().idxmax()
    ).to_dict()

    # Most common overall as fallback
    fallback = train["label"].value_counts().idxmax()

    preds = test.apply(
        lambda row: lookup.get((row["down"], row["ytg_bucket"]), fallback), axis=1
    ).values
    y_test = test["label"].values

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(f"Lookup Baseline  — Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "name": "Lookup (down x YTG)"}


def build_logistic_baseline(train_df, val_df, test_df) -> dict:
    """Logistic regression on the same feature set."""
    X_train, y_train = _flatten_features(train_df)
    X_test, y_test = _flatten_features(test_df)

    model = LogisticRegression(
        max_iter=1000, multi_class="multinomial", solver="lbfgs",
        class_weight="balanced", n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(f"Logistic Baseline — Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "name": "Logistic Regression"}


def build_xgboost_baseline(train_df, val_df, test_df) -> dict:
    """XGBoost classifier on the same feature set."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("XGBoost not installed, skipping baseline.")
        return {"accuracy": 0, "macro_f1": 0, "name": "XGBoost (not installed)"}

    X_train, y_train = _flatten_features(train_df)
    X_val, y_val = _flatten_features(val_df)
    X_test, y_test = _flatten_features(test_df)

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        device="cuda",
        eval_metric="mlogloss",
        early_stopping_rounds=20,
        verbosity=1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(f"XGBoost Baseline — Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "name": "XGBoost"}


def run_all_baselines(train_df, val_df, test_df) -> list[dict]:
    """Run all baselines and return results."""
    print("\n=== Baselines ===")
    results = [
        build_majority_baseline(test_df),
        build_lookup_baseline(train_df, test_df),
        build_logistic_baseline(train_df, val_df, test_df),
        build_xgboost_baseline(train_df, val_df, test_df),
    ]
    return results


if __name__ == "__main__":
    from train import setup_hardware

    device = setup_hardware()

    print("Loading data...")
    train_ds, val_ds, test_ds, train_df, val_df, test_df = build_datasets()

    # Run baselines
    run_all_baselines(train_df, val_df, test_df)

    # If a trained model exists, evaluate it
    import os
    if os.path.exists("checkpoints/best_model.pt"):
        print("\n=== PlayFormer Evaluation ===")
        from model import PlayFormer
        model = PlayFormer(CONFIG).to(device)
        model.load_state_dict(torch.load("checkpoints/best_model.pt", weights_only=True))

        loader_kwargs = {
            "batch_size": CONFIG["batch_size"],
            "num_workers": CONFIG["num_workers"],
            "pin_memory": CONFIG["pin_memory"],
            "persistent_workers": CONFIG["persistent_workers"] and CONFIG["num_workers"] > 0,
            "prefetch_factor": CONFIG["prefetch_factor"] if CONFIG["num_workers"] > 0 else None,
        }
        test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
        full_evaluation(model, test_loader, CONFIG, device)
