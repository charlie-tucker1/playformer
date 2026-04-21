"""Ensemble eval: load N checkpoints, average softmax probs over val and test."""

import sys
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from config import CONFIG, PLAY_TYPE_NAMES
from model import PlayFormer

CACHE_DIR = "data/cached"
CONFIG_OVERRIDES = {
    "n_numerical": 25, "d_model": 256, "n_heads": 4, "d_ff": 1024,
    "head_hidden": 128, "n_layers": 3, "dropout": 0.20,
}


def load_dataset(name: str):
    return torch.load(f"{CACHE_DIR}/{name}_ds.pt", weights_only=False)


@torch.no_grad()
def collect_probs(model, loader, device, n_classes):
    model.eval()
    all_probs = []
    all_labels = []
    for batch in loader:
        cat = batch["cat_feats"].to(device, non_blocking=True)
        num = batch["num_feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        pad = batch["padding_mask"].to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(cat, num, pad)
        probs = torch.softmax(logits.float(), dim=-1).reshape(-1, n_classes)
        flat_labels = labels.reshape(-1)
        valid = flat_labels != -100
        all_probs.append(probs[valid].cpu())
        all_labels.append(flat_labels[valid].cpu())
    return torch.cat(all_probs), torch.cat(all_labels)


def report(probs, labels, tag):
    preds = probs.argmax(dim=-1).numpy()
    y = labels.numpy()
    acc = (preds == y).mean()
    f1 = f1_score(y, preds, average="macro", zero_division=0)
    per_class = {PLAY_TYPE_NAMES[i]: (preds[y == i] == i).mean()
                 for i in range(probs.shape[1]) if (y == i).any()}
    print(f"{tag}: acc={acc:.4f} macro_f1={f1:.6f}")
    for k, v in per_class.items():
        print(f"  {k}: {v:.4f}")
    return f1


def main():
    ckpts = sys.argv[1:]
    if not ckpts:
        print("Usage: ensemble.py ckpt1.pt ckpt2.pt ...")
        sys.exit(1)
    config = {**CONFIG, **CONFIG_OVERRIDES}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = load_dataset("val")
    test_ds = load_dataset("test")
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

    val_probs_sum = None
    test_probs_sum = None
    val_labels = test_labels = None
    n_classes = config["n_classes"]

    for ckpt in ckpts:
        print(f"\n--- {ckpt} ---")
        model = PlayFormer(config).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

        vp, vl = collect_probs(model, val_loader, device, n_classes)
        tp, tl = collect_probs(model, test_loader, device, n_classes)
        report(vp, vl, "val")
        report(tp, tl, "test")

        val_probs_sum = vp if val_probs_sum is None else val_probs_sum + vp
        test_probs_sum = tp if test_probs_sum is None else test_probs_sum + tp
        val_labels = vl
        test_labels = tl

    print(f"\n=== ENSEMBLE ({len(ckpts)} models) ===")
    val_probs_avg = val_probs_sum / len(ckpts)
    test_probs_avg = test_probs_sum / len(ckpts)
    report(val_probs_avg, val_labels, "ensemble val")
    report(test_probs_avg, test_labels, "ensemble test")


if __name__ == "__main__":
    main()
