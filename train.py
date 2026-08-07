"""PlayFormer training loop — AMP, gradient accumulation, early stopping."""

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from config import CONFIG, PLAY_TYPE_NAMES
from dataset import build_datasets
from model import PlayFormer, count_parameters


# ---------------------------------------------------------------------------
# Cached data loading (for autoresearch)
# ---------------------------------------------------------------------------

def load_cached_datasets():
    """Load pre-cached DriveDataset objects from disk."""
    from prepare import CACHE_DIR
    return tuple(
        torch.load(CACHE_DIR / f"{s}_ds.pt", weights_only=False)
        for s in ["train", "val", "test"]
    )


# ---------------------------------------------------------------------------
# Hardware setup
# ---------------------------------------------------------------------------

def setup_hardware(config: dict = CONFIG) -> torch.device:
    """Configure device, TF32, cuDNN, seeding."""
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    return device


# ---------------------------------------------------------------------------
# Learning rate scheduler
# ---------------------------------------------------------------------------

class WarmupCosineScheduler:
    """Linear warmup -> cosine annealing to min_lr."""

    def __init__(self, optimizer, peak_lr: float, min_lr: float,
                 warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.current_step = 0
        self.lr_mults = [pg["lr"] / peak_lr for pg in optimizer.param_groups]

    def step(self):
        self.current_step += 1
        lr = self._compute_lr()
        for pg, mult in zip(self.optimizer.param_groups, self.lr_mults):
            pg["lr"] = lr * mult

    def _compute_lr(self) -> float:
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            return self.peak_lr * (self.current_step / max(1, self.warmup_steps))
        else:
            # Cosine annealing
            progress = (self.current_step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            progress = min(progress, 1.0)
            return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopper:
    """Track best validation metric and save checkpoints."""

    def __init__(self, patience: int, min_delta: float = 0.0,
                 checkpoint_path: str = "checkpoints/best_model.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.best_score = -float("inf")
        self.best_metrics = {}
        self.counter = 0

    def __call__(self, score: float, model: nn.Module,
                 metrics: dict | None = None) -> bool:
        """Returns True if training should stop."""
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_metrics = dict(metrics) if metrics else {}
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Exponential Moving Average
# ---------------------------------------------------------------------------

class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v, 1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def apply(self, model: nn.Module):
        """Copy EMA weights into model (save originals first)."""
        self._backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: nn.Module):
        """Restore original weights."""
        model.load_state_dict(self._backup)

    def state_dict(self):
        return self.shadow


# ---------------------------------------------------------------------------
# Training one epoch
# ---------------------------------------------------------------------------

def _make_head_labels(labels: torch.Tensor):
    """Convert 4-class labels to dual-head labels.

    Returns:
        action_labels: {0=play, 1=punt, 2=FG}, -100 for padding
        play_labels:   {0=pass, 1=run}, -100 for punt/FG/padding
    """
    action_labels = labels.clone()
    is_play = (labels == 0) | (labels == 1)
    action_labels[is_play] = 0       # pass/run -> play
    action_labels[labels == 2] = 1   # punt
    action_labels[labels == 3] = 2   # FG

    play_labels = labels.clone()
    play_labels[(labels == 2) | (labels == 3)] = -100  # ignore punt/FG
    return action_labels, play_labels


def train_one_epoch(
    model: nn.Module,
    action_criterion: nn.Module,
    play_criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: GradScaler,
    config: dict,
    device: torch.device,
    loader: DataLoader,
    ema: "EMA | None" = None,
) -> dict:
    """Train for one epoch with dual-head loss, AMP, and gradient accumulation."""
    model.train()
    accum_steps = config["gradient_accumulation_steps"]

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        cat_feats = batch["cat_feats"].to(device, non_blocking=True)
        num_feats = batch["num_feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.bfloat16):
            combined, action_logits, play_logits = model(
                cat_feats, num_feats, padding_mask, return_heads=True
            )

            # Dual-head loss: action (play/punt/FG) + play (pass/run)
            action_labels, play_labels = _make_head_labels(labels)
            action_loss = action_criterion(
                action_logits.reshape(-1, 3), action_labels.reshape(-1)
            )
            play_loss = play_criterion(
                play_logits.reshape(-1, 2), play_labels.reshape(-1)
            )
            loss = action_loss + play_loss

            # R-Drop: KL divergence between two forward passes
            rdrop_alpha = config.get("rdrop_alpha", 0.0)
            if rdrop_alpha > 0:
                combined2, _, _ = model(
                    cat_feats, num_feats, padding_mask, return_heads=True
                )
                valid = labels.reshape(-1) != -100
                p1 = F.log_softmax(combined.reshape(-1, config["n_classes"])[valid], dim=-1)
                p2 = F.log_softmax(combined2.reshape(-1, config["n_classes"])[valid], dim=-1)
                kl_loss = 0.5 * (
                    F.kl_div(p1, p2.exp(), reduction="batchmean") +
                    F.kl_div(p2, p1.exp(), reduction="batchmean")
                )
                loss = loss + rdrop_alpha * kl_loss

            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            if ema is not None:
                ema.update(model)

        # Metrics (on non-padded positions, using combined 4-class output)
        with torch.no_grad():
            valid = labels.reshape(-1) != -100
            preds = combined.reshape(-1, config["n_classes"]).argmax(dim=-1)
            total_correct += (preds[valid] == labels.reshape(-1)[valid]).sum().item()
            total_tokens += valid.sum().item()
            total_loss += loss.item() * accum_steps

    avg_loss = total_loss / len(loader)
    accuracy = total_correct / max(1, total_tokens)
    return {"loss": avg_loss, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: dict = CONFIG,
) -> dict:
    """Evaluate model on a DataLoader. Uses combined 4-class log-probs."""
    model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in loader:
        cat_feats = batch["cat_feats"].to(device, non_blocking=True)
        num_feats = batch["num_feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(cat_feats, num_feats, padding_mask)
            # CE on log-probs gives correct cross-entropy: -log P(target)
            flat_logits = logits.reshape(-1, config["n_classes"])
            flat_labels = labels.reshape(-1)
            valid_mask = flat_labels != -100
            if valid_mask.any():
                loss = nn.functional.cross_entropy(
                    flat_logits[valid_mask], flat_labels[valid_mask]
                )
            else:
                loss = torch.tensor(0.0)

        total_loss += loss.item()

        preds = flat_logits.argmax(dim=-1)
        all_preds.append(preds[valid_mask].cpu())
        all_labels.append(flat_labels[valid_mask].cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    accuracy = (all_preds == all_labels).mean()
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Top-2 accuracy would need logits; skip for val loop (evaluate.py has full version)
    # Per-class accuracy
    per_class = {}
    for cls_idx in range(config["n_classes"]):
        mask = all_labels == cls_idx
        if mask.sum() > 0:
            cls_name = PLAY_TYPE_NAMES.get(cls_idx, str(cls_idx))
            per_class[cls_name] = (all_preds[mask] == cls_idx).mean()

    return {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Compute class weights
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss with class weights and label smoothing support."""

    def __init__(self, weight=None, gamma=2.0, ignore_index=-100, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        # Standard CE with label smoothing (unreduced)
        ce_loss = nn.functional.cross_entropy(
            logits, targets, weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # Get probabilities of correct class
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def compute_action_weights() -> torch.Tensor:
    """Inverse frequency weights for action head: {play, punt, FG}."""
    freq = torch.tensor([0.90, 0.071, 0.029])
    weights = 1.0 / freq
    weights = weights / weights.sum() * len(weights)
    return weights


def compute_play_weights() -> torch.Tensor:
    """Inverse frequency weights for play head: {pass, run}."""
    freq = torch.tensor([0.582, 0.418])  # pass/run ratio among non-special-teams plays
    weights = 1.0 / freq
    weights = weights / weights.sum() * len(weights)
    return weights


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config: dict = CONFIG, use_cached: bool = False):
    """Full training orchestration."""
    device = setup_hardware(config)

    # Data
    print("\n=== Loading Data ===")
    if use_cached:
        print("Loading cached datasets...")
        train_ds, val_ds, test_ds = load_cached_datasets()
    else:
        train_ds, val_ds, test_ds, train_df, val_df, test_df = build_datasets(config)

    # On Windows, each DataLoader worker spawns a full copy of the dataset.
    # With cached datasets (already in memory), workers just waste RAM.
    n_workers = 0 if use_cached else config["num_workers"]
    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": n_workers,
        "pin_memory": config["pin_memory"],
        "persistent_workers": config["persistent_workers"] and n_workers > 0,
        "prefetch_factor": config["prefetch_factor"] if n_workers > 0 else None,
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # Model
    print("\n=== Building Model ===")
    model = PlayFormer(config).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Optimizer + scheduler (param groups: higher LR for play head)
    play_head_params = set(id(p) for p in model.play_head.parameters())
    action_head_params = set(id(p) for p in model.action_head.parameters())
    backbone_params = [p for p in model.parameters()
                       if id(p) not in play_head_params and id(p) not in action_head_params]
    play_head_lr_mult = config.get("play_head_lr_mult", 1.0)
    action_head_lr_mult = config.get("action_head_lr_mult", 1.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params},
            {"params": list(model.action_head.parameters()), "lr": config["peak_lr"] * action_head_lr_mult},
            {"params": list(model.play_head.parameters()), "lr": config["peak_lr"] * play_head_lr_mult},
        ],
        lr=config["peak_lr"],
        weight_decay=config["weight_decay"],
        betas=config.get("betas", (0.9, 0.999)),
    )

    steps_per_epoch = len(train_loader) // config["gradient_accumulation_steps"]
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = WarmupCosineScheduler(
        optimizer, config["peak_lr"], config["min_lr"],
        config["warmup_steps"], total_steps,
    )

    # Dual-head losses
    action_weights = compute_action_weights().to(device)
    action_criterion = FocalLoss(
        weight=action_weights,
        gamma=config.get("focal_gamma", 2.0),
        ignore_index=-100,
        label_smoothing=config["label_smoothing"],
    )
    play_weights = compute_play_weights().to(device)
    play_criterion = FocalLoss(
        weight=play_weights,
        gamma=config.get("focal_gamma", 2.0),
        ignore_index=-100,
        label_smoothing=config["label_smoothing"],
    )

    # AMP scaler
    scaler = GradScaler()

    # Early stopping
    early_stopper = EarlyStopper(
        patience=config["patience"],
        checkpoint_path=config.get("checkpoint_path", "checkpoints/best_model.pt"),
    )

    # EMA
    ema_decay = config.get("ema_decay", 0.0)
    ema = EMA(model, decay=ema_decay) if ema_decay > 0 else None

    # SWA: collect (epoch, val_f1, state_dict_clone) when val_f1 exceeds threshold
    swa_threshold = config.get("swa_threshold", 0.83)
    swa_checkpoints: list = []

    # Training history
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_f1": [], "lr": []}

    print(f"\n=== Training ({config['epochs']} epochs, effective batch={config['batch_size'] * config['gradient_accumulation_steps']}) ===")

    from prepare import TIME_BUDGET
    train_start_time = time.time()
    epochs_completed = 0

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, action_criterion, play_criterion,
            optimizer, scheduler, scaler, config, device, train_loader, ema=ema
        )

        # NaN / explosion guard
        if math.isnan(train_metrics["loss"]) or train_metrics["loss"] > 100:
            print(f"\nTrain loss is {train_metrics['loss']:.4f} — aborting (NaN or explosion).")
            sys.exit(1)

        # Evaluate on EMA weights if available
        if ema is not None:
            ema.apply(model)
        val_metrics = evaluate(model, val_loader, None, device, config)

        elapsed = time.time() - t0
        lr = scheduler.get_lr()
        epochs_completed = epoch

        # Log
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["macro_f1"])
        history["lr"].append(lr)

        print(
            f"Epoch {epoch:3d}/{config['epochs']} | "
            f"Train Loss: {train_metrics['loss']:.4f}  Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}  Acc: {val_metrics['accuracy']:.4f}  "
            f"F1: {val_metrics['macro_f1']:.4f} | "
            f"LR: {lr:.2e} | {elapsed:.1f}s"
        )

        # Per-class accuracy (compact)
        cls_str = "  ".join(f"{k}:{v:.3f}" for k, v in val_metrics["per_class"].items())
        print(f"         Per-class: {cls_str}")

        # SWA snapshot — collect promising checkpoints (BEFORE EMA restore so we
        # snapshot whatever weights produced the eval metric)
        if val_metrics["macro_f1"] >= swa_threshold:
            swa_checkpoints.append((
                epoch, val_metrics["macro_f1"],
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            ))

        # Early stopping on macro F1 (model has EMA weights during save)
        should_stop = early_stopper(val_metrics["macro_f1"], model, val_metrics)
        if ema is not None:
            ema.restore(model)
        if should_stop:
            print(f"\nEarly stopping at epoch {epoch} (best F1: {early_stopper.best_score:.4f})")
            break

        # Wall-clock timeout
        if time.time() - train_start_time >= TIME_BUDGET:
            print(f"\nTime budget ({TIME_BUDGET}s) reached at epoch {epoch}")
            break

    # Save history
    Path("checkpoints").mkdir(exist_ok=True)
    with open("checkpoints/history.json", "w") as f:
        json.dump(history, f, indent=2)

    # SWA: average top-K saved checkpoints (only if collected)
    swa_top_k = config.get("swa_top_k", 0)
    if swa_top_k > 0 and len(swa_checkpoints) >= 2:
        swa_checkpoints.sort(key=lambda x: x[1], reverse=True)
        top = swa_checkpoints[:swa_top_k]
        print(f"\n=== SWA: averaging top {len(top)} checkpoints ===")
        for ep, f1 in [(t[0], t[1]) for t in top]:
            print(f"  epoch {ep}: F1={f1:.4f}")
        keys = top[0][2].keys()
        avg_state = {}
        for k in keys:
            t0 = top[0][2][k]
            if t0.is_floating_point():
                stacked = torch.stack([s[2][k].float() for s in top], dim=0)
                avg_state[k] = stacked.mean(dim=0).to(t0.dtype)
            else:
                avg_state[k] = t0
        model.load_state_dict({k: v.to(device) for k, v in avg_state.items()})
        # Recompute BN running stats on train data
        model.train()
        with torch.no_grad():
            for batch in train_loader:
                cat = batch["cat_feats"].to(device, non_blocking=True)
                num = batch["num_feats"].to(device, non_blocking=True)
                mask = batch["padding_mask"].to(device, non_blocking=True)
                _ = model(cat, num, mask)
        model.eval()
        swa_val = evaluate(model, val_loader, None, device, config)
        print(f"\nSWA val_macro_f1: {swa_val['macro_f1']:.6f}")
        for k, v in swa_val["per_class"].items():
            print(f"  swa_{k}: {v:.4f}")
        if swa_val["macro_f1"] > early_stopper.best_score:
            print(f"SWA beats single best ({swa_val['macro_f1']:.4f} > {early_stopper.best_score:.4f}) — saving as best")
            torch.save(model.state_dict(), early_stopper.checkpoint_path)
            early_stopper.best_score = swa_val["macro_f1"]
            early_stopper.best_metrics = swa_val
        else:
            print(f"SWA did not beat single best ({swa_val['macro_f1']:.4f} vs {early_stopper.best_score:.4f})")

    # Load best model and evaluate on test set
    print("\n=== Test Evaluation ===")
    model.load_state_dict(torch.load(config.get("checkpoint_path", "checkpoints/best_model.pt"), weights_only=True))
    test_metrics = evaluate(model, test_loader, None, device, config)
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
    for k, v in test_metrics["per_class"].items():
        print(f"  {k}: {v:.4f}")

    # Machine-parseable summary block (for autoresearch agent)
    training_seconds = time.time() - train_start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / 1e6
        if device.type == "cuda" else 0.0
    )
    num_params = count_parameters(model)

    print("\n--- SUMMARY ---")
    print(f"val_macro_f1: {early_stopper.best_score:.6f}")
    print(f"val_accuracy: {early_stopper.best_metrics.get('accuracy', val_metrics['accuracy']):.6f}")
    best_per_class = early_stopper.best_metrics.get("per_class", val_metrics.get("per_class", {}))
    for cls_name, cls_acc in best_per_class.items():
        print(f"val_{cls_name}_acc: {cls_acc:.6f}")
    print(f"peak_vram_mb: {peak_vram_mb:.1f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"num_params: {num_params}")
    print(f"epochs_completed: {epochs_completed}")

    return model, test_metrics


if __name__ == "__main__":
    use_cached = "--cached" in sys.argv
    seed_override = None
    ckpt_override = None
    for i, a in enumerate(sys.argv):
        if a == "--seed" and i + 1 < len(sys.argv):
            seed_override = int(sys.argv[i + 1])
        elif a == "--ckpt" and i + 1 < len(sys.argv):
            ckpt_override = sys.argv[i + 1]
    config = {**CONFIG, "patience": 25,
              "train_seasons": list(range(2006, 2023)),
              "n_numerical": 25,
              "d_model": 256, "n_heads": 4, "d_ff": 1024, "head_hidden": 128,
              "n_layers": 3, "peak_lr": 1.5e-4, "betas": (0.9, 0.95),
              "gradient_accumulation_steps": 2,
              "warmup_steps": 200, "dropout": 0.20,
              "weight_decay": 1e-3,
              "focal_gamma": 0.0, "ema_decay": 0.0, "label_smoothing": 0.0, "epochs": 100, "rdrop_alpha": 0.0,
              "drop_path_rate": 0.0,
              "play_head_lr_mult": 1.0, "action_head_lr_mult": 1.0,
              "swa_top_k": 3, "swa_threshold": 0.84}
    if seed_override is not None:
        config["seed"] = seed_override
    if ckpt_override is not None:
        config["checkpoint_path"] = ckpt_override
    model, metrics = train(config=config, use_cached=use_cached)
