"""PlayFormer visualizations — attention, situation plots, t-SNE, training curves."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from config import CONFIG, PLAY_TYPE_NAMES
from model import PlayFormer, AttentionExtractor, enable_attention_output

plt.style.use("seaborn-v0_8-whitegrid")
FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Attention rollout
# ---------------------------------------------------------------------------

def compute_attention_rollout(attention_weights_per_layer: list[np.ndarray]) -> np.ndarray:
    """
    Compute attention rollout across layers.
    Each input: (T, T) attention matrix for one layer.
    Returns: (T, T) rolled-out attention.
    """
    result = None
    for attn in attention_weights_per_layer:
        # Add residual connection (identity)
        attn = 0.5 * attn + 0.5 * np.eye(attn.shape[0])
        # Normalize rows
        attn = attn / (attn.sum(axis=-1, keepdims=True) + 1e-8)
        if result is None:
            result = attn
        else:
            result = result @ attn
    return result


# ---------------------------------------------------------------------------
# Drive attention heatmap
# ---------------------------------------------------------------------------

def plot_drive_attention_heatmap(
    attn_weights: list[np.ndarray],
    play_descriptions: list[str],
    probs: np.ndarray = None,
    true_label: int = None,
    save_path: str = None,
):
    """
    Plot attention heatmap for a single drive.
    attn_weights: list of (T, T) arrays per layer.
    play_descriptions: list of str labels for each play.
    """
    rollout = compute_attention_rollout(attn_weights)
    T = len(play_descriptions)
    rollout = rollout[:T, :T]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(rollout, cmap="Blues", aspect="auto")
    ax.set_xticks(range(T))
    ax.set_yticks(range(T))
    ax.set_xticklabels(play_descriptions, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(play_descriptions, fontsize=8)
    ax.set_xlabel("Key (attends to)")
    ax.set_ylabel("Query (current position)")
    ax.set_title("Attention Rollout")
    plt.colorbar(im, ax=ax, label="Attention Weight")

    if probs is not None and true_label is not None:
        pred_label = PLAY_TYPE_NAMES[np.argmax(probs)]
        true_name = PLAY_TYPE_NAMES[true_label]
        ax.set_title(f"Attention Rollout | True: {true_name} | Pred: {pred_label} ({probs.max():.1%})")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


# ---------------------------------------------------------------------------
# Per-head attention
# ---------------------------------------------------------------------------

def plot_per_head_attention(
    attn_weights: np.ndarray,
    layer_idx: int,
    play_labels: list[str],
    save_path: str = None,
):
    """
    Plot attention maps for each head in a given layer.
    attn_weights: (n_heads, T, T) for the specified layer.
    """
    n_heads = attn_weights.shape[0]
    T = len(play_labels)

    fig, axes = plt.subplots(1, n_heads, figsize=(5 * n_heads, 5))
    if n_heads == 1:
        axes = [axes]

    for h, ax in enumerate(axes):
        im = ax.imshow(attn_weights[h, :T, :T], cmap="Blues", aspect="auto")
        ax.set_title(f"Head {h}")
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        ax.set_xticklabels(play_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(play_labels, fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f"Layer {layer_idx} — Per-Head Attention", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


# ---------------------------------------------------------------------------
# Situation heatmap (Down x Distance -> pass probability)
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_situation_heatmap(model: PlayFormer, config: dict = CONFIG, device=None, save_path=None):
    """Heatmap: P(pass) for each (down, yards-to-go) combination."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    downs = [1, 2, 3, 4]
    distances = list(range(1, 21))
    pass_probs = np.zeros((len(downs), len(distances)))

    for di, down in enumerate(downs):
        for yi, ytg in enumerate(distances):
            # Build a single-play input (position 0 of a length-1 drive)
            cat = torch.zeros(1, 1, 5, dtype=torch.long, device=device)
            num = torch.zeros(1, 1, 15, dtype=torch.float32, device=device)
            pad = torch.zeros(1, config["max_seq_len"], dtype=torch.bool, device=device)

            # Only position 0 is real
            pad[:, 1:] = True

            cat[0, 0, 0] = down - 1  # down_idx
            num[0, 0, 0] = ytg / 30.0  # yards_to_go_norm
            num[0, 0, 1] = 0.65  # yard_line_norm (35 yard line)
            num[0, 0, 2] = 0.0  # score_diff_norm (tied)
            num[0, 0, 3] = 0.5  # half_seconds_norm
            num[0, 0, 4] = 0.5  # game_seconds_norm
            num[0, 0, 7] = 0.5  # wp
            num[0, 0, 9] = 0.5  # season_progress

            # Pad to max_seq_len
            cat_full = torch.zeros(1, config["max_seq_len"], 5, dtype=torch.long, device=device)
            num_full = torch.zeros(1, config["max_seq_len"], 15, dtype=torch.float32, device=device)
            cat_full[:, :1] = cat
            num_full[:, :1] = num

            logits = model(cat_full, num_full, pad)
            probs = torch.softmax(logits[0, 0], dim=-1).cpu().numpy()
            pass_probs[di, yi] = probs[0]  # P(pass)

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(pass_probs, cmap="RdYlBu_r", aspect="auto", vmin=0.3, vmax=0.9)
    ax.set_xticks(range(len(distances)))
    ax.set_xticklabels(distances)
    ax.set_yticks(range(len(downs)))
    ax.set_yticklabels([f"{d}st" if d == 1 else f"{d}nd" if d == 2 else f"{d}rd" if d == 3 else f"{d}th" for d in downs])
    ax.set_xlabel("Yards to Go")
    ax.set_ylabel("Down")
    ax.set_title("P(Pass) by Down & Distance")
    plt.colorbar(im, ax=ax, label="P(pass)")

    # Annotate cells
    for di in range(len(downs)):
        for yi in range(len(distances)):
            ax.text(yi, di, f"{pass_probs[di, yi]:.0%}",
                    ha="center", va="center", fontsize=7,
                    color="white" if pass_probs[di, yi] > 0.65 else "black")

    plt.tight_layout()
    save_path = save_path or str(FIGDIR / "situation_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved situation heatmap to {save_path}")
    return fig


# ---------------------------------------------------------------------------
# Team predictability ranking
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_team_predictability(model, test_loader, config=CONFIG) -> dict:
    """Compute per-team prediction accuracy (higher = more predictable)."""
    device = next(model.parameters()).device
    model.eval()

    team_correct = {}
    team_total = {}

    for batch in test_loader:
        cat_feats = batch["cat_feats"].to(device)
        num_feats = batch["num_feats"].to(device)
        labels = batch["labels"].to(device)
        padding_mask = batch["padding_mask"].to(device)

        with autocast(device_type="cuda", dtype=torch.float16):
            logits = model(cat_feats, num_feats, padding_mask)

        preds = logits.argmax(dim=-1)
        valid = labels != -100
        teams = cat_feats[:, :, 1]  # team_idx

        for b in range(cat_feats.size(0)):
            for t in range(cat_feats.size(1)):
                if valid[b, t]:
                    team_id = teams[b, t].item()
                    correct = (preds[b, t] == labels[b, t]).item()
                    team_correct[team_id] = team_correct.get(team_id, 0) + correct
                    team_total[team_id] = team_total.get(team_id, 0) + 1

    from dataset import NFL_TEAMS
    results = {}
    for team_id, total in team_total.items():
        if team_id < len(NFL_TEAMS):
            name = NFL_TEAMS[team_id]
            results[name] = team_correct.get(team_id, 0) / total

    return dict(sorted(results.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------------------
# Play embeddings (t-SNE)
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_play_embeddings(
    model: PlayFormer,
    loader: DataLoader,
    config: dict = CONFIG,
    method: str = "tsne",
    max_points: int = 5000,
    save_path: str = None,
):
    """t-SNE or UMAP of play embeddings colored by play type."""
    device = next(model.parameters()).device
    model.eval()

    all_embs = []
    all_labels = []

    for batch in loader:
        cat_feats = batch["cat_feats"].to(device)
        num_feats = batch["num_feats"].to(device)
        labels = batch["labels"]
        padding_mask = batch["padding_mask"].to(device)

        embs = model.get_embeddings(cat_feats, num_feats, padding_mask).cpu()
        valid = labels != -100

        for b in range(embs.size(0)):
            for t in range(embs.size(1)):
                if valid[b, t]:
                    all_embs.append(embs[b, t].numpy())
                    all_labels.append(labels[b, t].item())

        if len(all_embs) >= max_points:
            break

    all_embs = np.array(all_embs[:max_points])
    all_labels = np.array(all_labels[:max_points])

    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    else:
        from umap import UMAP
        reducer = UMAP(n_components=2, random_state=42)

    coords = reducer.fit_transform(all_embs)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for cls_idx in range(config["n_classes"]):
        mask = all_labels == cls_idx
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=colors[cls_idx], label=PLAY_TYPE_NAMES[cls_idx],
                   alpha=0.4, s=10)

    ax.legend(fontsize=12)
    ax.set_title(f"Play Embeddings ({method.upper()})")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    plt.tight_layout()

    save_path = save_path or str(FIGDIR / f"embeddings_{method}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved embedding plot to {save_path}")
    return fig


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(history_path: str = "checkpoints/history.json", save_path: str = None):
    """Plot training and validation loss/accuracy/F1 curves."""
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, h["train_loss"], label="Train")
    axes[0].plot(epochs, h["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, h["train_acc"], label="Train")
    axes[1].plot(epochs, h["val_acc"], label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    # F1 + LR
    ax1 = axes[2]
    ax1.plot(epochs, h["val_f1"], label="Val Macro F1", color="green")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Macro F1")
    ax1.set_title("Validation F1 & Learning Rate")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(epochs, h["lr"], label="LR", color="gray", alpha=0.5, linestyle="--")
    ax2.set_ylabel("Learning Rate")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    save_path = save_path or str(FIGDIR / "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to {save_path}")
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, config=CONFIG, save_path=None):
    """Plot a styled confusion matrix."""
    from sklearn.metrics import confusion_matrix as cm_fn

    cm = cm_fn(y_true, y_pred)
    names = [PLAY_TYPE_NAMES[i] for i in range(config["n_classes"])]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # Annotate
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    save_path = save_path or str(FIGDIR / "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix to {save_path}")
    return fig


if __name__ == "__main__":
    # Plot training curves if history exists
    if Path("checkpoints/history.json").exists():
        plot_training_curves()
    else:
        print("No training history found. Train the model first.")
