"""PlayFormer Gradio demo — interactive drive builder with predictions."""

import numpy as np
import torch
import gradio as gr

from config import CONFIG, PLAY_TYPE_MAP, PLAY_TYPE_NAMES, SEQ_MAP
from dataset import NFL_TEAMS, TEAM_TO_IDX, TEAM_ALIAS
from model import PlayFormer, AttentionExtractor, enable_attention_output, count_parameters

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------

MODEL = None
DEVICE = None
DRIVE_HISTORY = []  # list of dicts with play info

# Famous drives presets
FAMOUS_DRIVES = {
    "28-3 Comeback (NE vs ATL, SB LI)": [
        {"team": "NE", "down": 1, "distance": 10, "yard_line": 75, "score_diff": -25,
         "half_seconds": 1080, "game_seconds": 1980, "shotgun": 1, "no_huddle": 0,
         "prev_play": "pass", "prev_yards": 12, "result": "pass"},
        {"team": "NE", "down": 1, "distance": 10, "yard_line": 63, "score_diff": -25,
         "half_seconds": 1050, "game_seconds": 1950, "shotgun": 1, "no_huddle": 0,
         "prev_play": "pass", "prev_yards": 5, "result": "pass"},
        {"team": "NE", "down": 2, "distance": 5, "yard_line": 58, "score_diff": -25,
         "half_seconds": 1020, "game_seconds": 1920, "shotgun": 0, "no_huddle": 0,
         "prev_play": "pass", "prev_yards": 0, "result": "run"},
    ],
    "Philly Special (PHI vs NE, SB LII)": [
        {"team": "PHI", "down": 1, "distance": 10, "yard_line": 33, "score_diff": -3,
         "half_seconds": 40, "game_seconds": 1840, "shotgun": 0, "no_huddle": 0,
         "prev_play": "run", "prev_yards": 4, "result": "run"},
        {"team": "PHI", "down": 2, "distance": 6, "yard_line": 29, "score_diff": -3,
         "half_seconds": 30, "game_seconds": 1830, "shotgun": 0, "no_huddle": 0,
         "prev_play": "run", "prev_yards": 2, "result": "run"},
        {"team": "PHI", "down": 3, "distance": 4, "yard_line": 27, "score_diff": -3,
         "half_seconds": 20, "game_seconds": 1820, "shotgun": 0, "no_huddle": 1,
         "prev_play": "run", "prev_yards": 8, "result": "pass"},
    ],
    "Clear — Start Fresh": [],
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model():
    global MODEL, DEVICE

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL = PlayFormer(CONFIG).to(DEVICE)

    try:
        MODEL.load_state_dict(
            torch.load("checkpoints/best_model.pt", map_location=DEVICE, weights_only=True)
        )
        print(f"Loaded trained model ({count_parameters(MODEL):,} params) on {DEVICE}")
    except FileNotFoundError:
        print("WARNING: No trained model found. Using random weights for demo.")

    MODEL.eval()
    enable_attention_output(MODEL)


# ---------------------------------------------------------------------------
# Feature encoding
# ---------------------------------------------------------------------------

def encode_play(play: dict, play_idx: int, drive_history: list) -> tuple:
    """Encode a play dict into cat_feats (5,) and num_feats (15,)."""
    team_name = TEAM_ALIAS.get(play["team"], play["team"])
    team_idx = TEAM_TO_IDX.get(team_name, 0)

    cat = np.array([
        play["down"] - 1,  # down_idx (0-3)
        team_idx,
        SEQ_MAP.get(play.get("prev_play", ""), 0),
        play.get("shotgun", 0),
        play.get("no_huddle", 0),
    ], dtype=np.int64)

    # Count pass ratio from prior plays in drive
    n_passes = sum(1 for p in drive_history[:play_idx] if p.get("result") == "pass")
    n_prior = max(1, play_idx)
    pass_ratio = n_passes / n_prior if play_idx > 0 else 0.5

    cum_yards = sum(p.get("prev_yards", 0) for p in drive_history[:play_idx])

    num = np.array([
        min(play["distance"], 30) / 30.0,                    # yards_to_go_norm
        play["yard_line"] / 100.0,                            # yard_line_norm
        np.clip(play["score_diff"], -35, 35) / 35.0,         # score_diff_norm
        play["half_seconds"] / 1800.0,                        # half_seconds_norm
        play["game_seconds"] / 3600.0,                        # game_seconds_norm
        1.0,                                                   # timeouts_pos_norm (assume 3)
        1.0,                                                   # timeouts_def_norm
        0.5,                                                   # wp (neutral)
        0.0,                                                   # ep_norm
        0.5,                                                   # season_progress
        np.clip(play.get("prev_yards", 0) / 10.0, -2, 2),   # prev_yards_norm
        float(play.get("prev_yards", 0) > 0),                # prev_success
        play_idx / 19.0,                                      # play_num_norm
        pass_ratio,                                           # drive_pass_ratio
        np.clip(cum_yards / 100.0, -1, 1),                   # cum_drive_yards_norm
    ], dtype=np.float32)

    return cat, num


def build_model_input(drive_history: list) -> tuple:
    """Build padded tensors from drive history."""
    T = CONFIG["max_seq_len"]
    n_plays = min(len(drive_history), T)

    cat_feats = np.zeros((T, 5), dtype=np.int64)
    num_feats = np.zeros((T, 15), dtype=np.float32)
    padding_mask = np.ones(T, dtype=bool)

    for i in range(n_plays):
        cat, num = encode_play(drive_history[i], i, drive_history)
        cat_feats[i] = cat
        num_feats[i] = num
        padding_mask[i] = False

    cat_t = torch.from_numpy(cat_feats).unsqueeze(0).to(DEVICE)
    num_t = torch.from_numpy(num_feats).unsqueeze(0).to(DEVICE)
    pad_t = torch.from_numpy(padding_mask).unsqueeze(0).to(DEVICE)

    return cat_t, num_t, pad_t, n_plays


# ---------------------------------------------------------------------------
# Prediction + attention
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_with_attention(drive_history: list) -> tuple:
    """Run model, get predictions and attention weights."""
    if not drive_history:
        return None, None, None

    cat_t, num_t, pad_t, n_plays = build_model_input(drive_history)

    with AttentionExtractor(MODEL) as extractor:
        logits = MODEL(cat_t, num_t, pad_t)
        attn_weights = extractor.get_weights()

    # Last real position's prediction
    last_pos = n_plays - 1
    probs = torch.softmax(logits[0, last_pos], dim=-1).cpu().numpy()

    # Extract attention for valid positions
    attn_layers = [w[0, :n_plays, :n_plays].numpy() for w in attn_weights]

    return probs, attn_layers, n_plays


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def make_prob_bar_chart(probs):
    """Create a bar chart of play-type probabilities."""
    if probs is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Add plays to see predictions", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        plt.tight_layout()
        return fig

    names = [PLAY_TYPE_NAMES[i] for i in range(len(probs))]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(names, probs, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_title("Next Play Prediction")

    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{p:.1%}", va="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    return fig


def make_attention_plot(attn_layers, n_plays, drive_history):
    """Create attention rollout heatmap."""
    if attn_layers is None or n_plays is None or n_plays < 1:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "No attention to display", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        plt.tight_layout()
        return fig

    from visualize import compute_attention_rollout
    rollout = compute_attention_rollout(attn_layers)

    play_labels = []
    for i, p in enumerate(drive_history[:n_plays]):
        d = p["down"]
        ytg = p["distance"]
        play_labels.append(f"P{i+1}: {d}&{ytg}")

    fig, ax = plt.subplots(figsize=(max(6, n_plays * 0.8), max(5, n_plays * 0.6)))
    im = ax.imshow(rollout, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n_plays))
    ax.set_yticks(range(n_plays))
    ax.set_xticklabels(play_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(play_labels, fontsize=9)
    ax.set_xlabel("Key (attends to)")
    ax.set_ylabel("Query")
    ax.set_title("Attention Rollout")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------

def add_play(team, down, distance, yard_line, score_diff, half_seconds,
             game_seconds, shotgun, no_huddle, prev_play, prev_yards):
    """Add a play to drive history and return predictions."""
    global DRIVE_HISTORY

    play = {
        "team": team,
        "down": int(down),
        "distance": int(distance),
        "yard_line": int(yard_line),
        "score_diff": int(score_diff),
        "half_seconds": int(half_seconds),
        "game_seconds": int(game_seconds),
        "shotgun": int(shotgun),
        "no_huddle": int(no_huddle),
        "prev_play": prev_play,
        "prev_yards": int(prev_yards),
    }
    DRIVE_HISTORY.append(play)

    probs, attn_layers, n_plays = predict_with_attention(DRIVE_HISTORY)

    # Build drive summary
    summary_lines = []
    for i, p in enumerate(DRIVE_HISTORY):
        summary_lines.append(
            f"Play {i+1}: {p['down']}&{p['distance']} at {p['yard_line']} | "
            f"Score diff: {p['score_diff']:+d} | "
            f"Prev: {p['prev_play']} ({p['prev_yards']:+d} yds)"
        )
    summary = "\n".join(summary_lines)

    prob_fig = make_prob_bar_chart(probs)
    attn_fig = make_attention_plot(attn_layers, n_plays, DRIVE_HISTORY)

    return summary, prob_fig, attn_fig


def clear_drive():
    """Reset drive history."""
    global DRIVE_HISTORY
    DRIVE_HISTORY = []
    empty_prob = make_prob_bar_chart(None)
    empty_attn = make_attention_plot(None, None, None)
    return "", empty_prob, empty_attn


def load_preset(preset_name):
    """Load a famous drive preset."""
    global DRIVE_HISTORY

    if preset_name not in FAMOUS_DRIVES:
        return "", make_prob_bar_chart(None), make_attention_plot(None, None, None)

    DRIVE_HISTORY = FAMOUS_DRIVES[preset_name].copy()

    if not DRIVE_HISTORY:
        return clear_drive()

    probs, attn_layers, n_plays = predict_with_attention(DRIVE_HISTORY)

    summary_lines = []
    for i, p in enumerate(DRIVE_HISTORY):
        summary_lines.append(
            f"Play {i+1}: {p['down']}&{p['distance']} at {p['yard_line']} | "
            f"Score diff: {p['score_diff']:+d} | {p.get('result', '?')}"
        )
    summary = "\n".join(summary_lines)

    return summary, make_prob_bar_chart(probs), make_attention_plot(attn_layers, n_plays, DRIVE_HISTORY)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def create_app():
    load_model()

    with gr.Blocks(title="PlayFormer — NFL Play Predictor", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# PlayFormer — NFL Play-Type Predictor")
        gr.Markdown("Build a drive play-by-play and predict the next play type using a causal Transformer.")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Add a Play")
                team = gr.Dropdown(choices=NFL_TEAMS, value="KC", label="Team")
                with gr.Row():
                    down = gr.Slider(1, 4, value=1, step=1, label="Down")
                    distance = gr.Slider(1, 30, value=10, step=1, label="Distance")
                yard_line = gr.Slider(1, 99, value=75, step=1, label="Yard Line (to endzone)")
                score_diff = gr.Slider(-35, 35, value=0, step=1, label="Score Differential")
                with gr.Row():
                    half_seconds = gr.Slider(0, 1800, value=900, step=10, label="Half Seconds Left")
                    game_seconds = gr.Slider(0, 3600, value=1800, step=10, label="Game Seconds Left")
                with gr.Row():
                    shotgun = gr.Radio([0, 1], value=0, label="Shotgun")
                    no_huddle = gr.Radio([0, 1], value=0, label="No Huddle")
                with gr.Row():
                    prev_play = gr.Dropdown(["pass", "run", "punt", "field_goal", ""], value="", label="Previous Play")
                    prev_yards = gr.Slider(-10, 40, value=0, step=1, label="Previous Yards")

                with gr.Row():
                    add_btn = gr.Button("Add Play", variant="primary")
                    clear_btn = gr.Button("Clear Drive", variant="secondary")

                gr.Markdown("### Famous Drives")
                preset = gr.Dropdown(choices=list(FAMOUS_DRIVES.keys()), label="Load Preset")
                preset_btn = gr.Button("Load")

            with gr.Column(scale=2):
                drive_summary = gr.Textbox(label="Drive History", lines=10, interactive=False)
                prob_plot = gr.Plot(label="Play Prediction")
                attn_plot = gr.Plot(label="Attention Rollout")

        # Wire up events
        add_btn.click(
            add_play,
            inputs=[team, down, distance, yard_line, score_diff, half_seconds,
                    game_seconds, shotgun, no_huddle, prev_play, prev_yards],
            outputs=[drive_summary, prob_plot, attn_plot],
        )
        clear_btn.click(clear_drive, outputs=[drive_summary, prob_plot, attn_plot])
        preset_btn.click(load_preset, inputs=[preset], outputs=[drive_summary, prob_plot, attn_plot])

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch(share=False)
