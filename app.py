"""PlayFormer Gradio demo — interactive drive builder with per-play predictions."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import gradio as gr

from config import CONFIG, PLAY_TYPE_MAP, PLAY_TYPE_NAMES, SEQ_MAP
from dataset import NFL_TEAMS, TEAM_TO_IDX, TEAM_ALIAS
from model import PlayFormer, count_parameters

# Mirror the released checkpoint's training architecture (train.py release config, ec8febf).
DEMO_CONFIG = {
    **CONFIG,
    "n_numerical": 25,
    "d_model": 256,
    "n_heads": 4,
    "d_ff": 1024,
    "head_hidden": 128,
    "n_layers": 3,
    "dropout": 0.20,
}

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------

MODEL = None
DEVICE = None
DRIVE_HISTORY = []  # list of dicts; each carries its own `result`/`yards_gained`

# Preset drive pools (populated from demo_drives.json at startup).
DEMO_DRIVES: list = []
RANDOM_POOL: list = []
EXCITING_POOL: list = []
PLAYOFFS_2024_POOL: list = []

FILTER_RANDOM = "Random 2023-24"
FILTER_EXCITING = "Exciting 2023-24"
FILTER_PLAYOFFS = "2024 Playoffs"


def load_drive_pool(path: str = "demo_drives.json"):
    """Populate pools from the demo JSON."""
    global DEMO_DRIVES, RANDOM_POOL, EXCITING_POOL, PLAYOFFS_2024_POOL

    p = Path(path)
    if not p.exists():
        print(f"WARNING: {path} not found — drive picker will be empty.")
        return

    with p.open() as f:
        DEMO_DRIVES = json.load(f)

    # Playoffs land in weeks 19-22 in nflfastR; the regular season ends at week 18.
    RANDOM_POOL = [d for d in DEMO_DRIVES if d.get("n_plays", 0) >= 3]
    EXCITING_POOL = [d for d in RANDOM_POOL if d.get("is_exciting")]
    PLAYOFFS_2024_POOL = [
        d for d in RANDOM_POOL if d.get("season") == 2024 and d.get("week", 0) >= 19
    ]
    seasons = sorted({d.get("season") for d in RANDOM_POOL if d.get("season")})
    print(
        f"Loaded {len(DEMO_DRIVES)} drives (seasons={seasons}) — "
        f"random={len(RANDOM_POOL)}, exciting={len(EXCITING_POOL)}, "
        f"2024 playoffs={len(PLAYOFFS_2024_POOL)}"
    )


def _demo_drive_to_history(drive: dict) -> list:
    """Convert a demo_drives.json drive into per-play dicts for DRIVE_HISTORY."""
    team = drive.get("team", "KC")
    history = []
    for p in drive["plays"]:
        history.append({
            "team": team,
            "down": int(p["down"]),
            "distance": int(p["distance"]),
            "yard_line": int(p["yard_line"]),
            "score_diff": int(p["score_diff"]),
            "quarter": int(p.get("quarter", 0)),
            "half_seconds": int(p.get("half_seconds", 900)),
            "game_seconds": int(p.get("game_seconds", 1800)),
            "shotgun": int(p.get("shotgun", 0)),
            "no_huddle": int(p.get("no_huddle", 0)),
            "result": p.get("result", ""),
            "yards_gained": int(p.get("yards_gained", 0)),
        })
    return history


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model():
    global MODEL, DEVICE

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL = PlayFormer(DEMO_CONFIG).to(DEVICE)

    try:
        MODEL.load_state_dict(
            torch.load("checkpoints/best_model.pt", map_location=DEVICE, weights_only=True)
        )
        print(f"Loaded trained model ({count_parameters(MODEL):,} params) on {DEVICE}")
    except FileNotFoundError:
        print("WARNING: No trained model found. Using random weights for demo.")

    MODEL.eval()


# ---------------------------------------------------------------------------
# Feature encoding (must match dataset.CAT_COLS / NUM_COLS order)
# ---------------------------------------------------------------------------

def encode_play(play: dict, play_idx: int, drive_history: list) -> tuple:
    """Encode one play into cat_feats (6,) and num_feats (25,)."""
    team_name = TEAM_ALIAS.get(play["team"], play["team"])
    team_idx = TEAM_TO_IDX.get(team_name, 0)

    # formation_idx: 1=shotgun/empty, 2=under center, 3=pistol, 0=unknown.
    formation_idx = 1 if play.get("shotgun", 0) else 2

    # Prior-play context derived from the drive (the stored result/yards of play i-1).
    prev = drive_history[play_idx - 1] if play_idx > 0 else None
    prev_play_type = SEQ_MAP.get(prev["result"], 0) if prev else 0
    prev_yards = int(prev["yards_gained"]) if prev else 0

    cat = np.array([
        play["down"] - 1,                # down_idx (0-3)
        team_idx,                         # team_idx
        prev_play_type,                   # prev_play_type
        formation_idx,                    # formation_idx
        play.get("no_huddle", 0),         # no_huddle_idx
        int(play.get("quarter", 0)),      # qtr_idx (0-4)
    ], dtype=np.int64)

    n_passes = sum(1 for p in drive_history[:play_idx] if p.get("result") == "pass")
    n_prior = max(1, play_idx)
    pass_ratio = n_passes / n_prior if play_idx > 0 else 0.5
    cum_yards = sum(int(p.get("yards_gained", 0)) for p in drive_history[:play_idx])

    goal_to_go = 1.0 if play["yard_line"] <= play["distance"] else 0.0

    num = np.array([
        min(play["distance"], 30) / 30.0,                    # yards_to_go_norm
        play["yard_line"] / 100.0,                            # yard_line_norm
        np.clip(play["score_diff"], -35, 35) / 35.0,         # score_diff_norm
        play["half_seconds"] / 1800.0,                        # half_seconds_norm
        play["game_seconds"] / 3600.0,                        # game_seconds_norm
        1.0,                                                   # timeouts_pos_norm
        1.0,                                                   # timeouts_def_norm
        0.5,                                                   # wp (neutral)
        0.0,                                                   # ep_norm
        0.5,                                                   # season_progress
        np.clip(prev_yards / 10.0, -2, 2),                    # prev_yards_norm
        float(prev_yards > 0),                                # prev_success
        play_idx / 19.0,                                      # play_num_norm
        pass_ratio,                                           # drive_pass_ratio
        np.clip(cum_yards / 100.0, -1, 1),                   # cum_drive_yards_norm
        0.0,                                                   # fg_prob
        0.1,                                                   # td_prob
        1.0 / 3.0,                                             # n_rb_norm
        1.0 / 4.0,                                             # n_te_norm
        3.0 / 5.0,                                             # n_wr_norm
        6.0 / 11.0,                                            # defenders_in_box_norm
        (65.0 - 32.0) / 68.0,                                  # temp_norm
        0.0,                                                   # wind_norm
        goal_to_go,                                            # goal_to_go
        1.0,                                                   # has_participation
    ], dtype=np.float32)

    return cat, num


def build_model_input(drive_history: list) -> tuple:
    """Build padded tensors from drive history."""
    T = DEMO_CONFIG["max_seq_len"]
    n_plays = min(len(drive_history), T)

    cat_feats = np.zeros((T, 6), dtype=np.int64)
    num_feats = np.zeros((T, DEMO_CONFIG["n_numerical"]), dtype=np.float32)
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
# Prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_drive(drive_history: list) -> tuple:
    """Return (last_play_probs, all_play_probs) for the drive, or (None, None)."""
    if not drive_history:
        return None, None

    cat_t, num_t, pad_t, n_plays = build_model_input(drive_history)
    logits = MODEL(cat_t, num_t, pad_t)

    all_probs = torch.softmax(logits[0, :n_plays].float(), dim=-1).cpu().numpy()
    return all_probs[-1], all_probs


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

_CLASS_COLORS = {"pass": "#1f77b4", "run": "#2ca02c", "punt": "#ff7f0e", "field_goal": "#d62728"}


def make_prob_bar_chart(probs):
    """Bar chart of next-play probabilities."""
    if probs is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Add plays to see predictions", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        plt.tight_layout()
        return fig

    names = [PLAY_TYPE_NAMES[i] for i in range(len(probs))]
    colors = [_CLASS_COLORS[n] for n in names]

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


def make_prob_evolution_chart(all_probs, drive_history):
    """Per-class probability over the drive, marking correct (o) vs miss (X)."""
    if all_probs is None or not drive_history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "Add plays to see how predictions evolve",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        plt.tight_layout()
        return fig

    n = min(len(drive_history), len(all_probs))
    xs = np.arange(1, n + 1)
    class_names = [PLAY_TYPE_NAMES[i] for i in range(4)]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.7), 4))

    for cls_idx, name in enumerate(class_names):
        ys = [all_probs[i][cls_idx] for i in range(n)]
        ax.plot(xs, ys, color=_CLASS_COLORS[name], linewidth=2, label=name, alpha=0.85)

    for i in range(n):
        actual = drive_history[i].get("result", "")
        actual_idx = PLAY_TYPE_MAP.get(actual, -1)
        if actual_idx < 0:
            continue
        pred_idx = int(all_probs[i].argmax())
        y = all_probs[i][actual_idx]
        marker = "o" if pred_idx == actual_idx else "X"
        ax.plot(xs[i], y, marker=marker, color=_CLASS_COLORS.get(actual, "gray"),
                markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=5)

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"{p['down']}&{p['distance']}" for p in drive_history[:n]],
        fontsize=9, rotation=45, ha="right",
    )
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Play (down & distance)")
    ax.set_title("Prediction Evolution Across Drive")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.annotate("o = correct    X = miss", xy=(0.01, 0.01),
                xycoords="axes fraction", fontsize=8, color="gray")

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Drive summary
# ---------------------------------------------------------------------------

def _format_drive_summary(drive_history, all_probs=None, header: str = "") -> str:
    lines = []
    if header:
        lines.extend([header, ""])

    for i, p in enumerate(drive_history):
        actual = p.get("result", "?")
        yds = p.get("yards_gained", 0)
        situation = f"{p['down']}&{p['distance']} at {p['yard_line']}"
        score = f"Score: {p['score_diff']:+d}"

        if all_probs is not None and i < len(all_probs):
            pred_idx = int(all_probs[i].argmax())
            pred_name = PLAY_TYPE_NAMES[pred_idx]
            conf = all_probs[i][pred_idx]
            match = "OK" if pred_name == actual else "MISS"
            lines.append(
                f"Play {i+1}: {situation} | {score} | "
                f"Actual: {actual:>10} ({yds:+d} yds) | "
                f"Predicted: {pred_name} ({conf:.0%}) [{match}]"
            )
        else:
            lines.append(
                f"Play {i+1}: {situation} | {score} | "
                f"Result: {actual} ({yds:+d} yds)"
            )

    if all_probs is not None and drive_history:
        n = min(len(drive_history), len(all_probs))
        correct = sum(
            1 for i in range(n)
            if PLAY_TYPE_NAMES[int(all_probs[i].argmax())] == drive_history[i].get("result", "")
        )
        lines.append(f"\nDrive accuracy: {correct}/{n} ({correct/n:.0%})")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------

def _estimate_seconds(quarter: int, play_idx: int) -> tuple:
    """Rough clock estimate: each quarter 900s, each play ~30s."""
    elapsed = play_idx * 30
    qtr_left = max(0, 900 - elapsed)
    half_seconds = qtr_left + (900 if (quarter % 2 == 0) else 0)
    game_seconds = qtr_left + max(0, (3 - quarter)) * 900
    return half_seconds, game_seconds


def add_play(team, down, distance, yard_line, score_diff, quarter,
             shotgun, no_huddle, play_result, yards_gained):
    """Append a play (with its actual outcome) and re-run the full drive."""
    global DRIVE_HISTORY

    play_idx = len(DRIVE_HISTORY)
    half_sec, game_sec = _estimate_seconds(int(quarter), play_idx)

    DRIVE_HISTORY.append({
        "team": team,
        "down": int(down),
        "distance": int(distance),
        "yard_line": int(yard_line),
        "score_diff": int(score_diff),
        "quarter": int(quarter),
        "half_seconds": half_sec,
        "game_seconds": game_sec,
        "shotgun": int(shotgun),
        "no_huddle": int(no_huddle),
        "result": play_result,
        "yards_gained": int(yards_gained),
    })

    probs, all_probs = predict_drive(DRIVE_HISTORY)
    summary = _format_drive_summary(DRIVE_HISTORY, all_probs)
    return summary, make_prob_bar_chart(probs), make_prob_evolution_chart(all_probs, DRIVE_HISTORY)


def clear_drive():
    global DRIVE_HISTORY
    DRIVE_HISTORY = []
    return "", make_prob_bar_chart(None), make_prob_evolution_chart(None, None)


def _pool_for_filter(filter_choice: str) -> tuple:
    if filter_choice == FILTER_EXCITING:
        return EXCITING_POOL, filter_choice
    if filter_choice == FILTER_PLAYOFFS:
        return PLAYOFFS_2024_POOL, filter_choice
    return RANDOM_POOL, FILTER_RANDOM


def load_random_drive(filter_choice: str):
    """Pick a random drive from the selected pool and display it with predictions."""
    global DRIVE_HISTORY

    pool, label = _pool_for_filter(filter_choice)
    if not pool:
        msg = f"No drives available in pool '{label}'. Run `python find_best_drives.py` to rebuild demo_drives.json."
        return msg, make_prob_bar_chart(None), make_prob_evolution_chart(None, None)

    drive = random.choice(pool)
    DRIVE_HISTORY = _demo_drive_to_history(drive)
    probs, all_probs = predict_drive(DRIVE_HISTORY)

    header = (
        f"[{label}] {drive.get('team', '?')} vs {drive.get('opponent', '?')} — "
        f"{drive.get('season', '?')} week {drive.get('week', '?')}"
    )
    summary = _format_drive_summary(DRIVE_HISTORY, all_probs, header=header)
    return summary, make_prob_bar_chart(probs), make_prob_evolution_chart(all_probs, DRIVE_HISTORY)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def create_app():
    load_model()
    load_drive_pool()

    with gr.Blocks(title="PlayFormer — NFL Play Predictor", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# PlayFormer — NFL Play-Type Predictor")
        gr.Markdown(
            "Build a drive play-by-play and watch the model's predictions evolve. "
            "Clock and analytics features are estimated; log the actual outcome so the "
            "next prediction has context."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Game Situation")
                team = gr.Dropdown(choices=NFL_TEAMS, value="KC", label="Offense")
                with gr.Row():
                    down = gr.Slider(1, 4, value=1, step=1, label="Down")
                    distance = gr.Slider(1, 30, value=10, step=1, label="Yards to Go")
                yard_line = gr.Slider(1, 99, value=75, step=1, label="Yard Line (to endzone)")
                with gr.Row():
                    score_diff = gr.Slider(-35, 35, value=0, step=1, label="Score Differential")
                    quarter = gr.Slider(0, 4, value=0, step=1, label="Quarter (0=Q1, 4=OT)")
                with gr.Row():
                    shotgun = gr.Radio([0, 1], value=0, label="Shotgun")
                    no_huddle = gr.Radio([0, 1], value=0, label="No Huddle")

                gr.Markdown("### Play Result")
                gr.Markdown("*What actually happened — used as prior context for the next prediction.*")
                with gr.Row():
                    play_result = gr.Dropdown(
                        ["pass", "run", "punt", "field_goal"], value="pass", label="Result"
                    )
                    yards_gained = gr.Slider(-10, 40, value=5, step=1, label="Yards Gained")

                with gr.Row():
                    add_btn = gr.Button("Add Play", variant="primary")
                    clear_btn = gr.Button("Clear Drive", variant="secondary")

                gr.Markdown("### Load a Real Drive")
                drive_filter = gr.Dropdown(
                    choices=[FILTER_RANDOM, FILTER_EXCITING, FILTER_PLAYOFFS],
                    value=FILTER_EXCITING,
                    label="Pool",
                )
                random_btn = gr.Button("Load Random Drive", variant="primary")

            with gr.Column(scale=2):
                drive_summary = gr.Textbox(label="Drive History", lines=12, interactive=False)
                prob_plot = gr.Plot(label="Next Play Prediction")
                evo_plot = gr.Plot(label="Prediction Evolution")

        outputs = [drive_summary, prob_plot, evo_plot]
        add_btn.click(
            add_play,
            inputs=[team, down, distance, yard_line, score_diff, quarter,
                    shotgun, no_huddle, play_result, yards_gained],
            outputs=outputs,
        )
        clear_btn.click(clear_drive, outputs=outputs)
        random_btn.click(load_random_drive, inputs=[drive_filter], outputs=outputs)

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch(share=False)
