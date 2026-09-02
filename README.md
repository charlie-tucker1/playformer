# PlayFormer

**A causal Transformer that predicts the next NFL play call — pass, run, punt, or field goal — from the drive so far.**

Play calls are not independent. A team that just failed on two consecutive runs faces a different decision space than one riding back-to-back first downs. PlayFormer treats play-calling as sequence prediction: a causally-masked Transformer attends over the full drive history plus the pre-snap game state, and outputs a probability distribution over the next call — the same next-token setup GPT uses for text, with plays instead of words.

<!-- TODO: add a screenshot/GIF of the Gradio demo here (docs/demo.png) -->

## Results

Evaluated on the **entire held-out 2024 season** (5,697 drives / 38,188 plays never seen in any form during training or model selection):

| Setup | Val macro F1 (2023) | Test macro F1 (2024) |
| --- | --- | --- |
| `best_seed42.pt` (single model) | 0.8567 | 0.8595 |
| `best_seed43.pt` (single model) | 0.8445 | 0.8472 |
| **2-model ensemble (softmax-prob average)** | **0.8590** | **0.8618** |

Per-class test recall for the ensemble: pass 74.6% · run 71.9% · **punt 98.7% · field goal 100.0%**, at 75.8% overall accuracy. For context: uniform random scores 25% and always-predicting the majority class (pass) scores ~52%. Prior open-source work on this problem is binary pass/rush only, with best reported accuracies of 61–75%; PlayFormer reaches 75.8% on the harder 4-class task.

Full evaluation protocol, baselines, failure modes, and limitations: [`write-ups/MODEL_CARD.md`](write-ups/MODEL_CARD.md).

## Why it works: three design decisions

**1. Causal attention over the drive.** Each play's representation attends only to itself and earlier plays (upper-triangular mask), so training on whole drives in parallel exactly matches inference-time behavior — no future-play leakage, and one forward pass yields a prediction at *every* step of the drive.

**2. Dual-head factorization.** Punts and field goals are rare (~9% of plays) but nearly deterministic given down, distance, and field position; pass-vs-run is frequent and genuinely hard. A single 4-way softmax couples those gradients and dilutes both signals. PlayFormer factors the decision:

- **Action head** — `{play, punt, field_goal}`, trained on every play
- **Play head** — `{pass, run}`, trained *only* on plays where the offense ran or threw (`ignore_index` masks special teams to zero gradient)

The heads recombine by the chain rule in log space: `P(pass) = P(play) · P(pass | play)`. This is what pushes punt/FG recall to 99–100% without starving the pass/run head.

**3. Strict pre-snap feature hygiene.** Every input is information a coach has *before* the snap. nflfastR columns like `pass_attempt`, `cp`, or `xpass` (another model's answer to the same question) inflate F1 to a meaningless ~0.95 and were audited out. Splits are time-based — train 2006–2022, validate 2023, test 2024 — so evaluation means "predict next season," not "interpolate shuffled history."

## Architecture

```
 drive history (≤20 plays, 6 categorical + 25 numerical features per play)
        │
  learned embeddings (down, team, prev play, formation, no-huddle, qtr)
  + BatchNorm→MLP for numericals → Linear(152→256) → LayerNorm
        │
  + sinusoidal positional encoding
        │
  3 × Transformer encoder layer          ┌─ Action head (3-way) ─ {play, punt, FG}
  (d_model=256, 4 heads, d_ff=1024,   ───┤
   causal mask, post-norm, GELU)         └─ Play head   (2-way) ─ {pass, run}
        │
  chain-rule combination in log space → P(pass, run, punt, FG) at every timestep
```

2.48M trainable parameters; each checkpoint is ~10 MB of fp32 weights. Small enough to train in 12–25 minutes per seed on a single consumer GPU (RTX 5070 Ti, <500 MB peak VRAM).

## Data

- **Source:** [nflfastR](https://www.nflfastr.com/) play-by-play + participation data (formations, personnel, defenders in box).
- **Scale:** 19 seasons (2006–2024) → **109,512 drives / 708,900 plays** after filtering to offensive scrimmage plays in drives of ≥2 plays.
- **Split:** train 2006–2022 (97,946 drives), val 2023 (5,869), test 2024 (5,697). No season shuffling.
- **Per-play features:** 6 categorical (down, team, previous play type, formation, no-huddle, quarter) + 25 numerical (distance, field position, score differential, clock, timeouts, drive pass ratio, personnel counts, weather, pre-snap win-probability estimates, …).

## Quickstart

```bash
pip install -r requirements.txt
```

**Run the interactive demo** — build a drive play-by-play or replay real 2023–24 drives (including the 2024 playoffs) and watch the predicted distribution evolve after every snap:

```bash
python app.py   # Gradio UI; uses checkpoints + demo_drives.{pt,json}
```

**Reproduce the headline numbers** with the released checkpoints:

```bash
python ensemble.py checkpoints/best_seed42.pt checkpoints/best_seed43.pt
```

**Retrain from scratch:**

```bash
python prepare.py                      # build data/cached/{train,val,test}_ds.pt (~45s pipeline, cached once)
python train.py --cached --seed 42     # train one seed (~12–25 min on a modern GPU)
```

**Load a checkpoint directly:**

```python
import torch
from config import CONFIG
from model import PlayFormer

config = {**CONFIG, "n_numerical": 25, "d_model": 256, "n_heads": 4,
          "d_ff": 1024, "head_hidden": 128, "n_layers": 3, "dropout": 0.20}
model = PlayFormer(config)
model.load_state_dict(torch.load("checkpoints/best_seed42.pt", map_location="cpu", weights_only=True))
model.eval()
```

(The `n_numerical=25` override is required — released checkpoints use the 25-feature numerical set, not the default 23 in `config.py`.)

## How the result was found: 160+ tracked experiments

The final recipe was not a lucky first run. The search is fully logged:

- **`results.tsv`** — 160 experiments, one row per run (config, val macro F1, per-class accuracy, peak VRAM, keep/discard verdict).
- **One commit per experiment** — 130+ git commits of the form `Experiment: …` / `Diagnostic: …`, so every result is reproducible from its exact code state.
- **`autoresearch.py`** — an automated harness that queues config variants (EMA decay, R-Drop, focal loss, warmup, LR, SWA), runs each under a 30-minute budget against the cached dataset, parses the metrics, and stops when a target F1 is beaten.

Two findings shaped the release. First, **seed instability**: across 10 identical-config runs, val macro F1 ranged 0.61–0.86 — six seeds collapsed on the punt or field-goal class. Second, **small diverse ensembles beat large ones**: averaging the two strong-but-different seeds (42, 43) fixed the rare-class variance, while adding more seeds converged to near-identical decision surfaces and stopped helping. Hence the released 2-model ensemble.

Training uses AdamW with linear-warmup + cosine decay, bfloat16 autocast, gradient accumulation, inverse-frequency class-weighted cross-entropy, early stopping on val macro F1, and top-3 SWA checkpoint averaging; focal loss, label smoothing, EMA, R-Drop, and stochastic depth are available as config flags for experimentation.

## Fantasy football system

The `ff/` package is a full machine-learning fantasy football system built on the same nflverse data:
leak-free player-week features (2012-2025, 1,497 features), per-position LightGBM/XGBoost weekly and
season projectors with quantiles and play probability, walk-forward backtests against market and
naive baselines, and engines for the draft (VORP board, Monte Carlo draft assistant), lineups
(win-probability optimizer), waivers (FAAB bids, streaming), trades and rest-of-season playoff /
title simulations, wired to Sleeper / ESPN / manual-CSV leagues.

```
pip install -r requirements.txt
python -m ff update-data && python -m ff build-features && python -m ff train
python -m ff draft-board            # ff_outputs/draft_board_2026.md
python -m ff sync && python -m ff report   # weekly: lineup, waivers, trades, odds -> ff_outputs/report_<season>_w<week>.md
```

See [`ff/README.md`](ff/README.md) for configuration (Sleeper / ESPN / manual), the draft-day and
weekly workflows, what every number means and the limitations; [`ff/DESIGN.md`](ff/DESIGN.md) for the
architecture; `ff_outputs/backtest_*.md` for the evaluation.

## Repository map

| Path | What it is |
| --- | --- |
| `model.py` | `PlayFormer` architecture, dual heads, attention-weight extraction hooks |
| `dataset.py` | nflfastR ingestion, feature engineering, drive assembly, leakage filtering |
| `prepare.py` | One-time dataset caching for fast experiment iteration |
| `train.py` | Training loop (focal loss, EMA/SWA/R-Drop, warmup-cosine, early stopping) |
| `ensemble.py` | Multi-checkpoint softmax-average evaluation on val + test |
| `evaluate.py` / `visualize.py` | Metrics, confusion matrices, attention visualization |
| `app.py` | Gradio demo: interactive drive builder + real-drive replay with live probability charts |
| `find_best_drives.py` | Ranks test-set drives to populate the demo's drive pools |
| `autoresearch.py` / `run_autoresearch.sh` | Automated hyperparameter-search harness |
| `train_tree_v2.py` | Interpretable decision-tree baseline on the same features |
| `results.tsv` | Full experiment log (160 runs) |
| `checkpoints/` | Released weights: `best_seed42.pt`, `best_seed43.pt` |
| `write-ups/` | Model card, architecture diagrams, presentation notes |
| `RELEASE.md` | Released-checkpoint details and reproduction instructions |

## Limitations

The model sees team identity but not personnel (a backup QB looks identical to the starter), no weather or venue, and only drive-local context — cross-drive momentum is invisible. Pass/run is inherently noisy: coaches deliberately randomize, so macro F1 has a ceiling around 0.88–0.90 with pre-snap features alone. See the [model card](write-ups/MODEL_CARD.md) for the full discussion, out-of-scope uses, and per-class failure modes.

## Citation

```bibtex
@misc{playformer2026,
  title        = {PlayFormer: A Causal Transformer for Next-Play Prediction in the NFL},
  author       = {Tucker, Charlie},
  year         = {2026},
  howpublished = {\url{https://github.com/charlie-tucker1/playformer}}
}
```
