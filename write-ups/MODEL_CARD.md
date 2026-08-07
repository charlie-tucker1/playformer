# Model Card: PlayFormer

**Model name.** PlayFormer — a causal Transformer for next-play prediction in the NFL.

**Version.** `release/best-model` (commit `ec8febf`), 2026-04-21.

**Artifacts.**
- `checkpoints/best_seed42.pt` — single model, seed 42 (9.5 MB)
- `checkpoints/best_seed43.pt` — single model, seed 43 (9.5 MB)
- `demo_drives.pt` + `demo_drives.json` — precomputed 2024-season inputs and per-drive metadata

**Headline numbers (macro F1 over 4 classes).**

| Setup | Val (2023) | Test (2024) |
| --- | --- | --- |
| `best_seed42.pt` (single) | 0.8567 | 0.8595 |
| `best_seed43.pt` (single) | 0.8445 | 0.8472 |
| **Ensemble (softmax-prob average)** | **0.8590** | **0.8618** |

---

## 1. Model details

**Task.** Given the history of plays in an NFL offensive drive and the pre-snap situational state for the next play, predict the *type* of that next play: one of `{pass, run, punt, field_goal}`.

**Architecture.** A 3-layer post-norm Transformer encoder with a **causal** self-attention mask, followed by two independent classification heads. The trunk is shared across all examples; the heads factor the 4-way decision into two easier sub-problems (see §3).

```
                         ┌─ Action head (3-way softmax) ─ {play, punt, FG}
embed → +PE → 3×Encoder ─┤
(causal)                 └─ Play head   (2-way softmax) ─ {pass, run}
```

**Parameter count.** 2,478,879 trainable parameters (~10 MB fp32 state dict; checkpoints stored in fp32).

**Key hyperparameters (final, deployed config).**

| | Value |
| --- | --- |
| `d_model` | 256 |
| `n_heads` | 4 (d_head = 64) |
| `d_ff` | 1024 |
| `n_layers` | 3 |
| `dropout` | 0.20 |
| `max_seq_len` | 20 prior plays |
| `head_hidden` | 128 |
| `n_numerical` | 25 |
| Positional encoding | Fixed sinusoidal |

**Inputs per play.**

*Categorical* (6 features, embedded via learned lookup tables):

| Feature | Vocab | Emb dim |
| --- | --- | --- |
| `down` | 4 | 16 |
| `team` (posteam) | 32 | 32 |
| `prev_play_type` | 5 | 16 |
| `formation` (SHOTGUN/UNDER CENTER/PISTOL/unknown) | 4 | 8 |
| `no_huddle` | 2 | 8 |
| `qtr` (Q1–Q4 + OT) | 5 | 8 |

*Numerical* (25 features including `ydstogo`, `yardline_100`, score differential, game clock, `fg_prob`, `td_prob`, and related pre-snap win-probability features from nflfastR). Normalized via a single `BatchNorm1d` over the flattened batch, then projected through `Linear(25, 64) → GELU`.

Final embedding: `Linear(88 + 64, 256) → LayerNorm`.

**Outputs.** At each timestep `t`, two log-softmax distributions:
- Action: `log P(play | x_{≤t}), log P(punt | x_{≤t}), log P(FG | x_{≤t})`
- Play: `log P(pass | play, x_{≤t}), log P(run | play, x_{≤t})`

Combined into the full 4-way distribution via the chain rule:

```
P(pass)  = P(play) × P(pass | play)
P(run)   = P(play) × P(run | play)
P(punt)  = P(punt)
P(FG)    = P(FG)
```

Implemented in log-space for numerical stability (`model.py:236-243`).

---

## 2. Intended use

**Primary intended uses.**
- Educational / research demos of sequence modeling on sports data.
- Baseline for published NFL play-call prediction benchmarks.
- Feature for downstream analyses (e.g., measuring a team's predictability, scoring defensive anticipation).

**Primary intended users.** Students, sports analytics researchers, and practitioners building play-prediction tools.

**Out-of-scope uses.**
- **Live gambling.** This model outputs a probability distribution over four play types, not a spread or totals line. It ignores injury reports, weather, and real-time context, and it has not been calibrated against any sportsbook. Do not use it to wager.
- **Personnel or contract decisions.** The model predicts macro-level play types, not individual player outcomes.
- **Leagues other than the NFL.** Feature definitions (down/distance semantics, clock rules, special-teams conventions) are NFL-specific.

---

## 3. Training procedure

### 3.1 Data

- **Source.** [`nflfastR`](https://www.nflfastr.com/) play-by-play data, loaded via the R-native Parquet cache.
- **Seasons.** Train 2006–2022, validate on 2023, test on 2024 (true time-held-out split — no season shuffling).
- **Unit of prediction.** A "play" within a "drive." Drives shorter than 2 plays are discarded. A drive's plays are ordered by `play_id` and truncated/padded to `max_seq_len=20`.
- **Training drives:** 97,946 (631,779 plays) across seventeen seasons. Validation: 5,869 drives (38,933 plays); test: 5,697 drives (38,188 plays).
- **Filtering.** Only offensive scrimmage plays are kept as targets; penalties, kickoffs, timeouts, and two-point conversions are excluded. Padding positions use `label = -100` (ignored by CE).
- **Class distribution (training split).**
  - pass: **52.7 %**
  - run: **37.9 %**
  - punt: **6.5 %**
  - field goal: **2.8 %**

### 3.2 Loss

Two independent class-weighted cross-entropy losses, summed:

```
loss = CE(action_logits, action_labels)   # {play, punt, FG}
     + CE(play_logits,   play_labels)     # {pass, run}, -100 for punt/FG
```

- Inverse-frequency class weights per head (`compute_action_weights`, `compute_play_weights` in `train.py`).
- Focal weighting `(1 − p_t)^γ` and label smoothing are implemented as config flags, but the released recipe uses `focal_gamma = 0.0` and `label_smoothing = 0.0` — plain weighted CE outperformed both in the experiment sweep.
- The play head's `ignore_index=-100` mask means punts and FGs produce **zero** gradient at the play head; the head is shaped entirely by pass/run examples. This is what breaks the rare-class / majority-class gradient coupling (see the dual-head slide in the write-up deck).

### 3.3 Optimization

- **Optimizer.** AdamW, `β = (0.9, 0.95)`, `weight_decay = 1e-3`.
- **LR schedule.** Linear warmup for `warmup_steps = 200`, then cosine annealing to `min_lr = 1e-6`. Peak LR = `1.5e-4`.
- **Batch.** `batch_size = 128`, `gradient_accumulation_steps = 2` → effective batch 256.
- **Precision.** bfloat16 autocast on CUDA; weights in fp32.
- **Gradient clipping.** Global norm at 1.0.
- **Early stopping.** Patience = 25 epochs on val macro F1.
- **SWA.** Checkpoints from every epoch with val macro F1 ≥ 0.84 are collected; the top 3 are weight-averaged (BatchNorm statistics re-estimated on the training data) and kept only if the average beats the best single epoch.
- **Off in the released recipe.** EMA, R-Drop, and stochastic depth are available as config flags but disabled in the release config — none improved on the plain recipe in the final sweep.
- **Seeds.** 42 and 43 — two full independent training runs, ensembled at eval.

### 3.4 Hardware & runtime

- GPU: NVIDIA RTX 5070 Ti (16 GB). Peak VRAM during training ~200 MB.
- Wall time per seed: roughly 12–25 minutes (up to 100 epochs, with early stopping and a 30-minute wall-clock cap).
- Framework: PyTorch 2.11 (bfloat16 + TF32 + cuDNN benchmark enabled).

---

## 4. Evaluation

### 4.1 Metrics

- **Primary:** Macro F1 across the 4 classes. Chosen because per-class recall on punt/FG matters and accuracy alone is dominated by pass/run.
- **Reported alongside:** Overall accuracy, per-class recall.

### 4.2 Results on the 2024 test season

**Ensemble (recommended; softmax-probability average of seeds 42 and 43):**

| Metric | Value |
| --- | --- |
| Overall accuracy | **75.79 %** |
| Macro F1 | **0.8618** (test) / **0.8590** (val) |
| Pass recall | 74.63 % |
| Run recall | 71.93 % |
| Punt recall | 98.68 % |
| Field-goal recall | 100.00 % |

**Baseline comparisons.**

| Baseline | 4-class accuracy | Macro F1 |
| --- | --- | --- |
| Uniform random | 25.0 % | ~0.17 |
| Always-predict-pass (majority class) | 52.1 % | 0.17 |
| **PlayFormer ensemble** | **75.79 %** | **0.8618** |

**Prior published work** (none directly comparable because all prior open-source papers predict binary pass/rush; PlayFormer is 4-class):

| Work | Task | Best reported |
| --- | --- | --- |
| Teich, Lutz, Kassarnig 2016 (arXiv:1601.00574) | Binary (pass/rush) | ~67 % acc (SVM / LDA) |
| Taylor 2020 (Stanford CS230) | Binary | 61.4 % acc (Random Forest) |
| Fernandes, Yakubov, Li, Prasad, Chan 2020 (J. Sports Analytics, 10.3233/JSA-190348) | Binary | 75.3 % acc (neural net) |
| **PlayFormer (this work)** | **4-class** | **75.79 % acc · 0.8618 macro F1** |

### 4.3 Evaluation conventions

- No post-snap leakage: every input feature is derivable before the snap. `fg_prob`, `td_prob`, and win-probability features come from nflfastR's pre-play estimates.
- No drive-level target leakage: the causal mask in the Transformer ensures position `t` attends only to `[0, t]`, never `[t+1, ...]`.
- No season leakage: 2023 and 2024 plays are never touched during training.

---

## 5. Quantitative analyses

**Single-seed variance.** Across 10 independent training runs at the same config (seeds 1, 2, 42–48, 100, 200, 300), val macro F1 ranged from 0.61 to 0.86. Six seeds collapsed to F1 < 0.84 by failing to learn the punt or FG class. Seeds 42 and 43 were selected because they cleared the 0.84 threshold and produced diverse predictions (seed-42 weight-class distribution differs from seed-43 on borderline 3rd-and-long punts). The published ensemble uses these two; adding additional seeds above 0.84 tended to *hurt* because they converged to near-identical decision surfaces.

**Ensemble lift.** The 2-seed ensemble improves macro F1 by +0.0023 over the best single seed (0.8567 → 0.8590 val). The lift is concentrated on the tiny classes: punt and FG recall both become near-perfect because the per-seed errors are uncorrelated on borderline special-teams examples.

**Per-class failure modes.**
- **Pass vs. run** is the hardest sub-task. Macro F1 on this binary alone is ~0.72.
- **Short-yardage runs (≤ 2 yards to go)** are predicted as pass disproportionately often on 2nd-and-medium.
- **Fake punts** (punt formation → pass or run play) are rare enough that the model treats punt formation as a nearly deterministic cue; it never predicts run from punt formation.
- **4th-and-short FG attempts from the 40-yard line** are borderline between FG and punt; the model slightly over-predicts punt in this zone.

---

## 6. Limitations

1. **No player-level information.** The model sees team identity but not quarterback, injury status, or specific personnel. A Lamar-Jackson-led offense is treated identically to a pocket-QB offense after conditioning on team embedding.
2. **No weather / venue / surface features.** Rain and wind both shift run-pass balance measurably in reality; the model is blind to them.
3. **Drive-local context only.** Each drive is treated independently. Game-state momentum across drives (e.g., the defense has been gashed by runs all half) is not captured.
4. **Train distribution is 2006–2022 NFL.** Rule changes, scheme trends (e.g., increased shotgun usage), and coaching turnover mean performance will drift on future seasons without retraining.
5. **Pass/run boundary is inherently noisy.** Even with full pre-snap coach knowledge, pass/run is ~75 % predictable; the remaining ~25 % reflects genuine strategic randomization. Macro F1 will not cross some ceiling around 0.88–0.90 on this task with pre-snap features alone.
6. **Ensemble is exactly two seeds.** This is a performance/simplicity trade-off. Larger ensembles either plateau or degrade because of seed-correlation.

---

## 7. Ethical considerations

**Risk level: low.** The model predicts macro-level play categories from public play-by-play data. It does not process personally identifying information, make decisions about individuals, or affect real-world safety.

**Gambling surface.** Calibrated pre-snap play-type probabilities can, in principle, feed prop-bet strategies (e.g., rushing-yards, pass-attempts totals). Users redistributing the weights or hosting a public API should be aware that the output is a useful but not decisive input to such strategies; we do not endorse gambling applications and the model is not calibrated against any sportsbook line.

**Data licensing.** nflfastR's play-by-play data is redistributed under its upstream license from NFL sources. This repository ships only model weights and demo-ready tensors derived from that data, not the raw play-by-play rows.

---

## 8. How to use

### 8.1 Load a single checkpoint

```python
import torch
from config import CONFIG
from model import PlayFormer

config = {**CONFIG, "n_numerical": 25, "d_model": 256, "n_heads": 4,
          "d_ff": 1024, "head_hidden": 128, "n_layers": 3, "dropout": 0.20}
model = PlayFormer(config)
model.load_state_dict(
    torch.load("checkpoints/best_seed42.pt", map_location="cpu", weights_only=True)
)
model.eval()
```

The `n_numerical=25` override is **required** — the released checkpoints were trained with 25 numerical features, not the default 23 in `config.py`.

### 8.2 Reproduce the reported ensemble numbers

```bash
python ensemble.py checkpoints/best_seed42.pt checkpoints/best_seed43.pt
```

### 8.3 Run the demo app

```bash
# uses checkpoints/best_model.pt + demo_drives.pt + demo_drives.json
python app.py
```

### 8.4 Retrain from scratch

```bash
# prepare the cached dataset first (builds data/cached/{train,val,test}_ds.pt)
python prepare.py

# train a new seed
python train.py --cached --seed 42
```

---

## 9. Citation

Please cite both this release and the baseline works compared to:

```bibtex
@misc{playformer2026,
  title   = {PlayFormer: A Causal Transformer for Next-Play Prediction in the NFL},
  author  = {Tucker, Charlie},
  year    = {2026},
  note    = {GitHub release release/best-model, commit ec8febf},
  howpublished = {\url{https://github.com/charlie-tucker1/playformer}}
}

@article{teich2016nfl,
  title   = {{NFL} Play Prediction},
  author  = {Teich, Brendan and Lutz, Roman and Kassarnig, Valentin},
  journal = {arXiv preprint arXiv:1601.00574},
  year    = {2016}
}

@article{fernandes2020predicting,
  title   = {Predicting plays in the {National Football League}},
  author  = {Fernandes, Craig Joash and Yakubov, Ronen and Li, Yuze
             and Prasad, Amrit Kumar and Chan, Timothy C. Y.},
  journal = {Journal of Sports Analytics},
  volume  = {6},
  number  = {1},
  pages   = {35--43},
  year    = {2020},
  doi     = {10.3233/JSA-190348}
}

@misc{taylor2020deep,
  title  = {Deep Learning for In-Game {NFL} Predictions},
  author = {Taylor, Cameron},
  year   = {2020},
  note   = {Stanford CS230 final project, Winter 2020}
}
```

---

## 10. Changelog

- **2026-04-21** — Initial release. 2-seed ensemble (seeds 42, 43); val macro F1 0.8590, test macro F1 0.8618. Includes demo-app artifacts.
