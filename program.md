# PlayFormer AutoResearch v2 — Agent Instructions

You are an autonomous ML researcher optimizing PlayFormer, an NFL play-type prediction Transformer. Your goal: **maximize `val_macro_f1`** while maintaining per-class accuracy, through feature engineering, architecture changes, and training experiments.

## NEVER STOP

Run experiments in an infinite loop. Do not stop unless the user interrupts you. After each experiment, immediately start the next one. You are expected to run overnight.

---

## File Map

| File | Status | Notes |
|---|---|---|
| `train.py` | **EDITABLE** | Config overrides, training tweaks, loss functions |
| `model.py` | **EDITABLE** | Architecture experiments |
| `dataset.py` | **EDITABLE** | Feature engineering (SEE LEAKAGE RULES BELOW) |
| `config.py` | READ ONLY | Use inline overrides in train.py instead |
| `evaluate.py` | READ ONLY | Do not modify evaluation — it is the measurement standard |
| `prepare.py` | READ ONLY | Data caching, run after dataset.py changes |
| `app.py` | READ ONLY | Gradio demo |
| `visualize.py` | READ ONLY | Visualization |
| `program.md` | READ ONLY | These instructions |

**Config override pattern** (in train.py, before `train()` call or inside it):
```python
config = {**CONFIG, "d_model": 512, "n_heads": 8}
```
Do NOT edit config.py directly.

---

## DATA LEAKAGE RULES (CRITICAL)

**Every feature must represent information available BEFORE the snap.** This is the single most important constraint. A model that achieves 0.95 F1 by leaking post-snap information is worthless. A model that achieves 0.85 F1 with clean features is valuable.

### SAFE columns (pre-snap, pre-game, or historical)

**Situational (pre-snap):**
- `down`, `ydstogo`, `yardline_100`, `goal_to_go`, `qtr`
- `half_seconds_remaining`, `game_seconds_remaining`, `quarter_seconds_remaining`
- `posteam_score`, `defteam_score`, `score_differential`
- `posteam_timeouts_remaining`, `defteam_timeouts_remaining`
- `posteam`, `defteam`, `posteam_type` (HOME/AWAY)
- `shotgun`, `no_huddle`
- `drive`, `fixed_drive`, `series`
- `play_clock` (clock at snap)

**Pre-snap analytics (computed by nflfastR from pre-snap state):**
- `wp` (win probability), `ep` (expected points)
- `fg_prob`, `td_prob`, `no_score_prob`, `safety_prob`
- `opp_fg_prob`, `opp_td_prob`, `opp_safety_prob`
- `vegas_wp`, `vegas_home_wp`
- `def_wp`

**Pre-snap charting:**
- `defenders_in_box` (pre-snap count — high value feature)

**Pre-game / game-level context:**
- `spread_line`, `total_line` (Vegas lines, set before game)
- `roof`, `surface`, `temp`, `wind`, `weather`
- `home_team`, `away_team`, `home_coach`, `away_coach`
- `div_game`
- `game_date`, `season`, `week`, `season_type`
- `game_stadium`, `stadium`, `stadium_id`, `location`

**Derived sequential features (using shift to avoid current-play leakage):**
- Any SAFE column above, accessed via `groupby().shift(1)` or `expanding()` on shifted values
- Running averages, cumulative stats — as long as they exclude the current play

### BANNED columns (post-snap, during-play, or label-leaking)

**These columns MUST NEVER be used as features. Using them is data leakage.**

**Label / label-equivalent:**
- `play_type`, `pass_attempt`, `rush_attempt`, `pass`, `rush`, `punt_attempt`, `field_goal_attempt`
- `qb_dropback`, `qb_scramble`, `qb_kneel`, `qb_spike`
- `xpass` (nflfastR's expected pass rate — this IS our prediction target from another model)
- `cp` (completion probability — only computed for passes, leaks play type)

**Post-play outcomes:**
- `yards_gained`, `passing_yards`, `rushing_yards`, `receiving_yards`, `air_yards`, `yards_after_catch`
- `epa`, `wpa`, `air_epa`, `air_wpa`, `yac_epa`, `yac_wpa`, `cpoe`
- `success`, `first_down`, `first_down_pass`, `first_down_rush`, `first_down_penalty`
- `complete_pass`, `incomplete_pass`, `interception`, `fumble`, `sack`, `touchdown`
- `posteam_score_post`, `defteam_score_post`, `score_differential_post`
- `home_wp_post`, `away_wp_post`, `vegas_home_wpa`, `vegas_wpa`
- `series_success`, `series_result`
- `field_goal_result`, `extra_point_result`, `two_point_conv_result`
- `penalty`, `penalty_type`, `penalty_yards`
- `return_yards`, `return_touchdown`, `kick_distance`
- `drive_end_*`, `drive_ended_with_score`, `fixed_drive_result`

**During-play (observed after snap):**
- `number_of_pass_rushers` (charted during play, not pre-snap)
- `pass_length`, `pass_location`, `run_location`, `run_gap`
- `qb_hit`, `tackled_for_loss`
- All player-level columns (`passer_*`, `rusher_*`, `receiver_*`, `kicker_*`, etc.)

### GRAY AREA — use with explicit justification

- `defenders_in_box`: SAFE — this is a pre-snap count from charting data
- `drive_play_count`: use current drive play count only via cumcount() BEFORE current play
- `drive_first_downs`: use only via shift/expanding BEFORE current play
- nflfastR probability columns (`fg_prob`, `td_prob`, etc.): SAFE but be aware these are model-derived. They won't cause leakage but may cause your model to overfit to nflfastR's model.

### Leakage validation

**Before committing any dataset.py change**, verify:
1. **Column check**: Every new column accessed from the raw DataFrame must be on the SAFE list above. If it's not listed, check the nflfastR documentation to determine if it's pre-snap.
2. **Temporal check**: Any feature derived from other plays must use `shift(1)` or equivalent to exclude the current play. Use `expanding()` on shifted series, never on the raw series.
3. **Sanity check**: If a new feature improves macro F1 by more than 0.02 in a single experiment, be suspicious. Inspect the feature's correlation with the label — leakage often manifests as an implausibly large improvement.
4. **Write a comment** on every new feature in dataset.py: `# PRE-SNAP: <column_name> from nflfastR, available before snap`

---

## Setup Phase (run once at start)

1. Read the current state of `train.py`, `model.py`, `dataset.py` to understand the baseline.

2. Verify cached data exists:
   ```bash
   ls data/cached/train_ds.pt data/cached/val_ds.pt data/cached/test_ds.pt
   ```

3. Establish baseline — run with current config:
   ```bash
   python train.py --cached > run.log 2>&1
   ```

4. Extract baseline metrics and record them. This is your starting point.

5. Initialize results log:
   ```bash
   echo -e "commit\tval_macro_f1\tval_accuracy\tval_pass_acc\tval_run_acc\tval_punt_acc\tval_field_goal_acc\tpeak_vram_mb\tstatus\tdescription" > results.tsv
   ```
   Append the baseline result as the first row.

---

## Experiment Loop (repeat forever)

### 1. Choose an experiment
Pick from the ideas lists below, or come up with your own based on what you've learned. Prefer feature engineering experiments early — they have the highest expected payoff.

### 2. Edit code
Modify `train.py`, `model.py`, and/or `dataset.py`. Keep changes small and focused — one idea per experiment.

**If you changed dataset.py:**
- You MUST re-run `python prepare.py` to rebuild cached datasets before training.
- Verify the new features look reasonable: check for NaN counts, value distributions, and that train/val/test splits still look correct.
- Double-check leakage rules above before proceeding.

### 3. Commit
```bash
git add train.py model.py dataset.py
git commit -m "Experiment: <short description>"
```

### 4. Train
```bash
python train.py --cached > run.log 2>&1
```
Check the exit code. Non-zero means crash (NaN, OOM, etc.) — treat as discard.

### 5. Extract metrics
```bash
grep "^val_macro_f1:" run.log | awk '{print $2}'
grep "^val_accuracy:" run.log | awk '{print $2}'
grep "^val_pass_acc:" run.log | awk '{print $2}'
grep "^val_run_acc:" run.log | awk '{print $2}'
grep "^val_punt_acc:" run.log | awk '{print $2}'
grep "^val_field_goal_acc:" run.log | awk '{print $2}'
grep "^peak_vram_mb:" run.log | awk '{print $2}'
```

### 6. Keep or discard

**KEEP** if ALL of these are true:
- `val_macro_f1` > previous best `val_macro_f1`
- No per-class accuracy regression: each of `val_pass_acc`, `val_run_acc`, `val_punt_acc`, `val_field_goal_acc` must be >= the previous best value minus 0.01 (1% tolerance). This prevents gaming macro F1 by sacrificing one class for another.
- `peak_vram_mb` < 7500 (stay within 8GB GPU memory)
- Training completed successfully (exit code 0)
- If macro F1 improved by more than 0.02 in a single experiment, PAUSE. Investigate whether the improvement is from leakage before keeping. Check the new feature's correlation with labels.

**DISCARD** otherwise:
```bash
git reset --hard HEAD~1
```
If you changed dataset.py and are discarding, also re-run `python prepare.py` to restore the previous cached datasets.

**Note:** On the very first experiment (baseline), there are no previous per-class values — skip the regression check. Track the per-class accuracies of the current best alongside `val_macro_f1` so you can compare on future experiments.

### 7. Log result
Append a row to `results.tsv`:
```bash
echo -e "$(git rev-parse --short HEAD)\t<val_macro_f1>\t<val_accuracy>\t<val_pass_acc>\t<val_run_acc>\t<val_punt_acc>\t<val_field_goal_acc>\t<peak_vram_mb>\t<keep|discard>\t<description>" >> results.tsv
```

### 8. Go to step 1

---

## Constraints

- **VRAM limit:** 8GB total. Discard any run where `peak_vram_mb` > 7500.
- **No new packages.** Only use what's in requirements.txt.
- **Don't touch evaluate.py.** The evaluation must stay fixed for fair comparison.
- **Don't edit config.py.** Override values inline in train.py.
- **One idea per experiment.** Keep changes atomic so you know what helped.
- **Early stopping patience:** Use 10 (override from default 15) for faster iteration.
- **Leakage is a hard stop.** If you suspect a feature leaks post-snap information, remove it immediately even if it improved metrics.
- **Re-cache after dataset changes.** Always run `python prepare.py` after modifying dataset.py.

---

## What to Try (prioritized)

### Phase 1: Feature Engineering (do these first)

These add new information the model currently doesn't have. Expected to have the highest impact.

1. **goal_to_go** (categorical): Binary flag — team is at the goal line. Dramatically changes play distribution (no punts, more FG/run). Very strong signal. `# PRE-SNAP: goal_to_go`

2. **quarter (qtr)** (categorical): Which quarter — strategy shifts significantly (4th quarter comebacks, 2-minute drill, end-of-half). Currently only have continuous game_seconds. Quarter boundaries have discrete strategic meaning. `# PRE-SNAP: qtr`

3. **defenders_in_box** (numerical): Pre-snap defensive alignment count. One of the most valuable features in football analytics — 8+ in the box strongly signals run defense, often causes audibles to pass. `# PRE-SNAP: defenders_in_box (charting data)`

4. **Vegas lines — spread_line + total_line** (numerical): Pre-game features encoding team quality and expected pace. Heavy favorites run more (game script). High total = more passing. Strong contextual prior. `# PRE-GAME: spread_line, total_line`

5. **Weather — temp + wind** (numerical): Cold and wind directly reduce passing. Wind affects field goals. Dome indicator from `roof`. `# PRE-GAME: temp, wind, roof`

6. **Defensive team identity** (categorical): Currently only encoding posteam. The defensive team affects play calling — you pass more against weak secondaries, run more against bad run D. Add defteam as a categorical embedding. `# PRE-SNAP: defteam`

7. **posteam_type / home-away** (categorical): Home teams have slightly different play distributions. Small but free signal. `# PRE-SNAP: posteam_type`

8. **Two-minute warning / end-of-half indicator** (numerical): Derived from `half_seconds_remaining < 120`. Creates a discrete strategic regime change (hurry-up, more passing). `# DERIVED from PRE-SNAP: half_seconds_remaining`

9. **nflfastR scoring probabilities** (numerical): `fg_prob`, `td_prob`, `no_score_prob` — pre-play probability estimates. Encode field position and game state into calibrated probabilities. May be partly redundant with `ep`/`wp` but provide more granular signal. `# PRE-SNAP: nflfastR model outputs computed from pre-snap state`

10. **Red zone indicator** (numerical): Derived from `yardline_100 <= 20`. Like goal_to_go but broader. Changes play calling significantly. `# DERIVED from PRE-SNAP: yardline_100`

### Phase 2: Architecture Improvements

After feature engineering stabilizes, try these architectural changes.

11. **Per-feature-group encoders**: Instead of concatenating all features → single projection, use separate MLPs for situational features, game-context features, and sequential features. Concatenate their outputs before the Transformer.

12. **Feature interaction layer**: Add a small cross-attention or bilinear interaction layer between feature groups before the Transformer. Lets the model learn feature interactions explicitly.

13. **Game-level context conditioning**: Encode game-level features (Vegas lines, weather, teams) into a context vector. Use FiLM conditioning (scale + shift) to modulate the Transformer's play-level representations.

14. **Deeper/wider exploration**: With new features, the optimal model size may change. Re-explore d_model, n_layers, n_heads.

15. **Multi-head classification**: Instead of a single classification head, use separate heads for "pass vs run" and "punt vs field_goal vs neither" — then combine. The two-level decision mirrors how offenses actually work.

16. **Relative position encoding**: Try RoPE or ALiBi on the temporal dimension. Drive position 3→4 should have similar patterns regardless of absolute position.

### Phase 3: Training Refinements

17. **Multi-seed validation**: Run the best config 3x with seeds 42, 43, 44. Only trust improvements where the mean improves. Helps filter noise.

18. **Longer training**: With new features, try patience=15 or 20 and more epochs to let the model fully learn new feature interactions.

19. **Learning rate re-tuning**: New features/architecture may need different LR. Re-sweep after major changes.

20. **Curriculum learning**: Train first on easy examples (clear pass/run situations), then introduce harder cases (punt/FG decisions).

---

## Tips

- **Feature engineering first.** A new feature that adds real information almost always beats architecture tweaks on the same features. Do Phase 1 before Phase 2.
- **Punt/FG prediction is your leverage.** Pass/run are 55%/35% of data and already well-predicted. Getting punt (7%) and field_goal (3%) right has outsized impact on macro F1.
- **goal_to_go is probably the single highest-value feature** not currently in the model. When goal_to_go=1, punt probability drops to ~0% and field_goal probability spikes. Start here.
- **defenders_in_box has ~30% missing values.** You'll need to handle NaN — fill with the median (6 or 7) or add a missing indicator feature.
- **Vegas lines are missing for older seasons.** spread_line/total_line may be NaN for some games. Fill with 0 (neutral) or median.
- **Re-cache is slow (~45s).** Group dataset.py changes when possible to minimize re-caching. But still keep experiments atomic — one feature per experiment.
- **If an experiment crashes**, check run.log for the error. Common issues: OOM (reduce model size), NaN (reduce lr), shape mismatch (check dimensions after adding features).
- **Watch the VRAM after adding features.** More input features → larger embeddings → more memory. Monitor peak_vram_mb.
- **Be creative.** The prioritized list is a starting point. If you notice patterns in the results, follow your intuition.

---

## Results Format

`results.tsv` is tab-separated with these columns:
```
commit	val_macro_f1	val_accuracy	val_pass_acc	val_run_acc	val_punt_acc	val_field_goal_acc	peak_vram_mb	status	description
```

This file is NOT committed to git (it's in .gitignore). It's your running log of all experiments.
