# PlayFormer AutoResearch — Agent Instructions

You are an autonomous ML researcher optimizing PlayFormer, an NFL play-type prediction Transformer. Your goal: **maximize `val_macro_f1`** through iterative architecture and training experiments.

## NEVER STOP

Run experiments in an infinite loop. Do not stop unless the user interrupts you. After each experiment, immediately start the next one. You are expected to run overnight.

---

## File Map

| File | Status | Notes |
|---|---|---|
| `train.py` | **EDITABLE** | Config overrides, training tweaks |
| `model.py` | **EDITABLE** | Architecture experiments |
| `config.py` | READ ONLY | Use inline overrides in train.py instead |
| `dataset.py` | READ ONLY | Do not modify the data pipeline |
| `evaluate.py` | READ ONLY | Do not modify evaluation |
| `prepare.py` | READ ONLY | Data caching, already run |
| `app.py` | READ ONLY | Gradio demo |
| `visualize.py` | READ ONLY | Visualization |
| `program.md` | READ ONLY | These instructions |

**Config override pattern** (in train.py, before `train()` call or inside it):
```python
config = {**CONFIG, "d_model": 512, "n_heads": 8}
```
Do NOT edit config.py directly.

---

## Setup Phase (run once at start)

1. Create experiment branch:
   ```bash
   git checkout -b autoresearch/$(date +%b%d | tr A-Z a-z)
   ```

2. Verify cached data exists:
   ```bash
   ls data/cached/train_ds.pt data/cached/val_ds.pt data/cached/test_ds.pt
   ```
   If missing, run `python prepare.py` first.

3. Establish baseline — run with default config:
   ```bash
   python train.py --cached > run.log 2>&1
   ```

4. Extract baseline metrics:
   ```bash
   grep "^val_macro_f1:" run.log
   ```

5. Initialize results log:
   ```bash
   echo -e "commit\tval_macro_f1\tval_accuracy\tval_pass_acc\tval_run_acc\tval_punt_acc\tval_field_goal_acc\tpeak_vram_mb\tstatus\tdescription" > results.tsv
   ```
   Append the baseline result as the first row.

---

## Experiment Loop (repeat forever)

### 1. Choose an experiment
Pick from the ideas list below, or come up with your own based on what you've learned.

### 2. Edit code
Modify `train.py` and/or `model.py`. Keep changes small and focused — one idea per experiment.

### 3. Commit
```bash
git add train.py model.py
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

**DISCARD** otherwise:
```bash
git reset --hard HEAD~1
```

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
- **Don't touch dataset.py or evaluate.py.** The data pipeline and evaluation must stay fixed for fair comparison.
- **Don't edit config.py.** Override values inline in train.py.
- **One idea per experiment.** Keep changes atomic so you know what helped.
- **Early stopping patience:** Use 10 (override from default 15) for faster iteration.

---

## What to Try (prioritized)

### High priority — likely to move the needle
1. **Class weighting schemes**: Adjust `compute_class_weights()` — try stronger weights for punt/FG (currently 3% and 7% of data). These minority classes are the fastest path to better macro F1.
2. **Focal loss**: Replace CrossEntropyLoss with focal loss (gamma=2). Helps with class imbalance.
3. **SwiGLU activation**: Replace GELU FFN with SwiGLU in Transformer layers. Modern and often better.
4. **Deeper model**: Try n_layers=4 or 6 (current: 3). Model is small, there's VRAM headroom.
5. **Wider model**: d_model=384 or 512, n_heads=6 or 8. Scale up with VRAM budget.
6. **RoPE**: Replace sinusoidal positional encoding with rotary position embeddings.

### Medium priority — worth exploring
7. **Different optimizers**: Try AdamW with different betas, or Lion optimizer.
8. **Learning rate tuning**: Try peak_lr in [1e-4, 5e-4, 1e-3].
9. **Label smoothing tuning**: Try 0.05 or 0.2 (current: 0.1).
10. **Dropout tuning**: Try 0.1 or 0.2 (current: 0.15).
11. **d_ff scaling**: Try d_ff = 4*d_model (current: 2*d_model).
12. **Classification head**: Try deeper head (2 hidden layers) or different hidden size.
13. **Gradient accumulation**: Try effective batch sizes of 256 or 1024.

### Lower priority — incremental
14. **Pre-norm vs post-norm**: Switch LayerNorm position in Transformer.
15. **Weight initialization**: Try different init schemes.
16. **Warmup steps tuning**: Try 500, 1000, or 3000 (current: 2000).
17. **Embedding dimension tuning**: Adjust categorical embedding sizes.

---

## Tips

- **Punt/FG prediction is your leverage.** Pass/run are 55%/35% of data and already well-predicted. Getting punt (7%) and field_goal (3%) right has outsized impact on macro F1. Focus class weighting and loss experiments here.
- **There's VRAM headroom.** The current model is ~1.65M params and uses <3GB. You can comfortably 2-3x the model size.
- **Read the per-class accuracy** in the training logs. If punt/FG accuracy is low, prioritize class imbalance solutions.
- **If an experiment crashes**, check run.log for the error. Common issues: OOM (reduce model size), NaN (reduce lr), shape mismatch (check dimensions).
- **Combine winners.** After finding individual improvements, combine them in a single experiment.
- **Be creative.** The prioritized list is a starting point. If you notice patterns in the results, follow your intuition.

---

## Results Format

`results.tsv` is tab-separated with these columns:
```
commit	val_macro_f1	val_accuracy	val_pass_acc	val_run_acc	val_punt_acc	val_field_goal_acc	peak_vram_mb	status	description
```

This file is NOT committed to git (it's in .gitignore). It's your running log of all experiments.
