# PlayFormer Paper-Readiness Fixes

Comprehensive todolist from a full project audit. Organized by priority tier.
Items within each tier are roughly ordered by impact.

Current best result: **F1=0.8630** (commit `056a596`, dropout=0.30 + R-Drop alpha=0.3 + EMA + post-norm)

---

## Tier 1: Paper-Blocking (must fix before submission)

These issues would cause immediate rejection or severely undermine credibility.

---

### 1.1 Multi-Seed Validation

**Problem:**
All 146 experiments use seed=42. The project's own seed-variance checks reveal massive instability:
- seed=42 F1=0.861 vs seed=43 F1=0.855 (delta 0.006)
- seed=42 F1=0.843 vs seed=44 F1=0.732 (delta 0.111, punt crashed to 50.7%)

The median improvement between late-stage keeps is 0.0007 -- an order of magnitude smaller
than observed seed variance. A reviewer will note that most "improvements" are statistically
indistinguishable from noise.

With 146 sequential experiments using a "keep if better" protocol, the expected maximum from
noise alone is ~0.011-0.023 in F1 (sigma * sqrt(2 * ln(146))). The total reported improvement
is 0.020. A hostile reviewer could argue the entire gain is selection bias.

**What to do:**
1. Run the **final** config (commit `056a596` settings) with seeds 42, 43, 44, 45, 46 (5 seeds)
2. For each seed, record: val_macro_f1, val_accuracy, val_pass_acc, val_run_acc, val_punt_acc, val_field_goal_acc
3. Report **mean +/- standard deviation** for every metric
4. This is the only honest performance estimate -- use it as the headline number in the paper
5. Also run a few key intermediate configs (e.g., baseline, post-norm, EMA) with multiple seeds
   to show the improvement trajectory is real, not just seed noise

**Where to change:**
- `train.py:576-588` -- the `__main__` block. Write a wrapper script that loops over seeds:
  ```python
  for seed in [42, 43, 44, 45, 46]:
      config = {**CONFIG, ..., "seed": seed}
      model, metrics = train(config=config, use_cached=use_cached)
  ```
- `train.py:42-46` (setup_hardware) already respects config["seed"], so this should work out of the box

**Expected outcome:**
The mean F1 will likely be lower than 0.863 (the single-seed best). That's fine -- an honest
0.858 +/- 0.003 is more publishable than an inflated 0.863. If the std is huge (>0.01),
that's a finding in itself worth discussing.

---

### 1.2 Report Test Set Results

**Problem:**
The 2024 test set is correctly held out and evaluated at the end of each training run
(`train.py:545-551`), but results are never logged in `results.tsv` or reported anywhere.
After 146 experiments optimizing against the 2023 val set, val metrics are an optimistic
upper bound on generalization. The test set is the only unbiased performance estimate.

**What to do:**
1. For the final 5-seed evaluation (item 1.1), also record all **test set** metrics
2. Report test metrics as the primary result in the paper
3. Optionally run the full `evaluate.py:full_evaluation()` function for the final model,
   which provides: accuracy, macro F1, top-2 accuracy, pseudo-R^2, confusion matrix,
   and full classification report

**Where to change:**
- `train.py:547-551` already computes and prints test metrics. Just capture them:
  ```python
  test_metrics = evaluate(model, test_loader, None, device, config)
  ```
- Add test metrics to the SUMMARY block (`train.py:561-570`):
  ```python
  print(f"test_macro_f1: {test_metrics['macro_f1']:.6f}")
  print(f"test_accuracy: {test_metrics['accuracy']:.6f}")
  for cls_name, cls_acc in test_metrics['per_class'].items():
      print(f"test_{cls_name}_acc: {cls_acc:.6f}")
  ```
- For the paper, call `full_evaluation()` from `evaluate.py:22-101` on the final model

**Expected outcome:**
Test F1 will likely be slightly lower than val F1 (due to val overfitting from 146 experiments).
A gap of 0.005-0.010 is normal and expected. A gap >0.02 would indicate serious val overfitting
and you'd need to discuss it.

---

### 1.3 Confidence Intervals

**Problem:**
Every result is a point estimate. F1=0.863 tells a reviewer nothing without uncertainty bounds.

**What to do:**
1. **Bootstrap CIs on the test set.** For the final model:
   - Get all_preds and all_labels from `evaluate.py:full_evaluation()`
   - Bootstrap: resample (preds, labels) pairs with replacement 1000 times
   - Compute macro F1, accuracy, per-class accuracies on each resample
   - Report 95% CI as [2.5th percentile, 97.5th percentile]

2. **Multi-seed CIs.** From item 1.1, report mean +/- 1.96*std across seeds.

3. For the paper, present both: bootstrap CIs capture sampling variance on a fixed model,
   multi-seed CIs capture initialization variance.

**Implementation (add to evaluate.py or a new script):**
```python
import numpy as np
from sklearn.metrics import f1_score

def bootstrap_ci(labels, preds, n_bootstrap=1000, ci=0.95):
    """Bootstrap confidence intervals for macro F1 and per-class accuracy."""
    n = len(labels)
    alpha = (1 - ci) / 2
    metrics = {"macro_f1": [], "accuracy": []}
    n_classes = len(np.unique(labels))
    for cls in range(n_classes):
        metrics[f"class_{cls}_acc"] = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        y_true, y_pred = labels[idx], preds[idx]
        metrics["macro_f1"].append(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["accuracy"].append((y_true == y_pred).mean())
        for cls in range(n_classes):
            mask = y_true == cls
            if mask.sum() > 0:
                metrics[f"class_{cls}_acc"].append((y_pred[mask] == cls).mean())

    results = {}
    for key, vals in metrics.items():
        vals = sorted(vals)
        results[key] = {
            "mean": np.mean(vals),
            "ci_low": vals[int(alpha * len(vals))],
            "ci_high": vals[int((1 - alpha) * len(vals))],
        }
    return results
```

**Expected outcome:**
Something like: "F1 = 0.858 (95% CI: [0.854, 0.862])" -- this is publishable.

---

### 1.4 Run and Report Baselines

**Problem:**
`evaluate.py:106-215` defines four baselines (majority, lookup table, logistic regression,
XGBoost) but there is no evidence they were ever run or their results recorded. A reviewer
will demand:
- Does the Transformer beat XGBoost on the same features? (Critical for tabular data)
- Does sequence modeling actually help? (MLP ablation)
- What does a simple decision rule achieve?

**What to do:**

**A. Run existing baselines (already implemented):**
```bash
python evaluate.py
```
This runs: majority baseline, down x YTG lookup, logistic regression, XGBoost.
Record all results.

**B. Add an MLP baseline (most critical missing baseline):**
This is the key ablation -- it proves the Transformer's sequential attention adds value
beyond just having good features. An MLP sees the same features for the current play but
has NO access to drive history.

Implementation: add to `evaluate.py`:
```python
from sklearn.neural_network import MLPClassifier

def build_mlp_baseline(train_df, val_df, test_df) -> dict:
    """MLP on the same features (no sequence modeling)."""
    X_train, y_train = _flatten_features(train_df)
    X_test, y_test = _flatten_features(test_df)

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(f"MLP Baseline     -- Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "name": "MLP (no sequence)"}
```

**C. nflfastR xpass comparison:**
nflfastR's expected pass model (xpass) is the closest published comparator, but it only
predicts pass probability (binary). You can't directly compare macro F1 on 4 classes.
Instead, note in the paper: "nflfastR's binary pass/run model achieves ~77% accuracy;
PlayFormer achieves [X]% on the binary pass/run subset while also handling punt/FG."

**D. Paper table format:**

| Model                    | Macro F1        | Accuracy        | Pass  | Run   | Punt  | FG    |
|--------------------------|-----------------|-----------------|-------|-------|-------|-------|
| Majority (always pass)   | X.XXX           | X.XXX           | ...   | ...   | ...   | ...   |
| Lookup (down x YTG)      | X.XXX           | X.XXX           | ...   | ...   | ...   | ...   |
| Logistic Regression      | X.XXX           | X.XXX           | ...   | ...   | ...   | ...   |
| XGBoost                  | X.XXX           | X.XXX           | ...   | ...   | ...   | ...   |
| MLP (no sequence)        | X.XXX           | X.XXX           | ...   | ...   | ...   | ...   |
| **PlayFormer (ours)**    | **X.XXX +/- Y** | **X.XXX +/- Y** | ...   | ...   | ...   | ...   |

**Expected outcome:**
If the MLP is within 0.005 F1 of PlayFormer, the Transformer's value is questionable and
you'd need to argue for it on other grounds (interpretability via attention, etc.). If the
gap is >0.01, the sequential modeling clearly helps and that's a strong contribution.

---

### 1.5 Attention / Sequence Ablation Analysis

**Problem:**
The core claim of PlayFormer is that modeling drives as sequences (via causal Transformer
attention over play history) improves prediction. But there's no direct evidence that the
model actually uses drive history rather than just current-play features.

**What to do:**

**A. Positional ablation:**
Run the final config with `max_seq_len=1` (only current play, no history). Compare F1.
If the gap is small, the Transformer isn't using history.

Implementation: just change config:
```python
config = {**CONFIG, ..., "max_seq_len": 1}
```
You'll need to re-prepare data with this setting (affects drive truncation in dataset.py).

**B. Attention weight visualization:**
Use the existing `AttentionExtractor` in `model.py:272-308` and `enable_attention_output`
in `model.py:311-324`:
```python
from model import PlayFormer, AttentionExtractor, enable_attention_output

enable_attention_output(model)
with AttentionExtractor(model) as extractor:
    logits = model(cat_feats, num_feats, padding_mask)
    weights = extractor.get_weights()  # list of (B, T, T) per layer
```

Produce:
1. Average attention heatmap across all val examples (which positions attend to which?)
2. Attention by drive position (does play 5 attend more to play 4 than play 1?)
3. Attention by play type (do punt decisions attend differently than pass/run decisions?)

This goes in the paper as a figure and proves the model leverages sequential context.

**C. Feature importance analysis:**
Run with individual feature groups zeroed out:
- Zero all sequential features (prev_yards, prev_success, drive_pass_ratio, cum_drive_yards, drive_play_idx) -- measures value of drive history as features
- Zero all numerical features -- measures relative importance of categorical vs numerical
- Zero all pre-snap probability features (wp, ep, fg_prob, td_prob) -- measures dependence on nflfastR model outputs

---

## Tier 2: Reviewer Concerns (need attention, defensible with explanation)

These won't cause rejection on their own but will appear in reviewer comments.
Either fix them or prepare a strong defense.

---

### 2.1 Validation Set Triple-Dipping

**Problem:**
The 2023 val set serves triple duty:
1. Early stopping within each training run (selects best epoch)
2. Keep/discard decision (selects best experiment)
3. Cross-experiment optimization target (146 experiments total)

This is adaptive data analysis. The compound selection effect is:
`max(max(val_F1 over epochs) over 146 experiments)` -- a double selection bias.

22 of 45 late-stage discards had F1 within 1 sigma of the final best, meaning the "kept"
config is statistically indistinguishable from many discarded configs on the val set.

**What to do:**
- **Acknowledge this in the paper.** Don't try to hide it -- reviewers will catch it.
- **Lean on test set results** (item 1.2) as the unbiased estimate.
- **Discuss in a "Limitations" section:** "Our experimental methodology used a single
  validation season (2023) for both early stopping and experiment selection across 146
  trials. While this introduces potential overfitting to the validation set, we report
  all final metrics on a held-out test season (2024) that was never used for any
  model selection decisions."
- **Ideally:** Split 2023 into two halves -- one for early stopping, one for experiment
  selection. But this may not be worth the effort if test results are solid.

**Where:** Paper text only. No code changes needed unless you split the val set.

---

### 2.2 Per-Class Accuracy Compound Regression

**Problem:**
The 1% per-step tolerance allows compound drift. Over 17 keeps:
- val_pass_acc: 0.746 (baseline) -> 0.733 (final) = -1.3pp total
- val_run_acc: 0.676 (baseline) -> 0.741 (final) = +6.5pp total

The protocol masked a gradual pass accuracy trade-off for run accuracy.

**What to do:**
- **Acknowledge in the paper.** Show the full progression of per-class metrics across keeps.
- **Frame it honestly:** "As we optimized macro F1, the model shifted slightly from pass
  accuracy toward run accuracy, consistent with the initial pass-run imbalance. The total
  pass accuracy regression (1.3pp) was within noise for any individual step but accumulated
  over multiple rounds of selection."
- **For future work:** Track per-class metrics against the ORIGINAL baseline, not just the
  previous keep. Add a "maximum regression from baseline" check.

**Where:** Paper text. Optionally add a figure showing per-class accuracy over the keep chain.

---

### 2.3 Combined Log-Probability Output Semantics

**Problem:**
The dual-head output combines log-probabilities:
```python
# model.py:242-246
combined[:, :, 0] = action_lp[:, :, 0] + play_lp[:, :, 0]  # log P(play)*P(pass|play)
combined[:, :, 1] = action_lp[:, :, 0] + play_lp[:, :, 1]  # log P(play)*P(run|play)
combined[:, :, 2] = action_lp[:, :, 1]                      # log P(punt)
combined[:, :, 3] = action_lp[:, :, 2]                      # log P(FG)
```

Then `evaluate.py:51` applies `torch.softmax(all_logits, dim=-1)`. But these four values
are NOT valid logits -- they're a mix of joint log-probs and marginal log-probs. Softmax
over them doesn't produce valid probabilities (they won't properly sum to 1 before softmax
because the decomposition mixes two different probability spaces).

The argmax for classification still works fine (the ordering is preserved), and empirically
the softmax probabilities are reasonable, but mathematically it's loose.

**What to do:**
- **Option A (clean fix):** Use proper marginalization. The correct 4-class probability is:
  ```python
  p_pass = softmax(action_logits)[play] * softmax(play_logits)[pass]
  p_run  = softmax(action_logits)[play] * softmax(play_logits)[run]
  p_punt = softmax(action_logits)[punt]
  p_fg   = softmax(action_logits)[fg]
  ```
  These sum to 1 exactly. Implement this in model.py and evaluate.py.

- **Option B (paper defense):** Note that for classification (argmax), the ordering is
  equivalent. For probability calibration, this is a limitation. Discuss in the paper.

**Where to change:**
- `model.py:237-246` -- the combined output computation
- `evaluate.py:51` -- softmax application
- `train.py:260-262` -- training metrics computation

---

### 2.4 Dual-Head Loss Weighting

**Problem:**
`train.py:228`: `loss = action_loss + play_loss` -- equal weighting with no justification.
The action head (3-class, all examples) and play head (2-class, only pass/run examples)
have different scales and gradient magnitudes.

**What to do:**
- **Run a quick ablation** with different weightings: (0.5, 1.5), (0.3, 0.7), (1.5, 0.5)
- **Or justify the equal weighting:** "We experimented with loss rebalancing (0.3/0.7)
  in experiment `0b4fc63` (row 47) which regressed pass accuracy by 1.6%, confirming
  that equal weighting is a reasonable default."
  (This is actually already in your results.tsv! Row 47 tested this.)
- **Add the ablation results to the paper** as evidence.

**Where:** Paper text, reference existing experiment row 47.

---

### 2.5 R-Drop KL Divergence Implementation

**Problem:**
`train.py:237-242` computes R-Drop KL divergence by taking log_softmax, then `.exp()` to
recover softmax, then passing to `F.kl_div()`. This is mathematically correct but
numerically roundabout -- it needlessly converts log-space -> probability-space -> back.

```python
# Current (convoluted):
p1 = F.log_softmax(combined.reshape(-1, config["n_classes"])[valid], dim=-1)
p2 = F.log_softmax(combined2.reshape(-1, config["n_classes"])[valid], dim=-1)
kl_loss = 0.5 * (
    F.kl_div(p1, p2.exp(), reduction="batchmean") +
    F.kl_div(p2, p1.exp(), reduction="batchmean")
)
```

**What to do:**
Clean up the implementation. Use `F.kl_div` with `log_target=True` (available since
PyTorch 1.8) to stay entirely in log-space:

```python
# Clean version:
logits1 = combined.reshape(-1, config["n_classes"])[valid]
logits2 = combined2.reshape(-1, config["n_classes"])[valid]
lp1 = F.log_softmax(logits1, dim=-1)
lp2 = F.log_softmax(logits2, dim=-1)
kl_loss = 0.5 * (
    F.kl_div(lp1, lp2, reduction="batchmean", log_target=True) +
    F.kl_div(lp2, lp1, reduction="batchmean", log_target=True)
)
```

This is numerically stable, cleaner, and avoids the `.exp()` roundtrip.

**Where to change:** `train.py:237-242`

**Risk:** This changes the loss computation slightly (floating-point differences).
Re-run 1-2 seed experiments to verify results are equivalent before committing.

---

### 2.6 Training-Mode Metrics Bug

**Problem:**
During `train_one_epoch()` (`train.py:260-265`), accuracy is computed with `torch.no_grad()`
but the model remains in `model.train()` mode (set at line 201). This means dropout is still
active during training metric computation, making training accuracy slightly noisy/lower than
it should be.

This does NOT affect validation or test metrics (the `evaluate()` function at line 285
correctly calls `model.eval()`). It only affects the training accuracy printed during
training, which is cosmetic.

**What to do:**
This is a cosmetic bug -- it doesn't affect any reported results. Mention it if a reviewer
notices the train/val accuracy gap is unusually large. Optionally fix:

```python
# train.py:260, inside train_one_epoch
with torch.no_grad():
    model.eval()  # disable dropout for metric computation
    valid = labels.reshape(-1) != -100
    preds = combined.reshape(-1, config["n_classes"]).argmax(dim=-1)
    total_correct += (preds[valid] == labels.reshape(-1)[valid]).sum().item()
    total_tokens += valid.sum().item()
    total_loss += loss.item() * accum_steps
    model.train()  # restore training mode
```

**Risk:** Very low. Only affects training logs, not model weights or evaluation.

---

## Tier 3: Architecture & Code Quality (fix for polish, not blocking)

These are things a thorough reviewer might mention. Fix if time permits.

---

### 3.1 Stochastic Depth Has Two Code Paths

**Problem:**
`model.py:222-228` has two completely separate forward paths depending on whether
drop_path_rate > 0:

```python
if self.drop_path_rate > 0 and self.training:
    for layer, p in zip(self.transformer.layers, self.drop_path_probs):
        if p > 0 and torch.rand((), device=x.device).item() < p:
            continue
        x = layer(x, src_mask=causal_mask, src_key_padding_mask=padding_mask)
else:
    x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
```

The manual loop uses `layer(..., src_mask=...)` while the TransformerEncoder uses
`self.transformer(..., mask=...)`. These are the same parameter with different names
at different API levels. The code works but is fragile -- the two paths could diverge
if PyTorch changes internal behavior.

Also, stochastic depth via `continue` (skip entire layer) is correct semantically but
could be confused with DropPath (which typically scales the output). Document the
distinction.

**What to do:**
Since `drop_path_rate=0.0` in the final config (`train.py:586`), this code path is never
used. Either:
- Remove it entirely (simplest, since it's unused and unvalidated)
- Or unify into a single code path that always iterates layers manually

**Where:** `model.py:222-228`

---

### 3.2 Sinusoidal PE Is Dated

**Problem:**
`model.py:86-106` uses fixed sinusoidal positional encoding. Modern Transformers use
learned absolute PE (nn.Embedding), relative PE (ALiBi, RoPE), or no PE at all.

For drives of length 1-20, sinusoidal PE is fine but a reviewer may flag it as outdated.
The project tried learned PE in experiment `d36ce11` (row 126) and it was much worse
(F1 0.851 -> 0.831, punt/FG degraded). So sinusoidal is actually the right choice here.

**What to do:**
- **In the paper:** "We evaluated learned positional encodings but found sinusoidal PE
  performed better (F1 0.851 vs 0.831), likely due to the short sequence lengths
  (mean drive length ~4 plays) where learned PE overfits."
- **No code change needed.** The ablation is already done (row 126).

---

### 3.3 Weight Initialization Inconsistencies

**Problem:**
`model.py:178-187`:
- Linear layers: Xavier uniform (reasonable)
- Embeddings: normal(0, 0.02) (standard BERT-style, but small for embedding dims 8-32)
- LayerNorm: ones/zeros (standard)

But the TransformerEncoder's internal layers are initialized by PyTorch's defaults (Kaiming
uniform), which are overwritten by the `self.apply(self._init_weights)` call. This is
actually fine -- `apply` traverses all submodules recursively.

**What to do:**
- Document the choice in the paper's appendix/supplementary
- No code change needed unless a reviewer specifically asks about it

---

### 3.4 No Checkpoint Metadata

**Problem:**
`train.py:127`: `torch.save(model.state_dict(), self.checkpoint_path)` saves only weights.
No config, epoch, optimizer state, or EMA shadow. Resuming training is impossible and
checkpoints aren't self-documenting.

**What to do (nice-to-have):**
```python
torch.save({
    "model_state_dict": model.state_dict(),
    "config": config,
    "epoch": epoch,
    "best_metrics": self.best_metrics,
    "ema_shadow": ema.state_dict() if ema else None,
}, self.checkpoint_path)
```

And update `train.py:546` to load with:
```python
checkpoint = torch.load("checkpoints/best_model.pt", weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
```

**Risk:** Breaks compatibility with existing checkpoints. Only do this if you're retraining
from scratch anyway (which you are, for multi-seed evaluation).

---

### 3.5 Hardcoded Magic Numbers

**Problem:**
Several constants in train.py lack documentation:
- `train.py:369`: `freq = torch.tensor([0.90, 0.071, 0.029])` -- action class frequencies
- `train.py:379`: `freq = torch.tensor([0.582, 0.418])` -- pass/run ratio
- `train.py:380`: `** 1.1` -- power for inverse-frequency weighting
- `model.py:89`: `max_len: int = 20` -- max drive length
- `config.py` (various): vocab sizes, embedding dims

**What to do:**
Add comments explaining where these numbers come from:
```python
# Class frequencies estimated from 2006-2022 training data:
# play (pass+run): 90.0%, punt: 7.1%, field_goal: 2.9%
freq = torch.tensor([0.90, 0.071, 0.029])
```

For the paper, include these distributions in a dataset statistics table.

---

### 3.6 Focal Loss with gamma=0.0

**Problem:**
The final config (`train.py:585`) uses `focal_gamma=0.0`, which makes FocalLoss identical
to standard CrossEntropyLoss (the `(1-pt)^gamma` term becomes 1.0 for all examples).
The FocalLoss class still runs -- it just does unnecessary computation.

**What to do:**
- Either use `nn.CrossEntropyLoss` directly when gamma=0 (cleaner)
- Or add a comment: `# gamma=0.0: focal loss degenerates to CE; kept for API consistency`
- In the paper, note that focal loss was tried (gamma=1.0, 1.5, 2.0, 2.5) but the
  best result used gamma=0.0, suggesting R-Drop + EMA provide sufficient regularization

---

### 3.7 EMA Warmup

**Problem:**
`train.py:138-163`: EMA updates start from step 1. In the first few steps, the EMA shadow
is an average of very few (noisy) weight snapshots, so it's essentially random. Standard
practice is to either:
- Skip EMA updates for the first N steps
- Use bias correction (like Adam does for its moment estimates)

**What to do:**
Add a step counter and skip EMA for the first ~100 steps:
```python
class EMA:
    def __init__(self, model, decay=0.999, warmup_steps=100):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            # During warmup, just copy weights (no averaging)
            for k, v in model.state_dict().items():
                self.shadow[k].copy_(v)
            return
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v, 1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)
```

**Risk:** Low. May slightly improve early-training stability but unlikely to change final
metrics significantly. Do this as part of the multi-seed retraining.

---

## Tier 4: Paper Writing Checklist

These aren't code changes -- they're things to include in the writeup.

---

### 4.1 Limitations Section

Must discuss:
- Single-season validation (2023) used for 146 experiments -- potential overfitting
- Seed variance exceeds most individual improvements
- NFL rule changes over time (concept drift from 2006-2024)
- Model uses nflfastR pre-snap probability features (ep, wp, fg_prob, td_prob) which are
  themselves model outputs -- PlayFormer partially learns to approximate nflfastR's model
- Class imbalance: punt (7%) and FG (3%) are rare; near-perfect accuracy on these classes
  inflates macro F1 relative to the harder pass/run distinction

### 4.2 Dataset Statistics Table

Include:
- Total plays by class (pass, run, punt, FG) for train/val/test
- Season range: 2006-2022 train, 2023 val, 2024 test
- Mean and max drive length
- Feature counts: 6 categorical, 25 numerical
- Missing value rates for key features (defenders_in_box, formation, etc.)

### 4.3 Ablation Table

Show the full progression of keeps as an ablation study. The 146 experiments are actually
a strength if presented as systematic exploration:

| Configuration        | Val F1  | Delta   | Key Change             |
|----------------------|---------|---------|------------------------|
| Baseline             | 0.843   | --      | FT-Transformer, CE     |
| + fg_prob, td_prob   | 0.850   | +0.007  | nflfastR features      |
| + dual-head          | 0.852   | +0.002  | Hierarchical classify  |
| + post-norm          | 0.858   | +0.006  | Transformer norm order |
| + EMA                | 0.861   | +0.003  | Weight averaging       |
| + R-Drop             | 0.863   | +0.002  | Consistency reg        |

Each row should include multi-seed mean +/- std (from item 1.1) to show improvements are
real. Rows where the improvement is within seed variance should be honestly flagged.

### 4.4 Related Work

Must cite:
- FT-Transformer (Gorishniy et al., 2021) -- the architectural inspiration
- nflfastR (Baldwin & Horowitz) -- data source and baseline model
- R-Drop (Wu et al., 2021) -- regularization technique
- EMA in deep learning (Polyak & Juditsky, 1992; Izmailov et al., 2018 for SWA)
- Focal Loss (Lin et al., 2017)
- Prior NFL play prediction work:
  - Fernandes et al., 2020 (neural net, 75.3% accuracy)
  - Teich et al., 2016 (XGBoost, 74.35% accuracy)
  - Becker & Sun, 2021 (HMM, 71.6% accuracy)

### 4.5 Contribution Statement

The paper's contributions should be:
1. **Sequential formulation:** First Transformer-based model treating drives as sequences
   for play-type prediction (vs. prior work treating plays independently)
2. **Hierarchical classification:** Dual-head architecture reflecting the offensive
   decision tree (play vs. special teams, then pass vs. run)
3. **Systematic evaluation:** 146 ablation experiments across features, architecture, and
   training techniques, with multi-seed validation
4. **State-of-the-art results:** [X.XXX +/- Y.YYY] macro F1 on 4-class prediction,
   exceeding prior published results on binary pass/run classification

---

## Execution Order

Recommended order of operations:

1. **Run baselines** (1.4A) -- fast, no code changes needed, just `python evaluate.py`
2. **Add MLP baseline** (1.4B) -- small code addition to evaluate.py
3. **Clean up R-Drop** (2.5) -- small code fix in train.py
4. **5-seed evaluation** (1.1) -- the big one, ~5x training time
5. **Report test set** (1.2) -- part of the 5-seed run
6. **Bootstrap CIs** (1.3) -- run after 5-seed eval completes
7. **Attention analysis** (1.5) -- visualization for the paper
8. **Sequence ablation** (1.5A) -- max_seq_len=1 experiment
9. **Write paper sections** (Tier 4) -- with all results in hand
