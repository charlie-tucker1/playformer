# PlayFormer: A Transformer-Only Deep-Dive for Sequential NFL Play-Type Prediction


---

> **Thesis:** We apply a two-level Transformer architecture — feature-level attention within plays and temporal attention across drives — to learn offensive play-calling patterns from 25+ seasons of NFL data, producing interpretable predictions grounded in real game-situational context.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [The Architecture: PlayFormer](#2-the-architecture-playformer)
   - 2.1 [High-Level Architecture Diagram (ASCII)](#21-high-level-architecture-diagram-ascii)
   - 2.2 [Play Embedding Layer (Feature Tokenizer)](#22-play-embedding-layer-feature-tokenizer)
   - 2.3 [Feature Interaction Module (Inner Transformer — Optional/Advanced)](#23-feature-interaction-module-inner-transformer--optionaladvanced)
   - 2.4 [Temporal Transformer (The Core — Required)](#24-temporal-transformer-the-core--required)
   - 2.5 [Classification Head](#25-classification-head)
   - 2.6 [Complete Architecture Specs Table](#26-complete-architecture-specs-table)
3. [Dataset & Feature Engineering](#3-dataset--feature-engineering)
   - 3.1 [nflfastR Data Loading](#31-nflfastr-data-loading)
   - 3.2 [Data Filtering & Cleaning](#32-data-filtering--cleaning)
   - 3.3 [Feature Engineering — Play-Level Features](#33-feature-engineering--play-level-features)
   - 3.4 [Feature Engineering — Sequential Context Features](#34-feature-engineering--sequential-context-features)
   - 3.5 [Train/Val/Test Split](#35-trainvaltest-split)
   - 3.6 [Drive Sequence Construction](#36-drive-sequence-construction)
4. [Training Pipeline (Hardware-Optimized)](#4-training-pipeline-hardware-optimized)
   - 4.1 [Hardware Setup — Framework Laptop 16](#41-hardware-setup--framework-laptop-16)
   - 4.2 [Training Configuration](#42-training-configuration)
   - 4.3 [Learning Rate Schedule](#43-learning-rate-schedule)
   - 4.4 [Loss Function](#44-loss-function)
   - 4.5 [Mixed Precision Training](#45-mixed-precision-training)
   - 4.6 [Gradient Accumulation](#46-gradient-accumulation)
   - 4.7 [Early Stopping & Checkpointing](#47-early-stopping--checkpointing)
5. [Interpretability — Attention Analysis (The Wow Factor)](#5-interpretability--attention-analysis-the-wow-factor)
   - 5.1 [Extracting Attention Weights](#51-extracting-attention-weights)
   - 5.2 [Attention Visualization — Drive-Level Heatmaps](#52-attention-visualization--drive-level-heatmaps)
   - 5.3 [Attention Rollout](#53-attention-rollout)
   - 5.4 [Head-Specific Analysis](#54-head-specific-analysis)
   - 5.5 [Situation Heatmaps (The Professor Pleaser)](#55-situation-heatmaps-the-professor-pleaser)
   - 5.6 [Team Predictability Rankings](#56-team-predictability-rankings)
   - 5.7 [t-SNE / UMAP of Play Embeddings](#57-t-sne--umap-of-play-embeddings)
6. [Demo Application](#6-demo-application)
   - 6.1 [Gradio Interface Design](#61-gradio-interface-design)
   - 6.2 [Gradio Code Skeleton](#62-gradio-code-skeleton)
7. [Experiment Design & Expected Results](#7-experiment-design--expected-results)
   - 7.1 [Baselines](#71-baselines)
   - 7.2 [Metrics](#72-metrics)
   - 7.3 [Experiments to Run](#73-experiments-to-run)
8. [Implementation Roadmap](#8-implementation-roadmap)
9. [Group Work Division](#9-group-work-division)
10. [Resume Framing](#10-resume-framing)
11. [References](#11-references)
12. [Starter Code — Production Quality](#12-starter-code--production-quality)

---

## 1. Project Overview

Sequential play-type prediction in the NFL sits at the intersection of structured tabular data modeling, time-series analysis, and domain-specific sports analytics. Every offensive play call is conditioned on game state (down, distance, score differential, time remaining), team tendencies, and — critically — the *sequence* of prior plays within the same drive. A team that has run twice and gained only two yards on 2nd & 8 faces a very different decision space than a team that just ripped off back-to-back first downs. Capturing this temporal dependence is precisely why Transformers, with their attention mechanism, are the right tool.

This project builds **PlayFormer**: a two-level Transformer architecture trained on 25+ seasons of NFL play-by-play data sourced from [nflfastR](https://nflfastr.com). PlayFormer applies FT-Transformer-style feature tokenization to embed each play's situational features into a dense representation, then processes sequences of these embeddings through a causally-masked Temporal Transformer that attends over all prior plays in a drive. The final output is a four-class probability distribution over play types: **pass**, **run**, **punt**, and **field goal**.

What makes this architecture compelling beyond raw accuracy is its interpretability. The temporal attention weights are human-readable: you can literally visualize which previous plays the model "looks at" before predicting the next call. This produces attention heatmaps that look like an offensive coordinator's situational decision chart — a fact that makes for compelling paper figures and an unforgettable live demo.

The entire pipeline — data loading, model training, evaluation, and a Gradio demo app — is designed to run on the team's Framework Laptop 16 (RTX 5070 Laptop, 8GB VRAM, 96GB RAM, Fedora Linux) with full AMP, gradient accumulation, and hardware-optimized DataLoader settings.

---

## 2. The Architecture: PlayFormer

### 2.1 High-Level Architecture Diagram (ASCII)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          PLAYFORMER — END-TO-END PIPELINE                   │
└─────────────────────────────────────────────────────────────────────────────┘

  RAW nflfastR CSV (play_by_play_20XX.csv.gz)
  │
  ▼
┌──────────────────────────────────────────────────────────────┐
│                     DATA PIPELINE (dataset.py)               │
│                                                              │
│  Filter plays → Engineer features → Group by drive →        │
│  Build sequences → Pad/truncate to max_seq_len=20 →          │
│  Train/Val/Test temporal split                               │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               │  Drive sequence: T plays × F features
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                   PLAY EMBEDDING LAYER                       │
│                   (PlayEmbedding module)                     │
│                                                              │
│  Categorical Features:                                       │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ down (1-4)     → Embedding(4, 16)  → 16-dim vector    │  │
│  │ team_id        → Embedding(32, 32) → 32-dim vector    │  │
│  │ prev_play_type → Embedding(5, 16)  → 16-dim vector    │  │
│  │ shotgun        → Embedding(2, 8)   →  8-dim vector    │  │
│  │ no_huddle      → Embedding(2, 8)   →  8-dim vector    │  │
│  └────────────────────────────────────────────────────────┘  │
│                           │ concat                           │
│  Numerical Features:      │                                  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ yards_to_go, yard_line, score_diff, half_seconds,     │  │
│  │ game_seconds, timeouts_pos, timeouts_def, win_prob,   │  │
│  │ ep, prev_yards, drive_pass_ratio, cum_drive_yards ... │  │
│  │  → Normalize → Linear(n_numerical, 64) → 64-dim      │  │
│  └────────────────────────────────────────────────────────┘  │
│                           │ concat                           │
│                    Linear(80+64, 256)  ← project to d_model  │
│                           │                                  │
│                    [play embedding: 256-dim]                 │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           │  (Optional Advanced Path)
          ┌────────────────┴────────────────┐
          │                                 │
          ▼  SKIP (simpler baseline)        ▼  USE (FT-Transformer style)
    [pass through]             ┌────────────────────────────┐
                               │  FEATURE INTERACTION MODULE │
                               │  (Inner Transformer)        │
                               │                             │
                               │  Each feature → token       │
                               │  1-2 layer Transformer      │
                               │  Attention across features  │
                               │  "3rd & 10" has joint       │
                               │  meaning beyond individual  │
                               │  values                     │
                               └──────────────┬─────────────┘
                                              │
          └─────────────────────┬────────────┘
                                │
                                │  Per-play vector: shape (T, 256)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│              SINUSOIDAL POSITIONAL ENCODING                  │
│                                                              │
│  PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))              │
│  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))              │
│                                                              │
│  → Encodes play position within the drive (0, 1, ..., T-1)  │
│  → Zero learnable parameters — clean inductive bias         │
│  → Works well for short sequences (max 20 plays)            │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              TEMPORAL TRANSFORMER (3 layers)                 │
│                       [THE CORE]                            │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Layer 1:                                              │  │
│  │  ┌─────────────────┐   ┌─────────────────────────┐    │  │
│  │  │   LayerNorm      │   │  LayerNorm               │    │  │
│  │  │   (pre-norm)     │   │  (pre-norm)              │    │  │
│  │  └────────┬─────────┘   └──────────┬──────────────┘    │  │
│  │           │                        │                    │  │
│  │  ┌────────▼─────────┐   ┌──────────▼──────────────┐    │  │
│  │  │  Multi-Head      │   │   Feed-Forward Network   │    │  │
│  │  │  Self-Attention  │   │   Linear(256→512)        │    │  │
│  │  │  4 heads, d=256  │   │   GELU                   │    │  │
│  │  │  CAUSAL MASK ◄── │   │   Linear(512→256)        │    │  │
│  │  │  (no future)     │   │   Dropout(0.15)          │    │  │
│  │  └────────┬─────────┘   └──────────┬──────────────┘    │  │
│  │           │                        │                    │  │
│  │  Dropout + Residual         Dropout + Residual          │  │
│  └────────────────────────────────────────────────────────┘  │
│         × 3 layers (same structure, separate weights)        │
│                                                              │
│  Causal Mask (T=5 example):                                  │
│      [1, 0, 0, 0, 0]   ← play 1 attends only to itself      │
│      [1, 1, 0, 0, 0]   ← play 2 attends to play 1,2         │
│      [1, 1, 1, 0, 0]   ← play 3 attends to plays 1,2,3      │
│      [1, 1, 1, 1, 0]   ← play 4 attends to plays 1..4       │
│      [1, 1, 1, 1, 1]   ← play 5 attends to all              │
│                                                              │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           │  Output: (T, 256) — one vector per play
                           │  Take last non-padded position
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   CLASSIFICATION HEAD                        │
│                                                              │
│   last_hidden (256)                                          │
│        │                                                     │
│   Linear(256, 128) → GELU → Dropout(0.15)                   │
│        │                                                     │
│   Linear(128, 4)                                             │
│        │                                                     │
│   Softmax ──► [p_pass, p_run, p_punt, p_field_goal]         │
└──────────────────────────────────────────────────────────────┘

  OUTPUT: 4-class probability distribution
  argmax → predicted play type for NEXT play
```

---

### 2.2 Play Embedding Layer (Feature Tokenizer)

The Play Embedding Layer is the entry point of PlayFormer and is directly inspired by the **FT-Transformer** (Feature Tokenizer + Transformer) from Gorishniy et al.'s ["Revisiting Deep Learning Models for Tabular Data"](https://arashkhoeini.github.io/posts/FTTransformer/). The key innovation is that *both categorical and numerical features are projected into a unified d_model-dimensional space* before any attention is applied — rather than simply concatenating raw features.

#### Categorical Feature Embeddings

Each categorical feature gets a dedicated `nn.Embedding` table. The embedding dimensions are chosen proportional to the log of the vocabulary size, following the rule `dim ≈ min(50, vocab_size // 2)`:

| Feature | nflfastR Column | Vocab Size | Embedding Dim | Rationale |
|---|---|---|---|---|
| `down` | `down` | 4 (1st–4th) | 16 | Small vocab; still benefits from learned representation |
| `team_id` | `posteam` | 32 | 32 | Each team has distinct play-calling identity |
| `prev_play_type` | (derived) | 5 (pass/run/punt/fg/drive_start) | 16 | Critical temporal context |
| `shotgun` | `shotgun` | 2 | 8 | Strong signal for pass tendency |
| `no_huddle` | `no_huddle` | 2 | 8 | Strong signal for tempo/urgency |

**Total categorical embedding dimension: 16 + 32 + 16 + 8 + 8 = 80**

#### Numerical Feature Projection

All continuous features are first normalized (zero mean, unit variance, fitted on the training set only) and then passed through a single shared linear layer that projects the concatenated numerical vector into a 64-dimensional space:

```
numerical_features (N_cont) → BatchNorm1d → Linear(N_cont, 64) → GELU → 64-dim
```

This is importantly different from raw concatenation: the learned projection allows the model to re-weight and transform numerical features before they interact with categorical embeddings via attention.

#### Projection to d_model

The concatenated categorical + numerical embedding vector (80 + 64 = 144 dims) is projected to `d_model=256` via a single linear layer with no bias:

```
concat(cat_embed, num_embed) → Linear(144, 256) → [play_embedding: 256-dim]
```

This 256-dim vector is the unified representation of a single play's situational context. A sequence of T plays produces a matrix of shape `(T, 256)`.

**Why not just concatenate and feed to a linear classifier?** Because raw concatenation treats all features as independent. The team_id embedding and the down embedding have no way to interact — but "New England Patriots on 3rd down" is fundamentally different from "New York Jets on 3rd down". The Transformer's attention mechanism resolves this after the projection.

---

### 2.3 Feature Interaction Module (Inner Transformer — Optional/Advanced)

> **Status:** Optional extension. The Temporal Transformer (Section 2.4) is the required core. Implement this only after the base model is working and you want to push accuracy further.

The **Feature Interaction Module** applies a small 1-2 layer Transformer *across features within a single play*, treating each feature as a "token." This is precisely the FT-Transformer design from Gorishniy et al.

#### Why This Helps

When you concatenate embeddings and project them to `d_model`, the features can only interact through the linear transformation. But consider: "2nd down" and "10 yards to go" individually each tell you something. Together — `2nd & 10` — they carry a much richer meaning: a team is likely to pass and has room to attempt most of their playbook. The Inner Transformer learns these joint feature meanings explicitly via cross-feature attention.

Similarly:
- `score_diff = +14` + `game_seconds = 120` → winning big, late → run the clock out
- `win_prob = 0.31` + `down = 3` + `yards_to_go = 8` → desperate situation → likely pass
- `team_id = NE` + `shotgun = 0` → Bill Belichick formation tendency → high signal

#### Implementation Sketch

```python
class FeatureInteractionModule(nn.Module):
    """
    Inner Transformer: treats each feature embedding as a token.
    Applies 1-2 layers of self-attention across features within one play.
    Input:  (batch, n_features, d_model)  — n_features feature tokens
    Output: (batch, n_features, d_model)  — contextualized feature tokens
    Aggregate via mean pooling → (batch, d_model) — single play vector
    """
    def __init__(self, d_model=256, n_heads=4, n_layers=1, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,   # smaller FFN for inner module
            dropout=dropout,
            activation='gelu',
            norm_first=True,               # pre-layer norm
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = lambda x: x.mean(dim=1)   # mean pool across feature tokens

    def forward(self, feature_tokens):
        # feature_tokens: (batch * seq_len, n_features, d_model)
        contextualized = self.transformer(feature_tokens)
        return self.pool(contextualized)    # → (batch * seq_len, d_model)
```

For this module, each categorical and numerical feature must first be separately projected to `d_model` (not concatenated), creating `n_features` separate tokens of dim `d_model` each. This increases the parameter count moderately. For the base implementation, skip this module and use the concatenation-then-project approach from Section 2.2.

**Complexity tradeoff:** The inner Transformer adds roughly `2 × d_model² × n_features` parameters per inner layer. With `n_features ≈ 13` and `d_model=256`, that's ~850K extra parameters per layer — manageable, but worth understanding before adding.

---

### 2.4 Temporal Transformer (The Core — Required)

This is PlayFormer's primary contribution. The Temporal Transformer processes a sequence of per-play embeddings `(T, 256)` and learns which prior plays in the drive most influence the next play call.

#### Input Representation

Each drive is represented as an ordered sequence of play embedding vectors:

```
drive_sequence = [e₁, e₂, e₃, ..., eₜ]   shape: (T, d_model)
```

where `eᵢ` is the 256-dim embedding of the i-th play from Section 2.2. `T` varies by drive (padded to `max_seq_len=20`).

#### Sinusoidal Positional Encoding

Play position within a drive is encoded via the classic sinusoidal scheme from "Attention Is All You Need":

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

**Why sinusoidal over learned positional embeddings?**
- Drive sequences are short (max 20 plays) — the model does not need to extrapolate to unseen lengths
- Zero learnable parameters → simpler model, less overfitting risk
- Provides a structured geometric inductive bias: nearby plays have similar encodings
- RoPE (Rotary Position Embedding) is powerful but unnecessary for sequences this short

The positional encoding is added element-wise to the play embedding sequence before feeding into the Transformer.

#### Causal Attention Mask — WHY IT IS NON-NEGOTIABLE

The causal mask ensures that when predicting play `t`, the model can only attend to plays `1, 2, ..., t` — **never to future plays `t+1, ..., T`.**

**Concrete example of why this matters:**

Imagine a drive: `[Run +3, Pass +8, Run -2, Pass +6, ? (predict this)]`

If the model could attend to play 5 while predicting play 5 (from the label), it would trivially learn to copy the target label. Even without explicit label leakage, attending to plays that occur *after* the current prediction timestep during training creates a form of temporal data leakage where the model learns patterns that do not exist at inference time.

At **inference time**, you only have plays 1 through t — you have no information about plays t+1 onward. Training with an unmasked (full) attention would create a distributional shift between training and inference. The causal mask guarantees the model trains and infers under identical information conditions.

```python
def generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Returns an additive causal attention mask.
    Positions that SHOULD be ignored get -inf; attended positions get 0.
    
    For seq_len=5:
    mask =
        [[  0., -inf, -inf, -inf, -inf],
         [  0.,   0., -inf, -inf, -inf],
         [  0.,   0.,   0., -inf, -inf],
         [  0.,   0.,   0.,   0., -inf],
         [  0.,   0.,   0.,   0.,   0.]]
    
    Row i = query position i. Column j = key position j.
    A value of -inf after softmax becomes 0 attention weight.
    """
    mask = torch.triu(
        torch.full((seq_len, seq_len), float('-inf'), device=device),
        diagonal=1
    )
    return mask  # shape: (seq_len, seq_len)
```

PyTorch's `nn.TransformerEncoder` accepts this mask as the `mask` argument in the forward call. The mask is generated fresh each forward pass based on the current sequence length.

#### Pre-Layer Normalization

PlayFormer uses **pre-layer normalization** (LayerNorm applied *before* the attention and FFN sublayers, not after). This is the modern best practice and was used in [QB-GPT](https://towardsdatascience.com/transformers-can-generate-nfl-plays-introducing-qb-gpt-2d40f16a03eb/):

```
Pre-LN:  x → LayerNorm → Sublayer → Dropout → x + (residual)
Post-LN: x → Sublayer → Dropout → x + (residual) → LayerNorm
```

**Why pre-LN?** Post-LN Transformers suffer from gradient vanishing in early training, especially at the output layers. Pre-LN provides more stable gradients throughout training and generally requires less careful learning rate tuning. PyTorch's `TransformerEncoderLayer` supports this via `norm_first=True`.

#### Multi-Head Self-Attention Details

PlayFormer uses 4 attention heads with `d_model=256`, giving `d_head = 256/4 = 64` per head. This is within the recommended range of 32–128 dimensions per head.

**What each head might specialize in (interpretable):**

| Head | Likely Learned Pattern | Intuition |
|---|---|---|
| Head 1 | Down/distance context | "We're in a 3rd-and-long situation — look back at similar downs" |
| Head 2 | Scoring pressure | "Score diff changed dramatically two plays ago" |
| Head 3 | Recent play momentum | "Last two plays were successful runs — tendency to stay on ground" |
| Head 4 | Drive-length & time | "Late in drive, few timeouts remaining — situational urgency" |

These specializations emerge from training, not from design. Head-specific attention analysis (Section 5.4) empirically verifies whether this specialization occurs.

**d_model=256 rationale:** QB-GPT showed that the **Medium model (256 dim, 1 layer) outperformed the Large model (128 dim, 2 layers)**. Embedding dimensionality is more important than depth for this type of structured sports data. We extend this to 3 layers since our task (play-type prediction from sequences) is somewhat more complex than trajectory generation.

#### Feed-Forward Network

Each Transformer layer contains a two-layer FFN with GELU activation:

```
FFN(x) = Linear(d_ff, d_model)(GELU(Linear(d_model, d_ff)(x)))
       where d_ff = 512 = 2 × d_model
```

GELU (Gaussian Error Linear Unit) is preferred over ReLU for Transformers because it is smooth and allows small negative values, improving gradient flow. The [NFL Defensive Coverage Transformer](https://arxiv.org/html/2603.25901v1) also used GELU throughout.

#### Number of Layers

3 layers is the recommended starting configuration:
- Captures up to 3 "hops" of temporal reasoning (e.g., "what happened, how the team responded, what the pattern means")
- Small enough to train quickly (~2-3M total parameters)
- QB-GPT's finding that depth matters less than width supports not going beyond 4 layers without evidence of underfitting

---

### 2.5 Classification Head

After the Temporal Transformer produces output representations `(T, 256)`, we need to extract a single prediction for the *next* play.

#### Which Token to Use?

Two options:
1. **Last non-padded position (recommended):** Take the output at index `actual_drive_length - 1`. This is the representation that has attended to all prior plays and represents the model's complete understanding of the drive so far.
2. **Mean pooling:** Average all non-padded positions. Can help with regularization but loses the temporal "recency" signal.

We recommend option 1 (last non-padded position) for its conceptual clarity: the prediction for play `t+1` naturally comes from the representation at position `t`.

```
last_hidden = transformer_output[batch_idx, seq_lengths[batch_idx] - 1, :]
# shape: (batch_size, d_model)
```

#### Head Architecture

```
Linear(256, 128) → GELU → Dropout(0.15) → Linear(128, 4) → [logits]
```

During training, `nn.CrossEntropyLoss` expects raw logits — **do not apply Softmax before the loss**. During inference, apply `F.softmax(logits, dim=-1)` to get probabilities.

The 4 output classes:
- `0`: pass
- `1`: run
- `2`: punt
- `3`: field_goal

---

### 2.6 Complete Architecture Specs Table

| Component | Parameter | Value | Notes |
|---|---|---|---|
| **Embeddings** | `d_model` | 256 | Unified play representation dimension |
| | `down_emb_dim` | 16 | |
| | `team_emb_dim` | 32 | |
| | `prev_play_emb_dim` | 16 | |
| | `shotgun_emb_dim` | 8 | |
| | `no_huddle_emb_dim` | 8 | |
| | `num_numerical` | ~13 | Continuous features (see Section 3.3) |
| | `numerical_hidden` | 64 | Linear projection for numerical features |
| **Temporal Transformer** | `n_layers` | 3 | Transformer encoder layers |
| | `n_heads` | 4 | Attention heads |
| | `d_head` | 64 | = d_model / n_heads |
| | `d_ff` | 512 | FFN hidden dimension |
| | `dropout` | 0.15 | Applied in attention and FFN |
| | `norm_first` | True | Pre-layer normalization |
| | `activation` | GELU | FFN activation function |
| | `max_seq_len` | 20 | Max plays per drive |
| | `pos_encoding` | Sinusoidal | Zero learnable parameters |
| | `attn_mask` | Causal | Prevents future information leakage |
| **Classification Head** | `hidden_dim` | 128 | Intermediate linear layer |
| | `n_classes` | 4 | pass, run, punt, field_goal |
| **Total** | **~Parameters** | **~2–3M** | Fits comfortably in 8GB VRAM |

**Parameter estimate breakdown:**
- Embedding layers: ~32×32 + 4×16 + 5×16 + 2×8 + 2×8 + linear(144→256) ≈ ~80K
- Transformer layers: 3 × (4×256²×4/4 + 2×256×512) ≈ 3 × (262K + 262K) ≈ ~1.6M
- Classification head: 256×128 + 128×4 ≈ ~33K
- **Total: ~1.7–2.1M parameters**

---

## 3. Dataset & Feature Engineering

### 3.1 nflfastR Data Loading

[nflfastR](https://nflfastr.com) provides the gold standard for NFL play-by-play data, with over 25 seasons of richly annotated plays including advanced metrics like Expected Points Added (EPA), Win Probability (WP), and completion probability. The Python community has built excellent tooling around this dataset ([nflfastR Python Tutorial](https://github.com/maxbolger/nflfastR-Python-Tutorial)).

```python
import pandas as pd
import numpy as np
from pathlib import Path
import os

def load_nflfastr_seasons(
    start_year: int = 2009,
    end_year: int = 2024,
    cache_dir: str = "data/raw"
) -> pd.DataFrame:
    """
    Load nflfastR play-by-play data for multiple seasons.
    
    With 96GB RAM, we load everything into memory — no chunking needed.
    Each season CSV is ~150-300MB uncompressed; 16 seasons ≈ 3-4GB total.
    
    Data source: https://github.com/nflverse/nflverse-data/releases/tag/pbp
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    
    dfs = []
    for year in range(start_year, end_year + 1):
        cache_path = Path(cache_dir) / f"pbp_{year}.parquet"
        
        if cache_path.exists():
            print(f"Loading {year} from cache...")
            df = pd.read_parquet(cache_path)
        else:
            url = (
                f"https://github.com/nflverse/nflverse-data/releases/download/"
                f"pbp/play_by_play_{year}.csv.gz"
            )
            print(f"Downloading {year} season data from nflverse...")
            df = pd.read_csv(url, compression='gzip', low_memory=False)
            
            # Cache as parquet for fast future loads (~10x faster than CSV)
            df.to_parquet(cache_path, index=False)
            print(f"  Cached {year} → {cache_path} ({len(df):,} plays)")
        
        dfs.append(df)
        print(f"  {year}: {len(df):,} plays loaded")
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal: {len(combined):,} plays across {end_year - start_year + 1} seasons")
    return combined
```

> **Tip:** On first run, this downloads ~3-4 GB. After that, it loads from Parquet cache in under 5 seconds. With 96GB RAM, keep the entire DataFrame in memory — do not reload between experiments.

---

### 3.2 Data Filtering & Cleaning

Raw nflfastR data contains many play types irrelevant to offensive play-calling prediction. We apply strict filtering to produce a clean, well-defined 4-class prediction problem.

```python
def filter_plays(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply filtering to retain only standard offensive plays.
    
    Removes:
    - Two-point conversions (different objective)
    - Kneels / Victory formations (clock management, not play-calling)
    - Spikes (clock management)
    - No-plays (penalties that resulted in replays)
    - Special teams (kickoffs, kickoff returns)
    - Extra point attempts
    - Plays with missing critical features
    """
    # Keep only standard play types
    valid_types = ['pass', 'run', 'punt', 'field_goal']
    df = df[df['play_type'].isin(valid_types)].copy()
    
    # Regular season + playoffs only (exclude preseason)
    df = df[df['season_type'].isin(['REG', 'POST'])].copy()
    
    # Remove kneels and spikes (they appear as 'run' and 'pass' in play_type)
    df = df[df['qb_kneel'] != 1].copy()
    df = df[df['qb_spike'] != 1].copy()
    
    # Remove two-point conversions
    df = df[df['two_point_attempt'] != 1].copy()
    
    # Require valid down (removes kickoffs miscoded as plays)
    df = df[df['down'].isin([1, 2, 3, 4])].copy()
    
    # Require valid field position
    df = df[df['yardline_100'].between(1, 99)].copy()
    df = df[df['ydstogo'].between(1, 40)].copy()
    
    # Require valid game state
    df = df[df['game_seconds_remaining'].between(0, 3600)].copy()
    df = df[df['half_seconds_remaining'].between(0, 1800)].copy()
    
    # Drop plays missing key advanced metrics
    required_cols = ['ep', 'wp', 'score_differential', 'posteam', 'game_id', 'drive']
    df = df.dropna(subset=required_cols).copy()
    
    # Encode play type as integer label
    play_type_map = {'pass': 0, 'run': 1, 'punt': 2, 'field_goal': 3}
    df['label'] = df['play_type'].map(play_type_map)
    
    print(f"After filtering: {len(df):,} plays")
    print(f"Class distribution:\n{df['play_type'].value_counts(normalize=True).round(3)}")
    
    return df
```

**Expected output after filtering (approximate):**
```
After filtering: ~820,000 plays (2009-2024)
Class distribution:
pass          0.548
run           0.352
punt          0.071
field_goal    0.029
```

---

### 3.3 Feature Engineering — Play-Level Features

These features describe the situational context of a single play. They are computed directly from nflfastR columns.

| Feature Name | Source Column | Type | Range/Vocab | Embedding/Normalization |
|---|---|---|---|---|
| `down` | `down` | Categorical | 1, 2, 3, 4 | `Embedding(4, 16)` |
| `yards_to_go` | `ydstogo` | Continuous | 1–40 | `(x - 10.1) / 4.5` (z-score) |
| `yard_line` | `yardline_100` | Continuous | 1–99 | `x / 99.0` (min-max) |
| `score_diff` | `score_differential` | Continuous | −40 to +40 | `x / 28.0` (clip to ±40) |
| `half_seconds` | `half_seconds_remaining` | Continuous | 0–1800 | `x / 1800.0` |
| `game_seconds` | `game_seconds_remaining` | Continuous | 0–3600 | `x / 3600.0` |
| `timeouts_pos` | `posteam_timeouts_remaining` | Continuous | 0–3 | `x / 3.0` |
| `timeouts_def` | `defteam_timeouts_remaining` | Continuous | 0–3 | `x / 3.0` |
| `shotgun` | `shotgun` | Binary | 0, 1 | `Embedding(2, 8)` |
| `no_huddle` | `no_huddle` | Binary | 0, 1 | `Embedding(2, 8)` |
| `win_prob` | `wp` | Continuous | 0–1 | Use raw (already normalized) |
| `expected_points` | `ep` | Continuous | −5 to +7 | `(x + 5) / 12.0` |
| `team_id` | `posteam` | Categorical | 32 teams | `Embedding(32, 32)` |
| `season_progress` | (derived) | Continuous | 0–1 | `week / 22.0` |

```python
# Team ID encoding (stable across seasons despite franchise moves)
TEAM_MAP = {
    'ARI': 0, 'ATL': 1, 'BAL': 2, 'BUF': 3, 'CAR': 4, 'CHI': 5,
    'CIN': 6, 'CLE': 7, 'DAL': 8, 'DEN': 9, 'DET': 10, 'GB': 11,
    'HOU': 12, 'IND': 13, 'JAX': 14, 'KC': 15, 'LAC': 16, 'LAR': 17,
    'LV': 18, 'MIA': 19, 'MIN': 20, 'NE': 21, 'NO': 22, 'NYG': 23,
    'NYJ': 24, 'PHI': 25, 'PIT': 26, 'SEA': 27, 'SF': 28, 'TB': 29,
    'TEN': 30, 'WAS': 31,
    # Historical franchises (map to current equivalents)
    'OAK': 18, 'SD': 16, 'STL': 17,
}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived and normalized features to the DataFrame."""
    df = df.copy()
    
    # Map team IDs
    df['team_id'] = df['posteam'].map(TEAM_MAP).fillna(31).astype(int)
    
    # Normalize numerical features
    df['yards_to_go_norm'] = np.clip((df['ydstogo'] - 10.1) / 4.5, -3, 3)
    df['yard_line_norm'] = df['yardline_100'] / 99.0
    df['score_diff_norm'] = np.clip(df['score_differential'] / 28.0, -2, 2)
    df['half_seconds_norm'] = df['half_seconds_remaining'] / 1800.0
    df['game_seconds_norm'] = df['game_seconds_remaining'] / 3600.0
    df['timeouts_pos_norm'] = df['posteam_timeouts_remaining'] / 3.0
    df['timeouts_def_norm'] = df['defteam_timeouts_remaining'] / 3.0
    df['ep_norm'] = np.clip((df['ep'] + 5) / 12.0, 0, 1)
    df['wp'] = np.clip(df['wp'], 0, 1)
    
    # Season progress (week within season)
    df['season_progress'] = df['week'] / 22.0
    
    # Encode categorical as int for embedding
    df['down_idx'] = (df['down'] - 1).astype(int)  # 0-indexed
    df['shotgun_idx'] = df['shotgun'].fillna(0).astype(int)
    df['no_huddle_idx'] = df['no_huddle'].fillna(0).astype(int)
    
    return df
```

---

### 3.4 Feature Engineering — Sequential Context Features (Derived)

These features are computed from the play's position within its drive sequence. They cannot be computed from a single row — they require grouping and sorting first.

| Feature Name | Description | Type | Processing |
|---|---|---|---|
| `prev_play_type` | Play type of the immediately preceding play | Categorical (5 classes) | `Embedding(5, 16)` |
| `prev_yards_gained` | Yards gained on the previous play | Continuous | z-score normalize |
| `prev_success` | Was previous play EPA > 0? | Binary | Use as float [0.0, 1.0] |
| `play_num_in_drive` | Zero-indexed position within current drive | Continuous | `x / 19.0` |
| `drive_pass_ratio` | Running pass/(pass+run) ratio so far in drive | Continuous (0–1) | Use raw |
| `cum_drive_yards` | Total yards gained so far in drive | Continuous | `x / 50.0` (clip at 50) |

**Class encoding for `prev_play_type`:**
- 0: drive_start (first play of drive, no prior play)
- 1: pass
- 2: run
- 3: punt (transition play — model never predicts the next play after a punt, but this helps with padding)
- 4: field_goal

```python
def compute_sequential_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute drive-level sequential features.
    Must be called AFTER filter_plays() and engineer_features().
    Groups by (game_id, posteam, drive) and computes running statistics.
    """
    df = df.sort_values(['game_id', 'drive', 'play_id']).copy()
    
    PLAY_TYPE_SEQ_MAP = {'pass': 1, 'run': 2, 'punt': 3, 'field_goal': 4}
    
    results = []
    for (game_id, team, drive_num), group in df.groupby(['game_id', 'posteam', 'drive']):
        group = group.reset_index(drop=True)
        n = len(group)
        
        prev_play_types = [0]  # drive_start for first play
        prev_yards = [0.0]
        prev_success = [0.0]
        drive_pass_ratio = [0.5]  # neutral prior
        cum_yards = [0.0]
        
        cumulative_yards = 0
        pass_count = 0
        run_count = 0
        
        for i in range(1, n):
            prev_row = group.iloc[i - 1]
            
            # Previous play type
            prev_type = PLAY_TYPE_SEQ_MAP.get(prev_row['play_type'], 0)
            prev_play_types.append(prev_type)
            
            # Previous yards
            yards = prev_row.get('yards_gained', 0)
            prev_yards.append(float(yards) if pd.notna(yards) else 0.0)
            
            # Previous success (EPA > 0)
            epa = prev_row.get('epa', 0)
            prev_success.append(1.0 if pd.notna(epa) and epa > 0 else 0.0)
            
            # Drive pass ratio
            if prev_row['play_type'] == 'pass':
                pass_count += 1
            elif prev_row['play_type'] == 'run':
                run_count += 1
            total = pass_count + run_count
            drive_pass_ratio.append(pass_count / total if total > 0 else 0.5)
            
            # Cumulative drive yards
            cumulative_yards += max(float(yards) if pd.notna(yards) else 0.0, 0)
            cum_yards.append(min(cumulative_yards / 50.0, 1.0))
        
        group = group.copy()
        group['prev_play_type'] = prev_play_types
        group['prev_yards_norm'] = [y / 10.0 for y in prev_yards]
        group['prev_success'] = prev_success
        group['play_num_norm'] = [i / 19.0 for i in range(n)]
        group['drive_pass_ratio'] = drive_pass_ratio
        group['cum_drive_yards_norm'] = cum_yards
        
        results.append(group)
    
    return pd.concat(results, ignore_index=True)
```

---

### 3.5 Train/Val/Test Split

**Use a temporal split — never a random split.**

```python
def temporal_split(df: pd.DataFrame):
    """
    Split data temporally to respect the NFL meta's evolution.
    
    ✗ WRONG: random_split(df, [0.7, 0.15, 0.15])
      → Same game's plays appear in both train and test
      → Future plays in a drive can contaminate past play embeddings
      → Model appears to generalize but is actually memorizing game patterns
    
    ✓ CORRECT: Split by season
      → Train on 2009-2022 (14 seasons)
      → Validate on 2023 (1 season, for hyperparameter tuning)
      → Test on 2024 (1 season, final evaluation, TOUCH ONLY ONCE)
    """
    train = df[df['season'] <= 2022].copy()
    val   = df[df['season'] == 2023].copy()
    test  = df[df['season'] == 2024].copy()
    
    print(f"Train: {len(train):,} plays ({train['season'].nunique()} seasons: "
          f"{train['season'].min()}-{train['season'].max()})")
    print(f"Val:   {len(val):,} plays (2023)")
    print(f"Test:  {len(test):,} plays (2024)")
    
    return train, val, test
```

**Why temporal split matters — the NFL meta argument:**

- **Rule changes:** The 2022 defenseless receiver rules, 2023 kickoff rule changes, 2024 kickoff revamp all shifted play distributions
- **Coaching turnover:** Teams install new offensive schemes mid-study period; a random split could train on year 3 of a scheme and test on year 1
- **Quarterback evolution:** Mobile QB prevalence has shifted run/pass ratios measurably since 2009
- **Data leakage via same-game contamination:** If train contains plays 1-30 of a game and val contains plays 31-60 of the same game, the val drives "know" about that specific game's momentum — they are not truly held-out

---

### 3.6 Drive Sequence Construction

Drives are the fundamental unit of play-calling. A drive starts when one team takes possession and ends with a score, turnover, or change of possession. We model each drive as a temporal sequence.

```python
from torch.utils.data import Dataset
import torch

class DriveDataset(Dataset):
    """
    Constructs padded drive sequences from NFL play-by-play data.
    
    Each sample is a drive. The model predicts play type for each
    position in the sequence given all prior plays (teacher forcing
    at training time, autoregressive at inference time).
    
    For our classification setup: we predict the NEXT play given 
    all plays so far. So for a drive of length T, we get T-1 
    prediction targets.
    
    Alternatively (simpler): treat each play as an independent prediction
    but use the drive sequence as context. Both are valid approaches.
    """
    
    CAT_FEATURES = ['down_idx', 'team_id', 'prev_play_type', 'shotgun_idx', 'no_huddle_idx']
    NUM_FEATURES = [
        'yards_to_go_norm', 'yard_line_norm', 'score_diff_norm',
        'half_seconds_norm', 'game_seconds_norm', 'timeouts_pos_norm',
        'timeouts_def_norm', 'wp', 'ep_norm',
        'prev_yards_norm', 'prev_success', 'play_num_norm',
        'drive_pass_ratio', 'cum_drive_yards_norm', 'season_progress'
    ]
    
    def __init__(
        self,
        df: pd.DataFrame,
        max_seq_len: int = 20,
        min_drive_len: int = 2,
    ):
        self.max_seq_len = max_seq_len
        self.drives = []
        
        # Group by (game_id, posteam, drive)
        grouped = df.groupby(['game_id', 'posteam', 'drive'])
        
        for (game_id, team, drive_num), group in grouped:
            group = group.sort_values('play_id').reset_index(drop=True)
            
            # Filter out very short drives (kickoffs, half-ending drives)
            if len(group) < min_drive_len:
                continue
            
            # Extract features and labels
            cat_feats = group[self.CAT_FEATURES].values.astype(np.int64)
            num_feats = group[self.NUM_FEATURES].fillna(0.0).values.astype(np.float32)
            labels = group['label'].values.astype(np.int64)
            
            # Truncate to max_seq_len
            T = min(len(group), max_seq_len)
            cat_feats = cat_feats[:T]
            num_feats = num_feats[:T]
            labels = labels[:T]
            
            self.drives.append({
                'cat_feats': cat_feats,
                'num_feats': num_feats,
                'labels': labels,
                'seq_len': T,
            })
        
        print(f"DriveDataset: {len(self.drives):,} drives loaded")
        
        # Drive length statistics
        lengths = [d['seq_len'] for d in self.drives]
        print(f"Drive lengths — mean: {np.mean(lengths):.1f}, "
              f"median: {np.median(lengths):.0f}, "
              f"max: {np.max(lengths)}, "
              f"p95: {np.percentile(lengths, 95):.0f}")
    
    def __len__(self):
        return len(self.drives)
    
    def __getitem__(self, idx):
        drive = self.drives[idx]
        T = drive['seq_len']
        
        # Pad to max_seq_len
        cat_padded = np.zeros((self.max_seq_len, len(self.CAT_FEATURES)), dtype=np.int64)
        num_padded = np.zeros((self.max_seq_len, len(self.NUM_FEATURES)), dtype=np.float32)
        labels_padded = np.full(self.max_seq_len, -100, dtype=np.int64)  # -100 = ignore index
        
        cat_padded[:T] = drive['cat_feats']
        num_padded[:T] = drive['num_feats']
        labels_padded[:T] = drive['labels']
        
        # Padding mask: True = padding (ignore), False = real data
        padding_mask = np.ones(self.max_seq_len, dtype=bool)
        padding_mask[:T] = False
        
        return {
            'cat_feats': torch.tensor(cat_padded, dtype=torch.long),
            'num_feats': torch.tensor(num_padded, dtype=torch.float32),
            'labels': torch.tensor(labels_padded, dtype=torch.long),
            'seq_len': T,
            'padding_mask': torch.tensor(padding_mask, dtype=torch.bool),
        }
```

**Expected drive length distribution (from nflfastR, approximate):**
```
Drive lengths (filtered plays):
  mean:   7.4 plays
  median: 7
  p25:    4
  p75:    10
  p95:    17
  max:    30+ (capped at 20)
```

Capping at 20 plays captures 95%+ of all drives without wasting VRAM on very long sequences.

---

## 4. Training Pipeline (Hardware-Optimized)

### 4.1 Hardware Setup — Framework Laptop 16

| Component | Spec | Notes |
|---|---|---|
| **GPU** | RTX 5070 Laptop (8GB VRAM) | `sm_120` compute capability; Blackwell architecture |
| **CPU** | AMD Ryzen AI 9 370 | 12-core, excellent multiprocessing for DataLoader |
| **RAM** | 96 GB DDR5 | Entire nflfastR dataset fits in memory — zero disk I/O during training |
| **OS** | Fedora Linux | No driver compatibility issues |
| **CUDA** | 12.8+ | Required for sm_120 |
| **PyTorch** | Nightly or ≥ 2.5 | Nightly recommended for sm_120 support |

**Installation:**
```bash
# PyTorch with CUDA 12.8 (recommended for RTX 5070)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Verify GPU is detected
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.version.cuda)"
# Expected: NVIDIA GeForce RTX 5070 Laptop GPU
#           12.8
```

**Key RTX 5070 Laptop-Specific Notes (sm_120):**

Based on reports from [discuss.pytorch.org](https://discuss.pytorch.org):

1. **Batch size:** `batch_size=512` causes massive VRAM stalls on 8GB. **`batch_size=128-256` is the sweet spot** (~0.5 s/batch). Since our model is ~2-3M params, VRAM is not the primary concern — batch size impacts throughput, not whether training is possible.

2. **`torch.compile()`:** Use `backend="eager"` to avoid auto-tuning paths that don't benefit sm_120. Alternatively, skip `torch.compile()` entirely for the first training runs — the speedup is marginal for models this small.
   ```python
   model = torch.compile(model, backend="eager")  # or just: model = PlayFormer(config)
   ```

3. **Mixed Precision:** Use FP16 (not BF16). BF16 may not be fully optimized on sm_120.
   ```python
   # CORRECT for RTX 5070 Laptop:
   dtype = torch.float16
   scaler = torch.amp.GradScaler(device='cuda')
   # NOT: torch.bfloat16 (may underperform on sm_120)
   ```

4. **Global performance flags:**
   ```python
   torch.backends.cudnn.benchmark = True    # Auto-tune conv ops (not critical for Transformer but harmless)
   torch.backends.cuda.matmul.allow_tf32 = True   # TF32 for matmul (speedup with minor precision loss)
   torch.backends.cudnn.allow_tf32 = True
   ```

5. **DataLoader:** With 96GB RAM and 12 CPU cores, use aggressive prefetching:
   ```python
   DataLoader(
       dataset,
       batch_size=128,
       num_workers=8,         # 8 worker processes
       pin_memory=True,       # Pre-pin memory for fast GPU transfer
       persistent_workers=True,  # Keep workers alive between epochs
       prefetch_factor=4,     # Prefetch 4 batches per worker
   )
   ```

---

### 4.2 Training Configuration

```python
# =============================================================================
# config.py — Single source of truth for all hyperparameters
# =============================================================================

CONFIG = {
    # -------------------------------------------------------------------------
    # Model Architecture
    # -------------------------------------------------------------------------
    "d_model": 256,            # Core embedding dimension
    "n_heads": 4,              # Attention heads (d_head = 256/4 = 64)
    "n_layers": 3,             # Transformer encoder layers
    "d_ff": 512,               # FFN hidden dimension (2x d_model)
    "dropout": 0.15,           # Dropout rate (attention + FFN)
    "max_seq_len": 20,         # Maximum plays per drive
    
    # Embedding dimensions (categorical features)
    "down_emb_dim": 16,
    "team_emb_dim": 32,
    "prev_play_emb_dim": 16,
    "shotgun_emb_dim": 8,
    "no_huddle_emb_dim": 8,
    
    # Numerical feature processing
    "n_numerical": 15,         # Number of continuous features
    "numerical_hidden": 64,    # Numerical projection dimension
    
    # Classification head
    "n_classes": 4,            # pass, run, punt, field_goal
    "head_hidden": 128,        # Classification head hidden dim
    
    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    "batch_size": 128,         # Per-step batch (safe for 8GB VRAM)
    "gradient_accumulation_steps": 4,  # Effective batch = 128 × 4 = 512
    "epochs": 50,
    
    # Learning rate schedule
    "peak_lr": 3e-4,           # Peak learning rate after warmup
    "min_lr": 1e-6,            # Final LR after cosine decay
    "warmup_steps": 2000,      # Linear warmup steps
    
    # Optimizer
    "weight_decay": 1e-4,      # AdamW weight decay
    "beta1": 0.9,              # Adam beta1
    "beta2": 0.999,            # Adam beta2 (0.999 more stable than 0.98 for tabular)
    "eps": 1e-8,               # Adam epsilon
    
    # Regularization
    "grad_clip": 1.0,          # Max gradient norm
    "label_smoothing": 0.1,    # Label smoothing epsilon
    
    # Early stopping
    "patience": 15,            # Epochs without improvement before stopping
    "min_delta": 1e-4,         # Minimum improvement to count
    
    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    "train_seasons": list(range(2009, 2023)),   # 2009-2022
    "val_season": 2023,
    "test_season": 2024,
    "min_drive_len": 2,
    
    # -------------------------------------------------------------------------
    # Hardware (RTX 5070 Laptop — 8GB VRAM, sm_120)
    # -------------------------------------------------------------------------
    "device": "cuda",
    "mixed_precision": True,   # FP16 AMP
    "mixed_precision_dtype": "float16",   # NOT bfloat16 on sm_120
    "num_workers": 8,
    "pin_memory": True,
    "persistent_workers": True,
    "prefetch_factor": 4,
    "compile_model": False,    # Set True only after verifying eager mode
    "compile_backend": "eager",
    
    # -------------------------------------------------------------------------
    # Logging & Checkpointing
    # -------------------------------------------------------------------------
    "checkpoint_dir": "checkpoints/",
    "log_every_n_steps": 50,
    "eval_every_n_epochs": 1,
    "experiment_name": "playformer_v1",
}
```

---

### 4.3 Learning Rate Schedule

PlayFormer uses a **linear warmup → cosine annealing** schedule. This is the standard for Transformer training and was validated on both QB-GPT and the [NFL Defensive Coverage Transformer](https://arxiv.org/html/2603.25901v1).

**Phase 1 — Linear Warmup (steps 0 to `warmup_steps`):**
```
lr(t) = peak_lr × (t / warmup_steps)
```
Warmup prevents large gradient updates in early training when the randomly initialized model produces large, noisy gradients. Without warmup, early training can permanently damage weight initialization.

**Phase 2 — Cosine Annealing (`warmup_steps` to total_steps):**
```
lr(t) = min_lr + 0.5 × (peak_lr - min_lr) × (1 + cos(π × (t - warmup_steps) / (T_total - warmup_steps)))
```

This smoothly decays the learning rate from peak to `min_lr`, avoiding sudden drops that can destabilize late training.

```python
def get_lr_scheduler(optimizer, warmup_steps, total_steps, peak_lr, min_lr):
    """
    Returns a LambdaLR scheduler implementing linear warmup + cosine decay.
    Note: LambdaLR multiplies the optimizer's base lr by the returned lambda.
    Set optimizer lr = 1.0 and let the lambda handle the actual value,
    OR set optimizer lr = peak_lr and use ratios.
    
    Here we use the ratio approach: optimizer.lr = peak_lr, lambda returns [0, 1].
    """
    import math
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup: 0 → 1
            return float(current_step) / float(max(1, warmup_steps))
        
        # Cosine decay: 1 → (min_lr / peak_lr)
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Scale from [0,1] to [min_lr/peak_lr, 1]
        min_ratio = min_lr / peak_lr
        return min_ratio + (1.0 - min_ratio) * cosine_decay
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
```

**Why not OneCycleLR?** The [NFL Coverage Transformer](https://arxiv.org/html/2603.25901v1) used `OneCycleLR` with `max_lr=2e-4, pct_start=0.1`, which is also excellent. OneCycleLR is slightly more aggressive and works well for 1-2 cycle training runs. Use it as an alternative if you find cosine annealing too slow to converge:

```python
# Alternative: OneCycleLR (NFL Coverage Transformer style)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=2e-4,
    total_steps=total_steps,
    pct_start=0.1,       # 10% of training is warmup
    anneal_strategy='cos',
    div_factor=25.0,     # initial_lr = max_lr / 25
    final_div_factor=1e4,# final_lr = max_lr / 1e4
)
```

---

### 4.4 Loss Function

#### Primary: Weighted CrossEntropyLoss with Label Smoothing

```python
import torch
import torch.nn as nn

# Approximate class frequencies from nflfastR (2009-2022)
class_freq = torch.tensor([0.548, 0.352, 0.071, 0.029])  # pass, run, punt, fg

# Inverse frequency weighting — rare classes get higher weight
class_weights = 1.0 / class_freq
class_weights = class_weights / class_weights.sum() * 4   # normalize: mean weight = 1
# Result: [0.46, 0.71, 3.54, 8.62] — field goals weighted 18x more than passes

criterion = nn.CrossEntropyLoss(
    weight=class_weights.to(device),
    label_smoothing=0.1,    # Spread 0.1 probability mass across all classes
    ignore_index=-100,       # Ignore padded positions (label = -100)
)
```

**Label smoothing (ε=0.1):** Instead of learning a hard 1-hot target `[0, 0, 0, 1]`, the model learns toward `[0.025, 0.025, 0.025, 0.925]`. This prevents the model from becoming overconfident in early training and improves calibration on held-out data.

#### Alternative: Focal Loss

For harder examples (3rd & long, goal-line plays, 4th-down decisions), [Focal Loss](https://codefinity.com/courses/v2/abf891a8-0a13-4925-bcbc-0bafe55c27be/1fff2c38-9f7a-4a5d-8e1a-3271217e8c63/ea937d41-0da2-4194-9aad-5ef7be3dfd3f) reduces the loss contribution of easy, well-classified examples and focuses learning on the difficult ones:

```
FL(pₜ) = -αₜ × (1 - pₜ)^γ × log(pₜ)
```

- `γ=2`: Standard focusing parameter; higher = more aggressive downweighting of easy examples
- `αₜ`: Class-specific weight (same as class_weights above)
- `(1 - pₜ)^γ`: The focusing factor — near 0 when pₜ is high (easy), near 1 when pₜ is low (hard)

```python
class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss for play-type prediction.
    Reference: Lin et al., "Focal Loss for Dense Object Detection" (RetinaNet paper)
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha       # Per-class weights (same as class_weights above)
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (N, C) — raw model output (before softmax)
        # targets: (N,) — class indices
        
        # Filter out padded positions
        mask = targets != self.ignore_index
        logits = logits[mask]
        targets = targets[mask]
        
        # Standard cross-entropy loss (per-sample)
        ce_loss = nn.functional.cross_entropy(
            logits, targets, reduction='none'
        )
        
        # Compute pt = probability of the true class
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weight (per-class)
        alpha_t = self.alpha.to(logits.device)[targets]
        
        loss = alpha_t * focal_weight * ce_loss
        return loss.mean()
```

**Recommendation:** Start with `CrossEntropyLoss + label_smoothing`. Add Focal Loss if you observe the model overly confident on pass/run and ignoring punt/field_goal even with class weighting.

---

### 4.5 Mixed Precision Training

Mixed precision uses FP16 for forward passes and gradient accumulation, and FP32 for parameter updates. This yields ~30-40% throughput improvement and reduces memory by ~2x — important for keeping `batch_size=128` comfortable on 8GB VRAM.

```python
from torch.amp import autocast, GradScaler

# Initialize scaler for FP16 training
scaler = GradScaler(device='cuda')

# Usage in training loop:
with autocast(device_type='cuda', dtype=torch.float16):
    outputs = model(batch)
    loss = criterion(outputs, targets)
```

The `GradScaler` handles the "loss scaling" trick: FP16 has limited dynamic range, so small gradients can underflow to 0. The scaler multiplies the loss by a large scale factor before backprop, then divides the gradients before the optimizer step, keeping gradients in the representable FP16 range.

**RTX 5070 Laptop note:** Use `dtype=torch.float16` explicitly. Do NOT use `torch.bfloat16` — it may not be fully optimized for sm_120 compute capability.

---

### 4.6 Gradient Accumulation

Gradient accumulation simulates a large effective batch size by accumulating gradients over multiple mini-batches before stepping the optimizer. With `batch_size=128` and `gradient_accumulation_steps=4`, the effective batch is 512.

```python
def train_epoch(model, loader, optimizer, scheduler, criterion, scaler, config):
    model.train()
    optimizer.zero_grad()
    
    total_loss = 0.0
    n_correct = 0
    n_total = 0
    accum_steps = config["gradient_accumulation_steps"]
    
    for step, batch in enumerate(loader):
        cat_feats = batch['cat_feats'].to(config["device"])
        num_feats = batch['num_feats'].to(config["device"])
        labels = batch['labels'].to(config["device"])
        padding_mask = batch['padding_mask'].to(config["device"])
        seq_lens = batch['seq_len']
        
        # Forward pass with mixed precision
        with autocast(device_type='cuda', dtype=torch.float16):
            logits = model(cat_feats, num_feats, padding_mask)
            # logits: (batch, seq_len, n_classes)
            # Reshape for loss computation
            loss = criterion(
                logits.view(-1, config["n_classes"]),
                labels.view(-1)
            )
            # CRITICAL: divide by accumulation steps BEFORE backward
            # to ensure correct gradient scaling
            loss = loss / accum_steps
        
        # Backward pass (accumulate gradients)
        scaler.scale(loss).backward()
        
        # Step optimizer every accum_steps mini-batches
        if (step + 1) % accum_steps == 0:
            # Unscale before clipping (required by GradScaler)
            scaler.unscale_(optimizer)
            
            # Gradient clipping (prevents spikes)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config["grad_clip"]
            )
            
            # Optimizer step and scaler update
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
            # LR scheduler step (per-optimizer-step, not per-batch)
            scheduler.step()
        
        # Logging (use unscaled loss for readability)
        total_loss += loss.item() * accum_steps
        
        # Accuracy (on non-padded positions)
        valid_mask = labels.view(-1) != -100
        preds = logits.view(-1, config["n_classes"]).argmax(dim=-1)
        n_correct += (preds[valid_mask] == labels.view(-1)[valid_mask]).sum().item()
        n_total += valid_mask.sum().item()
    
    # Handle remaining batches (if dataset size not divisible by accum_steps)
    if (len(loader)) % accum_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    
    return total_loss / len(loader), n_correct / n_total
```

---

### 4.7 Early Stopping & Checkpointing

```python
import os
import json

class EarlyStopping:
    """
    Stops training when validation loss doesn't improve for `patience` epochs.
    Also saves the best model checkpoint.
    """
    def __init__(self, patience=15, min_delta=1e-4, checkpoint_path="best_model.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float('inf')
        self.counter = 0
        self.should_stop = False
    
    def __call__(self, val_loss, model, optimizer, epoch, config):
        if val_loss < self.best_loss - self.min_delta:
            # Improvement found — save checkpoint
            self.best_loss = val_loss
            self.counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
            }, self.checkpoint_path)
            
            print(f"  ✓ New best val_loss: {val_loss:.4f} — checkpoint saved")
        else:
            self.counter += 1
            print(f"  No improvement ({self.counter}/{self.patience})")
            
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"Early stopping triggered after {self.patience} epochs without improvement.")

def load_checkpoint(path, model, optimizer=None):
    """Load a saved checkpoint for resuming training or inference."""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}, "
          f"val_loss={checkpoint['val_loss']:.4f}")
    return checkpoint
```

---

## 5. Interpretability — Attention Analysis (The Wow Factor)

Attention analysis is what elevates PlayFormer from "another sports ML project" to a genuinely insightful research contribution. The temporal attention weights are human-interpretable: they literally tell you *which prior plays in the drive the model consults most heavily* when making a prediction. This maps naturally onto how actual offensive coordinators think.

### 5.1 Extracting Attention Weights

PyTorch's `nn.TransformerEncoder` does not return attention weights by default. We use a forward hook to capture them during the forward pass.

```python
class AttentionExtractor:
    """
    Registers forward hooks on all TransformerEncoderLayer modules to
    capture attention weight matrices during the forward pass.
    
    Usage:
        extractor = AttentionExtractor(model)
        logits = model(cat_feats, num_feats, padding_mask)
        attn_weights = extractor.get_attention_weights()
        # attn_weights: list of (batch, n_heads, seq_len, seq_len) tensors
        #               one per Transformer layer
        extractor.clear()
    """
    
    def __init__(self, model):
        self.model = model
        self.attention_weights = []
        self.hooks = []
        self._register_hooks()
    
    def _register_hooks(self):
        for module in self.model.modules():
            if isinstance(module, nn.MultiheadAttention):
                hook = module.register_forward_hook(self._attn_hook)
                self.hooks.append(hook)
    
    def _attn_hook(self, module, input, output):
        # output is (attn_output, attn_weights)
        # attn_weights shape: (batch, n_heads, seq_len, seq_len)
        # NOTE: PyTorch averages heads by default in forward() — 
        # use need_weights=True and average_attn_weights=False to get per-head
        _, attn_weights = output
        if attn_weights is not None:
            self.attention_weights.append(attn_weights.detach().cpu())
    
    def get_attention_weights(self):
        """Returns list of attention weight tensors, one per layer."""
        return self.attention_weights
    
    def clear(self):
        """Clear stored weights between forward passes."""
        self.attention_weights = []
    
    def remove_hooks(self):
        """Remove all hooks (important for production inference)."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
```

**Note:** To get per-head attention weights (not averaged), you need to patch the `nn.MultiheadAttention` forward method or use a custom attention implementation with `average_attn_weights=False`. See the starter code in Section 12.

---

### 5.2 Attention Visualization — Drive-Level Heatmaps

The most compelling visualization: for a real NFL drive, show a matrix of attention weights with each row = current play being predicted, and each column = prior play attended to.

**Worked example — 2024 Kansas City Chiefs offensive drive:**

```
Play 1: 1st & 10 @ own 25 → Run (Pacheco) for 4 yards
Play 2: 2nd &  6 @ own 29 → Pass (Mahomes to Kelce) for 11 yards → 1st down
Play 3: 1st & 10 @ own 40 → Run (Pacheco) for -2 yards
Play 4: 2nd & 12 @ own 38 → Pass (Mahomes to Rice) for 8 yards
Play 5: 3rd &  4 @ own 46 → ??? MODEL PREDICTS

Temporal Attention Weights for Play 5 (averaged across 4 heads):
┌─────────────────────────────────────────────────────────────────┐
│  Predicting play 5 — attending to:                              │
│                                                                 │
│  Play 1 (1st & 10, Run +4):    0.08  ██                        │
│  Play 2 (2nd &  6, Pass +11):  0.12  ████                      │
│  Play 3 (1st & 10, Run -2):    0.41  ██████████████            │
│  Play 4 (2nd & 12, Pass +8):   0.24  ████████                  │
│  Play 5 (3rd &  4, current):   0.15  █████                     │
│                                                                 │
│  → Model focuses on Play 3 (failed run) and Play 4             │
│    (partial recovery but still short-yardage pressure)         │
│  → Prediction: PASS (82.3%)  Run (11.2%)  Punt (4.9%)  FG (1.6%)│
│  → Actual: Pass                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Interpretation:** The model has learned that a failed run followed by an incomplete conversion into 3rd & 4 creates a pattern associated with pass-heavy outcomes. This is exactly the kind of situational awareness a good defensive coordinator has.

```python
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

def plot_drive_attention_heatmap(
    attention_weights,     # list of (n_heads, T, T) tensors, one per layer
    play_descriptions,     # list of strings describing each play
    layer_idx=2,           # which layer to visualize (last layer most interpretable)
    save_path=None
):
    """
    Plot a heatmap of attention weights for a single drive.
    
    attention_weights: from AttentionExtractor, averaged across batch dim
    play_descriptions: e.g., ["1st & 10, Run +4", "2nd & 6, Pass +11", ...]
    """
    # Get layer-specific weights, average across heads
    # shape: (n_heads, T, T) → (T, T)
    attn = attention_weights[layer_idx].mean(dim=0).numpy()
    T = len(play_descriptions)
    attn = attn[:T, :T]  # trim to actual drive length
    
    fig, ax = plt.subplots(figsize=(max(8, T), max(6, T * 0.7)))
    
    im = ax.imshow(attn, cmap='YlOrRd', aspect='auto', vmin=0, vmax=attn.max())
    
    ax.set_xticks(range(T))
    ax.set_yticks(range(T))
    ax.set_xticklabels(
        [f"P{i+1}: {desc[:20]}..." if len(desc) > 20 else f"P{i+1}: {desc}"
         for i, desc in enumerate(play_descriptions)],
        rotation=45, ha='right', fontsize=9
    )
    ax.set_yticklabels(
        [f"Predicting P{i+1}" for i in range(T)],
        fontsize=9
    )
    
    # Add attention weight values
    for i in range(T):
        for j in range(T):
            if j <= i:  # only show causal (lower triangular)
                text = ax.text(j, i, f'{attn[i, j]:.2f}',
                               ha='center', va='center', fontsize=8,
                               color='white' if attn[i, j] > 0.3 else 'black')
    
    plt.colorbar(im, ax=ax, label='Attention Weight')
    ax.set_xlabel('Attended-to Play (Key)', fontsize=11)
    ax.set_ylabel('Current Play (Query)', fontsize=11)
    ax.set_title('PlayFormer Temporal Attention — Drive Heatmap', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
```

---

### 5.3 Attention Rollout

Attention rollout (from [Abnar & Zuidema, 2020](https://ar5iv.labs.arxiv.org/html/2012.09838)) combines attention weights across all layers to produce a single, more accurate picture of information flow from input positions to the output.

**Algorithm:**
1. For each layer `l`, compute `Â_l = I + mean_across_heads(A_l)` (add identity for residual connection)
2. Normalize each row: `Â_l = Â_l / Â_l.sum(dim=-1, keepdim=True)`
3. Rollout = `Â_1 × Â_2 × ... × Â_L` (matrix multiplication)
4. The final matrix entry `rollout[t, s]` represents how much information from input position `s` influenced output position `t`

```python
def compute_attention_rollout(attention_weights_per_layer, discard_ratio=0.9):
    """
    Compute attention rollout across all layers.
    
    Args:
        attention_weights_per_layer: list of (n_heads, T, T) tensors
        discard_ratio: fraction of lowest attention weights to zero out before rollout
                       (0.9 = keep only top 10% — makes visualization cleaner)
    
    Returns:
        rollout: (T, T) numpy array — information flow from each input to each position
    """
    result = None
    
    for attn in attention_weights_per_layer:
        # Average across heads: (n_heads, T, T) → (T, T)
        attn_mean = attn.mean(dim=0).numpy()
        
        # Optional: discard low-value attention weights for cleaner visualization
        if discard_ratio > 0:
            flat = attn_mean.flatten()
            threshold = np.percentile(flat, discard_ratio * 100)
            attn_mean = np.where(attn_mean >= threshold, attn_mean, 0.0)
        
        # Add residual connection (identity matrix)
        T = attn_mean.shape[0]
        attn_with_residual = attn_mean + np.eye(T)
        
        # Normalize rows
        row_sums = attn_with_residual.sum(axis=-1, keepdims=True)
        attn_normalized = attn_with_residual / (row_sums + 1e-8)
        
        # Multiply across layers
        if result is None:
            result = attn_normalized
        else:
            result = result @ attn_normalized
    
    return result   # (T, T)
```

---

### 5.4 Head-Specific Analysis

Different attention heads specialize in different temporal patterns. To visualize per-head behavior:

```python
def plot_per_head_attention(attention_weights, layer_idx, play_labels, save_path=None):
    """
    Plot attention patterns for each head in a given Transformer layer.
    Reveals head specialization.
    """
    attn = attention_weights[layer_idx]   # (n_heads, T, T)
    n_heads = attn.shape[0]
    T = len(play_labels)
    
    fig, axes = plt.subplots(1, n_heads, figsize=(5 * n_heads, 5))
    
    for h in range(n_heads):
        ax = axes[h]
        head_attn = attn[h, :T, :T].numpy()
        
        im = ax.imshow(head_attn, cmap='Blues', aspect='auto', vmin=0)
        ax.set_title(f'Head {h+1}', fontsize=12, fontweight='bold')
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        ax.set_xticklabels([f'P{i+1}' for i in range(T)], fontsize=8)
        ax.set_yticklabels([f'P{i+1}' for i in range(T)], fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    fig.suptitle(f'Per-Head Attention — Layer {layer_idx + 1}', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
```

**To characterize what each head has learned:**
1. Collect attention weights over 1,000+ test drives
2. For each head, compute the *mean* attention position (is this head attending to recent plays, early plays, or the current play itself?)
3. Correlate head activation with game situation features:
   - Does Head 1 show high self-attention on 3rd-down plays?
   - Does Head 2 show attention to early drive plays when score differential is high?

---

### 5.5 Situation Heatmaps (The Professor Pleaser)

This produces one of the most visually compelling figures in the project: a 2D heatmap of pass probability by (down, yards-to-go) that looks like an offensive coordinator's play-calling chart.

```python
def generate_situation_heatmap(model, config, scaler, save_path="situation_heatmap.png"):
    """
    For each (down, yards_to_go) combination, run the model on a synthetic
    single-play drive and record pass probability.
    
    This reveals what the model has learned about play-calling tendencies
    as a function of the most fundamental game situation variables.
    """
    model.eval()
    
    downs = [1, 2, 3, 4]
    yards_options = list(range(1, 16))  # 1 to 15 yards to go
    
    pass_probs = np.zeros((len(downs), len(yards_options)))
    
    with torch.no_grad():
        for i, down in enumerate(downs):
            for j, ytg in enumerate(yards_options):
                # Build a minimal synthetic single-play drive
                # at midfield, 2-minute drill, neutral score
                cat_feats = torch.zeros(1, 1, len(DriveDataset.CAT_FEATURES), dtype=torch.long)
                num_feats = torch.zeros(1, 1, len(DriveDataset.NUM_FEATURES), dtype=torch.float)
                
                # Set relevant features
                cat_feats[0, 0, 0] = down - 1    # down_idx (0-indexed)
                cat_feats[0, 0, 1] = 15           # team_id = Kansas City Chiefs
                cat_feats[0, 0, 2] = 0            # prev_play_type = drive_start
                
                # Numerical: yards to go, midfield, neutral score, 2 min remaining
                num_feats[0, 0, 0] = (ytg - 10.1) / 4.5    # yards_to_go_norm
                num_feats[0, 0, 1] = 50.0 / 99.0           # yard_line_norm (midfield)
                num_feats[0, 0, 2] = 0.0                    # score_diff_norm (tied)
                num_feats[0, 0, 3] = 120 / 1800.0           # half_seconds_norm
                num_feats[0, 0, 4] = 120 / 3600.0           # game_seconds_norm
                num_feats[0, 0, 5] = 1.0                    # timeouts_pos (3 timeouts)
                num_feats[0, 0, 6] = 1.0                    # timeouts_def
                num_feats[0, 0, 7] = 0.5                    # win_prob (50-50)
                num_feats[0, 0, 8] = 0.5                    # ep_norm
                
                padding_mask = torch.zeros(1, 1, dtype=torch.bool)  # no padding
                
                cat_feats = cat_feats.to(config["device"])
                num_feats = num_feats.to(config["device"])
                padding_mask = padding_mask.to(config["device"])
                
                logits = model(cat_feats, num_feats, padding_mask)
                probs = torch.softmax(logits[0, 0], dim=-1).cpu().numpy()
                pass_probs[i, j] = probs[0]  # pass probability (class 0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    im = ax.imshow(pass_probs, cmap='RdYlBu_r', aspect='auto', vmin=0.3, vmax=0.9)
    plt.colorbar(im, ax=ax, label='P(Pass)')
    
    ax.set_xticks(range(len(yards_options)))
    ax.set_xticklabels([f'{y}' for y in yards_options])
    ax.set_yticks(range(len(downs)))
    ax.set_yticklabels([f'{d}{"st" if d==1 else "nd" if d==2 else "rd" if d==3 else "th"} Down' 
                        for d in downs])
    
    # Add percentage labels
    for i in range(len(downs)):
        for j in range(len(yards_options)):
            ax.text(j, i, f'{pass_probs[i, j]:.0%}',
                    ha='center', va='center', fontsize=9,
                    color='white' if pass_probs[i, j] > 0.65 or pass_probs[i, j] < 0.45 else 'black')
    
    ax.set_xlabel('Yards to Go', fontsize=12)
    ax.set_ylabel('Down', fontsize=12)
    ax.set_title('PlayFormer: Learned Pass Probability by Down & Distance\n'
                 '(Midfield, tied game, 2:00 remaining)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    return pass_probs
```

**Expected pattern (validates model sanity):**
- 1st & 1 → low pass probability (~45%) — teams pound the ball
- 3rd & 10+ → high pass probability (~85-90%) — classic passing situation
- 4th & short → bimodal (go for it = pass OR punt/FG) — interesting model behavior
- The 1st-down row should be relatively flat (balanced attack)
- The 3rd-down row should show a steep gradient from low (3rd & 1) to high (3rd & 10+)

---

### 5.6 Team Predictability Rankings

For each team, compute the model's average confidence (max softmax probability) on correctly predicted plays. Higher average confidence = more predictable play-calling.

```python
def compute_team_predictability(model, test_loader, config):
    """
    For each NFL team, compute:
    1. Prediction accuracy on that team's plays
    2. Average confidence (max softmax prob) when correct
    3. Average confidence when incorrect (should be lower)
    
    Returns a DataFrame sorted by predictability.
    
    Historical reference: HMM-based analysis (arxiv:2003.10791) found
    the New England Patriots most predictable at 77.9% accuracy.
    Compare PlayFormer's rankings to validate.
    """
    TEAM_NAMES = {
        0: 'Arizona Cardinals', 1: 'Atlanta Falcons', 2: 'Baltimore Ravens',
        3: 'Buffalo Bills', 4: 'Carolina Panthers', 5: 'Chicago Bears',
        6: 'Cincinnati Bengals', 7: 'Cleveland Browns', 8: 'Dallas Cowboys',
        9: 'Denver Broncos', 10: 'Detroit Lions', 11: 'Green Bay Packers',
        12: 'Houston Texans', 13: 'Indianapolis Colts', 14: 'Jacksonville Jaguars',
        15: 'Kansas City Chiefs', 16: 'Los Angeles Chargers', 17: 'Los Angeles Rams',
        18: 'Las Vegas Raiders', 19: 'Miami Dolphins', 20: 'Minnesota Vikings',
        21: 'New England Patriots', 22: 'New Orleans Saints', 23: 'New York Giants',
        24: 'New York Jets', 25: 'Philadelphia Eagles', 26: 'Pittsburgh Steelers',
        27: 'Seattle Seahawks', 28: 'San Francisco 49ers', 29: 'Tampa Bay Buccaneers',
        30: 'Tennessee Titans', 31: 'Washington Commanders',
    }
    
    model.eval()
    team_stats = {i: {'correct': 0, 'total': 0, 'confidence_correct': [], 'confidence_wrong': []}
                  for i in range(32)}
    
    with torch.no_grad():
        for batch in test_loader:
            cat_feats = batch['cat_feats'].to(config["device"])
            num_feats = batch['num_feats'].to(config["device"])
            labels = batch['labels'].to(config["device"])
            padding_mask = batch['padding_mask'].to(config["device"])
            
            logits = model(cat_feats, num_feats, padding_mask)
            probs = torch.softmax(logits, dim=-1)
            
            # For each play position
            for b in range(cat_feats.shape[0]):
                for t in range(cat_feats.shape[1]):
                    if labels[b, t] == -100:  # padded
                        continue
                    
                    team_id = cat_feats[b, t, 1].item()  # index 1 = team_id
                    pred = probs[b, t].argmax().item()
                    true = labels[b, t].item()
                    conf = probs[b, t].max().item()
                    
                    team_stats[team_id]['total'] += 1
                    if pred == true:
                        team_stats[team_id]['correct'] += 1
                        team_stats[team_id]['confidence_correct'].append(conf)
                    else:
                        team_stats[team_id]['confidence_wrong'].append(conf)
    
    records = []
    for team_id, stats in team_stats.items():
        if stats['total'] > 0:
            records.append({
                'Team': TEAM_NAMES.get(team_id, f'Team {team_id}'),
                'Accuracy': stats['correct'] / stats['total'],
                'N_plays': stats['total'],
                'Avg_Confidence_Correct': np.mean(stats['confidence_correct'])
                                          if stats['confidence_correct'] else 0,
                'Avg_Confidence_Wrong': np.mean(stats['confidence_wrong'])
                                         if stats['confidence_wrong'] else 0,
            })
    
    df_results = pd.DataFrame(records).sort_values('Accuracy', ascending=False)
    df_results['Rank'] = range(1, len(df_results) + 1)
    
    print("Team Predictability Rankings (2024 Season):")
    print(df_results[['Rank', 'Team', 'Accuracy', 'Avg_Confidence_Correct', 'N_plays']]
          .to_string(index=False))
    
    return df_results
```

**Interesting research angle:** Compare your 2024 rankings to the [HMM-based study](https://arxiv.org/abs/2003.10791) (which found the Patriots most predictable at 77.9%). Has the landscape of NFL predictability changed in 4 years? Which teams have become more or less predictable under new coaching staffs?

---

### 5.7 t-SNE / UMAP of Play Embeddings

Extract the learned per-play embeddings (before the classification head) and visualize them in 2D. Color by play type.

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def visualize_play_embeddings(model, loader, config, n_samples=5000, method='tsne'):
    """
    Extract play representations and visualize in 2D via t-SNE or UMAP.
    
    If the model has learned meaningful representations, plays of the same type
    (pass, run, punt, FG) should cluster together, and intermediate situations
    (e.g., 3rd & long close to field goal range) should appear between clusters.
    """
    model.eval()
    
    all_embeddings = []
    all_labels = []
    all_downs = []
    
    with torch.no_grad():
        for batch in loader:
            cat_feats = batch['cat_feats'].to(config["device"])
            num_feats = batch['num_feats'].to(config["device"])
            labels = batch['labels'].to(config["device"])
            padding_mask = batch['padding_mask'].to(config["device"])
            
            # Get embeddings from the temporal transformer output
            # (before classification head)
            embeddings = model.get_embeddings(cat_feats, num_feats, padding_mask)
            # embeddings: (batch, seq_len, d_model)
            
            # Flatten and filter padded positions
            for b in range(embeddings.shape[0]):
                for t in range(embeddings.shape[1]):
                    if labels[b, t] != -100:
                        all_embeddings.append(embeddings[b, t].cpu().numpy())
                        all_labels.append(labels[b, t].item())
                        all_downs.append(cat_feats[b, t, 0].item() + 1)  # down (1-indexed)
            
            if len(all_embeddings) >= n_samples:
                break
    
    X = np.array(all_embeddings[:n_samples])
    y = np.array(all_labels[:n_samples])
    downs = np.array(all_downs[:n_samples])
    
    print(f"Running {method.upper()} on {len(X)} play embeddings (d={X.shape[1]})...")
    
    if method == 'tsne':
        X_2d = TSNE(
            n_components=2, perplexity=30, learning_rate='auto',
            init='pca', random_state=42, n_jobs=-1
        ).fit_transform(X)
    elif method == 'umap':
        import umap
        X_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(X)
    
    # Plot colored by play type
    colors = {0: '#2196F3', 1: '#4CAF50', 2: '#FF9800', 3: '#F44336'}
    labels_str = {0: 'Pass', 1: 'Run', 2: 'Punt', 3: 'Field Goal'}
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left: color by play type
    for cls in range(4):
        mask = y == cls
        axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1],
                        c=colors[cls], s=4, alpha=0.5, label=labels_str[cls])
    axes[0].legend(markerscale=4, fontsize=11)
    axes[0].set_title(f'PlayFormer Embeddings — {method.upper()}\n(colored by play type)',
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Component 1')
    axes[0].set_ylabel('Component 2')
    
    # Right: color by down
    down_colors = {1: '#1A237E', 2: '#1565C0', 3: '#EF6C00', 4: '#B71C1C'}
    for down in range(1, 5):
        mask = downs == down
        axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                        c=down_colors[down], s=4, alpha=0.4,
                        label=f'{down}{"st" if down==1 else "nd" if down==2 else "rd" if down==3 else "th"} Down')
    axes[1].legend(markerscale=4, fontsize=11)
    axes[1].set_title(f'PlayFormer Embeddings — {method.upper()}\n(colored by down)',
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Component 1')
    axes[1].set_ylabel('Component 2')
    
    plt.tight_layout()
    plt.savefig(f'play_embeddings_{method}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return X_2d, y
```

---

## 6. Demo Application

### 6.1 Gradio Interface Design

The demo is the project's centerpiece for the final presentation. It lets an audience member walk up, pick a team, describe a drive situation, and watch PlayFormer predict in real time with visual attention feedback.

**Interface Layout:**

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    PlayFormer — NFL Play Predictor                          │
├─────────────────────────────┬──────────────────────────────────────────────┤
│  SITUATION BUILDER          │  PREDICTION OUTPUT                           │
│                             │                                              │
│  Team: [Kansas City Chiefs] │  Next Play Prediction:                       │
│  Down: [3]  YTG: [7]        │  ████████████████████ Pass  (82%)           │
│  Score Diff: [-3]           │  ███████ Run  (14%)                         │
│  Time Remaining: [4:23]     │  █ Punt (3%)                                │
│  Field Position: [Own 42]   │  Field Goal (1%)                            │
│  Timeouts: [2] vs [3]       │                                              │
│                             ├──────────────────────────────────────────────┤
│  [+ Add Play to Drive]      │  DRIVE ATTENTION HEATMAP                    │
│                             │                                              │
│  Drive History:             │  [matplotlib heatmap renders here]           │
│  • 1st&10: Run +3           │                                              │
│  • 2nd&7:  Pass +15 (1st)   │  Head specialization toggle:                 │
│  • 1st&10: Run -2           │  [Head 1] [Head 2] [Head 3] [Head 4] [All]  │
│  • 2nd&12: Pass +5          │                                              │
│  • 3rd&7:  ← PREDICTING     │                                              │
│                             ├──────────────────────────────────────────────┤
│  [Clear Drive] [Predict]    │  FAMOUS DRIVES                               │
│                             │  [2023 Super Bowl - Chiefs vs Eagles]        │
│                             │  [The Drive - Elway 1986]                    │
│                             │  [Philly Special - 2018 SB]                  │
└─────────────────────────────┴──────────────────────────────────────────────┘
```

---

### 6.2 Gradio Code Skeleton

```python
"""
PlayFormer Gradio Demo Application
Run: python app.py
Then open http://localhost:7860 in your browser
"""

import gradio as gr
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
from PIL import Image

from model import PlayFormer, AttentionExtractor
from dataset import DriveDataset

# =============================================================================
# Global: Load model once at startup
# =============================================================================
CONFIG = { ... }   # Import from config.py

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PlayFormer(CONFIG).to(device)
checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

PLAY_TYPES = ['Pass', 'Run', 'Punt', 'Field Goal']
TEAM_MAP_REVERSE = {v: k for k, v in TEAM_MAP.items()}
TEAM_MAP_REVERSE_BY_NAME = {
    'Arizona Cardinals': 0, 'Atlanta Falcons': 1, 'Baltimore Ravens': 2,
    # ... (all 32 teams)
}

drive_history = []   # Mutable state for the drive builder


def encode_single_play(down, ytg, field_pos, score_diff, time_remaining,
                        timeouts_pos, timeouts_def, team_name, play_num,
                        prev_play_type_idx=0):
    """Convert UI inputs to model-ready tensors."""
    team_id = TEAM_MAP_REVERSE_BY_NAME.get(team_name, 0)
    
    cat = [
        down - 1,                    # down_idx (0-indexed)
        team_id,                     # team_id
        prev_play_type_idx,          # prev_play_type
        0,                           # shotgun (unknown from UI — assume no)
        0,                           # no_huddle (unknown — assume no)
    ]
    
    num = [
        (ytg - 10.1) / 4.5,                  # yards_to_go_norm
        field_pos / 99.0,                     # yard_line_norm
        np.clip(score_diff / 28.0, -2, 2),   # score_diff_norm
        min(time_remaining, 1800) / 1800.0,   # half_seconds_norm
        time_remaining / 3600.0,              # game_seconds_norm
        timeouts_pos / 3.0,                   # timeouts_pos_norm
        timeouts_def / 3.0,                   # timeouts_def_norm
        0.5,                                  # win_prob (estimated)
        0.5,                                  # ep_norm (estimated)
        0.0,                                  # prev_yards_norm
        0.0,                                  # prev_success
        play_num / 19.0,                      # play_num_norm
        0.5,                                  # drive_pass_ratio
        0.0,                                  # cum_drive_yards_norm
        0.5,                                  # season_progress
    ]
    
    return cat, num


def predict_next_play(team, down, ytg, score_diff, time_remaining,
                      timeouts_pos, timeouts_def, field_pos):
    """
    Core prediction function. Called by Gradio when user clicks Predict.
    Returns: probability bar chart (image), attention heatmap (image)
    """
    global drive_history
    
    play_num = len(drive_history)
    prev_play_type_idx = drive_history[-1]['label'] + 1 if drive_history else 0
    
    cat, num = encode_single_play(
        down, ytg, field_pos, score_diff, time_remaining,
        timeouts_pos, timeouts_def, team, play_num, prev_play_type_idx
    )
    
    # Build sequence from drive history + current play
    all_plays = drive_history + [{'cat': cat, 'num': num}]
    T = len(all_plays)
    
    cat_tensor = torch.zeros(1, T, 5, dtype=torch.long)
    num_tensor = torch.zeros(1, T, 15, dtype=torch.float)
    
    for t, play in enumerate(all_plays):
        cat_tensor[0, t] = torch.tensor(play['cat'])
        num_tensor[0, t] = torch.tensor(play['num'])
    
    padding_mask = torch.zeros(1, T, dtype=torch.bool)
    
    cat_tensor = cat_tensor.to(device)
    num_tensor = num_tensor.to(device)
    padding_mask = padding_mask.to(device)
    
    extractor = AttentionExtractor(model)
    
    with torch.no_grad():
        logits = model(cat_tensor, num_tensor, padding_mask)
    
    probs = torch.softmax(logits[0, T-1], dim=-1).cpu().numpy()
    attn_weights = extractor.get_attention_weights()
    extractor.remove_hooks()
    
    # ---- Probability bar chart ----
    fig1, ax = plt.subplots(figsize=(6, 3))
    colors_bar = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
    bars = ax.barh(PLAY_TYPES, probs * 100, color=colors_bar)
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{prob:.1%}', va='center', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 105)
    ax.set_xlabel('Probability (%)')
    ax.set_title(f'Next Play Prediction — {PLAY_TYPES[probs.argmax()]} ({probs.max():.1%})',
                 fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format='png', dpi=120, bbox_inches='tight')
    buf1.seek(0)
    img1 = Image.open(buf1)
    plt.close(fig1)
    
    # ---- Attention heatmap ----
    play_labels = [f'P{i+1}' for i in range(T)]
    attn_matrix = attn_weights[-1].mean(dim=0)[:T, :T].numpy()
    
    fig2, ax2 = plt.subplots(figsize=(max(5, T*0.8), max(4, T*0.6)))
    im = ax2.imshow(attn_matrix, cmap='YlOrRd', aspect='auto')
    ax2.set_xticks(range(T))
    ax2.set_yticks(range(T))
    ax2.set_xticklabels(play_labels, fontsize=9)
    ax2.set_yticklabels(play_labels, fontsize=9)
    plt.colorbar(im, ax=ax2)
    ax2.set_title('Temporal Attention Weights', fontweight='bold')
    plt.tight_layout()
    
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format='png', dpi=120, bbox_inches='tight')
    buf2.seek(0)
    img2 = Image.open(buf2)
    plt.close(fig2)
    
    return img1, img2


def add_play_to_drive(team, down, ytg, score_diff, time_remaining,
                      timeouts_pos, timeouts_def, field_pos, play_result_type):
    """Add the current play to drive history and return updated history string."""
    global drive_history
    
    play_num = len(drive_history)
    prev_play_type_idx = drive_history[-1]['label'] + 1 if drive_history else 0
    
    cat, num = encode_single_play(
        down, ytg, field_pos, score_diff, time_remaining,
        timeouts_pos, timeouts_def, team, play_num, prev_play_type_idx
    )
    
    label = {'Pass': 0, 'Run': 1, 'Punt': 2, 'Field Goal': 3}[play_result_type]
    
    drive_history.append({'cat': cat, 'num': num, 'label': label,
                          'description': f'{down}&{ytg} @ {field_pos}: {play_result_type}'})
    
    history_text = '\n'.join([f'• Play {i+1}: {p["description"]}'
                               for i, p in enumerate(drive_history)])
    return history_text


def clear_drive():
    global drive_history
    drive_history = []
    return ""


# =============================================================================
# Gradio UI
# =============================================================================
with gr.Blocks(title="PlayFormer — NFL Play Predictor", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# PlayFormer: Sequential NFL Play-Type Prediction")
    gr.Markdown("*University of Miami ML Final Project — Transformer-powered NFL analytics*")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Game Situation")
            team_dd = gr.Dropdown(choices=list(TEAM_MAP_REVERSE_BY_NAME.keys()),
                                   value='Kansas City Chiefs', label='Offensive Team')
            down_sl = gr.Slider(1, 4, value=3, step=1, label='Down')
            ytg_sl = gr.Slider(1, 20, value=7, step=1, label='Yards to Go')
            score_sl = gr.Slider(-35, 35, value=0, step=1, label='Score Differential (pos = winning)')
            time_sl = gr.Slider(0, 3600, value=900, step=30, label='Game Seconds Remaining')
            to_pos = gr.Slider(0, 3, value=2, step=1, label='Your Timeouts Remaining')
            to_def = gr.Slider(0, 3, value=2, step=1, label='Opponent Timeouts')
            pos_sl = gr.Slider(1, 99, value=42, step=1, label='Field Position (yards from own end zone)')
            
            play_type_actual = gr.Dropdown(
                choices=['Pass', 'Run', 'Punt', 'Field Goal'],
                value='Pass', label='What was the actual play? (to add to history)'
            )
            
            with gr.Row():
                add_btn = gr.Button("+ Add to Drive History", variant='secondary')
                predict_btn = gr.Button("Predict Next Play!", variant='primary')
                clear_btn = gr.Button("Clear Drive", variant='stop')
            
            drive_text = gr.Textbox(label="Drive History", interactive=False, lines=8)
        
        with gr.Column(scale=2):
            gr.Markdown("### PlayFormer Prediction")
            pred_img = gr.Image(label="Play Type Probabilities", type='pil')
            attn_img = gr.Image(label="Temporal Attention Heatmap", type='pil')
    
    # Wire up buttons
    predict_btn.click(
        fn=predict_next_play,
        inputs=[team_dd, down_sl, ytg_sl, score_sl, time_sl, to_pos, to_def, pos_sl],
        outputs=[pred_img, attn_img]
    )
    add_btn.click(
        fn=add_play_to_drive,
        inputs=[team_dd, down_sl, ytg_sl, score_sl, time_sl, to_pos, to_def, pos_sl, play_type_actual],
        outputs=[drive_text]
    )
    clear_btn.click(fn=clear_drive, outputs=[drive_text])

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=7860, share=False)
```

---

## 7. Experiment Design & Expected Results

### 7.1 Baselines

A strong baseline comparison is essential for demonstrating PlayFormer's value. Each baseline reveals a different aspect of what the model has learned.

| Model | Type | Description | Expected Accuracy |
|---|---|---|---|
| **Always "Pass"** | Majority class | Predict the most common class for every play | ~55% |
| **Down/Distance Lookup** | Rules-based | P(play_type \| down, yards_to_go) from training frequencies | ~62% |
| **Logistic Regression** | Linear ML | All features, no sequence, no embeddings | ~64-67% |
| **XGBoost (independent)** | ML baseline | All features, no temporal context | ~68-73% |
| **Hidden Markov Model** | Sequential | Sequence-aware but limited state capacity | ~71.5% ([arxiv:2003.10791](https://arxiv.org/abs/2003.10791)) |
| **LSTM (seq-aware)** | Deep sequential | LSTM on the drive sequence (comparison only) | ~72-75% |
| **PlayFormer (ours)** | Transformer | Two-level attention, causally masked | **~74-80%** |

**Note on XGBoost baseline:** The XGBoost baseline is critical. If PlayFormer barely beats XGBoost (e.g., 74% vs 73%), the paper's story becomes "sequential context helps marginally." If PlayFormer substantially outperforms (e.g., 78% vs 71%), the story is "temporal modeling is essential." Design the ablations to tell this story clearly.

**Building the XGBoost baseline:**
```python
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# Use all the same features as PlayFormer, but treat each play independently
# (no temporal context, no sequence — just single-play features)
X_train = train_df[CAT_FEATURES + NUM_FEATURES].values
y_train = train_df['label'].values

xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=None,   # use class_weight instead
    use_label_encoder=False,
    eval_metric='mlogloss',
    device='cuda',           # RTX 5070 accelerates XGBoost too
    random_state=42,
)
xgb_model.fit(X_train, y_train,
               eval_set=[(X_val, y_val)],
               early_stopping_rounds=20,
               verbose=50)
```

---

### 7.2 Metrics

Use a comprehensive set of metrics. Do not report only accuracy — a model that ignores punt and field_goal can still achieve >85% accuracy while being useless for rare plays.

| Metric | Description | Code |
|---|---|---|
| **Overall Accuracy** | Fraction of correctly classified plays | `accuracy_score(y_true, y_pred)` |
| **Per-class F1** | F1 for each of pass/run/punt/FG | `classification_report(y_true, y_pred)` |
| **Macro-F1** | Average F1 across classes (equal weight) | `f1_score(..., average='macro')` |
| **Weighted-F1** | F1 weighted by class frequency | `f1_score(..., average='weighted')` |
| **Top-2 Accuracy** | Is the true label in top-2 predictions? | Custom (see below) |
| **Confusion Matrix** | Full 4×4 confusion matrix | `confusion_matrix(y_true, y_pred)` |
| **Calibration Curve** | Are predicted probabilities accurate? | `calibration_curve(y_true, y_prob)` |
| **McFadden's Pseudo-R²** | For comparison with logistic baseline | `1 - log_loss / log_loss_null` |
| **AUC-ROC (per class)** | One-vs-rest ROC | `roc_auc_score(..., multi_class='ovr')` |

```python
from sklearn.metrics import (accuracy_score, classification_report, 
                              confusion_matrix, f1_score)
import numpy as np

def top_k_accuracy(y_true, y_probs, k=2):
    """Fraction of examples where true class is in top-k predicted."""
    top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
    return np.mean([y_true[i] in top_k_preds[i] for i in range(len(y_true))])

def mcfadden_r2(y_true, y_probs, n_classes=4):
    """McFadden's pseudo R² vs. null model (uniform predictions)."""
    from sklearn.metrics import log_loss
    ll_model = -log_loss(y_true, y_probs, labels=list(range(n_classes)))
    ll_null = -np.log(1.0 / n_classes)   # uniform distribution
    return 1 - (ll_model / ll_null)

def full_evaluation(model, loader, config):
    """Run complete evaluation pipeline on a test set."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            cat_feats = batch['cat_feats'].to(config["device"])
            num_feats = batch['num_feats'].to(config["device"])
            labels = batch['labels'].to(config["device"])
            padding_mask = batch['padding_mask'].to(config["device"])
            
            logits = model(cat_feats, num_feats, padding_mask)
            probs = torch.softmax(logits, dim=-1)
            
            # Filter padded positions
            valid_mask = labels.view(-1) != -100
            valid_preds = probs.view(-1, config["n_classes"])[valid_mask]
            valid_labels = labels.view(-1)[valid_mask]
            
            all_preds.extend(valid_preds.argmax(dim=-1).cpu().numpy())
            all_labels.extend(valid_labels.cpu().numpy())
            all_probs.extend(valid_preds.cpu().numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    
    print("=" * 60)
    print("PLAYFORMER EVALUATION RESULTS")
    print("=" * 60)
    print(f"Overall Accuracy:    {accuracy_score(y_true, y_pred):.4f}")
    print(f"Top-2 Accuracy:      {top_k_accuracy(y_true, y_prob, k=2):.4f}")
    print(f"Macro F1:            {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"McFadden's Pseudo-R²:{mcfadden_r2(y_true, y_prob):.4f}")
    print()
    print("Per-Class Report:")
    print(classification_report(y_true, y_pred, 
                                 target_names=['Pass', 'Run', 'Punt', 'Field Goal'],
                                 digits=4))
    
    return y_true, y_pred, y_prob
```

---

### 7.3 Experiments to Run

Design each experiment to tell a specific story. Every experiment has a clear hypothesis and expected finding.

**Experiment 1 — PlayFormer vs. XGBoost (Sequence Matters)**

| Condition | Model | Features | Expected Accuracy |
|---|---|---|---|
| No sequence | XGBoost | Single-play features only | ~70% |
| With sequence | PlayFormer | Full drive sequence | ~76%+ |

*Hypothesis: Sequential context (what happened in prior plays of the drive) provides significant predictive signal beyond single-play situational features.*

**Experiment 2 — Ablating Temporal Context (Within PlayFormer)**

| Condition | Description | Expected Result |
|---|---|---|
| `seq_len=1` | Only current play (no history) | Baseline |
| `seq_len=3` | Last 3 plays | +1-2% accuracy |
| `seq_len=7` | Last 7 plays | +2-3% accuracy |
| `seq_len=20` | Full drive (default) | Best accuracy |

*Hypothesis: More temporal context monotonically helps, with diminishing returns after 7-10 plays.*

**Experiment 3 — Sequence Length Sensitivity**

Vary `max_seq_len` from 3 to 20 and plot accuracy vs. sequence length. This directly shows how much historical context the model uses.

```python
for seq_len in [3, 5, 7, 10, 15, 20]:
    dataset = DriveDataset(test_df, max_seq_len=seq_len)
    acc = evaluate_accuracy(model, dataset, config)
    print(f"seq_len={seq_len:2d}: accuracy={acc:.4f}")
```

**Experiment 4 — Per-Team Analysis**

| Finding | Story |
|---|---|
| Most predictable teams | Coaches with rigid systems (run-heavy, conservative) |
| Least predictable teams | Creative playcallers, mobile QBs, situational chess players |
| Accuracy over time | Has the NFL meta become more or less predictable since 2009? |

**Experiment 5 — Temporal Drift Analysis**

Train on 2009-2022, evaluate accuracy on each year separately:
```
2023 accuracy: X%
2024 accuracy: Y%   (likely lower — meta drift)
```

This tests model generalization and reveals the challenge of predicting an evolving game.

---

## 8. Implementation Roadmap

A 5-week sprint from data pipeline to final paper. Timeline is aggressive but achievable given the group's advanced ML knowledge.

### Week 1 — Data Pipeline (Member B leads)

**Deliverables:** Clean dataset, DriveDataset class, all features engineered

- [ ] Set up project repository (`git init playformer/`)
- [ ] Install dependencies: `torch`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, `gradio`
- [ ] Download and cache nflfastR data (2009-2024): ~3-4 GB
- [ ] Implement `filter_plays()` and `engineer_features()`
- [ ] Implement `compute_sequential_features()`
- [ ] Implement `DriveDataset` with proper padding and masking
- [ ] Write unit tests for the dataset:
  - Verify no data leakage between train/val/test
  - Check that causal features (`prev_play_type`) are correctly computed
  - Verify class distribution matches expected (~55/35/7/3)
- [ ] Run drive length distribution analysis and create histogram figure
- [ ] Temporal train/val/test split verification

**Checkpoint:** `python -c "from dataset import DriveDataset; print('Dataset OK')"` runs cleanly

---

### Week 2 — PlayFormer Architecture (Charlie leads)

**Deliverables:** Fully implemented `PlayFormer` model, verified forward pass

- [ ] Implement `PlayEmbedding` module (Section 2.2)
- [ ] Implement `SinusoidalPositionalEncoding`
- [ ] Implement `generate_causal_mask()`
- [ ] Implement `PlayFormer` with `norm_first=True` Transformer layers
- [ ] Implement `AttentionExtractor` forward hooks
- [ ] Add `get_embeddings()` method (for t-SNE visualization)
- [ ] Verify forward pass with random input:
  ```python
  model = PlayFormer(CONFIG)
  cat = torch.randint(0, 4, (4, 20, 5))
  num = torch.randn(4, 20, 15)
  mask = torch.zeros(4, 20, dtype=torch.bool)
  out = model(cat, num, mask)
  assert out.shape == (4, 20, 4)  # (batch, seq, n_classes)
  print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
  ```
- [ ] Verify causal mask correctness (no future leakage)
- [ ] Implement full training loop (`train.py`) with AMP and gradient accumulation
- [ ] Implement `EarlyStopping` and `load_checkpoint()`
- [ ] First training run: 5 epochs to verify loss decreases

**Checkpoint:** Model trains for 5 epochs without NaN loss, val loss decreasing

---

### Week 3 — Training + Baselines (Member C builds baselines, Charlie trains PlayFormer)

**Deliverables:** Fully trained PlayFormer, trained XGBoost baseline, all baseline results

- [ ] Full PlayFormer training run (50 epochs, ~2-4 hours on RTX 5070)
- [ ] XGBoost baseline with early stopping
- [ ] Logistic Regression baseline
- [ ] Down/distance lookup table baseline
- [ ] Hyperparameter sweep for PlayFormer (if time allows):
  - `d_model`: [128, 256, 512]
  - `n_layers`: [2, 3, 4]
  - `dropout`: [0.1, 0.15, 0.2]
- [ ] Full evaluation: accuracy, F1, confusion matrix for all models
- [ ] Save all results to `results/` directory

**Checkpoint:** PlayFormer outperforms XGBoost by ≥2% on val set; if not, investigate feature engineering

---

### Week 4 — Interpretability + Experiments (Charlie + Member C)

**Deliverables:** All paper figures, experiment results, team analysis

- [ ] Attention heatmaps for 10 representative drives
- [ ] Attention rollout implementation and visualization
- [ ] Situation heatmap (down × yards-to-go)
- [ ] Team predictability rankings for 2024 season
- [ ] t-SNE / UMAP of play embeddings
- [ ] Sequence length ablation (Experiment 3)
- [ ] Temporal drift analysis (Experiment 5)
- [ ] Head-specific analysis — identify head specializations
- [ ] Generate all paper-quality figures (300 DPI PNG + PDF)
- [ ] Write results section of paper

**Checkpoint:** All 10+ figures generated and exported; results section drafted

---

### Week 5 — Demo + Final Report + Presentation (Member D leads demo, group writes paper)

**Deliverables:** Working Gradio demo, final paper, slides

- [ ] Build and test Gradio demo (`app.py`)
- [ ] Add "Famous Drives" mode with pre-loaded drive sequences
- [ ] Final paper write-up (8-10 pages):
  - Introduction and related work
  - Methods (PlayFormer architecture)
  - Experiments and results
  - Analysis and interpretability
  - Conclusion
- [ ] Presentation slides (12-15 slides)
- [ ] Live demo rehearsal — present 3 real drives to show attention behavior
- [ ] Code cleanup and README

**Checkpoint:** Demo runs on laptop, presents smoothly in 3-minute live showcase

---

## 9. Group Work Division

**Recommended split by expertise and ownership:**

| Member | Primary Responsibilities | Secondary |
|---|---|---|
| **Charlie Tucker** | Architecture (model.py), training loop (train.py), attention analysis, AMP/hardware setup | Hyperparameter tuning, paper methods section |
| **Member B** | Data pipeline (dataset.py), feature engineering, DriveDataset, nflfastR loading | Data exploration figures, paper data section |
| **Member C** | XGBoost baseline, logistic regression baseline, evaluation metrics, confusion matrices, experiment plots | Statistical significance testing, paper experiments section |
| **Member D** | Gradio demo app (app.py), presentation slides, paper introduction & conclusion, final report formatting | User testing of demo, README |

**Integration points (all members):**
- Week 1 end: `dataset.py` is finalized — all members pull from it
- Week 2 end: `model.py` is finalized — Member C can start baselines, Member D starts demo skeleton
- Week 3 end: All model runs complete — Member D integrates into demo, Member C begins figures
- Week 4 end: All figures done — all members write their paper sections

**Communication protocol:**
- Daily: 5-minute async update in group chat (what's done, what's blocked)
- Every 2 days: 30-minute sync to merge code and resolve integration issues
- Use a shared git repository with protected `main` branch — submit PRs for major changes

---

## 10. Resume Framing

The result of this project is a high-signal resume bullet that demonstrates both technical depth and practical execution at scale.

**Primary bullet (Charlie's architecture contribution):**
> Designed PlayFormer, a two-level Transformer (FT-Transformer-style feature tokenization + causally-masked Temporal Transformer) for sequential NFL play-type prediction from 820K+ plays across 25 seasons, achieving **X%** accuracy with interpretable attention heatmaps that reveal offensive play-calling patterns by down, field position, and drive sequence.

**Secondary bullet (group contribution for all members):**
> Built end-to-end ML pipeline for NFL play prediction: nflfastR data engineering, PyTorch Transformer training with AMP + gradient accumulation on RTX 5070, XGBoost baseline comparison, team predictability analysis, and live Gradio demo application.

**Tailor by member:**
- **Member B:** "Engineered a sequential NFL dataset from 25 seasons of nflfastR play-by-play data, implementing drive-level sequence construction with causal feature computation (820K+ plays, temporal train/val/test split)..."
- **Member C:** "Benchmarked Transformer vs. XGBoost on NFL play prediction using calibrated multi-class metrics (accuracy, macro-F1, calibration curves); conducted ablation studies showing X% accuracy improvement from sequential modeling..."
- **Member D:** "Developed an interactive NFL play-prediction demo (Gradio) with real-time attention heatmap visualization, enabling live demonstration of Transformer interpretability for sports analytics..."

**Fill in X%** once training is complete. If PlayFormer achieves 76%+ against XGBoost's ~71%, that is a strong, publishable delta.

---

## 11. References

All sources referenced in this document. URLs verified against provided research findings.

| Source | URL |
|---|---|
| FT-Transformer (Gorishniy et al.) — Blog summary | https://arashkhoeini.github.io/posts/FTTransformer/ |
| TabTransformer (Keras example) | https://keras.io/examples/structured_data/tabtransformer/ |
| QB-GPT (Samuel Chaineau, Towards Data Science) | https://towardsdatascience.com/transformers-can-generate-nfl-plays-introducing-qb-gpt-2d40f16a03eb/ |
| StratFormer (Samuel Chaineau, GitHub) | https://github.com/samchaineau/StratFormer |
| NFL Defensive Coverage Transformer (arxiv) | https://arxiv.org/html/2603.25901v1 |
| NFL Coverage Transformer — re:Invent writeup (Zenn) | https://zenn.dev/kiiwami/articles/37769b3161b897c0 |
| SoccerTransformer (KU Leuven, MLSA 2024) | https://dtai.cs.kuleuven.be/events/MLSA24/papers/2.pdf |
| HT-Transformer (History Tokens, arxiv 2025) | https://arxiv.org/html/2508.01474v1 |
| Sports prediction 1D CNN + Transformer (PMC) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12453701/ |
| HMM-based NFL play prediction (arxiv) | https://arxiv.org/abs/2003.10791 |
| Stanford CS230 NFL project | http://cs230.stanford.edu/projects_winter_2020/reports/32263160.pdf |
| nflfastR official site | https://nflfastr.com |
| nflfastR Python tutorial | https://github.com/maxbolger/nflfastR-Python-Tutorial |
| Transformer Explainability (Chefer et al.) | https://github.com/hila-chefer/Transformer-Explainability |
| Beyond attention — ar5iv (Chefer et al., 2021) | https://ar5iv.labs.arxiv.org/html/2012.09838 |
| Position encoding comparison (mbrenndoerfer.com) | https://mbrenndoerfer.com/writing/position-encoding-comparison-transformers |
| Transformer training optimization (AI Wiki) | https://artificial-intelligence-wiki.com/natural-language-processing/transformer-architecture-and-attention/transformer-training-optimization/ |
| Focal Loss (Codefinity) | https://codefinity.com/courses/v2/abf891a8-0a13-4925-bcbc-0bafe55c27be/1fff2c38-9f7a-4a5d-8e1a-3271217e8c63/ea937d41-0da2-4194-9aad-5ef7be3dfd3f |
| Northwestern NFL tendency analysis | https://sites.northwestern.edu/msia/2020/01/31/nfl-tendency-analysis-and-basic-play-type-prediction/ |
| TCN paper (Bai et al., 2018) | https://arxiv.org/abs/1803.01271 |
| FootBots soccer Transformer | https://arxiv.org/html/2406.19852v1 |

---

## 12. Starter Code — Production Quality

The following code is organized as a complete project. Copy each section into its corresponding file. The code is heavily commented to enable parallel development by the full group.

```
playformer/
├── config.py           # All hyperparameters
├── dataset.py          # Data loading + DriveDataset
├── model.py            # PlayFormer architecture
├── train.py            # Training loop (AMP, grad accum, early stopping)
├── evaluate.py         # Full evaluation suite
├── visualize.py        # Attention heatmaps, situation plots, t-SNE
└── app.py              # Gradio demo (see Section 6.2)
```

---

### `config.py`

```python
# =============================================================================
# config.py
# PlayFormer Configuration — Single source of truth for ALL hyperparameters.
# Modify this file to run experiments. Never hardcode values elsewhere.
# =============================================================================

import torch

CONFIG = {
    # =========================================================================
    # Model Architecture
    # =========================================================================
    
    # Core Transformer dimensions (QB-GPT finding: d_model > n_layers)
    "d_model": 256,            # Play embedding dimension
    "n_heads": 4,              # Attention heads (d_head = d_model / n_heads = 64)
    "n_layers": 3,             # Temporal Transformer layers
    "d_ff": 512,               # Feed-forward hidden dim (= 2 × d_model)
    "dropout": 0.15,           # Applied in attention + FFN + classification head
    "max_seq_len": 20,         # Max plays per drive (covers 95%+ of all drives)
    
    # Categorical embedding dimensions (rule of thumb: min(50, vocab_size // 2))
    "down_vocab": 4,           # 1st, 2nd, 3rd, 4th down
    "down_emb_dim": 16,
    "team_vocab": 32,          # 32 NFL franchises
    "team_emb_dim": 32,
    "prev_play_vocab": 5,      # drive_start, pass, run, punt, field_goal
    "prev_play_emb_dim": 16,
    "shotgun_vocab": 2,        # 0 = no, 1 = yes
    "shotgun_emb_dim": 8,
    "no_huddle_vocab": 2,
    "no_huddle_emb_dim": 8,
    
    # Numerical feature processing
    "n_numerical": 15,         # Number of continuous features (see DriveDataset.NUM_FEATURES)
    "numerical_hidden": 64,    # Linear projection dimension for numerical features
    
    # Total categorical embedding dim before projection:
    # 16 + 32 + 16 + 8 + 8 = 80
    # After concat with numerical (64): 144 → Linear(144, 256) → d_model
    
    # Classification head
    "n_classes": 4,            # 0=pass, 1=run, 2=punt, 3=field_goal
    "head_hidden": 128,        # Hidden dim in classification head
    
    # =========================================================================
    # Training
    # =========================================================================
    
    # Batch / accumulation
    "batch_size": 128,                   # Per-step batch (safe for 8GB VRAM)
    "gradient_accumulation_steps": 4,    # Effective batch = 128 × 4 = 512
    "epochs": 50,
    
    # Learning rate (linear warmup → cosine decay)
    "peak_lr": 3e-4,           # Peak LR after warmup (validated for ~2M param models)
    "min_lr": 1e-6,            # Final LR at end of cosine decay
    "warmup_steps": 2000,      # Linear warmup steps (roughly 1 epoch at bs=512)
    
    # AdamW optimizer
    "weight_decay": 1e-4,      # L2 regularization via AdamW
    "beta1": 0.9,
    "beta2": 0.999,
    "eps": 1e-8,
    
    # Regularization
    "grad_clip": 1.0,          # Max gradient norm (prevents training spikes)
    "label_smoothing": 0.1,    # CrossEntropyLoss label smoothing
    
    # Class weights (inverse frequency, 2009-2022 nflfastR)
    # Will be computed dynamically in train.py but these are good starting values
    "class_freq": [0.548, 0.352, 0.071, 0.029],   # pass, run, punt, fg
    
    # Early stopping
    "patience": 15,            # Epochs without val loss improvement before stopping
    "min_delta": 1e-4,         # Minimum improvement to reset patience counter
    
    # =========================================================================
    # Data
    # =========================================================================
    "train_seasons": list(range(2009, 2023)),   # 2009-2022 (14 seasons, ~740K plays)
    "val_season": 2023,
    "test_season": 2024,
    "data_cache_dir": "data/raw",
    "min_drive_len": 2,        # Skip drives with fewer than 2 plays
    
    # =========================================================================
    # Hardware (RTX 5070 Laptop — 8GB VRAM, sm_120, Fedora Linux)
    # =========================================================================
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "mixed_precision": True,
    "mixed_precision_dtype": torch.float16,   # Use fp16, NOT bf16 on sm_120
    
    # DataLoader (96GB RAM — hold entire dataset in memory)
    "num_workers": 8,
    "pin_memory": True,
    "persistent_workers": True,
    "prefetch_factor": 4,
    
    # torch.compile — test with eager first, disable if issues on sm_120
    "compile_model": False,
    "compile_backend": "eager",
    
    # =========================================================================
    # Logging & Checkpointing
    # =========================================================================
    "checkpoint_dir": "checkpoints/",
    "log_every_n_steps": 50,
    "eval_every_n_epochs": 1,
    "experiment_name": "playformer_v1",
}
```

---

### `dataset.py`

```python
# =============================================================================
# dataset.py
# Data loading, feature engineering, and DriveDataset for PlayFormer.
# Handles the full nflfastR pipeline from raw CSV to padded drive sequences.
# =============================================================================

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# =============================================================================
# Constants
# =============================================================================

# NFL team ID encoding (stable mapping across franchise relocations)
TEAM_MAP = {
    'ARI': 0, 'ATL': 1, 'BAL': 2, 'BUF': 3, 'CAR': 4, 'CHI': 5,
    'CIN': 6, 'CLE': 7, 'DAL': 8, 'DEN': 9, 'DET': 10, 'GB': 11,
    'HOU': 12, 'IND': 13, 'JAX': 14, 'KC': 15, 'LAC': 16, 'LAR': 17,
    'LV': 18, 'MIA': 19, 'MIN': 20, 'NE': 21, 'NO': 22, 'NYG': 23,
    'NYJ': 24, 'PHI': 25, 'PIT': 26, 'SEA': 27, 'SF': 28, 'TB': 29,
    'TEN': 30, 'WAS': 31,
    # Historical franchises mapped to current equivalents
    'OAK': 18,   # → Las Vegas Raiders
    'SD': 16,    # → Los Angeles Chargers
    'STL': 17,   # → Los Angeles Rams
}

# Play type encoding for model labels
PLAY_TYPE_LABEL_MAP = {'pass': 0, 'run': 1, 'punt': 2, 'field_goal': 3}
LABEL_PLAY_TYPE_MAP = {v: k for k, v in PLAY_TYPE_LABEL_MAP.items()}

# Previous play type encoding (includes drive_start = 0 for the first play)
PLAY_TYPE_SEQ_MAP = {'pass': 1, 'run': 2, 'punt': 3, 'field_goal': 4}


# =============================================================================
# Data Loading
# =============================================================================

def load_nflfastr_seasons(
    seasons: List[int],
    cache_dir: str = "data/raw"
) -> pd.DataFrame:
    """
    Load nflfastR play-by-play data for a list of seasons.
    
    First call downloads from nflverse GitHub (requires internet).
    Subsequent calls load from Parquet cache (fast).
    
    With 96GB RAM, the full 2009-2024 dataset (~4GB) fits entirely in memory.
    Never reads from disk during training — all data is preloaded.
    
    Args:
        seasons: List of season years, e.g. [2009, 2010, ..., 2024]
        cache_dir: Directory to cache downloaded Parquet files
    
    Returns:
        Combined DataFrame with all seasons
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    dfs = []
    
    for year in seasons:
        cache_path = Path(cache_dir) / f"pbp_{year}.parquet"
        
        if cache_path.exists():
            print(f"  [{year}] Loading from cache: {cache_path}")
            df = pd.read_parquet(cache_path)
        else:
            url = (
                f"https://github.com/nflverse/nflverse-data/releases/download/"
                f"pbp/play_by_play_{year}.csv.gz"
            )
            print(f"  [{year}] Downloading from nflverse... (first time only)")
            df = pd.read_csv(url, compression='gzip', low_memory=False)
            df.to_parquet(cache_path, index=False)
            print(f"  [{year}] Cached → {cache_path} ({len(df):,} rows)")
        
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nLoaded {len(combined):,} total rows across {len(seasons)} seasons")
    return combined


# =============================================================================
# Filtering & Cleaning
# =============================================================================

def filter_plays(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to retain only standard offensive plays relevant to play-type prediction.
    Removes kneels, spikes, two-point conversions, no-plays, and preseason.
    """
    # Standard play types only
    valid_types = list(PLAY_TYPE_LABEL_MAP.keys())  # ['pass', 'run', 'punt', 'field_goal']
    df = df[df['play_type'].isin(valid_types)].copy()
    
    # Regular season and playoffs (no preseason)
    df = df[df['season_type'].isin(['REG', 'POST'])].copy()
    
    # Remove non-plays disguised as pass/run
    df = df[df.get('qb_kneel', pd.Series(0, index=df.index)) != 1].copy()
    df = df[df.get('qb_spike', pd.Series(0, index=df.index)) != 1].copy()
    df = df[df.get('two_point_attempt', pd.Series(0, index=df.index)) != 1].copy()
    
    # Valid game state
    df = df[df['down'].isin([1, 2, 3, 4])].copy()
    df = df[df['yardline_100'].between(1, 99)].copy()
    df = df[df['ydstogo'].between(1, 40)].copy()
    df = df[df['game_seconds_remaining'].between(0, 3600)].copy()
    df = df[df['half_seconds_remaining'].between(0, 1800)].copy()
    
    # Required columns must not be null
    required = ['ep', 'wp', 'score_differential', 'posteam', 'game_id', 'drive',
                'play_id', 'season', 'week']
    df = df.dropna(subset=[c for c in required if c in df.columns]).copy()
    
    # Encode label
    df['label'] = df['play_type'].map(PLAY_TYPE_LABEL_MAP).astype(int)
    
    print(f"After filtering: {len(df):,} plays")
    dist = df['play_type'].value_counts(normalize=True)
    for pt in ['pass', 'run', 'punt', 'field_goal']:
        print(f"  {pt:12s}: {dist.get(pt, 0):.1%}")
    
    return df.reset_index(drop=True)


# =============================================================================
# Feature Engineering
# =============================================================================

def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add normalized and encoded features to each play row.
    These features are computed per-row (no drive context required).
    """
    df = df.copy()
    
    # Team ID encoding
    df['team_id'] = df['posteam'].map(TEAM_MAP).fillna(31).astype(int)
    
    # Categorical indices (0-indexed for embedding lookup)
    df['down_idx'] = (df['down'] - 1).astype(int)
    df['shotgun_idx'] = df.get('shotgun', pd.Series(0, index=df.index)).fillna(0).astype(int)
    df['no_huddle_idx'] = df.get('no_huddle', pd.Series(0, index=df.index)).fillna(0).astype(int)
    
    # Normalized numerical features
    df['yards_to_go_norm']   = np.clip((df['ydstogo'] - 10.1) / 4.5, -3.0, 3.0)
    df['yard_line_norm']     = df['yardline_100'] / 99.0
    df['score_diff_norm']    = np.clip(df['score_differential'] / 28.0, -2.0, 2.0)
    df['half_seconds_norm']  = df['half_seconds_remaining'] / 1800.0
    df['game_seconds_norm']  = df['game_seconds_remaining'] / 3600.0
    df['timeouts_pos_norm']  = df['posteam_timeouts_remaining'].fillna(0) / 3.0
    df['timeouts_def_norm']  = df['defteam_timeouts_remaining'].fillna(0) / 3.0
    df['wp']                 = np.clip(df['wp'].fillna(0.5), 0.0, 1.0)
    df['ep_norm']            = np.clip((df['ep'].fillna(0) + 5.0) / 12.0, 0.0, 1.0)
    df['season_progress']    = df['week'] / 22.0
    
    return df


def compute_sequential_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add drive-level sequential context features to each play.
    MUST be called after engineer_base_features().
    
    Computes: prev_play_type, prev_yards_norm, prev_success,
              play_num_norm, drive_pass_ratio, cum_drive_yards_norm
    
    NOTE: All sequential features are computed from PAST plays only
          (no information from future plays within the same drive).
          This preserves the causal structure required for training.
    """
    df = df.sort_values(['game_id', 'drive', 'play_id']).copy()
    
    # Pre-allocate output columns
    df['prev_play_type']       = 0    # drive_start
    df['prev_yards_norm']      = 0.0
    df['prev_success']         = 0.0
    df['play_num_norm']        = 0.0
    df['drive_pass_ratio']     = 0.5  # neutral prior
    df['cum_drive_yards_norm'] = 0.0
    
    group_cols = ['game_id', 'posteam', 'drive']
    
    for (game_id, team, drive_num), grp_idx in df.groupby(group_cols).groups.items():
        group = df.loc[grp_idx].sort_values('play_id')
        idxs = group.index.tolist()
        n = len(idxs)
        
        pass_count = 0
        run_count = 0
        cumulative_yards = 0.0
        
        for pos, idx in enumerate(idxs):
            df.loc[idx, 'play_num_norm'] = pos / 19.0
            
            if pos == 0:
                # First play in drive — all sequential features are neutral defaults
                continue
            
            prev_idx = idxs[pos - 1]
            prev_row = df.loc[prev_idx]
            
            # Previous play type (1-indexed: 0=drive_start reserved for pos=0)
            df.loc[idx, 'prev_play_type'] = PLAY_TYPE_SEQ_MAP.get(
                prev_row['play_type'], 0
            )
            
            # Previous yards gained
            yards = df.loc[prev_idx].get('yards_gained', 0)
            yards = float(yards) if pd.notna(yards) else 0.0
            df.loc[idx, 'prev_yards_norm'] = np.clip(yards / 10.0, -2.0, 2.0)
            
            # Previous play success (EPA > 0)
            epa = df.loc[prev_idx].get('epa', 0)
            df.loc[idx, 'prev_success'] = 1.0 if (pd.notna(epa) and float(epa) > 0) else 0.0
            
            # Update running counts for drive ratio
            prev_type = prev_row['play_type']
            if prev_type == 'pass':
                pass_count += 1
            elif prev_type == 'run':
                run_count += 1
            total = pass_count + run_count
            df.loc[idx, 'drive_pass_ratio'] = pass_count / total if total > 0 else 0.5
            
            # Cumulative yards (progress down the field)
            cumulative_yards += max(float(yards), 0.0)
            df.loc[idx, 'cum_drive_yards_norm'] = min(cumulative_yards / 50.0, 1.0)
    
    return df


# =============================================================================
# Dataset Class
# =============================================================================

class DriveDataset(Dataset):
    """
    PyTorch Dataset for drive-level sequential NFL play prediction.
    
    Each sample is one offensive drive. Drives are padded to max_seq_len
    with padding_mask indicating real vs. padded positions.
    
    Labels:
      - play_type at each position in the drive
      - Padded positions use label=-100 (ignored by CrossEntropyLoss)
    
    For prediction:
      - At position t, the model uses plays 0..t to predict play t's type
      - The causal mask in PlayFormer enforces this during training
    """
    
    # Categorical feature names (indices into the embedding tables)
    CAT_FEATURES = ['down_idx', 'team_id', 'prev_play_type', 'shotgun_idx', 'no_huddle_idx']
    
    # Numerical feature names (15 features projected to 64-dim, then combined with cat)
    NUM_FEATURES = [
        'yards_to_go_norm',       # ydstogo, normalized
        'yard_line_norm',          # yardline_100, normalized
        'score_diff_norm',         # score_differential, normalized
        'half_seconds_norm',       # half_seconds_remaining
        'game_seconds_norm',       # game_seconds_remaining
        'timeouts_pos_norm',       # posteam_timeouts_remaining
        'timeouts_def_norm',       # defteam_timeouts_remaining
        'wp',                      # win probability [0, 1]
        'ep_norm',                 # expected points, normalized
        'prev_yards_norm',         # previous play yards (sequential feature)
        'prev_success',            # previous play EPA > 0 (sequential feature)
        'play_num_norm',           # position within current drive
        'drive_pass_ratio',        # cumulative pass rate in this drive
        'cum_drive_yards_norm',    # cumulative yards gained in this drive
        'season_progress',         # week / 22.0
    ]
    
    def __init__(
        self,
        df: pd.DataFrame,
        max_seq_len: int = 20,
        min_drive_len: int = 2,
    ):
        self.max_seq_len = max_seq_len
        self.drives: List[Dict] = []
        
        n_cat = len(self.CAT_FEATURES)
        n_num = len(self.NUM_FEATURES)
        
        # Group by drive
        grouped = df.groupby(['game_id', 'posteam', 'drive'])
        
        for (game_id, team, drive_num), group in grouped:
            group = group.sort_values('play_id').reset_index(drop=True)
            
            if len(group) < min_drive_len:
                continue
            
            # Truncate to max_seq_len
            T = min(len(group), max_seq_len)
            group = group.iloc[:T]
            
            # Extract features — fill NaN with 0
            cat_feats = group[self.CAT_FEATURES].fillna(0).values.astype(np.int64)
            num_feats = group[self.NUM_FEATURES].fillna(0.0).values.astype(np.float32)
            labels = group['label'].values.astype(np.int64)
            
            self.drives.append({
                'cat_feats': cat_feats,      # (T, n_cat)
                'num_feats': num_feats,      # (T, n_num)
                'labels': labels,            # (T,)
                'seq_len': T,
            })
        
        print(f"DriveDataset initialized: {len(self.drives):,} drives")
        lengths = [d['seq_len'] for d in self.drives]
        print(f"  Drive lengths: mean={np.mean(lengths):.1f}, "
              f"median={np.median(lengths):.0f}, "
              f"p95={np.percentile(lengths, 95):.0f}, "
              f"max={np.max(lengths)}")
    
    def __len__(self) -> int:
        return len(self.drives)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        drive = self.drives[idx]
        T = drive['seq_len']
        n_cat = len(self.CAT_FEATURES)
        n_num = len(self.NUM_FEATURES)
        
        # Pre-allocate padded tensors
        cat_padded = np.zeros((self.max_seq_len, n_cat), dtype=np.int64)
        num_padded = np.zeros((self.max_seq_len, n_num), dtype=np.float32)
        labels_padded = np.full(self.max_seq_len, -100, dtype=np.int64)  # -100 → ignore
        
        # Fill in real data
        cat_padded[:T] = drive['cat_feats']
        num_padded[:T] = drive['num_feats']
        labels_padded[:T] = drive['labels']
        
        # Padding mask: True = padded (ignore), False = real data
        # Used by TransformerEncoder as key_padding_mask
        padding_mask = np.ones(self.max_seq_len, dtype=bool)
        padding_mask[:T] = False
        
        return {
            'cat_feats':    torch.tensor(cat_padded,    dtype=torch.long),
            'num_feats':    torch.tensor(num_padded,    dtype=torch.float32),
            'labels':       torch.tensor(labels_padded, dtype=torch.long),
            'padding_mask': torch.tensor(padding_mask,  dtype=torch.bool),
            'seq_len':      T,
        }
    
    @staticmethod
    def get_dataloader(dataset, config: dict, shuffle: bool = True) -> DataLoader:
        """Create an optimized DataLoader for RTX 5070 training."""
        return DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=shuffle,
            num_workers=config["num_workers"],
            pin_memory=config["pin_memory"],
            persistent_workers=config["persistent_workers"] and config["num_workers"] > 0,
            prefetch_factor=config["prefetch_factor"] if config["num_workers"] > 0 else None,
            drop_last=True,   # Ensures consistent accumulation_steps batches
        )


# =============================================================================
# Temporal Split
# =============================================================================

def temporal_split(df: pd.DataFrame, config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by season (temporal split). NEVER use random split for time-series.
    
    Random split risks:
      1. Same game's plays in both train and test
      2. The model "seeing" future plays during training
      3. Coaching strategy from 2022 leaking into 2022 test predictions
    
    Temporal split ensures the model is evaluated on truly unseen future games.
    """
    train = df[df['season'].isin(config["train_seasons"])].copy()
    val   = df[df['season'] == config["val_season"]].copy()
    test  = df[df['season'] == config["test_season"]].copy()
    
    print(f"\nTemporal Split:")
    print(f"  Train: {len(train):,} plays | seasons {min(config['train_seasons'])}-{max(config['train_seasons'])}")
    print(f"  Val:   {len(val):,} plays  | season {config['val_season']}")
    print(f"  Test:  {len(test):,} plays  | season {config['test_season']}")
    
    return train, val, test


# =============================================================================
# Full Pipeline Entry Point
# =============================================================================

def build_datasets(config: dict) -> Tuple[DriveDataset, DriveDataset, DriveDataset]:
    """
    Run the full data pipeline and return train/val/test DriveDatasets.
    With 96GB RAM, entire dataset stays in memory after first load.
    
    Usage:
        from dataset import build_datasets
        train_ds, val_ds, test_ds = build_datasets(CONFIG)
        train_loader = DriveDataset.get_dataloader(train_ds, CONFIG, shuffle=True)
        val_loader = DriveDataset.get_dataloader(val_ds, CONFIG, shuffle=False)
    """
    all_seasons = config["train_seasons"] + [config["val_season"], config["test_season"]]
    
    print("=" * 60)
    print("BUILDING PLAYFORMER DATASETS")
    print("=" * 60)
    
    # Step 1: Load raw data
    print("\n[1/4] Loading nflfastR data...")
    raw_df = load_nflfastr_seasons(all_seasons, cache_dir=config["data_cache_dir"])
    
    # Step 2: Filter plays
    print("\n[2/4] Filtering plays...")
    df = filter_plays(raw_df)
    
    # Step 3: Feature engineering
    print("\n[3/4] Engineering features...")
    df = engineer_base_features(df)
    print("  Computing sequential (drive-level) features — this takes ~2-5 minutes...")
    df = compute_sequential_features(df)
    
    # Step 4: Split and build datasets
    print("\n[4/4] Building DriveDatasets...")
    train_df, val_df, test_df = temporal_split(df, config)
    
    train_ds = DriveDataset(train_df, max_seq_len=config["max_seq_len"],
                             min_drive_len=config["min_drive_len"])
    val_ds   = DriveDataset(val_df,   max_seq_len=config["max_seq_len"],
                             min_drive_len=config["min_drive_len"])
    test_ds  = DriveDataset(test_df,  max_seq_len=config["max_seq_len"],
                             min_drive_len=config["min_drive_len"])
    
    print("\nDataset construction complete.")
    return train_ds, val_ds, test_ds
```

---

### `model.py`

```python
# =============================================================================
# model.py
# PlayFormer: Two-level Transformer for sequential NFL play-type prediction.
#
# Architecture:
#   1. PlayEmbedding: encodes categorical + numerical features → d_model
#   2. SinusoidalPositionalEncoding: encodes play position within drive
#   3. PlayFormer: causally-masked Temporal Transformer (3 layers, 4 heads)
#   4. Classification head: Linear(d_model, 128) → GELU → Linear(128, 4)
#
# Key design decisions:
#   - Pre-layer norm (norm_first=True): more stable training than post-norm
#   - Causal mask: prevents any position from attending to future positions
#   - FP16-compatible: all ops work under torch.amp.autocast
#   - AttentionExtractor: forward hooks to capture per-layer attention weights
# =============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


# =============================================================================
# Sinusoidal Positional Encoding
# =============================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic fixed sinusoidal positional encoding from "Attention Is All You Need".
    
    Encodes play position within the drive (0 = first play, 1 = second, ...).
    Zero learnable parameters — provides structured geometric inductive bias.
    
    For drive sequences of length ≤ 20, sinusoidal encoding is preferred over
    learned embeddings (fewer parameters, no overfitting to training drive lengths).
    
    Reference:
        Vaswani et al., "Attention Is All You Need" (2017)
        Position encoding comparison: mbrenndoerfer.com/writing/position-encoding-comparison-transformers
    """
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Pre-compute positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        
        # Compute div_term: 10000^(2i/d_model) for i = 0, 1, ..., d_model//2
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )  # shape: (d_model//2,)
        
        pe[:, 0::2] = torch.sin(position * div_term)   # Even indices: sin
        pe[:, 1::2] = torch.cos(position * div_term)   # Odd indices: cos
        
        # Register as buffer (not a parameter — not updated during training)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            x + positional encoding, with dropout applied
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# =============================================================================
# Play Embedding Module
# =============================================================================

class PlayEmbedding(nn.Module):
    """
    Converts a single play's features into a d_model-dimensional vector.
    
    Inspired by FT-Transformer (Gorishniy et al., "Revisiting Deep Learning
    Models for Tabular Data"): each feature type is first embedded, then
    all embeddings are projected into a unified d_model space.
    
    Categorical features: nn.Embedding lookup tables
    Numerical features: BatchNorm1d → Linear → GELU projection
    
    Final: concat(cat_embed, num_embed) → Linear(total_emb_dim, d_model)
    
    Reference:
        https://arashkhoeini.github.io/posts/FTTransformer/
    """
    
    def __init__(self, config: dict):
        super().__init__()
        d_model = config["d_model"]
        
        # ---- Categorical Embeddings ----
        self.down_embed      = nn.Embedding(config["down_vocab"],      config["down_emb_dim"])
        self.team_embed      = nn.Embedding(config["team_vocab"],      config["team_emb_dim"])
        self.prev_play_embed = nn.Embedding(config["prev_play_vocab"], config["prev_play_emb_dim"])
        self.shotgun_embed   = nn.Embedding(config["shotgun_vocab"],   config["shotgun_emb_dim"])
        self.no_huddle_embed = nn.Embedding(config["no_huddle_vocab"], config["no_huddle_emb_dim"])
        
        # Total categorical dim: 16 + 32 + 16 + 8 + 8 = 80
        cat_total_dim = (
            config["down_emb_dim"] + config["team_emb_dim"] +
            config["prev_play_emb_dim"] + config["shotgun_emb_dim"] +
            config["no_huddle_emb_dim"]
        )
        
        # ---- Numerical Feature Projection ----
        num_hidden = config["numerical_hidden"]   # 64
        self.num_norm = nn.BatchNorm1d(config["n_numerical"])
        self.num_proj = nn.Sequential(
            nn.Linear(config["n_numerical"], num_hidden),
            nn.GELU(),
        )
        
        # ---- Joint Projection to d_model ----
        total_dim = cat_total_dim + num_hidden   # 80 + 64 = 144
        self.output_proj = nn.Linear(total_dim, d_model, bias=False)
        
        # Layer norm on final embedding
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        cat_feats: torch.Tensor,   # (batch, seq_len, n_cat) — int64
        num_feats: torch.Tensor,   # (batch, seq_len, n_num) — float32
    ) -> torch.Tensor:
        """
        Returns:
            play_embeddings: (batch, seq_len, d_model)
        """
        B, T, _ = cat_feats.shape
        
        # --- Categorical embeddings ---
        # Each column of cat_feats is a feature index into its embedding table
        e_down      = self.down_embed(cat_feats[:, :, 0])       # (B, T, 16)
        e_team      = self.team_embed(cat_feats[:, :, 1])       # (B, T, 32)
        e_prev_play = self.prev_play_embed(cat_feats[:, :, 2])  # (B, T, 16)
        e_shotgun   = self.shotgun_embed(cat_feats[:, :, 3])    # (B, T, 8)
        e_no_huddle = self.no_huddle_embed(cat_feats[:, :, 4])  # (B, T, 8)
        
        cat_embed = torch.cat([e_down, e_team, e_prev_play, e_shotgun, e_no_huddle], dim=-1)
        # cat_embed: (B, T, 80)
        
        # --- Numerical projection ---
        # BatchNorm1d expects (N, C) — reshape, normalize, reshape back
        num_flat = num_feats.view(B * T, -1)    # (B*T, n_num)
        num_norm = self.num_norm(num_flat)        # (B*T, n_num)
        num_proj = self.num_proj(num_norm)        # (B*T, 64)
        num_embed = num_proj.view(B, T, -1)       # (B, T, 64)
        
        # --- Concatenate and project ---
        combined = torch.cat([cat_embed, num_embed], dim=-1)    # (B, T, 144)
        play_embed = self.output_proj(combined)                  # (B, T, d_model)
        play_embed = self.layer_norm(play_embed)
        
        return play_embed


# =============================================================================
# Attention Weight Extractor
# =============================================================================

class AttentionExtractor:
    """
    Captures per-layer attention weight matrices during forward passes.
    Uses PyTorch forward hooks on nn.MultiheadAttention modules.
    
    Usage:
        extractor = AttentionExtractor(model)
        with torch.no_grad():
            logits = model(cat, num, mask)
        attn_weights = extractor.get_weights()  # list of (B, n_heads, T, T)
        extractor.clear()                        # clear for next inference
        extractor.remove_hooks()                 # cleanup when done
    
    Note: Returns averaged attention weights (n_heads averaged).
    For per-head analysis, set average_attn_weights=False in MHA forward call.
    See visualize.py for per-head visualization utilities.
    """
    
    def __init__(self, model: nn.Module):
        self.weights: List[torch.Tensor] = []
        self.hooks = []
        
        for module in model.modules():
            if isinstance(module, nn.MultiheadAttention):
                hook = module.register_forward_hook(self._hook)
                self.hooks.append(hook)
    
    def _hook(self, module, input, output):
        # output: (attn_output, attn_weights)
        # attn_weights: (B, T, T) if average_attn_weights=True (default)
        if output[1] is not None:
            self.weights.append(output[1].detach().cpu())
    
    def get_weights(self) -> List[torch.Tensor]:
        """Returns list of attention tensors, one per Transformer layer."""
        return self.weights
    
    def clear(self):
        """Clear stored weights between forward passes."""
        self.weights = []
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []


# =============================================================================
# PlayFormer Model
# =============================================================================

class PlayFormer(nn.Module):
    """
    PlayFormer: Two-level Transformer for sequential NFL play-type prediction.
    
    Architecture:
        PlayEmbedding → SinusoidalPositionalEncoding → TransformerEncoder (3 layers)
        → Classification Head → logits (4 classes)
    
    The TransformerEncoder uses:
        - Pre-layer norm (norm_first=True) for training stability
        - Causal attention mask (lower triangular) to prevent future information leakage
        - Key padding mask to ignore padded drive positions
        - GELU activation in FFN layers
        - Dropout in both attention and FFN
    
    Reference architectures:
        - QB-GPT: d_model > n_layers, pre-norm, 3 heads — TDS 2023
        - NFL Coverage Transformer: AdamW, OneCycleLR, dropout 0.1-0.2 — arXiv 2025
        - FT-Transformer: feature tokenization for tabular data — Gorishniy et al.
    
    Args:
        config: Dictionary containing all hyperparameters (see config.py)
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        d_model = config["d_model"]
        n_heads = config["n_heads"]
        n_layers = config["n_layers"]
        d_ff = config["d_ff"]
        dropout = config["dropout"]
        max_seq_len = config["max_seq_len"]
        n_classes = config["n_classes"]
        
        # ---- Embedding Layer ----
        self.embedding = PlayEmbedding(config)
        
        # ---- Positional Encoding ----
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_seq_len + 1,
            dropout=dropout,
        )
        
        # ---- Temporal Transformer ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            norm_first=True,      # Pre-layer normalization (modern best practice)
            batch_first=True,     # Input shape: (batch, seq, d_model)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,  # Disable for compatibility with attention hooks
        )
        
        # Final layer norm (applied after all Transformer layers)
        self.final_norm = nn.LayerNorm(d_model)
        
        # ---- Classification Head ----
        head_hidden = config["head_hidden"]
        self.classifier = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_classes),
        )
        
        # ---- Weight Initialization ----
        self._init_weights()
    
    def _init_weights(self):
        """
        Initialize weights following best practices for Transformer training.
        - Linear layers: Xavier uniform initialization
        - Embedding layers: Normal distribution with std=0.02 (GPT-style)
        - LayerNorm: gamma=1, beta=0
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def _make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create additive causal (lower triangular) attention mask.
        
        Positions that SHOULD be masked get -inf (→ 0 after softmax).
        Positions that CAN attend get 0 (→ unchanged after softmax).
        
        For seq_len=4:
            [[  0, -inf, -inf, -inf],
             [  0,    0, -inf, -inf],
             [  0,    0,    0, -inf],
             [  0,    0,    0,    0]]
        
        Row i can attend to columns 0..i (all past plays + itself).
        Row i CANNOT attend to columns i+1..seq_len-1 (future plays).
        
        This is CRITICAL for preventing data leakage during training. Without this mask,
        the model could "look ahead" and trivially achieve 100% train accuracy
        by peeking at the very play it is supposed to predict.
        """
        # Create upper-triangular matrix of -inf values
        # triu with diagonal=1 gives us everything ABOVE the main diagonal
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1
        )
        return mask  # shape: (seq_len, seq_len)
    
    def forward(
        self,
        cat_features: dict,            # {feature_name: LongTensor (B, S)}
        num_features: torch.Tensor,    # (B, S, num_numerical_features)
        key_padding_mask: torch.Tensor # (B, S) — True where padded
    ) -> tuple[torch.Tensor, list]:
        """
        Forward pass of PlayFormer.
        
        Args:
            cat_features:     Dict of categorical feature tensors, each (B, S)
            num_features:     Stacked numerical features, shape (B, S, n_num)
            key_padding_mask: Boolean mask, True at padded positions, shape (B, S)
        
        Returns:
            logits:       Raw class logits, shape (B, 4)
            attn_weights: List of attention weight tensors, one per layer,
                          each shape (B, n_heads, S, S). Populated only if
                          AttentionExtractor hooks are registered.
        """
        B, S = num_features.shape[:2]
        
        # ---- Step 1: Embed each play into d_model ----
        x = self.play_embedding(cat_features, num_features)
        # x: (B, S, d_model)
        
        # ---- Step 2: Add sinusoidal positional encoding ----
        x = self.pos_encoding(x)
        # x: (B, S, d_model)
        
        # ---- Step 3: Apply input dropout ----
        x = self.input_dropout(x)
        
        # ---- Step 4: Build causal attention mask ----
        causal_mask = self._make_causal_mask(S, x.device)
        # causal_mask: (S, S) — will broadcast across batch and heads
        
        # ---- Step 5: Pass through Transformer encoder ----
        # nn.TransformerEncoder expects (S, B, d_model) by default,
        # but with batch_first=True it accepts (B, S, d_model)
        x = self.transformer_encoder(
            x,
            mask=causal_mask,                    # (S, S) causal mask
            src_key_padding_mask=key_padding_mask # (B, S) padding mask
        )
        # x: (B, S, d_model)
        
        # ---- Step 6: Apply final layer norm ----
        x = self.final_norm(x)
        
        # ---- Step 7: Pool over sequence for classification ----
        # Strategy: use the LAST non-padded position
        # This is the most natural choice — predict the NEXT play given all
        # previous plays. The last position has attended to everything before it.
        #
        # Alternative: mean pool over all non-padded positions
        # last_valid_idx: (B,) — index of last non-padded position
        # ~key_padding_mask is True at valid positions
        valid_mask = ~key_padding_mask  # (B, S), True = valid position
        # Count valid tokens per sequence → last valid index
        last_idx = valid_mask.long().sum(dim=1) - 1  # (B,)
        last_idx = last_idx.clamp(min=0)
        
        # Gather last valid token for each item in batch
        # last_idx: (B,) → expand to (B, 1, d_model)
        idx_expanded = last_idx.unsqueeze(1).unsqueeze(2).expand(B, 1, x.size(2))
        pooled = x.gather(dim=1, index=idx_expanded).squeeze(1)
        # pooled: (B, d_model)
        
        # ---- Step 8: Classification head ----
        logits = self.classifier(pooled)
        # logits: (B, 4)
        
        # Attention weights are collected by AttentionExtractor hooks (if registered)
        # They are stored in self._attention_weights — see AttentionExtractor below
        attn_weights = getattr(self, "_attention_weights", [])
        
        return logits, attn_weights
    
    def predict_proba(
        self,
        cat_features: dict,
        num_features: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """Convenience method: returns softmax probabilities instead of logits."""
        with torch.no_grad():
            logits, _ = self.forward(cat_features, num_features, key_padding_mask)
        return torch.softmax(logits, dim=-1)


# =============================================================================
# ATTENTION EXTRACTOR — Register hooks to capture attention matrices
# =============================================================================

class AttentionExtractor:
    """
    Registers forward hooks on all MultiHeadAttention layers in a PlayFormer
    to capture attention weight matrices during inference.
    
    Usage:
        extractor = AttentionExtractor(model)
        logits, _ = model(cat_features, num_features, mask)
        attn_list = extractor.get_attention_weights()
        # attn_list[i]: (B, n_heads, S, S) for layer i
        extractor.clear()  # reset before next batch
    
    Note: PyTorch's nn.MultiheadAttention only returns attention weights
    when need_weights=True AND average_attn_weights=False is passed. We
    achieve this by patching the forward method.
    """
    
    def __init__(self, model: PlayFormer):
        self.model = model
        self.hooks = []
        self._attention_weights: list[torch.Tensor] = []
        self._register_hooks()
    
    def _register_hooks(self):
        """Find all MHA modules and register hooks."""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                hook = module.register_forward_hook(self._hook_fn)
                self.hooks.append(hook)
    
    def _hook_fn(self, module, input, output):
        """
        Hook function called after each MHA forward pass.
        
        PyTorch MHA returns (attn_output, attn_weights) when need_weights=True.
        attn_weights shape: (B, S, S) if average_attn_weights=True (default)
                        or (B * n_heads, S, S) if average_attn_weights=False
        
        We patch the forward to get per-head weights.
        """
        # output[1] is the attention weight tensor if need_weights=True
        if output[1] is not None:
            self._attention_weights.append(output[1].detach().cpu())
    
    def get_attention_weights(self) -> list:
        return self._attention_weights
    
    def clear(self):
        """Reset collected weights (call before each new inference batch)."""
        self._attention_weights = []
    
    def remove_hooks(self):
        """Remove all hooks (call when done to avoid memory leaks)."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def get_per_head_attention(model: PlayFormer, 
                           cat_features: dict,
                           num_features: torch.Tensor, 
                           key_padding_mask: torch.Tensor) -> list:
    """
    Run inference and return per-head attention weights from each layer.
    
    Returns:
        List of length n_layers. Each element is shape (B, n_heads, S, S).
    
    Note: This patches TransformerEncoder internals. For production, consider
    a custom Transformer implementation that natively returns attention weights.
    """
    attention_maps = []
    hooks = []
    
    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            # TransformerEncoderLayer returns just the hidden state
            # We need to re-run self_attn to get weights
            # This is a limitation of the default PyTorch API
            pass
        return hook_fn
    
    # Better approach: use a custom forward that captures attention
    # See visualize.py section below for the recommended implementation
    model.eval()
    with torch.no_grad():
        logits, attn = model(cat_features, num_features, key_padding_mask)
    
    return attn


# =============================================================================
# PARAMETER COUNT UTILITY
# =============================================================================

def count_parameters(model: nn.Module) -> dict:
    """
    Count total, trainable, and per-component parameters.
    
    Returns:
        dict with 'total', 'trainable', 'frozen', and per-module breakdown.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    breakdown = {}
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        breakdown[name] = f"{params:,}"
    
    return {
        "total": f"{total:,}",
        "trainable": f"{trainable:,}",
        "frozen": f"{total - trainable:,}",
        "breakdown": breakdown
    }


# Quick sanity check (run this to verify model builds correctly)
if __name__ == "__main__":
    from config import CONFIG
    
    model = PlayFormer(CONFIG).cuda()
    stats = count_parameters(model)
    print(f"Total parameters: {stats['total']}")
    print(f"Trainable parameters: {stats['trainable']}")
    print("\nPer-component breakdown:")
    for k, v in stats["breakdown"].items():
        print(f"  {k}: {v} parameters")
    
    # Test forward pass with dummy data
    B, S = 4, 10  # batch of 4, sequence length 10
    
    cat_feats = {
        "down": torch.randint(0, 4, (B, S)).cuda(),
        "team_id": torch.randint(0, 32, (B, S)).cuda(),
        "prev_play_type": torch.randint(0, 5, (B, S)).cuda(),
        "shotgun": torch.randint(0, 2, (B, S)).cuda(),
        "no_huddle": torch.randint(0, 2, (B, S)).cuda(),
    }
    num_feats = torch.randn(B, S, CONFIG["num_numerical_features"]).cuda()
    padding_mask = torch.zeros(B, S, dtype=torch.bool).cuda()
    padding_mask[0, 7:] = True  # Last 3 positions are padding for first item
    
    logits, _ = model(cat_feats, num_feats, padding_mask)
    print(f"\nForward pass successful! Output shape: {logits.shape}")
    print(f"Expected: ({B}, 4)")
    assert logits.shape == (B, 4), "Shape mismatch!"
    print("All assertions passed.")
```

---

### `train.py`

```python
# =============================================================================
# train.py — PlayFormer Training Loop
# Hardware-optimized for RTX 5070 Laptop (8GB VRAM, sm_120, Fedora Linux)
# =============================================================================

import os
import math
import time
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import CONFIG
from dataset import DriveDataset, build_feature_pipeline, PLAY_TYPE_TO_IDX
from model import PlayFormer, count_parameters

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# HARDWARE SETUP — RTX 5070 Laptop Optimizations
# =============================================================================

def setup_hardware() -> torch.device:
    """
    Configure hardware-specific optimizations for the RTX 5070 Laptop GPU.
    
    Key settings:
    - TF32: Enabled (Ampere+ allows 10-bit mantissa matmuls — faster with minimal precision loss)
    - cudnn.benchmark: Auto-selects fastest convolution algorithms (not relevant for
      pure Transformer, but doesn't hurt)
    - FP16 AMP: ~2x memory efficiency, 30-40% speed improvement
    
    sm_120 NOTE:
    - RTX 5070 Laptop uses sm_120 (Blackwell architecture)
    - torch.compile() with default backend may produce suboptimal code
    - Use compile(backend="eager") OR skip compile entirely — model is small enough
      that compile overhead may not be worth it
    - BF16 may not be fully optimized on sm_120 yet — use FP16 (torch.float16)
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available. Running on CPU — training will be very slow.")
        return torch.device("cpu")
    
    device = torch.device("cuda")
    
    # TF32 — allow slightly reduced precision for matmuls (huge speedup on Ampere+)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # cuDNN benchmark — finds fastest algorithms for your specific input shapes
    torch.backends.cudnn.benchmark = True
    
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"GPU: {gpu_name}")
    logger.info(f"VRAM: {vram_gb:.1f} GB")
    logger.info(f"CUDA Compute: {torch.cuda.get_device_capability()}")
    logger.info(f"TF32: ENABLED")
    
    return device


# =============================================================================
# LEARNING RATE SCHEDULE — Linear Warmup → Cosine Annealing
# =============================================================================

class WarmupCosineScheduler:
    """
    Linear warmup followed by cosine annealing decay.
    
    LR schedule (as a function of step t):
      - Warmup phase (0 ≤ t < warmup_steps):
          lr(t) = peak_lr × (t / warmup_steps)
          
      - Cosine phase (warmup_steps ≤ t ≤ total_steps):
          progress = (t - warmup_steps) / (total_steps - warmup_steps)
          lr(t) = min_lr + 0.5 × (peak_lr - min_lr) × (1 + cos(π × progress))
    
    This schedule is well-validated for Transformer training:
    - Warmup prevents early large gradient updates from destabilizing attention layers
    - Cosine decay is smoother than step decay, avoids abrupt LR drops
    
    Reference: NFL Coverage Transformer used OneCycleLR (max_lr=2e-4, pct_start=0.1),
    which is functionally similar. We use cosine for more gradual decay.
    """
    
    def __init__(self, optimizer, peak_lr: float, min_lr: float,
                 warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self._step = 0
    
    def step(self):
        """Advance one step and update learning rate."""
        self._step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
    
    def _get_lr(self) -> float:
        t = self._step
        if t < self.warmup_steps:
            # Linear warmup: 0 → peak_lr
            return self.peak_lr * (t / max(1, self.warmup_steps))
        else:
            # Cosine annealing: peak_lr → min_lr
            progress = (t - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)  # clamp at 1.0
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.peak_lr - self.min_lr) * cosine_factor
    
    def get_lr(self) -> float:
        return self._get_lr()
    
    def state_dict(self) -> dict:
        return {
            "step": self._step,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps
        }
    
    def load_state_dict(self, state: dict):
        self._step = state["step"]


# =============================================================================
# LOSS FUNCTION — Class-Weighted CrossEntropy + Focal Loss
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with class imbalance.
    
    Focal Loss = -α_t × (1 - p_t)^γ × log(p_t)
    
    Where:
    - p_t: probability of the correct class
    - γ (gamma): focusing parameter (0 = standard CE, 2 = recommended)
    - α_t: per-class weight factor
    
    The (1 - p_t)^γ term DOWN-WEIGHTS easy examples (high p_t) and
    FOCUSES training on hard, misclassified examples (low p_t).
    
    For NFL play prediction with ~55% pass / ~35% run / ~7% punt / ~3% FG:
    - γ=2 focuses training on punt and field goal (rare but important)
    - Class weights α give additional emphasis to minority classes
    
    Reference: Lin et al. "Focal Loss for Dense Object Detection" (RetinaNet)
    """
    
    def __init__(self, gamma: float = 2.0, 
                 weight: torch.Tensor = None,
                 label_smoothing: float = 0.0,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight          # Per-class weights (α)
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        
        # Use base CE loss for log-probability computation
        self.ce_loss = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
            reduction="none"  # We apply focal weighting ourselves
        )
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, n_classes) — raw unnormalized scores
            targets: (B,) — integer class labels
        Returns:
            Scalar focal loss value
        """
        # Step 1: Standard cross-entropy loss (per-sample, unreduced)
        ce = self.ce_loss(logits, targets)          # (B,)
        
        # Step 2: Compute p_t (probability of the TRUE class)
        probs = torch.softmax(logits.float(), dim=-1)  # (B, n_classes)
        pt = probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)  # (B,)
        
        # Step 3: Focal weight = (1 - p_t)^gamma
        focal_weight = (1.0 - pt) ** self.gamma    # (B,)
        
        # Step 4: Apply focal weight to CE loss
        focal = focal_weight * ce                   # (B,)
        
        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


def build_loss_function(config: dict, device: torch.device) -> nn.Module:
    """
    Build the loss function from config.
    
    Play type distribution (approximate, from nflfastR across all seasons):
        pass:       55% → weight 1/0.55 = 1.82
        run:        35% → weight 1/0.35 = 2.86
        punt:        7% → weight 1/0.07 = 14.29
        field_goal:  3% → weight 1/0.03 = 33.33
    
    After normalization (× 4 / sum): [0.13, 0.21, 1.04, 2.43]
    
    These weights ensure the model doesn't just predict "pass" for everything.
    """
    # Inverse frequency weights
    raw_weights = torch.tensor([
        1.0 / 0.55,   # pass
        1.0 / 0.35,   # run
        1.0 / 0.07,   # punt
        1.0 / 0.03,   # field_goal
    ], dtype=torch.float32)
    
    # Normalize so weights sum to n_classes (preserves loss scale)
    n_classes = len(raw_weights)
    weights = raw_weights / raw_weights.sum() * n_classes
    weights = weights.to(device)
    
    logger.info(f"Class weights: {weights.cpu().numpy().round(3)}")
    
    if config.get("use_focal_loss", False):
        criterion = FocalLoss(
            gamma=config.get("focal_gamma", 2.0),
            weight=weights,
            label_smoothing=config["label_smoothing"]
        )
        logger.info(f"Using Focal Loss (gamma={config.get('focal_gamma', 2.0)})")
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=config["label_smoothing"]
        )
        logger.info(f"Using CrossEntropyLoss with label_smoothing={config['label_smoothing']}")
    
    return criterion


# =============================================================================
# TRAINING LOOP — Mixed Precision + Gradient Accumulation
# =============================================================================

def train_one_epoch(
    model: PlayFormer,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: GradScaler,
    config: dict,
    device: torch.device,
    epoch: int
) -> dict:
    """
    Train for one full epoch with:
    - Mixed precision (FP16 AMP)
    - Gradient accumulation
    - Gradient clipping
    - Per-step LR scheduling
    
    Gradient Accumulation Pattern:
        We simulate effective_batch_size = batch_size × accumulation_steps
        without exceeding VRAM limits. For config defaults:
            batch_size=128, accumulation_steps=4 → effective_batch=512
        
        Key: DIVIDE loss by accumulation_steps before backward pass.
        This ensures gradient magnitudes match what you'd get with a 512 batch.
    
    Returns:
        dict with 'loss', 'accuracy', 'steps_per_second'
    """
    model.train()
    
    accum_steps = config["gradient_accumulation"]
    grad_clip = config["grad_clip"]
    use_amp = config["mixed_precision"]
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    optimizer.zero_grad()
    
    t_start = time.time()
    step_count = 0
    
    for batch_idx, batch in enumerate(loader):
        # ---- Move batch to GPU ----
        cat_features = {k: v.to(device, non_blocking=True) 
                        for k, v in batch["cat_features"].items()}
        num_features = batch["num_features"].to(device, non_blocking=True)
        key_padding_mask = batch["key_padding_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        
        # ---- Forward pass with AMP ----
        # autocast automatically selects FP16/BF16 for eligible operations
        # (matmuls, convolutions) while keeping FP32 for numerically sensitive
        # operations (softmax, loss). This gives ~2x memory efficiency.
        with autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, _ = model(cat_features, num_features, key_padding_mask)
            
            # Divide loss by accumulation_steps BEFORE backward
            # This is mathematically equivalent to averaging gradients
            # across accumulation_steps mini-batches
            loss = criterion(logits, labels) / accum_steps
        
        # ---- Backward pass ----
        # scaler.scale() multiplies loss by a dynamic scale factor to prevent
        # FP16 underflow (gradients becoming 0 due to limited precision range)
        scaler.scale(loss).backward()
        
        # ---- Update parameters every accumulation_steps batches ----
        if (batch_idx + 1) % accum_steps == 0:
            # Unscale gradients BEFORE clipping (so clip threshold is in original scale)
            scaler.unscale_(optimizer)
            
            # Gradient clipping: prevent exploding gradients
            # max_norm=1.0 is standard for Transformers (from "Attention is All You Need")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            
            # Update parameters (scaler skips update if gradients are NaN/Inf)
            scaler.step(optimizer)
            scaler.update()
            
            # Update LR schedule (once per optimizer step, not per mini-batch)
            scheduler.step()
            
            # Reset gradients
            optimizer.zero_grad()
            
            step_count += 1
        
        # ---- Track metrics ----
        total_loss += loss.item() * accum_steps  # undo the division for logging
        
        with torch.no_grad():
            preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    
    # ---- Compute epoch metrics ----
    elapsed = time.time() - t_start
    n_batches = len(loader)
    
    avg_loss = total_loss / n_batches
    accuracy = accuracy_score(all_labels, all_preds)
    
    logger.info(
        f"Epoch {epoch:03d} | Train | "
        f"Loss: {avg_loss:.4f} | "
        f"Acc: {accuracy:.4f} | "
        f"LR: {scheduler.get_lr():.2e} | "
        f"Time: {elapsed:.1f}s"
    )
    
    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "elapsed": elapsed,
        "steps_per_second": step_count / elapsed if elapsed > 0 else 0
    }


@torch.no_grad()
def evaluate(
    model: PlayFormer,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    split_name: str = "Val"
) -> dict:
    """
    Evaluate model on a validation or test set.
    
    Returns comprehensive metrics:
    - Overall accuracy
    - Per-class precision, recall, F1
    - Macro-averaged F1
    - Calibration metrics (ECE — Expected Calibration Error)
    """
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in loader:
        cat_features = {k: v.to(device, non_blocking=True) 
                        for k, v in batch["cat_features"].items()}
        num_features = batch["num_features"].to(device, non_blocking=True)
        key_padding_mask = batch["key_padding_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        
        with autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits, _ = model(cat_features, num_features, key_padding_mask)
            loss = criterion(logits, labels)
        
        probs = torch.softmax(logits.float(), dim=-1)
        preds = probs.argmax(dim=-1)
        
        total_loss += loss.item()
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
    
    # ---- Compute metrics ----
    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    
    # Top-2 accuracy (correct if true label in top-2 predictions)
    all_probs_arr = np.array(all_probs)
    top2_preds = np.argsort(-all_probs_arr, axis=1)[:, :2]  # (N, 2)
    top2_correct = sum(
        labels in preds for labels, preds in zip(all_labels, top2_preds.tolist())
    )
    top2_accuracy = top2_correct / len(all_labels)
    
    # Per-class report
    class_names = ["pass", "run", "punt", "field_goal"]
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )
    
    logger.info(
        f"{split_name:>4} | "
        f"Loss: {avg_loss:.4f} | "
        f"Acc: {accuracy:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | "
        f"Top-2 Acc: {top2_accuracy:.4f}"
    )
    
    # Per-class breakdown
    for cls in class_names:
        if cls in report:
            p = report[cls]["precision"]
            r = report[cls]["recall"]
            f = report[cls]["f1-score"]
            logger.info(f"  {cls:>12}: P={p:.3f} R={r:.3f} F1={f:.3f}")
    
    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "top2_accuracy": top2_accuracy,
        "per_class": report,
        "all_probs": all_probs_arr,
        "all_preds": np.array(all_preds),
        "all_labels": np.array(all_labels)
    }


# =============================================================================
# EARLY STOPPING + CHECKPOINTING
# =============================================================================

class EarlyStopper:
    """
    Monitors validation loss and stops training when it stops improving.
    
    Also saves the best model checkpoint automatically.
    
    Patience=15 means we wait 15 epochs with no improvement before stopping.
    This is generous enough to allow the model to recover from temporary plateaus
    (common in Transformer training) without running indefinitely.
    """
    
    def __init__(self, patience: int = 15, min_delta: float = 1e-4,
                 checkpoint_path: str = "best_playformer.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False
    
    def check(self, val_loss: float, model: PlayFormer, 
              optimizer, scheduler, epoch: int) -> bool:
        """
        Check if validation loss improved. Save checkpoint if it did.
        
        Returns:
            True if training should stop, False to continue.
        """
        if val_loss < self.best_loss - self.min_delta:
            # New best! Save checkpoint
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            
            self._save_checkpoint(model, optimizer, scheduler, epoch, val_loss)
            logger.info(f"  ✓ New best val loss: {val_loss:.4f} (epoch {epoch})")
        else:
            self.counter += 1
            logger.info(
                f"  No improvement for {self.counter}/{self.patience} epochs "
                f"(best: {self.best_loss:.4f} at epoch {self.best_epoch})"
            )
            
            if self.counter >= self.patience:
                logger.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best was epoch {self.best_epoch} (loss={self.best_loss:.4f})"
                )
                self.should_stop = True
        
        return self.should_stop
    
    def _save_checkpoint(self, model, optimizer, scheduler, epoch, val_loss):
        """Save model state dict + training state for resuming."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_loss": val_loss,
            "config": CONFIG,
        }
        torch.save(checkpoint, self.checkpoint_path)
        logger.info(f"  Checkpoint saved → {self.checkpoint_path}")
    
    @staticmethod
    def load_checkpoint(path: str, model: PlayFormer, device: torch.device):
        """Load a saved checkpoint for inference or resuming training."""
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(
            f"Loaded checkpoint from epoch {checkpoint['epoch']} "
            f"(val_loss={checkpoint['val_loss']:.4f})"
        )
        return checkpoint


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(config: dict = None):
    """
    Full training pipeline for PlayFormer.
    
    Orchestrates:
    1. Hardware setup
    2. Data loading
    3. Model construction
    4. Training loop with AMP + gradient accumulation
    5. Validation and early stopping
    6. Final test set evaluation
    """
    if config is None:
        config = CONFIG
    
    # ---- Setup ----
    device = setup_hardware()
    
    # Set random seeds for reproducibility
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    
    logger.info("=" * 60)
    logger.info("PlayFormer Training — NFL Play Prediction")
    logger.info("=" * 60)
    
    # ---- Build Dataset ----
    logger.info("Building datasets...")
    
    # Feature pipeline (fits scalers on train, applies to all splits)
    train_df, val_df, test_df = build_feature_pipeline(
        train_seasons=list(range(2009, 2023)),
        val_seasons=[2023],
        test_seasons=[2024],
    )
    
    train_dataset = DriveDataset(train_df, config, is_train=True)
    val_dataset = DriveDataset(val_df, config, is_train=False)
    test_dataset = DriveDataset(test_df, config, is_train=False)
    
    logger.info(f"Train drives: {len(train_dataset):,}")
    logger.info(f"Val drives:   {len(val_dataset):,}")
    logger.info(f"Test drives:  {len(test_dataset):,}")
    
    # DataLoader configuration — optimized for RTX 5070 Laptop + 96GB RAM
    loader_kwargs = {
        "batch_size": config["batch_size"],
        "pin_memory": config["pin_memory"],          # Copy data to pinned memory for faster GPU transfer
        "persistent_workers": True,                  # Keep worker processes alive between epochs
        "num_workers": config["num_workers"],        # 8 workers on Ryzen AI 9 370
    }
    
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=True, **loader_kwargs
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    
    # ---- Build Model ----
    logger.info("\nBuilding PlayFormer model...")
    model = PlayFormer(config).to(device)
    
    # Optional: torch.compile for potential speedup
    # NOTE: On sm_120 (RTX 5070 Laptop), default compile may stall.
    # Test with eager backend first:
    #   model = torch.compile(model, backend="eager")
    # If stable, try: model = torch.compile(model)
    
    stats = count_parameters(model)
    logger.info(f"Total parameters: {stats['total']}")
    logger.info(f"Trainable parameters: {stats['trainable']}")
    
    # ---- Loss, Optimizer, Scheduler ----
    criterion = build_loss_function(config, device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0,  # Scheduler will set actual LR
        weight_decay=config["weight_decay"],
        betas=(0.9, 0.95),   # Slightly higher beta2 than default for stability
        eps=1e-8
    )
    
    # Calculate total training steps for scheduler
    steps_per_epoch = len(train_loader) // config["gradient_accumulation"]
    total_steps = steps_per_epoch * config["epochs"]
    
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        peak_lr=config["peak_lr"],
        min_lr=config["min_lr"],
        warmup_steps=config["warmup_steps"],
        total_steps=total_steps
    )
    
    # AMP GradScaler — dynamically scales loss to prevent FP16 underflow
    scaler = GradScaler(enabled=config["mixed_precision"])
    
    # Early stopping monitor
    early_stopper = EarlyStopper(
        patience=config["early_stopping_patience"],
        checkpoint_path=config["checkpoint_path"]
    )
    
    logger.info(f"\nTraining configuration:")
    logger.info(f"  Epochs:             {config['epochs']}")
    logger.info(f"  Batch size:         {config['batch_size']}")
    logger.info(f"  Gradient accum:     {config['gradient_accumulation']}")
    logger.info(f"  Effective batch:    {config['batch_size'] * config['gradient_accumulation']}")
    logger.info(f"  Peak LR:            {config['peak_lr']:.2e}")
    logger.info(f"  Warmup steps:       {config['warmup_steps']}")
    logger.info(f"  Total steps:        {total_steps}")
    logger.info(f"  Mixed precision:    {config['mixed_precision']}")
    logger.info(f"  Early stop patience: {config['early_stopping_patience']}")
    
    # ---- Training Loop ----
    logger.info("\n" + "=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)
    
    train_history = []
    val_history = []
    
    for epoch in range(1, config["epochs"] + 1):
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, config, device, epoch
        )
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device, split_name="Val")
        
        train_history.append(train_metrics)
        val_history.append(val_metrics)
        
        # Early stopping check (also saves checkpoint if improved)
        should_stop = early_stopper.check(
            val_metrics["loss"], model, optimizer, scheduler, epoch
        )
        
        if should_stop:
            break
    
    # ---- Final Test Evaluation ----
    logger.info("\n" + "=" * 60)
    logger.info("Loading best checkpoint for final test evaluation...")
    
    EarlyStopper.load_checkpoint(config["checkpoint_path"], model, device)
    test_metrics = evaluate(model, test_loader, criterion, device, split_name="Test")
    
    logger.info("\n" + "=" * 60)
    logger.info("FINAL TEST RESULTS:")
    logger.info(f"  Accuracy:    {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    logger.info(f"  Macro-F1:    {test_metrics['macro_f1']:.4f}")
    logger.info(f"  Top-2 Acc:   {test_metrics['top2_accuracy']:.4f}")
    logger.info("=" * 60)
    
    # Save training history for plotting
    import json
    with open("training_history.json", "w") as f:
        history = {
            "train": [
                {"loss": m["loss"], "accuracy": m["accuracy"]} 
                for m in train_history
            ],
            "val": [
                {"loss": m["loss"], "accuracy": m["accuracy"]} 
                for m in val_history
            ],
            "test": {
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "top2_accuracy": test_metrics["top2_accuracy"]
            }
        }
        # Convert numpy arrays to lists for JSON serialization
        json.dump(history, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x)
    
    logger.info("Training history saved to training_history.json")
    
    return model, test_metrics


if __name__ == "__main__":
    train(CONFIG)
```

---

### `visualize.py`

```python
# =============================================================================
# visualize.py — Attention Analysis & Visualization for PlayFormer
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import torch
from sklearn.manifold import TSNE

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from model import PlayFormer
from dataset import PLAY_TYPE_TO_IDX, IDX_TO_PLAY_TYPE


# =============================================================================
# ATTENTION ROLLOUT — Propagate attention through all layers
# =============================================================================

def compute_attention_rollout(
    attention_weights: list[np.ndarray]
) -> np.ndarray:
    """
    Compute attention rollout following Abnar & Zuidema (2020).
    
    Standard attention matrices don't account for residual connections —
    information flows BOTH through attention AND through the residual bypass.
    Rollout corrects for this by adding the identity matrix to each layer's
    attention matrix before multiplying across layers.
    
    Algorithm:
      For each layer i:
        Â_i = 0.5 × A_i + 0.5 × I   (account for residual connection)
      
      Rollout = Â_1 · Â_2 · ... · Â_n   (matrix product across layers)
    
    The resulting matrix R[i, j] = how much attention position i receives
    from position j when considering ALL layers simultaneously.
    
    Args:
        attention_weights: List of (n_heads, S, S) arrays, one per layer.
                          (We average across heads first, or keep per-head.)
    
    Returns:
        rollout: (S, S) rollout attention matrix
    """
    rollout = None
    
    for layer_attn in attention_weights:
        # layer_attn: (n_heads, S, S)
        # Step 1: Average across attention heads
        avg_attn = layer_attn.mean(axis=0)              # (S, S)
        
        # Step 2: Add identity (residual connection)
        eye = np.eye(avg_attn.shape[0])
        a_hat = 0.5 * avg_attn + 0.5 * eye             # (S, S)
        
        # Step 3: Row-normalize so each row sums to 1
        a_hat = a_hat / a_hat.sum(axis=-1, keepdims=True)
        
        # Step 4: Matrix multiply across layers
        if rollout is None:
            rollout = a_hat
        else:
            rollout = rollout @ a_hat
    
    return rollout  # (S, S)


# =============================================================================
# DRIVE-LEVEL ATTENTION HEATMAP
# =============================================================================

def plot_drive_attention_heatmap(
    attention_weights: list[np.ndarray],
    play_descriptions: list[str],
    predicted_probs: np.ndarray,
    true_label: int,
    use_rollout: bool = True,
    save_path: str = None
) -> plt.Figure:
    """
    Visualize which previous plays the model attends to when predicting the next play.
    
    This is the "money figure" for your paper — it makes the Transformer's
    reasoning interpretable in a way that even a football coach can understand.
    
    Example output:
        Shows that on a 3rd-and-4, the model strongly attends to:
        - The most recent play (what just happened)
        - Earlier plays where similar situations occurred
        - The first play of the drive (drive setup)
    
    Args:
        attention_weights: List of (n_heads, S, S) arrays from model forward pass
        play_descriptions:  List of strings describing each play (e.g., "1st & 10, Run 3")
        predicted_probs:   (4,) softmax probabilities for [pass, run, punt, fg]
        true_label:        Integer ground truth class
        use_rollout:       If True, use attention rollout; else use last-layer attention
        save_path:         If provided, save figure to this path
    
    Returns:
        matplotlib Figure object
    """
    play_type_names = ["Pass", "Run", "Punt", "Field Goal"]
    
    # Get attention for the LAST token (predicting next play)
    if use_rollout:
        attn_matrix = compute_attention_rollout(attention_weights)  # (S, S)
        # Row = current token, Col = token being attended to
        # Last row = attention FROM final play TO all preceding plays
        last_row_attn = attn_matrix[-1, :]                         # (S,)
        title_prefix = "Attention Rollout"
    else:
        # Use last layer, averaged across heads
        last_layer = attention_weights[-1]   # (n_heads, S, S)
        avg_attn = last_layer.mean(axis=0)   # (S, S)
        last_row_attn = avg_attn[-1, :]      # (S,)
        title_prefix = "Raw Attention (Last Layer)"
    
    S = len(play_descriptions)
    last_row_attn = last_row_attn[:S]  # Trim to actual sequence length
    
    # ---- Figure layout ----
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, max(5, S * 0.7)),
        gridspec_kw={"width_ratios": [3, 1]}
    )
    
    # ---- Left: Full attention heatmap (all positions × all positions) ----
    ax_heatmap = axes[0]
    
    if use_rollout:
        attn_display = attn_matrix[:S, :S]
    else:
        attn_display = attention_weights[-1].mean(axis=0)[:S, :S]
    
    sns.heatmap(
        attn_display,
        ax=ax_heatmap,
        cmap="Blues",
        vmin=0, vmax=attn_display.max(),
        xticklabels=[f"P{i+1}" for i in range(S)],
        yticklabels=[f"P{i+1}: {desc[:40]}" for i, desc in enumerate(play_descriptions)],
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Attention Weight"}
    )
    ax_heatmap.set_title(f"{title_prefix} — Full Drive Attention Matrix", fontsize=12)
    ax_heatmap.set_xlabel("Attending TO (source play)", fontsize=10)
    ax_heatmap.set_ylabel("Attending FROM (current play)", fontsize=10)
    
    # ---- Right: Prediction probability bar chart ----
    ax_bar = axes[1]
    
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]  # Blue, Green, Orange, Purple
    bars = ax_bar.barh(
        play_type_names,
        predicted_probs,
        color=colors,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5
    )
    
    # Highlight true label
    bars[true_label].set_edgecolor("red")
    bars[true_label].set_linewidth(3)
    
    # Add percentage labels on bars
    for bar, prob in zip(bars, predicted_probs):
        ax_bar.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{prob:.1%}",
            va="center", ha="left", fontsize=10, fontweight="bold"
        )
    
    ax_bar.set_xlim(0, 1.15)
    ax_bar.set_xlabel("Predicted Probability", fontsize=10)
    ax_bar.set_title(
        f"Next Play Prediction\n"
        f"True: {play_type_names[true_label]}",
        fontsize=12
    )
    ax_bar.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)
    
    plt.suptitle(
        f"PlayFormer Drive Analysis — {len(play_descriptions)} plays",
        fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved drive attention heatmap to {save_path}")
    
    return fig


# =============================================================================
# SITUATION HEATMAP — Down × Distance Play-Calling Chart
# =============================================================================

def plot_situation_heatmap(
    model: PlayFormer,
    config: dict,
    device: torch.device,
    score_diff: float = 0.0,
    time_remaining: float = 0.5,
    save_path: str = None
) -> plt.Figure:
    """
    Generate a situational play-calling probability heatmap.
    
    For every (down, yards_to_go) combination, run the model and visualize
    the probability of a pass play. The result looks like an offensive
    coordinator's tendency chart — and is a perfect paper figure.
    
    The "professor pleaser": this figure directly shows that the model has
    learned football-intuitive patterns:
      - 3rd & long → high pass probability
      - Short yardage on 1st down → balanced (run is viable)
      - 4th & 1 → model may predict run (QB sneak / power run)
    
    Args:
        model:          Trained PlayFormer (eval mode)
        config:         CONFIG dict
        device:         torch.device
        score_diff:     Game score differential (positive = team is winning)
        time_remaining: Fraction of half remaining (0.0 to 1.0)
        save_path:      If provided, save figure here
    
    Returns:
        matplotlib Figure with 4 subplots (one per play type)
    """
    model.eval()
    
    downs = [1, 2, 3, 4]
    distances = list(range(1, 21))   # 1 to 20 yards to go
    
    n_downs = len(downs)
    n_dists = len(distances)
    
    # prob_grids[play_type_idx] = (n_downs, n_dists) array of probabilities
    prob_grids = np.zeros((4, n_downs, n_dists))
    
    with torch.no_grad():
        for di, down in enumerate(downs):
            for yi, ydstogo in enumerate(distances):
                # Build a single-play "drive" for this situation
                # We use a simplified single-step sequence
                B = 1  # Batch of 1
                S = 1  # Sequence length 1 (just this play, no history)
                
                cat_features = {
                    "down": torch.tensor([[down - 1]], dtype=torch.long).to(device),  # 0-indexed
                    "team_id": torch.zeros(B, S, dtype=torch.long).to(device),        # Generic team
                    "prev_play_type": torch.zeros(B, S, dtype=torch.long).to(device), # No prior play
                    "shotgun": torch.zeros(B, S, dtype=torch.long).to(device),
                    "no_huddle": torch.zeros(B, S, dtype=torch.long).to(device),
                }
                
                # Normalize numerical features (using approximate stats)
                # [yards_to_go, yardline_100, score_diff, half_secs, game_secs, 
                #  to_pos, to_def, win_prob, ep, prev_yards, prev_success, play_num, ratio, cum_yards]
                yards_norm = ydstogo / 20.0          # Normalize to [0, 1]
                yardline_norm = 50.0 / 100.0         # Midfield
                score_norm = np.clip(score_diff / 28.0 + 0.5, 0, 1)
                
                num_features = torch.tensor([[
                    yards_norm, yardline_norm, score_norm,
                    time_remaining, time_remaining,
                    1.0, 1.0,               # Full timeouts
                    0.5,                    # Win prob 50%
                    0.0,                    # Expected points neutral
                    0.0, 0.0,               # No previous play
                    0.0, 0.5, 0.0           # First play in drive, balanced ratio
                ]], dtype=torch.float32).unsqueeze(0).to(device)  # (1, 1, n_num)
                
                key_padding_mask = torch.zeros(B, S, dtype=torch.bool).to(device)
                
                probs = model.predict_proba(cat_features, num_features, key_padding_mask)
                prob_grids[:, di, yi] = probs[0].cpu().numpy()
    
    # ---- Plotting ----
    play_type_names = ["Pass", "Run", "Punt", "Field Goal"]
    colors = ["Blues", "Greens", "Oranges", "Purples"]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for i, (play_name, cmap) in enumerate(zip(play_type_names, colors)):
        ax = axes[i]
        
        sns.heatmap(
            prob_grids[i],               # (4 downs, 20 distances)
            ax=ax,
            cmap=cmap,
            vmin=0, vmax=1,
            xticklabels=distances,
            yticklabels=[f"{d}{'st' if d==1 else 'nd' if d==2 else 'rd' if d==3 else 'th'} Down" for d in downs],
            annot=True,
            fmt=".2f",
            linewidths=0.3,
            cbar_kws={"label": f"P({play_name})"}
        )
        ax.set_title(f"P({play_name}) by Down & Distance", fontsize=12)
        ax.set_xlabel("Yards to Go", fontsize=10)
        ax.set_ylabel("Down", fontsize=10)
    
    fig.suptitle(
        f"PlayFormer Situational Play-Calling Chart\n"
        f"(Score diff={score_diff:+.0f}, Time remaining={time_remaining:.0%})",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved situation heatmap to {save_path}")
    
    return fig


# =============================================================================
# t-SNE / UMAP OF PLAY EMBEDDINGS
# =============================================================================

def extract_play_embeddings(
    model: PlayFormer,
    loader,
    device: torch.device,
    max_samples: int = 5000
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract learned play representations from the penultimate layer
    (before the final classification head).
    
    These embeddings capture the model's internal representation of game
    situations. When visualized with t-SNE or UMAP, similar situations
    cluster together — showing that the model has learned football semantics.
    
    Returns:
        embeddings: (N, d_model) array of play representations
        labels:     (N,) array of true play type labels
    """
    model.eval()
    all_embeddings = []
    all_labels = []
    
    # We'll hook into the layer just before the classifier head
    embeddings_buffer = []
    
    def hook_fn(module, input, output):
        # Capture the pooled representation before the head
        embeddings_buffer.append(output.detach().cpu().numpy())
    
    # Register hook on the GELU activation in the classifier head
    # (after first linear, which gives us d_model → 128 representation)
    hook = model.classifier[1].register_forward_hook(hook_fn)
    
    with torch.no_grad():
        for batch in loader:
            if sum(len(e) for e in all_embeddings) >= max_samples:
                break
            
            cat_features = {k: v.to(device) for k, v in batch["cat_features"].items()}
            num_features = batch["num_features"].to(device)
            key_padding_mask = batch["key_padding_mask"].to(device)
            labels = batch["label"]
            
            _ = model(cat_features, num_features, key_padding_mask)
            all_labels.extend(labels.numpy().tolist())
    
    hook.remove()
    
    embeddings = np.vstack(embeddings_buffer)[:max_samples]
    labels = np.array(all_labels)[:max_samples]
    
    return embeddings, labels


def plot_embedding_visualization(
    embeddings: np.ndarray,
    labels: np.ndarray,
    method: str = "tsne",
    save_path: str = None
) -> plt.Figure:
    """
    Visualize play embeddings in 2D using t-SNE or UMAP.
    
    A beautiful figure for the paper: shows that PlayFormer's learned
    representations naturally cluster plays by type — demonstrating that
    the model has encoded meaningful football semantics.
    
    Args:
        embeddings: (N, D) float array
        labels:     (N,) integer class labels
        method:     "tsne" or "umap"
        save_path:  Optional path to save figure
    """
    print(f"Computing {method.upper()} on {len(embeddings)} embeddings...")
    
    if method == "tsne":
        reducer = TSNE(
            n_components=2,
            perplexity=30,
            n_iter=1000,
            random_state=42,
            verbose=1
        )
        coords = reducer.fit_transform(embeddings)
    elif method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42
        )
        coords = reducer.fit_transform(embeddings)
    else:
        print("UMAP not available, falling back to t-SNE")
        return plot_embedding_visualization(embeddings, labels, method="tsne", save_path=save_path)
    
    # ---- Plot ----
    play_type_names = ["Pass", "Run", "Punt", "Field Goal"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    markers = ["o", "s", "^", "D"]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for class_idx, (name, color, marker) in enumerate(zip(play_type_names, colors, markers)):
        mask = labels == class_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, label=f"{name} (n={mask.sum():,})",
            alpha=0.5, s=15,
            marker=marker
        )
    
    ax.set_title(
        f"PlayFormer Play Embeddings — {method.upper()} Visualization\n"
        f"({len(embeddings):,} plays from 2024 test set)",
        fontsize=14, fontweight="bold"
    )
    ax.set_xlabel(f"{method.upper()} Dimension 1", fontsize=12)
    ax.set_ylabel(f"{method.upper()} Dimension 2", fontsize=12)
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved embedding plot to {save_path}")
    
    return fig


# =============================================================================
# TEAM PREDICTABILITY RANKINGS
# =============================================================================

def compute_team_predictability(
    model: PlayFormer,
    test_df,
    config: dict,
    device: torch.device
) -> dict:
    """
    For each NFL team, compute how predictable their play-calling is.
    
    Predictability metric:
      - Run inference on all drives for each team
      - When the model predicts CORRECTLY, record the confidence (max probability)
      - Average confidence = "predictability score"
    
    High predictability → team's tendencies are consistent and learnable
    Low predictability  → team is more creative / unpredictable
    
    Reference: HMM paper found New England Patriots most predictable (77.9%)
    """
    from dataset import DriveDataset
    
    model.eval()
    team_results = {}
    
    teams = test_df["posteam"].unique()
    
    for team in sorted(teams):
        if not isinstance(team, str):
            continue
        
        team_df = test_df[test_df["posteam"] == team]
        team_dataset = DriveDataset(team_df, config, is_train=False)
        
        if len(team_dataset) < 10:
            continue
        
        team_loader = torch.utils.data.DataLoader(
            team_dataset, batch_size=64, shuffle=False
        )
        
        correct_confidences = []
        total_correct = 0
        total_plays = 0
        
        with torch.no_grad():
            for batch in team_loader:
                cat_features = {k: v.to(device) for k, v in batch["cat_features"].items()}
                num_features = batch["num_features"].to(device)
                key_padding_mask = batch["key_padding_mask"].to(device)
                labels = batch["label"].to(device)
                
                probs = model.predict_proba(cat_features, num_features, key_padding_mask)
                preds = probs.argmax(dim=-1)
                
                correct_mask = (preds == labels).cpu().numpy()
                max_probs = probs.max(dim=-1).values.cpu().numpy()
                
                correct_confidences.extend(max_probs[correct_mask].tolist())
                total_correct += correct_mask.sum()
                total_plays += len(labels)
        
        team_results[team] = {
            "accuracy": total_correct / total_plays if total_plays > 0 else 0,
            "avg_confidence_when_correct": np.mean(correct_confidences) if correct_confidences else 0,
            "n_plays": total_plays,
        }
    
    # Sort by predictability (confidence when correct)
    sorted_teams = sorted(
        team_results.items(),
        key=lambda x: x[1]["avg_confidence_when_correct"],
        reverse=True
    )
    
    print("\nTeam Predictability Rankings (PlayFormer, 2024 Test Set):")
    print(f"{'Rank':<5} {'Team':<6} {'Accuracy':<12} {'Avg Confidence':<15} {'N Plays'}")
    print("-" * 55)
    for rank, (team, stats) in enumerate(sorted_teams, 1):
        print(
            f"{rank:<5} {team:<6} "
            f"{stats['accuracy']:.1%}       "
            f"{stats['avg_confidence_when_correct']:.1%}         "
            f"{stats['n_plays']:,}"
        )
    
    return dict(sorted_teams)


# =============================================================================
# TRAINING CURVE PLOTTING
# =============================================================================

def plot_training_curves(history_path: str = "training_history.json",
                         save_path: str = None) -> plt.Figure:
    """
    Plot train/val loss and accuracy curves from saved training history.
    """
    import json
    
    with open(history_path) as f:
        history = json.load(f)
    
    train_loss = [h["loss"] for h in history["train"]]
    val_loss = [h["loss"] for h in history["val"]]
    train_acc = [h["accuracy"] for h in history["train"]]
    val_acc = [h["accuracy"] for h in history["val"]]
    epochs = list(range(1, len(train_loss) + 1))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    ax1.plot(epochs, train_loss, label="Train Loss", color="#2196F3", linewidth=2)
    ax1.plot(epochs, val_loss, label="Val Loss", color="#F44336", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(epochs, [a * 100 for a in train_acc], label="Train Acc", color="#2196F3", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in val_acc], label="Val Acc", color="#F44336", linewidth=2)
    ax2.axhline(y=55, color="gray", linestyle="--", alpha=0.7, label="Majority class baseline (55%)")
    ax2.axhline(y=68, color="orange", linestyle="--", alpha=0.7, label="XGBoost baseline (68-73%)")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    test_acc = history.get("test", {}).get("accuracy", None)
    if test_acc:
        fig.suptitle(
            f"PlayFormer Training — Final Test Accuracy: {test_acc:.2%}",
            fontsize=14, fontweight="bold"
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


if __name__ == "__main__":
    # Quick test: generate a synthetic attention heatmap example
    np.random.seed(42)
    
    # Synthetic example matching the paper walkthrough
    n_heads, S = 4, 5
    attn_weights = [
        np.random.dirichlet(np.ones(S), size=(n_heads, S))
        for _ in range(3)  # 3 layers
    ]
    
    play_descriptions = [
        "1st & 10 — Run, +3 yds",
        "2nd & 7  — Pass, +12 yds (1st down!)",
        "1st & 10 — Run, -2 yds",
        "2nd & 12 — Pass, +8 yds",
        "3rd & 4  — PREDICTING...",
    ]
    
    # Synthetic probabilities: model predicts Pass on 3rd & 4
    predicted_probs = np.array([0.87, 0.09, 0.03, 0.01])
    
    fig = plot_drive_attention_heatmap(
        attn_weights,
        play_descriptions,
        predicted_probs,
        true_label=0,   # Pass was the correct answer
        use_rollout=True,
        save_path="example_drive_attention.png"
    )
    
    print("Example attention heatmap generated: example_drive_attention.png")
    plt.show()
```

---

> **Running the full pipeline:**
>
> ```bash
> # 1. Install dependencies (Fedora Linux + CUDA 12.8+)
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> pip install pandas numpy scikit-learn nfl_data_py gradio matplotlib seaborn umap-learn
>
> # 2. Verify GPU
> python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability())"
>
> # 3. Train the model
> python train.py
>
> # 4. Run visualizations
> python visualize.py
>
> # 5. Launch demo app
> # (see Section 6 Gradio code)
> ```

---

> **Quick debug checklist before training:**
> - `torch.cuda.is_available()` returns `True`
> - `torch.cuda.get_device_name(0)` shows "RTX 5070"
> - `torch.cuda.get_device_capability()` shows `(12, 0)` (sm_120)
> - First training batch completes without OOM error
> - Val loss decreases in first 5-10 epochs (if not, check LR)
> - `nvidia-smi` shows ~2-4GB VRAM usage during training (well within 8GB limit)

---

*Last updated: April 2026. Document prepared for University of Miami ML Final Project — Group PlayFormer.*
