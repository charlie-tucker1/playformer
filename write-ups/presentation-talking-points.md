# PlayFormer — Presentation Talking Points

Speaker notes for a ~20-minute class talk. Use alongside the hero diagram
(`playformer-presentation.drawio`, page 1) and the deep-dive PDF for any
technical details students ask about.

---

## Context & framing

- **Audience**: ML class, comfortable with classification and basic neural
  nets; NOT assumed to know transformers, attention, or positional encoding.
- **Goal**: they walk away understanding *what PlayFormer is*, *why the
  design choices make sense given the problem*, and *how well it works*.
  Not: all the training-recipe tricks.
- **Core narrative**: this is a transformer, but a small, domain-specific
  one — so every architectural choice is motivated by the football problem.
  Lean into the football story; keep transformer internals to the minimum.

## The one-line pitch

> PlayFormer is a causal-attention Transformer that predicts the next NFL
> offensive play — pass, run, punt, or field goal — from the history of
> plays in the current drive.

---

## Slide-by-slide plan

### Slide 1 — Title / Hook  (~1:30)

**What to show**: project title + one frozen game state. Something like:
*"3rd & 4 at the Chiefs 35, 2:11 left in Q4, down 3, previous two plays
were both runs."*

**What to say**:
- "Pass or run? Hands up for pass." (Get the room involved.)
- "Now, humans at this only beat ~60%. Coaches do a bit better. Let's see
  how a neural net does — and more importantly, *what shape the problem
  forces the architecture to take.*"

**Why open this way**: an ML class has heard "transformer" a hundred times.
Giving them an audience-specific task puts them in the model's shoes.

---

### Slide 2 — Why this isn't trivial  (~1:30)

**Core message**: plays aren't independent. History matters.

**Talking points**:
- If a team just ran twice and got stuffed, are they running again? Probably
  not — they'd pass.
- A model that only sees the *current* state is throwing away the sequence.
- So: we need a **sequence model** that conditions on the drive history.

**Transition**: "Once you say 'sequence model', the modern go-to is a
transformer. Let's talk about why."

---

### Slide 3 — Why a Transformer  (~2:30)

**Core message**: each play can look at every earlier play and decide which
ones are relevant — learned, data-dependent weighting.

**One-slide attention intuition** (keep this high level):
- RNNs: read plays one at a time, have a recency bias, train slowly.
- MLPs: no temporal structure.
- Transformers: each play **attends** to every earlier play in parallel, and
  *learns* how much weight to put on each one. Like asking every prior play
  "how similar is your situation to mine?" and combining their answers.

**What to say on stage**:
- "The big difference is the weighting is *learned*. An RNN forgets at a
  fixed rate; a transformer can put 90% weight on play 1 and 10% on play 4
  if that's what the data says."

**What to skip**: Q/K/V matrices, scaled dot-product, multi-head math.
A single sentence is enough: *"We use 4 attention heads so the model can
look at 4 different kinds of similarity in parallel."*

---

### Slide 4 — The model  (THE HERO DIAGRAM)  (~5:00)

**What to show**: page 1 of `playformer-presentation.drawio`.

Walk through the diagram top to bottom, ~1 min per section.

**Top: Drive history**
> "Input is the drive so far — up to 20 plays. Each play carries a bundle
> of features: down, yards to go, score differential, clock, field position,
> formation, what the previous play was."

**Section 1: Tokenize**
> "First we turn each play into a single 256-dimensional vector. Categorical
> fields — down, team, formation — go through learned embeddings, like a
> tiny word-embedding table. Numerical fields — yards, time, score — go
> through a small MLP. We concatenate and project to 256. Then we add
> **positional encoding** so the model knows play 1 came before play 2."

**Section 2: Transformer**
> "Three identical transformer layers. Each layer does two things: causal
> self-attention, where each play attends to prior plays only — we'll come
> back to 'causal' — and a feed-forward network that refines each play's
> representation. Residual connections and layer norms between sub-layers."

**Section 3: Dual heads**
> "We read the final play's vector — the one whose prediction we actually
> want — and send it through two classification heads. One predicts
> {play, punt, FG}; the other predicts {pass, run}. We'll cover why two."

**Bottom: Output**
> "Chain-rule combines them into a 4-way distribution. We'll unpack that on
> a later slide."

**What to emphasize**: the *flow*. Students should leave this slide able to
recite: *inputs → tokenize → transformer stack → dual heads → output*.

**What NOT to emphasize**: tensor shapes, dropout, layer norm placement.

---

### Slide 5 — Causal attention  (~2:30)

**What to show**: page 2 of `playformer-presentation.drawio`.

**Core message**: the model trains on the whole drive at once, but we
*mask* it so each play can't cheat by peeking at future plays.

**Talking points**:
- Point at Play 4 on the diagram: "When the model computes Play 4's
  representation, it can look at plays 1, 2, 3 — and itself. It cannot
  look at plays 5 onward."
- Show the mask matrix: "Lower-triangular pattern. Green cells are
  allowed; gray are blocked. Every row follows the same rule."
- "Why mask instead of just feeding plays one at a time? **Parallelism.**
  In one forward pass we compute predictions for every play in the drive,
  and gradients flow back through all of them. Without the mask, we'd be
  cheating — play 3's prediction would use play 5 as a hint. With the mask,
  training-time behavior matches inference-time behavior exactly."
- "This is the same trick GPT uses for next-word prediction. We're just
  swapping 'words' for 'plays'."

**Why this slide matters pedagogically**: causal masking is one of the most
leverageable concepts in modern ML. Students who leave understanding it have
gained a real tool, not a trivia point.

---

### Slide 6 — Dual-head factorization  (~2:30)

**What to show**: page 3 of `playformer-presentation.drawio`.

**Core message**: split the easy/rare decisions from the hard/frequent one.

**Talking points**:
- Point at the class distribution: punt + FG make up ~10% of plays. Pass
  + run make up ~90%.
- Punt and FG are *rare but easy*: 4th down + yard line + score tells you
  almost everything. We hit >99% on these.
- Pass vs. run is *frequent and hard*: ~73–75% accuracy — close to the
  ceiling for what's predictable from pre-snap state.
- If we used one big 4-way softmax, the abundant-but-easy punt/FG gradients
  would dominate training and dilute the pass/run signal.
- **The fix**: two heads.
  - Action head: `{play, punt, FG}` — trained on everything.
  - Play head: `{pass, run}` — *only* trained on plays where the team
    actually ran or threw. Punts and FGs don't contribute gradients to it.
- Chain rule at inference: `P(pass) = P(play) × P(pass | play)`.

**Why this slide matters pedagogically**: this is a clean example of
**problem-shaped architectural design**. Call it out explicitly — it's the
kind of thing they can steal for their own projects.

---

### Slide 7 — Data & the leakage story  (~2:00)

**Core message**: every feature must represent pre-snap information. This
is the single hardest thing to get right in a project like this.

**Talking points**:
- Data source: nflfastR play-by-play + participation data (formations,
  defenders in box).
- Splits: train 2006–2022, validate 2023, test 2024 — **time-based**, not
  random. We predict next season from prior seasons.
- **The leakage story**:
  - Naive feature list includes columns like `pass_attempt`, `rush_yards`,
    `cp` (completion probability). These are *post-snap*.
  - A model trained on them hits ~0.95 F1 and is worthless.
  - Sneakier: `xpass` is nflfastR's own expected-pass rate — it's literally
    another model's answer to the same question.
  - Our audit: every feature has to be "information the coach has at the
    snap." Pre-game weather, yes. Whether the pass completed, no.
- Takeaway: **a model's evaluation number is only as honest as its feature
  hygiene.**

**Why this slide matters pedagogically**: leakage is a career-long trap.
Every ML student will encounter it. A concrete story like this lands better
than a textbook warning.

---

### Slide 8 — Results  (~1:30)

**Core message**: ~0.86 macro F1, ~76% overall accuracy.

**Key numbers to show**:
- Overall accuracy: ~76%
- Macro F1: ~0.86 (averaged across the 4 classes)
- Per-class accuracy:
  - Pass: ~73%
  - Run: ~74%
  - Punt: ~99%
  - Field goal: ~99%

**What to say**:
- Baselines to contextualize:
  - Random 4-way: 25%
  - Always-predict-pass: ~58% (since pass is the mode)
  - PlayFormer: ~76%
- The *real* signal is pass vs. run at 73–75%. That's the contested,
  interesting decision and we're well above the 58% frequency baseline.
- Punt/FG at 99% confirms the dual-head design: it nails the rare classes
  without wasting capacity on them.

---

### Slide 9 — Live demo  (~3:00)

**What to show**: `app.py` (Gradio interface, `demo_drives.pt` loaded).

**Demo plan**:
1. Load a random 2024 test drive.
2. Walk through play-by-play: show how the predicted distribution
   evolves as the drive extends.
3. **Ideal**: find a drive where the prediction *flips* (e.g., after two
   failed runs, the model shifts to pass). That's the sequence model
   earning its keep.
4. Optional: show the attention weights for one play. "See how this token
   puts most of its weight on the 3rd-and-short two plays back? That's
   the model saying 'this situation is similar to one I saw earlier.'"

**What to have queued up**: 2–3 drives pre-selected in case the random
one is boring. (Your `find_best_drives.py` already ranks them — pick
from the interesting end.)

---

### Slide 10 — Takeaways  (~1:00)

Three bullets:

1. **Transformers aren't just for text.** Any sequential decision problem
   — ordered plays, clicks, medical visits, financial transactions — is
   fair game with the right input framing.
2. **Problem-shaped design wins.** Causal masking because football is
   causal. Dual heads because the class structure is asymmetric. Pre-snap
   features because leakage destroys evaluation.
3. **Small + well-scoped > big + generic.** PlayFormer is a few million
   parameters with a crisp input schema. Works better than dumping
   everything into a bigger model with fuzzy inputs.

---

## Likely Q&A — prepped answers

**"What *is* attention, exactly?"**
> A learned, input-dependent weighted sum. Each output position decides,
> for itself, how much to weight each input position, using a softmax over
> similarity scores. The weights change with every input — that's what
> makes it different from a fixed convolution or RNN recurrence.

**"Why not an RNN or LSTM?"**
> Three reasons. First, RNNs are sequential so they train slowly.
> Second, on short sequences (~20 plays) the parallelism of attention is
> a huge win. Third, the *uniform* access pattern — each play can attend
> equally well to any prior play — avoids the recency bias RNNs get.

**"Why 20 plays max?"**
> NFL drives rarely exceed 15 plays. 20 covers essentially all of them.
> We pad shorter drives and use a padding mask so the attention ignores
> the padded positions.

**"How do you handle the first play of a drive (no history)?"**
> It still produces a prediction — just based entirely on pre-snap state
> and game context, no sequence signal. The transformer gracefully
> degrades.

**"Isn't pass vs. run just ~50/50?"**
> Closer to 58/42 league-wide. But with pre-snap state (down, distance,
> time), it shifts a lot — third-and-long is 80%+ pass, for instance.
> The model gets from 58% (frequency baseline) to ~74%.

**"What made the biggest difference in performance?"**
> Honest answer: feature engineering and the dual-head design. Training
> tricks (label smoothing, R-Drop, EMA) were small single-digit-percent
> boosts stacked together. The architectural decisions moved the
> per-class accuracies by a lot more.

**"Could this be used in-game?"**
> Latency is fine — milliseconds per forward pass. The bottleneck would
> be feeding pre-snap features fast enough. Betting tools already do
> things like this.

**"Did you try other architectures?"**
> [If you did] Mention briefly — a simple MLP baseline without sequence
> info, a GRU baseline, etc. If not, be honest: "Transformer was the
> first thing I reached for because the drive-as-sequence framing is so
> natural. An RNN baseline would be a good ablation."

**"Why focal loss / EMA / R-Drop?"**
> [If asked] These are standard training regularizers. Focal loss
> down-weights easy examples so the model focuses on hard ones. EMA
> averages model weights over training for smoother generalization.
> R-Drop adds a consistency loss between two dropout samples. Each
> gave small gains; I can dig into any one if there's time.

---

## Cut list — things to SKIP unless asked

These eat time and don't move the story:

- AdamW optimizer, betas, weight decay
- Warmup + cosine LR schedule
- Gradient accumulation, AMP / mixed precision
- Focal loss, label smoothing, R-Drop, EMA, stochastic depth
- Specific list of all 23 numerical features
- The `AttentionExtractor` hook code
- Per-team embedding dimension choices
- Post-norm vs. pre-norm transformer debate

If a student asks, you have the deep-dive PDF. On stage, skip.

---

## Rehearsal priorities

Practice these three in front of a mirror:

1. **The causal-mask explanation.** Someone always asks "wait, why do we
   need a mask?" Have the parallelism-during-training answer crisp.

2. **The dual-head story.** This is where you sound like someone who
   designed the model intentionally instead of copy-pasting one.

3. **The leakage slide.** Have one concrete bad feature in your back
   pocket (`xpass` is a great one). It'll get asked.

## Timing flex

- Target: 20 minutes + Q&A.
- Flex room: slide 3 (Transformer background) — can shrink to 90s if the
  class is already comfortable.
- Anchor: the hero diagram (slide 4) is worth its full 5 minutes. Don't
  rush it.
- If you're behind, cut slide 10's third bullet and the live demo from 3
  minutes to 2.
