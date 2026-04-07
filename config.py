"""PlayFormer configuration- Defines all hyperparameters and settings for the model, training, and data processing."""

CONFIG = {
    # === Model ===
    "d_model": 256,
    "n_heads": 4,               # d_head = 64
    "n_layers": 3,
    "d_ff": 512,                # 2 * d_model
    "dropout": 0.15,
    "max_seq_len": 20,

    # Categorical embeddings
    "down_vocab": 4,        "down_emb_dim": 16,
    "team_vocab": 32,       "team_emb_dim": 32,
    "prev_play_vocab": 5,   "prev_play_emb_dim": 16,
    "formation_vocab": 4,   "formation_emb_dim": 8,   # SHOTGUN/UNDER CENTER/PISTOL/unknown
    "no_huddle_vocab": 2,   "no_huddle_emb_dim": 8,
    "qtr_vocab": 5,         "qtr_emb_dim": 8,         # Q1-Q4 + OT
    # Total cat dim: 16 + 32 + 16 + 8 + 8 + 8 = 88

    # Numerical features
    "n_numerical": 24,
    "numerical_hidden": 64,
    # Projection: Linear(88 + 64 = 152, 256)

    # Classification
    "n_classes": 4,             # pass=0, run=1, punt=2, field_goal=3
    "head_hidden": 128,

    # === Training ===
    "batch_size": 128,
    "gradient_accumulation_steps": 4,  # effective batch = 512
    "epochs": 50,
    "peak_lr": 3e-4,
    "min_lr": 1e-6,
    "warmup_steps": 2000,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "label_smoothing": 0.1,
    "patience": 15,

    # === Data ===
    "train_seasons": list(range(2016, 2023)),  # 2016-2022 (participation data available)
    "val_season": 2023,
    "test_season": 2024,
    "data_cache_dir": "data/raw",
    "min_drive_len": 2,

    # === Hardware (auto-detect but defaults for RTX 5070) ===
    "num_workers": 8,
    "pin_memory": True,
    "persistent_workers": True,
    "prefetch_factor": 4,
    "seed": 42,
}

# Label mapping
PLAY_TYPE_MAP = {"pass": 0, "run": 1, "punt": 2, "field_goal": 3}
PLAY_TYPE_NAMES = {v: k for k, v in PLAY_TYPE_MAP.items()}

# Sequential feature mapping (for prev_play_type)
SEQ_MAP = {"pass": 1, "run": 2, "punt": 3, "field_goal": 4}  # 0 = no previous / padding

# Team name -> index mapping (built at runtime from data)
# Reserved: 0 = unknown/padding
