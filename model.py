"""PlayFormer model — FT-Transformer with causal temporal Transformer."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CONFIG


# ---------------------------------------------------------------------------
# Play Embedding (categorical + numerical -> d_model)
# ---------------------------------------------------------------------------

class PlayEmbedding(nn.Module):
    """Tokenize each play's features into a d_model-dimensional vector."""

    def __init__(self, config: dict = CONFIG):
        super().__init__()
        # Categorical embeddings
        self.down_emb = nn.Embedding(config["down_vocab"], config["down_emb_dim"])
        self.team_emb = nn.Embedding(config["team_vocab"], config["team_emb_dim"])
        self.prev_play_emb = nn.Embedding(config["prev_play_vocab"], config["prev_play_emb_dim"])
        self.formation_emb = nn.Embedding(config["formation_vocab"], config["formation_emb_dim"])
        self.no_huddle_emb = nn.Embedding(config["no_huddle_vocab"], config["no_huddle_emb_dim"])
        self.qtr_emb = nn.Embedding(config["qtr_vocab"], config["qtr_emb_dim"])

        cat_dim = (config["down_emb_dim"] + config["team_emb_dim"] +
                   config["prev_play_emb_dim"] + config["formation_emb_dim"] +
                   config["no_huddle_emb_dim"] + config["qtr_emb_dim"])  # 88

        # Numerical MLP: BatchNorm -> Linear -> GELU
        n_num = config["n_numerical"]  # 15
        num_hidden = config["numerical_hidden"]  # 64
        self.num_bn = nn.BatchNorm1d(n_num)
        self.num_proj = nn.Sequential(
            nn.Linear(n_num, num_hidden),
            nn.GELU(),
        )

        # Final projection: concat(cat, num) -> d_model
        total_dim = cat_dim + num_hidden  # 80 + 64 = 144
        d_model = config["d_model"]  # 256
        self.projection = nn.Linear(total_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, cat_feats: torch.Tensor, num_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cat_feats: (B, T, 6) int64 — [down, team, prev_play, formation, no_huddle, qtr]
            num_feats: (B, T, 23) float32
        Returns:
            (B, T, d_model)
        """
        B, T, _ = cat_feats.shape

        # Categorical embeddings
        cat_parts = [
            self.down_emb(cat_feats[:, :, 0]),       # (B, T, 16)
            self.team_emb(cat_feats[:, :, 1]),        # (B, T, 32)
            self.prev_play_emb(cat_feats[:, :, 2]),   # (B, T, 16)
            self.formation_emb(cat_feats[:, :, 3]),   # (B, T, 8)
            self.no_huddle_emb(cat_feats[:, :, 4]),   # (B, T, 8)
            self.qtr_emb(cat_feats[:, :, 5]),         # (B, T, 8)
        ]
        cat_vec = torch.cat(cat_parts, dim=-1)  # (B, T, 88)

        # Numerical: reshape for BatchNorm1d then back
        num_flat = num_feats.reshape(B * T, -1)       # (B*T, 23)
        num_flat = self.num_bn(num_flat)               # (B*T, 23)
        num_vec = self.num_proj(num_flat)              # (B*T, 64)
        num_vec = num_vec.reshape(B, T, -1)            # (B, T, 64)

        # Concat + project
        combined = torch.cat([cat_vec, num_vec], dim=-1)  # (B, T, 152)
        x = self.projection(combined)                      # (B, T, 256)
        x = self.layer_norm(x)
        return x


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal PE (no learned parameters)."""

    def __init__(self, d_model: int, max_len: int = 20, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model) -> (B, T, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# PlayFormer
# ---------------------------------------------------------------------------

class PlayFormer(nn.Module):
    """Two-level Transformer for NFL play-type prediction."""

    def __init__(self, config: dict = CONFIG):
        super().__init__()
        self.config = config
        d_model = config["d_model"]
        max_seq_len = config["max_seq_len"]

        # Feature tokenization
        self.embedding = PlayEmbedding(config)

        # Positional encoding
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model, max_len=max_seq_len, dropout=config["dropout"]
        )

        # Temporal Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=False,  # Post-norm
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config["n_layers"],
        )
        # Stochastic depth (DropPath): linearly-scaled per-layer skip probability.
        # Rate 0.0 means standard behavior (use nn.TransformerEncoder forward).
        self.drop_path_rate = config.get("drop_path_rate", 0.0)
        if self.drop_path_rate > 0:
            n_layers = config["n_layers"]
            self.drop_path_probs = [
                self.drop_path_rate * i / max(1, n_layers - 1) for i in range(n_layers)
            ]

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

        # Dual classification heads (gradient-isolated pass/run from punt/FG)
        # Action head: {play=0, punt=1, field_goal=2}
        self.action_head = nn.Sequential(
            nn.Linear(d_model, config["head_hidden"]),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["head_hidden"], 3),
        )
        # Play head: {pass=0, run=1} (only trained on pass/run examples)
        self.play_head = nn.Sequential(
            nn.Linear(d_model, config["head_hidden"]),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["head_hidden"], config["head_hidden"]),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["head_hidden"], 2),
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _generate_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular causal mask: True above diagonal (positions to block)."""
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(
        self,
        cat_feats: torch.Tensor,
        num_feats: torch.Tensor,
        padding_mask: torch.Tensor,
        return_heads: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            cat_feats:    (B, T, 6)  int64
            num_feats:    (B, T, N)  float32
            padding_mask: (B, T)     bool (True = padding)
            return_heads: if True, also return raw head logits for training
        Returns:
            logits: (B, T, 4) combined log-probabilities
            (optional) action_logits: (B, T, 3), play_logits: (B, T, 2)
        """
        B, T, _ = cat_feats.shape

        # 1. Embed
        x = self.embedding(cat_feats, num_feats)  # (B, T, d_model)

        # 2. Add positional encoding
        x = self.pos_encoding(x)

        # 3. Build causal mask
        causal_mask = self._generate_causal_mask(T, x.device)

        # 4. Transformer encoder (with optional stochastic depth)
        if self.drop_path_rate > 0 and self.training:
            for layer, p in zip(self.transformer.layers, self.drop_path_probs):
                if p > 0 and torch.rand((), device=x.device).item() < p:
                    continue  # skip layer entirely (identity)
                x = layer(x, src_mask=causal_mask, src_key_padding_mask=padding_mask)
        else:
            x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)

        # 5. Final LayerNorm
        x = self.final_norm(x)

        # 6. Dual-head classification
        action_logits = self.action_head(x)  # (B, T, 3) play/punt/FG
        play_logits = self.play_head(x)      # (B, T, 2) pass/run

        # Combine into 4-class log-probabilities
        # softmax(log_probs) recovers true probabilities (evaluate.py compatible)
        action_lp = F.log_softmax(action_logits, dim=-1)
        play_lp = F.log_softmax(play_logits, dim=-1)

        combined = torch.empty(B, T, 4, device=x.device, dtype=x.dtype)
        combined[:, :, 0] = action_lp[:, :, 0] + play_lp[:, :, 0]  # P(play)*P(pass|play)
        combined[:, :, 1] = action_lp[:, :, 0] + play_lp[:, :, 1]  # P(play)*P(run|play)
        combined[:, :, 2] = action_lp[:, :, 1]                      # P(punt)
        combined[:, :, 3] = action_lp[:, :, 2]                      # P(FG)

        if return_heads:
            return combined, action_logits, play_logits
        return combined

    def get_embeddings(
        self,
        cat_feats: torch.Tensor,
        num_feats: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns pre-classifier representations for t-SNE."""
        B, T, _ = cat_feats.shape
        x = self.embedding(cat_feats, num_feats)
        x = self.pos_encoding(x)
        causal_mask = self._generate_causal_mask(T, x.device)
        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        x = self.final_norm(x)
        return x  # (B, T, d_model)


# ---------------------------------------------------------------------------
# Attention Extractor (hooks into MultiheadAttention)
# ---------------------------------------------------------------------------

class AttentionExtractor:
    """Register forward hooks to capture attention weights from MHA layers."""

    def __init__(self, model: PlayFormer):
        self.model = model
        self.attention_weights = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for layer in self.model.transformer.layers:
            hook = layer.self_attn.register_forward_hook(self._hook_fn)
            self.hooks.append(hook)

    def _hook_fn(self, module, input, output):
        # nn.MultiheadAttention returns (attn_output, attn_weights)
        # attn_weights: (B, T, T) when average_attn_weights=True (default)
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            self.attention_weights.append(output[1].detach().cpu())

    def get_weights(self) -> list[torch.Tensor]:
        """Returns list of (B, T, T) tensors, one per layer."""
        return self.attention_weights

    def clear(self):
        self.attention_weights = []

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove_hooks()


def enable_attention_output(model: PlayFormer):
    """Set need_weights=True on all MHA layers for attention extraction."""
    for layer in model.transformer.layers:
        layer.self_attn._orig_forward = layer.self_attn.forward

        def make_wrapper(sa):
            orig = sa.forward
            def wrapper(*args, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = True
                return orig(*args, **kwargs)
            return wrapper

        layer.self_attn.forward = make_wrapper(layer.self_attn)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = PlayFormer(CONFIG)
    print(f"PlayFormer parameters: {count_parameters(model):,}")

    # Smoke test
    B, T = 4, CONFIG["max_seq_len"]
    cat = torch.randint(0, 2, (B, T, 6))
    num = torch.randn(B, T, CONFIG["n_numerical"])
    pad = torch.zeros(B, T, dtype=torch.bool)
    pad[:, -5:] = True  # last 5 positions are padding

    logits = model(cat, num, pad)
    print(f"Combined output shape: {logits.shape}")  # (4, 20, 4)

    # Test dual-head output
    combined, action, play = model(cat, num, pad, return_heads=True)
    print(f"Action head shape: {action.shape}")  # (4, 20, 3)
    print(f"Play head shape: {play.shape}")       # (4, 20, 2)

    # Test attention extraction
    enable_attention_output(model)
    with AttentionExtractor(model) as extractor:
        _ = model(cat, num, pad)
        weights = extractor.get_weights()
        print(f"Attention layers: {len(weights)}, shape: {weights[0].shape}")
