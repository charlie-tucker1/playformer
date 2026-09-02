"""Shared DataFrame contracts (see DESIGN.md §2)."""

from __future__ import annotations

import pandas as pd

POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
POSITION_ALIASES = {"FB": "RB", "HB": "RB", "DEF": "DST", "D/ST": "DST", "PK": "K", "D": "DST"}

# Player-week table keys (features/player_week.py)
PLAYER_WEEK_KEYS = ["player_id", "season", "week"]
PLAYER_WEEK_REQUIRED = PLAYER_WEEK_KEYS + [
    "name", "position", "team", "opponent", "game_id", "home", "season_type", "gameday", "fp",
]

# ProjectionTable columns (DESIGN.md §2.4). week == 0 -> season-long row.
PROJ_KEYS = ["player_id", "season", "week"]
PROJ_COLS = PROJ_KEYS + [
    "name", "position", "team", "opponent",
    "p_play", "mean", "mean_if_play", "sd",
    "q10", "q25", "q50", "q75", "q90",
    "games", "fppg", "source",
]
PROJ_NUMERIC = ["p_play", "mean", "mean_if_play", "sd", "q10", "q25", "q50", "q75", "q90", "games", "fppg"]


def normalize_position(pos: str | None) -> str | None:
    if pos is None or (isinstance(pos, float) and pd.isna(pos)):
        return None
    p = str(pos).upper().strip()
    p = POSITION_ALIASES.get(p, p)
    return p if p in POSITIONS else None


def dst_player_id(team: str) -> str:
    return f"DST_{team}"


def empty_projection_table() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in PROJ_COLS})
    for c in ["player_id", "name", "position", "team", "opponent", "source"]:
        df[c] = df[c].astype("object")
    df["season"] = df["season"].astype("int64")
    df["week"] = df["week"].astype("int64")
    return df


def validate_projection_table(df: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Check required columns, fill optional ones, assert quantile monotonicity."""
    missing = [c for c in PROJ_KEYS + ["position", "mean"] if c not in df.columns]
    if missing:
        raise ValueError(f"ProjectionTable missing columns: {missing}")
    out = df.copy()
    for c in PROJ_COLS:
        if c not in out.columns:
            out[c] = None
    if out["p_play"].isna().any():
        out["p_play"] = out["p_play"].fillna(1.0)
    if out["mean_if_play"].isna().any():
        mip = out["mean"] / out["p_play"].clip(lower=1e-6)
        out["mean_if_play"] = out["mean_if_play"].fillna(mip)
    if out["q50"].isna().any():
        out["q50"] = out["q50"].fillna(out["mean_if_play"])
    if out["sd"].isna().any():
        out["sd"] = out["sd"].fillna(0.45 * out["mean_if_play"].abs() + 1.0)
    if out["source"].isna().any():
        out["source"] = out["source"].fillna("model")
    for c in PROJ_NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["season"] = out["season"].astype(int)
    out["week"] = out["week"].astype(int)
    if strict:
        qs = ["q10", "q25", "q50", "q75", "q90"]
        have = out[qs].notna().all(axis=1)
        if have.any():
            q = out.loc[have, qs].to_numpy()
            if (q[:, 1:] < q[:, :-1] - 1e-9).any():
                raise ValueError("ProjectionTable quantiles must be non-decreasing (q10<=q25<=q50<=q75<=q90)")
        if out.duplicated(PROJ_KEYS).any():
            raise ValueError("ProjectionTable has duplicate (player_id, season, week) rows")
    return out[PROJ_COLS + [c for c in out.columns if c not in PROJ_COLS]]
