"""Season-start market priors (prefix ``m_``) aligned to (season, player_id).

* FantasyFootballCalculator ADP for every season 2015+ (format chosen from the league's reception
  scoring; ``ppr``/``standard`` are cached for 2015-2026, ``half-ppr`` for 2026 only and falls back
  to ``ppr``): ``m_adp, m_log_adp, m_adp_sd, m_adp_rank, m_adp_pos_rank, m_adp_high, m_adp_low,
  m_adp_pct, m_has_adp`` (+ ``m_adp_filled`` = ADP with missing → 300 so tree models can split).
* For the *current* season only (2026 here): ESPN season projection (``m_espn_proj``,
  ``m_espn_proj_pos_rank``, ``m_espn_adp``, ``m_espn_prev_pts``, ``m_espn_pct_owned``) and the
  FantasyPros draft ECR (``m_ecr, m_ecr_ave, m_ecr_sd, m_ecr_pos_rank, m_ecr_tier``) with
  ``m_has_espn`` / ``m_has_ecr`` indicators. Historical rows keep NaN + indicator 0.

Rule: market features are **season-start** priors. Weekly ECR / weekly projections are never
attached to historical rows (they do not exist historically), so nothing here depends on the week.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.data.ids import PlayerIdMap
from ff.data.market import load_espn_projections, load_fantasypros_ecr, load_ffc_adp
from ff.data.nflverse import current_season, is_offline
from ff.paths import RAW_DIR
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["season_market_priors", "attach_market_features", "MARKET_COLS", "ffc_format_for", "fp_scoring_for"]

MARKET_COLS = [
    "m_adp", "m_log_adp", "m_adp_sd", "m_adp_rank", "m_adp_pos_rank", "m_adp_high", "m_adp_low", "m_adp_pct",
    "m_adp_filled", "m_has_adp",
    "m_espn_proj", "m_espn_proj_pos_rank", "m_espn_adp", "m_espn_prev_pts", "m_espn_pct_owned", "m_has_espn",
    "m_ecr", "m_ecr_ave", "m_ecr_sd", "m_ecr_pos_rank", "m_ecr_tier", "m_has_ecr",
]
_ADP_FILL = 300.0
_FFC_MIN_SEASON = 2015


def ffc_format_for(cfg: LeagueConfig) -> str:
    """FFC ADP format matching the league's reception scoring (``ppr`` / ``half`` / ``standard``)."""
    rec = cfg.points("rec")
    if rec >= 0.75:
        return "ppr"
    if rec > 0:
        return "half"
    return "standard"


def fp_scoring_for(cfg: LeagueConfig) -> str:
    """FantasyPros scoring label (``ppr`` / ``half`` / ``std``)."""
    f = ffc_format_for(cfg)
    return {"ppr": "ppr", "half": "half", "standard": "std"}[f]


def _pos_rank(df: pd.DataFrame, col: str, ascending: bool = True) -> pd.Series:
    return df.groupby("position")[col].rank(method="first", ascending=ascending)


def _adp_frame(season: int, fmt: str, ids: PlayerIdMap) -> pd.DataFrame:
    adp = load_ffc_adp(season, fmt=fmt, ids=ids)
    if adp.empty and fmt != "ppr":
        log.info("FFC %s ADP unavailable for %d; falling back to ppr", fmt, season)
        adp = load_ffc_adp(season, fmt="ppr", ids=ids)
    if adp.empty:
        return pd.DataFrame(columns=["season", "player_id"])
    a = adp[adp["player_id"].notna()].copy()
    a["adp"] = pd.to_numeric(a["adp"], errors="coerce")
    a = a[a["adp"].notna()].sort_values("adp").drop_duplicates("player_id")
    out = pd.DataFrame({
        "season": int(season), "player_id": a["player_id"].astype(object), "position": a["position"].astype(object),
        "m_adp": a["adp"].astype(float), "m_log_adp": np.log(a["adp"].astype(float).clip(lower=1.0)),
        "m_adp_sd": pd.to_numeric(a["adp_sd"], errors="coerce"),
        "m_adp_high": pd.to_numeric(a["high"], errors="coerce"), "m_adp_low": pd.to_numeric(a["low"], errors="coerce"),
    })
    out["m_adp_rank"] = out["m_adp"].rank(method="first")
    out["m_adp_pos_rank"] = _pos_rank(out, "m_adp")
    out["m_adp_pct"] = out["m_adp_rank"] / len(out)
    out["m_has_adp"] = 1.0
    return out.drop(columns=["position"])


def _espn_frame(season: int, ids: PlayerIdMap) -> pd.DataFrame:
    cached = (RAW_DIR / f"espn_projections_{season}_w0.json").exists()
    if season < current_season() and not cached:
        return pd.DataFrame(columns=["season", "player_id"])
    if is_offline() and not cached:
        return pd.DataFrame(columns=["season", "player_id"])
    e = load_espn_projections(season, week=None, ids=ids)
    if e.empty:
        return pd.DataFrame(columns=["season", "player_id"])
    e = e[e["player_id"].notna()].copy()
    e["proj_pts"] = pd.to_numeric(e["proj_pts"], errors="coerce")
    e = e.sort_values("proj_pts", ascending=False).drop_duplicates("player_id")
    out = pd.DataFrame({
        "season": int(season), "player_id": e["player_id"].astype(object), "position": e["position"].astype(object),
        "m_espn_proj": e["proj_pts"].astype(float),
        "m_espn_adp": pd.to_numeric(e["espn_adp"], errors="coerce"),
        "m_espn_prev_pts": pd.to_numeric(e["prev_season_pts"], errors="coerce"),
        "m_espn_pct_owned": pd.to_numeric(e["pct_owned"], errors="coerce"),
    })
    out["m_espn_proj_pos_rank"] = _pos_rank(out, "m_espn_proj", ascending=False).where(out["m_espn_proj"].notna())
    out["m_has_espn"] = out["m_espn_proj"].notna().astype(float)
    return out.drop(columns=["position"])


def _ecr_frame(season: int, scoring: str, ids: PlayerIdMap) -> pd.DataFrame:
    if season < current_season():
        return pd.DataFrame(columns=["season", "player_id"])
    f = load_fantasypros_ecr("draft", scoring=scoring, position=None, season=season, ids=ids)
    if f.empty and scoring != "ppr":
        f = load_fantasypros_ecr("draft", scoring="ppr", position=None, season=season, ids=ids)
    if f.empty:
        return pd.DataFrame(columns=["season", "player_id"])
    f = f[f["player_id"].notna()].copy()
    f["rank_ecr"] = pd.to_numeric(f["rank_ecr"], errors="coerce")
    f = f.sort_values("rank_ecr").drop_duplicates("player_id")
    pos_rank = f["pos_rank"].astype(object).map(lambda v: float("".join(ch for ch in str(v) if ch.isdigit()) or "nan") if isinstance(v, str) else np.nan)
    out = pd.DataFrame({
        "season": int(season), "player_id": f["player_id"].astype(object),
        "m_ecr": f["rank_ecr"].astype(float), "m_ecr_ave": pd.to_numeric(f["rank_ave"], errors="coerce"),
        "m_ecr_sd": pd.to_numeric(f["rank_std"], errors="coerce"), "m_ecr_pos_rank": pos_rank,
        "m_ecr_tier": pd.to_numeric(f["tier"], errors="coerce"),
    })
    out["m_has_ecr"] = 1.0
    return out


def season_market_priors(seasons: Iterable[int], cfg: LeagueConfig, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Season-start market priors per (season, player_id) — :data:`MARKET_COLS` (see module docstring)."""
    ids = ids or PlayerIdMap.load()
    fmt = ffc_format_for(cfg)
    scoring = fp_scoring_for(cfg)
    frames = []
    for season in sorted({int(s) for s in seasons}):
        parts = []
        if season >= _FFC_MIN_SEASON:
            parts.append(_adp_frame(season, fmt, ids))
        parts.append(_espn_frame(season, ids))
        parts.append(_ecr_frame(season, scoring, ids))
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        m = parts[0]
        for p in parts[1:]:
            m = m.merge(p, on=["season", "player_id"], how="outer")
        frames.append(m)
    if not frames:
        return pd.DataFrame(columns=["season", "player_id"] + MARKET_COLS)
    out = pd.concat(frames, ignore_index=True)
    for c in MARKET_COLS:
        if c not in out.columns:
            out[c] = np.nan
    for c in ("m_has_adp", "m_has_espn", "m_has_ecr"):
        out[c] = out[c].fillna(0.0)
    out["m_adp_filled"] = out["m_adp"].fillna(_ADP_FILL)
    return out[["season", "player_id"] + MARKET_COLS].drop_duplicates(["season", "player_id"]).reset_index(drop=True)


def attach_market_features(df: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    """Left-join :data:`MARKET_COLS` by ``(season, player_id)``; indicators default to 0, ``m_adp_filled`` to 300.

    Seasons before 2015 (no ADP feed) keep NaN in every ``m_`` column except the indicators.
    """
    base = df.drop(columns=[c for c in MARKET_COLS if c in df.columns])
    keys = base[["season", "player_id"]].copy()
    keys["player_id"] = keys["player_id"].astype(object)
    pri = priors[["season", "player_id"] + [c for c in MARKET_COLS if c in priors.columns]].copy()
    pri["player_id"] = pri["player_id"].astype(object)
    out = keys.merge(pri, on=["season", "player_id"], how="left")
    out.index = base.index
    for c in MARKET_COLS:
        if c not in out.columns:
            out[c] = np.nan
    covered = out["season"] >= _FFC_MIN_SEASON
    for c in ("m_has_adp", "m_has_espn", "m_has_ecr"):
        out[c] = out[c].fillna(0.0).where(covered, np.nan)
    out["m_adp_filled"] = out["m_adp_filled"].fillna(_ADP_FILL).where(covered, np.nan)
    return pd.concat([base, out[MARKET_COLS].astype("float32")], axis=1)
