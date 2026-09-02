"""Vectorised fantasy-point computation for any :class:`ff.config.LeagueConfig`.

Works directly on nflverse ``stats_player_week`` rows (offense + kicking columns
are present on every row, zero for non-kickers) and on ``stats_team_week``
rows for team defenses. Scoring keys follow Sleeper naming (see config.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ff.config import LeagueConfig


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def _tier_points(values: pd.Series, tiers: list[tuple[int, int, float]]) -> pd.Series:
    out = pd.Series(0.0, index=values.index)
    if not tiers:
        return out
    v = values.fillna(0).astype(float)
    for lo, hi, pts in tiers:
        out = out.where(~((v >= lo) & (v <= hi)), pts)
    return out


# ---------------------------------------------------------------------------
# Offense + kicking (player rows)
# ---------------------------------------------------------------------------

def offense_points(df: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """Fantasy points from passing/rushing/receiving/fumble/bonus rules."""
    s = cfg.points
    pass_yd = _num(df, "passing_yards"); rush_yd = _num(df, "rushing_yards"); rec_yd = _num(df, "receiving_yards")
    att = _num(df, "attempts"); cmp_ = _num(df, "completions"); rec = _num(df, "receptions")
    pts = (
        s("pass_yd") * pass_yd
        + s("pass_td") * _num(df, "passing_tds")
        + s("pass_int") * _num(df, "passing_interceptions")
        + s("pass_2pt") * _num(df, "passing_2pt_conversions")
        + s("pass_cmp") * cmp_
        + s("pass_att") * att
        + s("pass_inc") * (att - cmp_)
        + s("pass_sack") * _num(df, "sacks_suffered")
        + s("pass_fd") * _num(df, "passing_first_downs")
        + s("rush_yd") * rush_yd
        + s("rush_td") * _num(df, "rushing_tds")
        + s("rush_2pt") * _num(df, "rushing_2pt_conversions")
        + s("rush_att") * _num(df, "carries")
        + s("rush_fd") * _num(df, "rushing_first_downs")
        + s("rec") * rec
        + s("rec_yd") * rec_yd
        + s("rec_td") * _num(df, "receiving_tds")
        + s("rec_2pt") * _num(df, "receiving_2pt_conversions")
        + s("rec_fd") * _num(df, "receiving_first_downs")
        + s("rec_tgt") * _num(df, "targets")
        + s("st_td") * _num(df, "special_teams_tds")
    )
    fum_lost = _num(df, "sack_fumbles_lost") + _num(df, "rushing_fumbles_lost") + _num(df, "receiving_fumbles_lost")
    fum = _num(df, "sack_fumbles") + _num(df, "rushing_fumbles") + _num(df, "receiving_fumbles")
    pts = pts + s("fum_lost") * fum_lost + s("fum") * fum
    if s("bonus_rec_te") and "position" in df.columns:
        is_te = df["position"].astype(str).str.upper().eq("TE")
        pts = pts + s("bonus_rec_te") * rec.where(is_te, 0.0)
    if s("bonus_rec_rb") and "position" in df.columns:
        pts = pts + s("bonus_rec_rb") * rec.where(df["position"].astype(str).str.upper().eq("RB"), 0.0)
    if s("bonus_rec_wr") and "position" in df.columns:
        pts = pts + s("bonus_rec_wr") * rec.where(df["position"].astype(str).str.upper().eq("WR"), 0.0)
    # yardage bonuses
    pts = pts + s("bonus_pass_yd_300") * (pass_yd >= 300) + s("bonus_pass_yd_400") * (pass_yd >= 400)
    pts = pts + s("bonus_rush_yd_100") * (rush_yd >= 100) + s("bonus_rush_yd_200") * (rush_yd >= 200)
    pts = pts + s("bonus_rec_yd_100") * (rec_yd >= 100) + s("bonus_rec_yd_200") * (rec_yd >= 200)
    combo = rush_yd + rec_yd
    pts = pts + s("bonus_rush_rec_yd_100") * (combo >= 100) + s("bonus_rush_rec_yd_200") * (combo >= 200)
    pts = pts + s("bonus_pass_cmp_25") * (cmp_ >= 25)
    return pts.astype(float)


def kicking_points(df: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    s = cfg.points
    made_50p = _num(df, "fg_made_50_59") + _num(df, "fg_made_60_")
    miss_50p = _num(df, "fg_missed_50_59") + _num(df, "fg_missed_60_")
    pts = (
        s("fgm_0_19") * _num(df, "fg_made_0_19")
        + s("fgm_20_29") * _num(df, "fg_made_20_29")
        + s("fgm_30_39") * _num(df, "fg_made_30_39")
        + s("fgm_40_49") * _num(df, "fg_made_40_49")
        + s("fgm_50p") * made_50p
        + s("fgm") * _num(df, "fg_made")
        + s("fgm_yds") * _num(df, "fg_made_distance")
        + s("fgmiss") * _num(df, "fg_missed")
        + s("fgmiss_0_19") * _num(df, "fg_missed_0_19")
        + s("fgmiss_20_29") * _num(df, "fg_missed_20_29")
        + s("fgmiss_30_39") * _num(df, "fg_missed_30_39")
        + s("fgmiss_40_49") * _num(df, "fg_missed_40_49")
        + s("fgmiss_50p") * miss_50p
        + s("xpm") * _num(df, "pat_made")
        + s("xpmiss") * _num(df, "pat_missed")
    )
    return pts.astype(float)


def player_points(df: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """Offense + kicking points for ``stats_player_week``-shaped rows."""
    return offense_points(df, cfg) + kicking_points(df, cfg)


# ---------------------------------------------------------------------------
# Team defense / special teams
# ---------------------------------------------------------------------------

def attach_allowed(team_week: pd.DataFrame) -> pd.DataFrame:
    """Add ``points_allowed`` / ``yards_allowed`` by self-joining the opponent's row.

    Requires columns ``game_id, team, opponent_team`` plus per-team
    ``passing_yards, rushing_yards`` and (optional) ``points_scored`` — if
    ``points_scored`` is absent it is approximated from TDs/FGs/PATs.
    """
    tw = team_week.copy()
    if "points_scored" not in tw.columns:
        tds = _num(tw, "passing_tds") + _num(tw, "rushing_tds") + _num(tw, "special_teams_tds") + _num(tw, "def_tds")
        two = _num(tw, "passing_2pt_conversions") + _num(tw, "rushing_2pt_conversions") + _num(tw, "receiving_2pt_conversions")
        tw["points_scored"] = 6 * tds + 3 * _num(tw, "fg_made") + _num(tw, "pat_made") + 2 * two + 2 * _num(tw, "def_safeties")
    tw["yards_gained"] = _num(tw, "passing_yards") + _num(tw, "rushing_yards")
    opp = tw[["game_id", "team", "points_scored", "yards_gained"]].rename(
        columns={"team": "opponent_team", "points_scored": "points_allowed", "yards_gained": "yards_allowed"})
    tw = tw.drop(columns=[c for c in ("points_allowed", "yards_allowed") if c in tw.columns])
    return tw.merge(opp, on=["game_id", "opponent_team"], how="left")


def dst_points(team_week: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """DST points for ``stats_team_week`` rows (needs ``points_allowed``; see attach_allowed)."""
    s = cfg.points
    blocks = _num(team_week, "def_punt_blocks") + _num(team_week, "def_pat_blocks") + _num(team_week, "def_fg_blocks")
    pts = (
        s("sack") * _num(team_week, "def_sacks")
        + s("int") * _num(team_week, "def_interceptions")
        + s("fum_rec") * _num(team_week, "fumble_recovery_opp")
        + s("ff") * _num(team_week, "def_fumbles_forced")
        + s("def_td") * (_num(team_week, "def_tds") + _num(team_week, "fumble_recovery_tds"))
        + s("def_st_td") * _num(team_week, "special_teams_tds")
        + s("safe") * _num(team_week, "def_safeties")
        + s("blk_kick") * blocks
        + s("def_2pt") * _num(team_week, "def_2pt_made")
        + s("int_ret_yd") * _num(team_week, "def_interception_yards")
        + s("fum_ret_yd") * _num(team_week, "fumble_recovery_yards_opp")
    )
    if "points_allowed" in team_week.columns:
        pts = pts + _tier_points(team_week["points_allowed"], cfg.pts_allowed_tiers())
    if "yards_allowed" in team_week.columns:
        pts = pts + _tier_points(team_week["yards_allowed"], cfg.yds_allowed_tiers())
    return pts.astype(float)


# ---------------------------------------------------------------------------
# Projection helpers: expected points from expected stat lines
# ---------------------------------------------------------------------------

STAT_LINE_KEYS = [
    "passing_yards", "passing_tds", "passing_interceptions", "completions", "attempts",
    "carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
    "receiving_tds", "fumbles_lost",
]


def stat_line_points(stat_line: dict[str, float] | pd.DataFrame, cfg: LeagueConfig, position: str | None = None) -> float | pd.Series:
    """Points for a (possibly fractional) stat line dict or frame. Bonuses are ignored
    for fractional lines because they are non-linear; callers wanting exact
    bonus handling should sample stat lines instead."""
    if isinstance(stat_line, dict):
        df = pd.DataFrame([stat_line])
        if position is not None:
            df["position"] = position
        if "fumbles_lost" in df.columns:
            df["rushing_fumbles_lost"] = df.pop("fumbles_lost")
        sub = LeagueConfig.from_dict({**cfg.to_dict(), "scoring": {k: v for k, v in cfg.scoring.items() if not k.startswith("bonus_") or k.startswith("bonus_rec_")}})
        return float(player_points(df, sub).iloc[0])
    df = stat_line.copy()
    if "fumbles_lost" in df.columns and "rushing_fumbles_lost" not in df.columns:
        df["rushing_fumbles_lost"] = df["fumbles_lost"]
    return player_points(df, cfg)


def blank_stat_line() -> dict[str, float]:
    return {k: 0.0 for k in STAT_LINE_KEYS}


__all__ = [
    "offense_points", "kicking_points", "player_points", "dst_points", "attach_allowed",
    "stat_line_points", "blank_stat_line", "STAT_LINE_KEYS",
]
