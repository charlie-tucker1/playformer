"""Per player-game and per team-game usage aggregates from nflverse play-by-play (2016+).

Two pure aggregation functions work on a play-by-play frame loaded with
:data:`PBP_USAGE_COLUMNS`:

* :func:`player_game_usage` – one row per (player_id, season, week, game_id, team) with
  red-zone / goal-line / end-zone usage, aDOT, deep targets, dropbacks, scrambles ...
* :func:`team_game_context` – one row per (season, week, game_id, team) with the team's
  offensive volume, pass rate, PROE, neutral-script pass rate, pace and EPA plus what its
  *defense* faced / allowed (``def_*`` columns).

:func:`load_pbp_usage` wraps both with a per-season cache under ``data/ff/processed``
(``pbp_usage_{season}.parquet`` / ``pbp_usage_team_{season}.parquet``).

Definitions (verified against nflverse ``stats_player_week`` 2025):

* a **target** is ``pass_attempt == 1`` with a receiver id on a play that is not a
  ``no_play`` and not a two-point attempt (nflverse excludes 2-pt tries from ``targets``);
* a **carry** is ``rush_attempt == 1`` with a rusher id on a ``run``/``qb_kneel`` play (scrambles
  and kneels included, exactly like nflverse ``carries``), two-point tries excluded; a pass
  attempt likewise includes spikes;
* a **dropback** is ``qb_dropback == 1`` on a counted play; scrambles are dropbacks whose
  ``passer_player_id`` is empty, so they are credited to the ``rusher_player_id``;
* red zone ``yardline_100 <= 20``, inside-10 ``<= 10``, goal line ``<= 5``;
  end-zone target ``air_yards >= yardline_100``; deep target ``air_yards >= 20``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ff.data.nflverse import current_season, load_pbp
from ff.paths import PROCESSED_DIR
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = [
    "PBP_USAGE_COLUMNS", "PLAYER_USAGE_COLS", "TEAM_CONTEXT_COLS",
    "player_game_usage", "team_game_context", "load_pbp_usage",
]

#: Play-by-play columns needed by this module (intersected with each file's schema by ``load_pbp``).
PBP_USAGE_COLUMNS: list[str] = [
    "play_id", "game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team",
    "play_type", "qtr", "down", "ydstogo", "yardline_100", "game_seconds_remaining", "half_seconds_remaining",
    "wp", "vegas_wp", "xpass", "pass_oe", "epa", "qb_epa", "success",
    "pass", "rush", "pass_attempt", "rush_attempt", "complete_pass", "qb_dropback", "qb_scramble", "sack",
    "air_yards", "yards_gained", "yards_after_catch", "touchdown", "pass_touchdown", "rush_touchdown",
    "first_down", "interception", "fumble_lost", "two_point_attempt", "penalty", "aborted_play",
    "no_huddle", "shotgun", "score_differential", "fixed_drive",
    "passer_player_id", "receiver_player_id", "rusher_player_id",
]

PLAYER_KEYS = ["player_id", "season", "week", "game_id", "team"]
TEAM_KEYS = ["season", "week", "game_id", "team"]

#: Player-game usage metrics produced by :func:`player_game_usage` (all counts unless noted).
PLAYER_USAGE_COLS: list[str] = [
    # receiving
    "targets_pbp", "rz_targets", "i10_targets", "gl_targets", "ez_targets", "deep_targets",
    "air_yards_pbp", "adot", "rec_yac_pbp", "rec_epa_pbp", "rec_first_downs_pbp", "target_td_pbp",
    "receptions_pbp",
    # rushing
    "carries_pbp", "rz_carries", "i10_carries", "gl_carries", "rush_epa_pbp", "rush_first_downs_pbp",
    "rush_td_pbp", "scrambles", "stuffed_carries", "explosive_carries",
    # passing (as the passer)
    "dropbacks", "pass_attempts_pbp", "pass_air_yards_pbp", "pass_adot", "deep_attempts", "rz_dropbacks",
    "rz_pass_attempts", "gl_pass_attempts", "sacks_taken_pbp", "pass_epa_pbp", "qb_epa_pbp",
    "pass_td_pbp", "scramble_yards",
    # combined
    "rz_touches", "gl_touches", "rz_opps", "opportunities_pbp", "touches_pbp",
]

#: Team-game context metrics produced by :func:`team_game_context`.
TEAM_CONTEXT_COLS: list[str] = [
    "plays", "dropbacks", "rush_att", "pass_rate", "xpass", "pass_oe", "neutral_plays", "neutral_pass_rate",
    "neutral_xpass", "neutral_pass_oe", "sec_per_play", "neutral_sec_per_play", "no_huddle_rate", "shotgun_rate",
    "epa_per_play", "pass_epa_per_db", "rush_epa_per_att", "success_rate", "rz_plays", "rz_drives", "gl_plays",
    "drives", "yards_per_play", "explosive_rate", "air_yards_per_att", "sacks_taken", "turnovers",
    "def_plays", "def_dropbacks_faced", "def_rush_faced", "def_pass_rate_faced", "def_epa_per_play",
    "def_pass_epa_per_db", "def_rush_epa_per_att", "def_success_rate", "def_rz_plays", "def_rz_drives",
    "def_sacks", "def_takeaways", "def_yards_per_play", "def_explosive_rate", "def_sec_per_play",
    "def_neutral_pass_rate_faced",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def _flag(df: pd.DataFrame, col: str) -> pd.Series:
    return _num(df, col).eq(1.0)


def _prepare(pbp: pd.DataFrame) -> pd.DataFrame:
    """Add boolean helper columns shared by both aggregations."""
    p = pbp.copy()
    p["season"] = pd.to_numeric(p["season"], errors="coerce").astype("Int64")
    p["week"] = pd.to_numeric(p["week"], errors="coerce").astype("Int64")
    ptype = p["play_type"].astype(object)
    p["_counted"] = ptype.isin(["pass", "run"])
    two_pt = _flag(p, "two_point_attempt")
    p["_target"] = p["_counted"] & _flag(p, "pass_attempt") & p["receiver_player_id"].notna() & ~two_pt
    p["_carry"] = ptype.isin(["run", "qb_kneel"]) & _flag(p, "rush_attempt") & p["rusher_player_id"].notna() & ~two_pt
    p["_dropback"] = p["_counted"] & _flag(p, "qb_dropback")
    p["_scramble"] = p["_dropback"] & _flag(p, "qb_scramble") & p["rusher_player_id"].notna()
    p["_pass_att"] = (p["_counted"] | ptype.eq("qb_spike")) & _flag(p, "pass_attempt") & ~two_pt & p["passer_player_id"].notna()
    p["_designed_rush"] = ptype.eq("run") & _flag(p, "rush") & ~two_pt
    p["_sack"] = _flag(p, "sack") & p["_counted"]
    yl = _num(p, "yardline_100", np.nan)
    p["_rz"] = yl <= 20
    p["_i10"] = yl <= 10
    p["_gl"] = yl <= 5
    ay = _num(p, "air_yards", np.nan)
    p["_ay"] = ay
    p["_ez"] = ay >= yl
    p["_deep"] = ay >= 20
    p["_epa"] = _num(p, "epa", np.nan)
    p["_qb_epa"] = _num(p, "qb_epa", np.nan)
    p["_yards"] = _num(p, "yards_gained", np.nan)
    p["_yac"] = _num(p, "yards_after_catch", np.nan)
    p["_td"] = _flag(p, "touchdown")
    p["_fd"] = _flag(p, "first_down")
    p["_complete"] = _flag(p, "complete_pass")
    return p


def _sum_by(df: pd.DataFrame, keys: list[str], spec: dict[str, pd.Series]) -> pd.DataFrame:
    """Sum the series in ``spec`` (aligned to ``df``) by ``keys``."""
    tmp = pd.DataFrame({k: df[k] for k in keys})
    for name, s in spec.items():
        tmp[name] = s.astype(float).to_numpy()
    return tmp.groupby(keys, dropna=False, sort=False).sum(min_count=1)


# ---------------------------------------------------------------------------
# player-game usage
# ---------------------------------------------------------------------------

def player_game_usage(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per player-game usage from play-by-play.

    Returns one row per ``(player_id, season, week, game_id, team)`` with :data:`PLAYER_USAGE_COLS`.
    ``adot`` / ``pass_adot`` are means of ``air_yards`` over targets / attempts (NaN without any);
    everything else is a count or a sum. Players appear if they had at least one target, carry,
    dropback or pass attempt.
    """
    if pbp is None or len(pbp) == 0:
        return pd.DataFrame(columns=PLAYER_KEYS + PLAYER_USAGE_COLS)
    p = _prepare(pbp)
    keys = ["player_id", "season", "week", "game_id", "team"]
    frames: list[pd.DataFrame] = []

    # --- receiving (receiver_player_id on targets)
    r = p[p["_target"]].copy()
    if len(r):
        r["player_id"] = r["receiver_player_id"].astype(object)
        r["team"] = r["posteam"].astype(object)
        one = pd.Series(1.0, index=r.index)
        spec = {
            "targets_pbp": one,
            "rz_targets": r["_rz"].astype(float),
            "i10_targets": r["_i10"].astype(float),
            "gl_targets": r["_gl"].astype(float),
            "ez_targets": r["_ez"].astype(float),
            "deep_targets": r["_deep"].astype(float),
            "air_yards_pbp": r["_ay"].fillna(0.0),
            "_ay_n": r["_ay"].notna().astype(float),
            "rec_yac_pbp": r["_yac"].fillna(0.0),
            "rec_epa_pbp": r["_epa"].fillna(0.0),
            "rec_first_downs_pbp": r["_fd"].astype(float),
            "target_td_pbp": (r["_td"] & r["_complete"]).astype(float),
            "receptions_pbp": r["_complete"].astype(float),
        }
        g = _sum_by(r, keys, spec)
        g["adot"] = g["air_yards_pbp"] / g["_ay_n"].replace(0.0, np.nan)
        frames.append(g.drop(columns=["_ay_n"]))

    # --- rushing (rusher_player_id on carries; scrambles included as in nflverse)
    c = p[p["_carry"]].copy()
    if len(c):
        c["player_id"] = c["rusher_player_id"].astype(object)
        c["team"] = c["posteam"].astype(object)
        one = pd.Series(1.0, index=c.index)
        spec = {
            "carries_pbp": one,
            "rz_carries": c["_rz"].astype(float),
            "i10_carries": c["_i10"].astype(float),
            "gl_carries": c["_gl"].astype(float),
            "rush_epa_pbp": c["_epa"].fillna(0.0),
            "rush_first_downs_pbp": c["_fd"].astype(float),
            "rush_td_pbp": c["_td"].astype(float),
            "scrambles": _flag(c, "qb_scramble").astype(float),
            "scramble_yards": c["_yards"].where(_flag(c, "qb_scramble"), 0.0).fillna(0.0),
            "stuffed_carries": (c["_yards"] <= 0).astype(float),
            "explosive_carries": (c["_yards"] >= 10).astype(float),
        }
        frames.append(_sum_by(c, keys, spec))

    # --- passing (passer_player_id on dropbacks; scrambles credited to the rusher)
    q = p[p["_dropback"]].copy()
    if len(q):
        pid = q["passer_player_id"].astype(object)
        pid = pid.where(pid.notna(), q["rusher_player_id"].astype(object))
        q["player_id"] = pid
        q["team"] = q["posteam"].astype(object)
        q = q[q["player_id"].notna()]
        att = q["_pass_att"]
        spec = {
            "dropbacks": pd.Series(1.0, index=q.index),
            "pass_attempts_pbp": att.astype(float),
            "pass_air_yards_pbp": q["_ay"].where(att, 0.0).fillna(0.0),
            "_pay_n": (att & q["_ay"].notna()).astype(float),
            "deep_attempts": (att & q["_deep"]).astype(float),
            "rz_dropbacks": q["_rz"].astype(float),
            "rz_pass_attempts": (att & q["_rz"]).astype(float),
            "gl_pass_attempts": (att & q["_gl"]).astype(float),
            "sacks_taken_pbp": q["_sack"].astype(float),
            "pass_epa_pbp": q["_epa"].where(att, 0.0).fillna(0.0),
            "qb_epa_pbp": q["_qb_epa"].fillna(0.0),
            "pass_td_pbp": (att & _flag(q, "pass_touchdown")).astype(float),
        }
        g = _sum_by(q, keys, spec)
        g["pass_adot"] = g["pass_air_yards_pbp"] / g["_pay_n"].replace(0.0, np.nan)
        frames.append(g.drop(columns=["_pay_n"]))

    if not frames:
        return pd.DataFrame(columns=PLAYER_KEYS + PLAYER_USAGE_COLS)
    out = pd.concat(frames, axis=1)
    out = out.reset_index()
    out = out[out["player_id"].notna() & out["team"].notna()]
    for col in PLAYER_USAGE_COLS:
        if col not in out.columns:
            out[col] = np.nan
    count_cols = [c for c in PLAYER_USAGE_COLS if c not in ("adot", "pass_adot")]
    out[count_cols] = out[count_cols].fillna(0.0)
    out["rz_touches"] = out["rz_targets"] + out["rz_carries"]
    out["gl_touches"] = out["gl_targets"] + out["gl_carries"]
    out["rz_opps"] = out["rz_targets"] + out["rz_carries"] + out["rz_pass_attempts"]
    out["opportunities_pbp"] = out["targets_pbp"] + out["carries_pbp"]
    out["touches_pbp"] = out["carries_pbp"] + out["receptions_pbp"]
    out["season"] = out["season"].astype(int)
    out["week"] = out["week"].astype(int)
    # a player traded mid-week or with a bad posteam tag could appear twice -> keep the busier row
    out = out.sort_values("opportunities_pbp", ascending=False).drop_duplicates(["player_id", "season", "week"])
    out = out.sort_values(["season", "week", "player_id"]).reset_index(drop=True)
    return out[PLAYER_KEYS + PLAYER_USAGE_COLS]


# ---------------------------------------------------------------------------
# team-game context (offense + defense)
# ---------------------------------------------------------------------------

def _seconds_to_next_snap(p: pd.DataFrame) -> pd.Series:
    """Seconds elapsed from each play to the next play of the same drive (NaN for the last one)."""
    order = p.sort_values(["game_id", "play_id"])
    gsr = _num(order, "game_seconds_remaining", np.nan)
    nxt = gsr.groupby([order["game_id"], order["fixed_drive"]]).shift(-1)
    sec = (gsr - nxt).reindex(p.index)
    sec = sec.where((sec >= 0) & (sec <= 120))
    return sec


def team_game_context(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per team-game offensive context and defensive results from play-by-play.

    Returns one row per ``(season, week, game_id, team)`` with :data:`TEAM_CONTEXT_COLS`.
    ``pass_rate = dropbacks / (dropbacks + designed rushes)``; ``pass_oe`` is the mean
    pass-over-expected (PROE, percentage points) on counted plays; ``neutral_*`` restrict to
    win probability 20-80% in the first three quarters; ``sec_per_play`` is the mean time from
    one snap to the next within a drive (pace, lower = faster); ``def_*`` describe what the
    team's defense faced/allowed in the same game.
    """
    if pbp is None or len(pbp) == 0:
        return pd.DataFrame(columns=TEAM_KEYS + TEAM_CONTEXT_COLS)
    p = _prepare(pbp)
    p = p[p["posteam"].notna() & p["defteam"].notna()].copy()
    counted = p["_counted"]
    wp = _num(p, "wp", np.nan)
    qtr = _num(p, "qtr", np.nan)
    neutral = counted & (wp >= 0.2) & (wp <= 0.8) & (qtr <= 3)
    sec = _seconds_to_next_snap(p)
    xpass = _num(p, "xpass", np.nan)
    poe = _num(p, "pass_oe", np.nan)
    db = p["_dropback"]
    rush = p["_designed_rush"]
    yards = p["_yards"]
    drive_key = p["game_id"].astype(str) + "_" + p["fixed_drive"].astype(str)
    rz_drive = (counted & p["_rz"]).groupby(drive_key).transform("any")
    first_of_drive = ~drive_key.duplicated()
    spec = {
        "plays": counted.astype(float),
        "dropbacks": db.astype(float),
        "rush_att": rush.astype(float),
        "_xpass_sum": xpass.where(counted, 0.0).fillna(0.0),
        "_xpass_n": (counted & xpass.notna()).astype(float),
        "_poe_sum": poe.where(counted, 0.0).fillna(0.0),
        "_poe_n": (counted & poe.notna()).astype(float),
        "neutral_plays": neutral.astype(float),
        "_neutral_db": (neutral & db).astype(float),
        "_neutral_rush": (neutral & rush).astype(float),
        "_neutral_xpass_sum": xpass.where(neutral, 0.0).fillna(0.0),
        "_neutral_xpass_n": (neutral & xpass.notna()).astype(float),
        "_neutral_poe_sum": poe.where(neutral, 0.0).fillna(0.0),
        "_neutral_poe_n": (neutral & poe.notna()).astype(float),
        "_sec_sum": sec.where(counted, 0.0).fillna(0.0),
        "_sec_n": (counted & sec.notna()).astype(float),
        "_nsec_sum": sec.where(neutral, 0.0).fillna(0.0),
        "_nsec_n": (neutral & sec.notna()).astype(float),
        "_no_huddle": (counted & _flag(p, "no_huddle")).astype(float),
        "_shotgun": (counted & _flag(p, "shotgun")).astype(float),
        "_epa_sum": p["_epa"].where(counted, 0.0).fillna(0.0),
        "_epa_n": (counted & p["_epa"].notna()).astype(float),
        "_pass_epa": p["_epa"].where(db, 0.0).fillna(0.0),
        "_rush_epa": p["_epa"].where(rush, 0.0).fillna(0.0),
        "_success": _num(p, "success").where(counted, 0.0),
        "rz_plays": (counted & p["_rz"]).astype(float),
        "rz_drives": (first_of_drive & rz_drive).astype(float),
        "gl_plays": (counted & p["_gl"]).astype(float),
        "drives": first_of_drive.astype(float),
        "_yards": yards.where(counted, 0.0).fillna(0.0),
        "_explosive": (counted & (yards >= 15)).astype(float),
        "_air_yards": p["_ay"].where(p["_pass_att"], 0.0).fillna(0.0),
        "_pass_att": p["_pass_att"].astype(float),
        "sacks_taken": p["_sack"].astype(float),
        "turnovers": (counted & (_flag(p, "interception") | _flag(p, "fumble_lost"))).astype(float),
    }
    off_keys = ["season", "week", "game_id", "posteam"]
    off = _sum_by(p, off_keys, spec).reset_index().rename(columns={"posteam": "team"})

    def ratio(a: str, b: str) -> pd.Series:
        return off[a] / off[b].replace(0.0, np.nan)

    off["pass_rate"] = off["dropbacks"] / (off["dropbacks"] + off["rush_att"]).replace(0.0, np.nan)
    off["xpass"] = ratio("_xpass_sum", "_xpass_n")
    off["pass_oe"] = ratio("_poe_sum", "_poe_n")
    off["neutral_pass_rate"] = off["_neutral_db"] / (off["_neutral_db"] + off["_neutral_rush"]).replace(0.0, np.nan)
    off["neutral_xpass"] = ratio("_neutral_xpass_sum", "_neutral_xpass_n")
    off["neutral_pass_oe"] = ratio("_neutral_poe_sum", "_neutral_poe_n")
    off["sec_per_play"] = ratio("_sec_sum", "_sec_n")
    off["neutral_sec_per_play"] = ratio("_nsec_sum", "_nsec_n")
    off["no_huddle_rate"] = ratio("_no_huddle", "plays")
    off["shotgun_rate"] = ratio("_shotgun", "plays")
    off["epa_per_play"] = ratio("_epa_sum", "_epa_n")
    off["pass_epa_per_db"] = ratio("_pass_epa", "dropbacks")
    off["rush_epa_per_att"] = ratio("_rush_epa", "rush_att")
    off["success_rate"] = ratio("_success", "plays")
    off["yards_per_play"] = ratio("_yards", "plays")
    off["explosive_rate"] = ratio("_explosive", "plays")
    off["air_yards_per_att"] = ratio("_air_yards", "_pass_att")

    # defense: the same offensive numbers keyed by defteam
    dspec = {
        "def_plays": counted.astype(float),
        "def_dropbacks_faced": db.astype(float),
        "def_rush_faced": rush.astype(float),
        "_d_epa_sum": p["_epa"].where(counted, 0.0).fillna(0.0),
        "_d_epa_n": (counted & p["_epa"].notna()).astype(float),
        "_d_pass_epa": p["_epa"].where(db, 0.0).fillna(0.0),
        "_d_rush_epa": p["_epa"].where(rush, 0.0).fillna(0.0),
        "_d_success": _num(p, "success").where(counted, 0.0),
        "def_rz_plays": (counted & p["_rz"]).astype(float),
        "def_rz_drives": (first_of_drive & rz_drive).astype(float),
        "def_sacks": p["_sack"].astype(float),
        "def_takeaways": (counted & (_flag(p, "interception") | _flag(p, "fumble_lost"))).astype(float),
        "_d_yards": yards.where(counted, 0.0).fillna(0.0),
        "_d_explosive": (counted & (yards >= 15)).astype(float),
        "_d_sec_sum": sec.where(counted, 0.0).fillna(0.0),
        "_d_sec_n": (counted & sec.notna()).astype(float),
        "_d_neutral_db": (neutral & db).astype(float),
        "_d_neutral_rush": (neutral & rush).astype(float),
    }
    def_keys = ["season", "week", "game_id", "defteam"]
    d = _sum_by(p, def_keys, dspec).reset_index().rename(columns={"defteam": "team"})
    d["def_pass_rate_faced"] = d["def_dropbacks_faced"] / (d["def_dropbacks_faced"] + d["def_rush_faced"]).replace(0.0, np.nan)
    d["def_epa_per_play"] = d["_d_epa_sum"] / d["_d_epa_n"].replace(0.0, np.nan)
    d["def_pass_epa_per_db"] = d["_d_pass_epa"] / d["def_dropbacks_faced"].replace(0.0, np.nan)
    d["def_rush_epa_per_att"] = d["_d_rush_epa"] / d["def_rush_faced"].replace(0.0, np.nan)
    d["def_success_rate"] = d["_d_success"] / d["def_plays"].replace(0.0, np.nan)
    d["def_yards_per_play"] = d["_d_yards"] / d["def_plays"].replace(0.0, np.nan)
    d["def_explosive_rate"] = d["_d_explosive"] / d["def_plays"].replace(0.0, np.nan)
    d["def_sec_per_play"] = d["_d_sec_sum"] / d["_d_sec_n"].replace(0.0, np.nan)
    d["def_neutral_pass_rate_faced"] = d["_d_neutral_db"] / (d["_d_neutral_db"] + d["_d_neutral_rush"]).replace(0.0, np.nan)

    out = off.merge(d, on=TEAM_KEYS, how="outer")
    out = out[out["team"].notna()]
    out["season"] = out["season"].astype(int)
    out["week"] = out["week"].astype(int)
    for col in TEAM_CONTEXT_COLS:
        if col not in out.columns:
            out[col] = np.nan
    out = out.sort_values(["season", "week", "team"]).reset_index(drop=True)
    return out[TEAM_KEYS + TEAM_CONTEXT_COLS]


# ---------------------------------------------------------------------------
# cached per-season loader
# ---------------------------------------------------------------------------

def _cache_paths(season: int) -> tuple[Path, Path]:
    return PROCESSED_DIR / f"pbp_usage_{season}.parquet", PROCESSED_DIR / f"pbp_usage_team_{season}.parquet"


def load_pbp_usage(seasons: Iterable[int] | None = None, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player-game usage and team-game context for ``seasons`` (default 2016..current), cached per season.

    Returns ``(player_usage, team_context)``. Seasons without a cached play-by-play file are skipped
    with a warning (never raise). The in-progress season is always recomputed from the (possibly
    refreshed) play-by-play file so new weeks appear.
    """
    seasons = list(range(2016, current_season() + 1)) if seasons is None else sorted({int(s) for s in seasons})
    players: list[pd.DataFrame] = []
    teams: list[pd.DataFrame] = []
    for season in seasons:
        if season < 2016:
            continue
        p_path, t_path = _cache_paths(season)
        fresh = p_path.exists() and t_path.exists() and not refresh and season < current_season()
        if fresh:
            try:
                players.append(pd.read_parquet(p_path))
                teams.append(pd.read_parquet(t_path))
                continue
            except Exception as exc:  # corrupt cache -> rebuild
                log.warning("pbp usage cache for %d unreadable (%s); rebuilding", season, exc)
        pbp = load_pbp([season], columns=PBP_USAGE_COLUMNS)
        if pbp.empty:
            log.warning("no play-by-play for %d; usage features will be NaN", season)
            continue
        pu = player_game_usage(pbp)
        tc = team_game_context(pbp)
        del pbp
        try:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            pu.to_parquet(p_path, index=False)
            tc.to_parquet(t_path, index=False)
        except Exception as exc:
            log.warning("could not cache pbp usage for %d: %s", season, exc)
        log.info("pbp usage %d: %d player-games, %d team-games", season, len(pu), len(tc))
        players.append(pu)
        teams.append(tc)
    if not players:
        return (pd.DataFrame(columns=PLAYER_KEYS + PLAYER_USAGE_COLS),
                pd.DataFrame(columns=TEAM_KEYS + TEAM_CONTEXT_COLS))
    return pd.concat(players, ignore_index=True), pd.concat(teams, ignore_index=True)
