"""Availability features (prefix ``a_``) and the ``y_played`` label.

Inputs live on the player-week table (:mod:`ff.features.player_week`): the game-week injury report
(``inj_report_status``, ``inj_practice_status``, ``inj_primary``), weekly roster status
(``roster_status``), the depth-chart rank published before the game (``depth_rank``,
``depth_position``, ``depth_as_of_days``), snap counts and the ``y_played`` history.

Everything derived from history uses strictly-prior rows (previous snap share, games missed in the
last 4 rostered weeks, rows since the last game played, current playing streak, last week's report
status). Same-week inputs are all *pre-kickoff* information: the injury report, roster status and
the depth chart are published before the game.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ff.features.rolling import RollingEngine
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["add_availability_features", "AVAILABILITY_COLS", "REPORT_CODES", "PRACTICE_CODES", "ROSTER_CODES", "label_played"]

REPORT_CODES = {"Out": 3.0, "Doubtful": 2.0, "Questionable": 1.0}
PRACTICE_CODES = {"DNP": 2.0, "Limited": 1.0, "Full": 0.0}
ROSTER_CODES = {"ACT": 0.0, "INA": 1.0, "RES": 2.0, "PUP": 2.0, "NON": 2.0, "SUS": 3.0, "EXE": 3.0, "DEV": 4.0, "CUT": 5.0,
                "RET": 5.0, "TRC": 5.0, "TRD": 5.0}
_BODY_GROUPS = {
    "soft": ("hamstring", "groin", "calf", "quad", "quadricep", "thigh", "hip", "oblique", "abdomen", "core", "glute"),
    "knee": ("knee", "acl", "mcl", "pcl", "meniscus"),
    "ankle_foot": ("ankle", "foot", "toe", "achilles", "heel"),
    "upper": ("shoulder", "elbow", "wrist", "hand", "finger", "thumb", "arm", "bicep", "tricep", "pectoral", "clavicle", "collarbone"),
    "head": ("concussion", "head", "neck"),
    "back": ("back", "rib", "ribs", "chest", "spine"),
    "illness": ("illness", "not injury related", "personal", "rest", "covid", "coach"),
}

AVAILABILITY_COLS = [
    "a_report_status", "a_report_out", "a_report_doubtful", "a_report_questionable", "a_on_report", "a_practice",
    "a_practice_dnp", "a_practice_limited", "a_injury_soft", "a_injury_knee", "a_injury_ankle_foot", "a_injury_upper",
    "a_injury_head", "a_injury_back", "a_injury_illness",
    "a_roster_status", "a_roster_active", "a_roster_inactive", "a_roster_reserve",
    "a_depth_rank", "a_depth_starter", "a_depth_top2", "a_depth_fb_slot", "a_depth_known", "a_depth_age_days",
    "a_prev_snap_pct", "a_snap_pct_l3", "a_prev_st_snaps", "a_played_prev", "a_played_l4", "a_games_missed_l4",
    "a_rows_since_played", "a_play_streak", "a_return_from_absence", "a_report_prev", "a_on_report_prev",
    "a_report_streak", "a_prev_stat_row",
]


def label_played(df: pd.DataFrame) -> pd.Series:
    """``y_played``: 1 if a stat line exists or any offensive/special-teams snap; DST rows always 1."""
    stat = pd.to_numeric(df.get("stat_row"), errors="coerce").fillna(0.0).eq(1.0)
    snaps = pd.to_numeric(df.get("offense_snaps"), errors="coerce").fillna(0) > 0
    st = pd.to_numeric(df.get("st_snaps"), errors="coerce").fillna(0) > 0
    dst = df["position"].astype(str).eq("DST")
    return (stat | snaps | st | dst).astype(float)


def _body_flags(primary: pd.Series) -> dict[str, pd.Series]:
    s = primary.astype(object).map(lambda v: v.lower() if isinstance(v, str) else "")
    out = {}
    for name, words in _BODY_GROUPS.items():
        out[f"a_injury_{name}"] = s.map(lambda v, w=words: float(any(x in v for x in w)) if v else 0.0)
    return out


def _rows_since_played(eng: RollingEngine, played_sorted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows since the last prior played row, current streak of played rows before this one), sorted order."""
    n = eng.n
    idx = np.arange(n)
    last_played = np.where(played_sorted == 1.0, idx, -1)
    # reset at group starts: subtract-and-accumulate trick
    last_played = np.maximum.accumulate(np.where(eng.group_start, idx - 1, last_played))
    # the value at i includes row i itself when played -> use the shifted version for "prior"
    prior = np.full(n, -1.0)
    if n > 1:
        prior[1:] = last_played[:-1]
    prior[eng.group_start] = -1.0
    valid = prior >= eng.start_idx
    since = np.where(valid, idx - prior, np.nan)
    # streak: number of consecutive played rows immediately before i
    not_played_idx = np.where(played_sorted != 1.0, idx, -1)
    last_miss = np.maximum.accumulate(np.where(eng.group_start, idx - 1, not_played_idx))
    prior_miss = np.full(n, -1.0)
    if n > 1:
        prior_miss[1:] = last_miss[:-1]
    prior_miss[eng.group_start] = -1.0
    streak = idx - np.maximum(prior_miss, eng.start_idx - 1) - 1
    streak = np.maximum(streak, 0).astype(float)
    return since, streak


def add_availability_features(df: pd.DataFrame, engine: RollingEngine | None = None) -> pd.DataFrame:
    """Add :data:`AVAILABILITY_COLS` to a player-week frame (needs ``y_played``; returns a copy).

    Same-week (pre-kickoff) inputs: injury report / practice designation / body part, roster status,
    depth-chart rank. History (strictly prior rows): previous-game snap share, snap share over the
    previous 3 games, games missed in the last 4 rostered weeks, rows since the last game played,
    playing streak, last week's report status and its streak, return-from-absence flag
    (missed the previous rostered week and is not ruled Out now).
    """
    out = df.copy()
    rs = out.get("inj_report_status", pd.Series(None, index=out.index, dtype=object)).astype(object)
    covered = out["season"] >= 2009
    code = rs.map(REPORT_CODES).astype(float)
    out["a_report_status"] = code.fillna(0.0).where(covered, np.nan)
    out["a_report_out"] = code.eq(3.0).astype(float).where(covered, np.nan)
    out["a_report_doubtful"] = code.eq(2.0).astype(float).where(covered, np.nan)
    out["a_report_questionable"] = code.eq(1.0).astype(float).where(covered, np.nan)
    on_rep = pd.to_numeric(out.get("inj_on_report"), errors="coerce")
    out["a_on_report"] = on_rep.fillna(0.0).where(covered, np.nan)
    prac = out.get("inj_practice_status", pd.Series(None, index=out.index, dtype=object)).astype(object).map(PRACTICE_CODES).astype(float)
    out["a_practice"] = prac.fillna(0.0).where(covered, np.nan)
    out["a_practice_dnp"] = prac.eq(2.0).astype(float).where(covered, np.nan)
    out["a_practice_limited"] = prac.eq(1.0).astype(float).where(covered, np.nan)
    for k, v in _body_flags(out.get("inj_primary", pd.Series(None, index=out.index, dtype=object))).items():
        out[k] = v.where(covered, np.nan)
    ro = out.get("roster_status", pd.Series(None, index=out.index, dtype=object)).astype(object)
    rcode = ro.map(ROSTER_CODES).astype(float)
    out["a_roster_status"] = rcode
    out["a_roster_active"] = rcode.eq(0.0).astype(float).where(rcode.notna())
    out["a_roster_inactive"] = rcode.eq(1.0).astype(float).where(rcode.notna())
    out["a_roster_reserve"] = rcode.isin([2.0, 3.0]).astype(float).where(rcode.notna())
    dr = pd.to_numeric(out.get("depth_rank"), errors="coerce")
    out["a_depth_rank"] = dr
    out["a_depth_starter"] = dr.eq(1.0).astype(float).where(dr.notna())
    out["a_depth_top2"] = dr.le(2.0).astype(float).where(dr.notna())
    out["a_depth_fb_slot"] = out.get("depth_position", pd.Series(None, index=out.index, dtype=object)).astype(object).eq("FB").astype(float)
    out["a_depth_known"] = dr.notna().astype(float)
    out["a_depth_age_days"] = pd.to_numeric(out.get("depth_as_of_days"), errors="coerce")

    eng = engine or RollingEngine(out, group="player_id", order=("season", "week"))
    played = eng.sorted_values("y_played")
    snap = eng.sorted_values("offense_pct") if "offense_pct" in out.columns else np.full(eng.n, np.nan)
    st = eng.sorted_values("st_snaps") if "st_snaps" in out.columns else np.full(eng.n, np.nan)
    out["a_prev_snap_pct"] = eng.unsort(eng.shifted(snap))
    out["a_snap_pct_l3"] = eng.unsort(eng.trailing_mean(snap, 3))
    out["a_prev_st_snaps"] = eng.unsort(eng.shifted(st))
    out["a_played_prev"] = eng.unsort(eng.shifted(played))
    l4 = eng.trailing_mean(played, 4)
    s4, c4 = eng.trailing_sums(played, 4)
    out["a_played_l4"] = eng.unsort(l4)
    out["a_games_missed_l4"] = eng.unsort(c4 - s4)
    since, streak = _rows_since_played(eng, played)
    out["a_rows_since_played"] = eng.unsort(since)
    out["a_play_streak"] = eng.unsort(streak)
    out["a_return_from_absence"] = ((out["a_played_prev"] == 0.0) & (out["a_report_status"].fillna(0.0) < 3.0)).astype(float).where(out["a_played_prev"].notna())
    rep = eng.sorted_values("a_report_status")
    out["a_report_prev"] = eng.unsort(eng.shifted(rep))
    onr = eng.sorted_values("a_on_report")
    out["a_on_report_prev"] = eng.unsort(eng.shifted(onr))
    s3, c3 = eng.trailing_sums(onr, 3)
    out["a_report_streak"] = eng.unsort(s3)
    stat = eng.sorted_values("stat_row") if "stat_row" in out.columns else np.full(eng.n, np.nan)
    out["a_prev_stat_row"] = eng.unsort(eng.shifted(stat))
    return out
