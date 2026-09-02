"""ffverse ``ffopportunity`` expected fantasy points (``ep_weekly_{season}.parquet``, 2016+).

One row per (player_id, season, week, posteam). Columns (159): ``season, posteam, week, game_id, player_id,
full_name, position`` then, for each of ``pass_*, rec_*, rush_*`` families, the actual (``pass_attempt,
rec_attempt, rush_attempt, pass_completions, receptions, *_yards_gained, *_touchdown, *_two_point_conv,
*_first_down, *_interception, rec_fumble_lost, rush_fumble_lost, *_fantasy_points``), the model
expectation (``*_exp``) and the difference (``*_diff``), the totals (``total_yards_gained[_exp|_diff],
total_touchdown[_exp|_diff], total_first_down[_exp|_diff], total_fantasy_points[_exp|_diff]``) and team-level
sums with a ``_team`` suffix. ``*_fantasy_points`` are PPR-scored.

Leakage note: ``*_exp`` of the *current* week is a post-game quantity (it is computed from the plays
that happened) and must only be used through strictly-prior rolling windows.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from ff.data.cache import FFOPP_BASE
from ff.data.nflverse import _load_by_season, _seasons, normalize_team_series
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["load_ep_weekly", "EP_KEY_COLS", "EP_EXP_COLS"]

EP_KEY_COLS = ["player_id", "season", "week", "team", "game_id", "full_name", "position"]
#: The expected-stat columns most useful as features.
EP_EXP_COLS = [
    "pass_completions_exp", "pass_yards_gained_exp", "pass_touchdown_exp", "pass_interception_exp",
    "pass_first_down_exp", "pass_fantasy_points_exp",
    "receptions_exp", "rec_yards_gained_exp", "rec_touchdown_exp", "rec_first_down_exp", "rec_fantasy_points_exp",
    "rush_yards_gained_exp", "rush_touchdown_exp", "rush_first_down_exp", "rush_fantasy_points_exp",
    "total_yards_gained_exp", "total_touchdown_exp", "total_first_down_exp", "total_fantasy_points_exp",
]


def load_ep_weekly(seasons: Iterable[int] | int | None = None, columns: Iterable[str] | None = None,
                   drop_unidentified: bool = True) -> pd.DataFrame:
    """Load ffopportunity ``ep_weekly`` for ``seasons`` (default 2016..current).

    Adds ``team`` (normalised ``posteam``) and casts ``week`` to int. Rows without a ``player_id``
    (the feed's unattributed remainder rows; ~400/season) are dropped when ``drop_unidentified``.
    After that, ``(player_id, season, week)`` is unique.
    """
    cols = None
    if columns is not None:
        cols = list(dict.fromkeys(["season", "posteam", "week", "game_id", "player_id", "full_name", "position"] + list(columns)))
    df = _load_by_season("ep_weekly_{season}.parquet", f"{FFOPP_BASE}/ep_weekly_{{season}}.parquet",
                         _seasons(seasons, 2016), columns=cols, min_season=2016)
    if df.empty:
        return df
    df["team"] = normalize_team_series(df["posteam"])
    df["week"] = pd.to_numeric(df["week"], errors="coerce").astype("Int64")
    if drop_unidentified:
        n0 = len(df)
        df = df[df["player_id"].notna()].reset_index(drop=True)
        if n0 - len(df):
            log.debug("ep_weekly: dropped %d rows without player_id", n0 - len(df))
        dups = df.duplicated(["player_id", "season", "week"], keep=False)
        if dups.any():  # a player traded mid-week appears twice: keep the row with more opportunities
            log.warning("ep_weekly: %d duplicate (player, season, week) rows; keeping the busiest", int(dups.sum()))
            opp = df.get("pass_attempt", 0) + df.get("rec_attempt", 0) + df.get("rush_attempt", 0)
            df = df.assign(_opp=opp).sort_values("_opp", ascending=False).drop_duplicates(
                ["player_id", "season", "week"]).drop(columns="_opp").sort_values(["season", "week", "player_id"]).reset_index(drop=True)
    return df
