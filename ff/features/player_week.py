"""Long player-game table: one row per (player_id, season, week) (DESIGN.md §2.2).

:func:`build_player_week` stacks

* nflverse ``stats_player_week`` rows for QB/RB/WR/TE/K (fullbacks folded into RB),
* synthetic ``DST_<TEAM>`` rows from ``stats_team_week`` (points allowed taken from the actual
  opponent score in ``games.csv`` when available),
* **roster rows** for players who were on an active/inactive roster the week their team played
  but recorded no stat line (``y_played = 0`` unless snap counts show snaps) so the
  play-probability model has negatives (weekly rosters exist from 2002),

and attaches expected stats (ffopportunity, 2016+), snap counts (2013+, joined via the PFR id
crosswalk with a name+team+week fallback), play-by-play usage (2016+, :mod:`ff.features.pbp_usage`),
team totals for share features, game context from ``games.csv`` (opponent, home, gameday, Vegas
spread/total/implied totals, roof, surface, rest, temperature, wind ...), the game-week injury
report, weekly roster status and the depth-chart rank published before the game.

``fp`` is the fantasy score under the active :class:`~ff.config.LeagueConfig` (``ff.scoring``);
``y_played`` is 1 when the player recorded a stat line or any offensive/special-teams snap
(DST rows always 1). The scoring-independent part is cached as
``data/ff/processed/player_week_base_<first>_<last>.parquet`` and the scored table as
``player_week_<scoring_hash>.parquet``.

Post-game columns (raw stats, ``*_exp``, snaps, usage, ``team_points`` ...) are *targets or
history*; downstream features must only use them through strictly-prior windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.data.ffopportunity import EP_EXP_COLS, load_ep_weekly
from ff.data.ids import PlayerIdMap
from ff.data.nflverse import (current_season, dst_weekly_rows, filter_fantasy_positions, load_depth_charts,
                              load_injuries, load_schedules, load_snap_counts, load_team_stats, load_weekly_rosters,
                              load_weekly_stats, normalize_position)
from ff.features.pbp_usage import PLAYER_USAGE_COLS, TEAM_CONTEXT_COLS, load_pbp_usage
from ff.paths import PROCESSED_DIR
from ff.schemas import PLAYER_WEEK_KEYS
from ff.scoring import dst_points, player_points
from ff.utils import get_logger, normalize_name, timer

log = get_logger(__name__)

__all__ = [
    "build_player_week", "team_games_table", "attach_game_context", "roster_rows", "attach_snap_counts",
    "attach_expected_points", "attach_pbp_usage", "attach_team_totals", "attach_injuries", "attach_roster_status",
    "attach_depth_rank", "compute_fp", "PLAYER_STAT_COLS", "DST_STAT_COLS", "GAME_CONTEXT_COLS", "TEAM_TOTAL_COLS",
    "player_week_path",
]

#: Raw offensive/kicking stat columns kept from ``stats_player_week`` (intersected with the file schema).
PLAYER_STAT_COLS: list[str] = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "sack_yards_lost", "sack_fumbles", "sack_fumbles_lost", "passing_air_yards", "passing_yards_after_catch",
    "passing_first_downs", "passing_epa", "passing_cpoe", "passing_2pt_conversions", "pacr",
    "carries", "rushing_yards", "rushing_tds", "rushing_fumbles", "rushing_fumbles_lost", "rushing_first_downs",
    "rushing_epa", "rushing_2pt_conversions",
    "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_fumbles", "receiving_fumbles_lost",
    "receiving_air_yards", "receiving_yards_after_catch", "receiving_first_downs", "receiving_epa",
    "receiving_2pt_conversions", "racr", "target_share", "air_yards_share", "wopr", "special_teams_tds",
    "fg_made", "fg_att", "fg_missed", "fg_blocked", "fg_long", "fg_made_0_19", "fg_made_20_29", "fg_made_30_39",
    "fg_made_40_49", "fg_made_50_59", "fg_made_60_", "fg_missed_0_19", "fg_missed_20_29", "fg_missed_30_39",
    "fg_missed_40_49", "fg_missed_50_59", "fg_missed_60_", "fg_made_distance", "pat_made", "pat_att", "pat_missed",
    "pat_blocked", "fantasy_points", "fantasy_points_ppr",
]
#: Defensive columns kept on DST rows.
DST_STAT_COLS: list[str] = [
    "def_sacks", "def_interceptions", "def_interception_yards", "def_tds", "def_fumbles_forced", "fumble_recovery_opp",
    "fumble_recovery_yards_opp", "fumble_recovery_tds", "def_safeties", "def_punt_blocks", "def_pat_blocks", "def_fg_blocks",
    "def_pass_defended", "def_qb_hits", "def_tackles_for_loss", "def_2pt_made", "special_teams_tds",
    "points_allowed", "yards_allowed",
]
#: Game-context columns produced by :func:`team_games_table`.
GAME_CONTEXT_COLS: list[str] = [
    "game_id", "opponent", "home", "gameday", "season_type", "game_type", "kickoff", "weekday", "kickoff_hour",
    "primetime", "spread", "total_line", "implied_total", "opp_implied", "favored", "moneyline", "rest", "opp_rest",
    "rest_diff", "roof", "dome", "surface", "grass", "temp", "wind", "div_game", "team_points", "opp_points",
    "team_won", "neutral_site",
]
#: Team-week totals attached to every player row (share denominators).
TEAM_TOTAL_COLS: list[str] = [
    "tm_attempts", "tm_completions", "tm_passing_yards", "tm_passing_tds", "tm_carries", "tm_rushing_yards",
    "tm_rushing_tds", "tm_targets", "tm_receptions", "tm_receiving_yards", "tm_receiving_tds", "tm_air_yards",
    "tm_fg_att", "tm_pat_att", "tm_plays_stats", "tm_yards", "tm_rz_targets", "tm_rz_carries", "tm_gl_carries",
    "tm_i10_carries", "tm_ez_targets", "tm_deep_targets", "tm_targets_pbp", "tm_carries_pbp", "tm_air_yards_pbp",
]
EP_KEEP_COLS: list[str] = EP_EXP_COLS + [
    "total_fantasy_points_diff", "rec_fantasy_points_diff", "rush_fantasy_points_diff", "pass_fantasy_points_diff",
    "total_fantasy_points_exp_team", "rec_fantasy_points_exp_team", "rush_fantasy_points_exp_team",
    "pass_fantasy_points_exp_team", "rec_attempt_team", "rush_attempt_team", "pass_attempt_team", "rec_air_yards",
    "rec_air_yards_team", "rec_attempt", "rush_attempt", "rec_touchdown_exp_team", "rush_touchdown_exp_team",
]
SNAP_COLS = ["offense_snaps", "offense_pct", "st_snaps", "st_pct"]
INJURY_COLS = ["inj_report_status", "inj_practice_status", "inj_primary", "inj_on_report"]
ROSTER_STATUS_COLS = ["roster_status"]
DEPTH_COLS = ["depth_rank", "depth_position", "depth_as_of_days"]
META_COLS = ["name", "position", "team"]

_ROSTER_STATUSES_FOR_ROWS = ("ACT", "INA")
_REPORT_ORDER = {"Out": 3, "Doubtful": 2, "Questionable": 1}


# ---------------------------------------------------------------------------
# game context
# ---------------------------------------------------------------------------

def team_games_table(games: pd.DataFrame | None = None, seasons: Iterable[int] | None = None) -> pd.DataFrame:
    """One row per (season, week, team) from ``games.csv`` with the game seen from that team's side.

    Columns: ``season, week, team`` + :data:`GAME_CONTEXT_COLS`. ``spread`` is positive when the team
    is favoured (nflverse ``spread_line`` is home-favoured-positive); ``implied_total`` is the team's
    Vegas implied score; ``rest`` days since the previous game; ``team_points``/``opp_points`` are the
    final scores (NaN for unplayed games) — history only, never a same-game feature.
    """
    g = load_schedules() if games is None else games
    if g.empty:
        return pd.DataFrame(columns=["season", "week", "team"] + GAME_CONTEXT_COLS)
    if seasons is not None:
        ss = {int(s) for s in seasons}
        g = g[g["season"].astype(int).isin(ss)]
    g = g[g["home_team"].notna() & g["away_team"].notna()].copy()
    tl = pd.to_numeric(g["total_line"], errors="coerce")
    sl = pd.to_numeric(g["spread_line"], errors="coerce")
    gameday = pd.to_datetime(g["gameday"], errors="coerce")
    kickoff = pd.to_datetime(g["gameday"].astype(str) + " " + g["gametime"].fillna("13:00").astype(str), errors="coerce")
    roof = g["roof"].astype(object).str.lower() if "roof" in g.columns else pd.Series(None, index=g.index, dtype=object)
    surface = g["surface"].astype(object).str.lower() if "surface" in g.columns else pd.Series(None, index=g.index, dtype=object)
    common = pd.DataFrame({
        "season": g["season"].astype(int), "week": g["week"].astype(int), "game_id": g["game_id"].astype(object),
        "gameday": gameday, "game_type": g["game_type"].astype(object),
        "season_type": np.where(g["game_type"].astype(str).eq("REG"), "REG", "POST"),
        "kickoff": kickoff, "weekday": g["weekday"].astype(object) if "weekday" in g.columns else None,
        "kickoff_hour": kickoff.dt.hour + kickoff.dt.minute / 60.0,
        "total_line": tl, "roof": roof, "dome": roof.isin(["dome", "closed"]).astype(float).where(roof.notna()),
        "surface": surface, "grass": surface.eq("grass").astype(float).where(surface.notna()),
        "temp": pd.to_numeric(g["temp"], errors="coerce") if "temp" in g.columns else np.nan,
        "wind": pd.to_numeric(g["wind"], errors="coerce") if "wind" in g.columns else np.nan,
        "div_game": pd.to_numeric(g["div_game"], errors="coerce") if "div_game" in g.columns else np.nan,
        "neutral_site": g["location"].astype(str).str.lower().eq("neutral").astype(float) if "location" in g.columns else 0.0,
    }, index=g.index)
    common["primetime"] = (common["kickoff_hour"] >= 19.0).astype(float).where(common["kickoff_hour"].notna())
    home_score = pd.to_numeric(g["home_score"], errors="coerce")
    away_score = pd.to_numeric(g["away_score"], errors="coerce")
    home_rest = pd.to_numeric(g["home_rest"], errors="coerce") if "home_rest" in g.columns else np.nan
    away_rest = pd.to_numeric(g["away_rest"], errors="coerce") if "away_rest" in g.columns else np.nan
    home_ml = pd.to_numeric(g["home_moneyline"], errors="coerce") if "home_moneyline" in g.columns else np.nan
    away_ml = pd.to_numeric(g["away_moneyline"], errors="coerce") if "away_moneyline" in g.columns else np.nan
    home = common.copy()
    home["team"] = g["home_team"].astype(object)
    home["opponent"] = g["away_team"].astype(object)
    home["home"] = 1
    home["spread"] = sl
    home["implied_total"] = tl / 2 + sl / 2
    home["opp_implied"] = tl / 2 - sl / 2
    home["moneyline"] = home_ml
    home["rest"] = home_rest
    home["opp_rest"] = away_rest
    home["team_points"] = home_score
    home["opp_points"] = away_score
    away = common.copy()
    away["team"] = g["away_team"].astype(object)
    away["opponent"] = g["home_team"].astype(object)
    away["home"] = 0
    away["spread"] = -sl
    away["implied_total"] = tl / 2 - sl / 2
    away["opp_implied"] = tl / 2 + sl / 2
    away["moneyline"] = away_ml
    away["rest"] = away_rest
    away["opp_rest"] = home_rest
    away["team_points"] = away_score
    away["opp_points"] = home_score
    out = pd.concat([home, away], ignore_index=True)
    out["favored"] = (out["spread"] > 0).astype(float).where(out["spread"].notna())
    out["rest_diff"] = out["rest"] - out["opp_rest"]
    out["team_won"] = (out["team_points"] > out["opp_points"]).astype(float).where(out["team_points"].notna())
    out = out.drop_duplicates(["season", "week", "team"]).sort_values(["season", "week", "team"]).reset_index(drop=True)
    return out[["season", "week", "team"] + GAME_CONTEXT_COLS]


def attach_game_context(df: pd.DataFrame, team_games: pd.DataFrame, drop_unmatched: bool = True) -> pd.DataFrame:
    """Merge :data:`GAME_CONTEXT_COLS` onto ``df`` by ``(season, week, team)``.

    Existing ``game_id``/``opponent`` columns are replaced by the schedule's; rows whose team has no
    game that week are dropped when ``drop_unmatched`` (Pro Bowl / bad team codes).
    """
    out = df.drop(columns=[c for c in GAME_CONTEXT_COLS if c in df.columns])
    out = out.merge(team_games, on=["season", "week", "team"], how="left")
    if drop_unmatched:
        miss = out["game_id"].isna()
        if miss.any():
            log.info("dropping %d rows without a scheduled game", int(miss.sum()))
            out = out[~miss]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# stat rows
# ---------------------------------------------------------------------------

def _player_stat_rows(seasons: Sequence[int]) -> pd.DataFrame:
    cols = ["player_id", "player_display_name", "player_name", "position", "season", "week", "season_type", "game_id",
            "team", "opponent_team"] + PLAYER_STAT_COLS
    st = load_weekly_stats(seasons, columns=cols)
    if st.empty:
        return pd.DataFrame(columns=PLAYER_WEEK_KEYS + META_COLS)
    st = filter_fantasy_positions(st, "position")
    st = st[st["player_id"].notna() & st["team"].notna()].copy()
    st["name"] = st["player_display_name"].where(st["player_display_name"].notna(), st.get("player_name"))
    st = st.drop(columns=[c for c in ("player_display_name", "player_name") if c in st.columns])
    st["season"] = st["season"].astype(int)
    st["week"] = st["week"].astype(int)
    st["stat_row"] = 1.0
    # a player with two rows in one week (mid-week trade) -> keep the busier one
    dup = st.duplicated(PLAYER_WEEK_KEYS, keep=False)
    if dup.any():
        opp = pd.to_numeric(st.get("attempts", 0), errors="coerce").fillna(0) + pd.to_numeric(st.get("carries", 0), errors="coerce").fillna(0) \
            + pd.to_numeric(st.get("targets", 0), errors="coerce").fillna(0)
        st = st.assign(_opp=opp).sort_values("_opp", ascending=False).drop_duplicates(PLAYER_WEEK_KEYS).drop(columns="_opp")
    return st.reset_index(drop=True)


def _dst_stat_rows(seasons: Sequence[int], team_games: pd.DataFrame) -> pd.DataFrame:
    tw = load_team_stats(seasons)
    if tw.empty:
        return pd.DataFrame(columns=PLAYER_WEEK_KEYS + META_COLS)
    d = dst_weekly_rows(tw)
    d = d.rename(columns={"player_display_name": "name", "opponent_team": "opponent_team"})
    keep = ["player_id", "name", "position", "season", "week", "season_type", "game_id", "team", "opponent_team"] + \
        [c for c in DST_STAT_COLS if c in d.columns]
    d = d[keep].copy()
    d["season"] = d["season"].astype(int)
    d["week"] = d["week"].astype(int)
    # exact points allowed from the schedule when the game has a result
    tg = team_games[["season", "week", "team", "opp_points", "team_points"]]
    d = d.merge(tg, on=["season", "week", "team"], how="left")
    d["points_allowed"] = pd.to_numeric(d["opp_points"], errors="coerce").where(d["opp_points"].notna(), d["points_allowed"])
    d = d.drop(columns=["opp_points", "team_points"])
    d["def_blocks"] = sum(pd.to_numeric(d[c], errors="coerce").fillna(0.0) for c in ("def_punt_blocks", "def_pat_blocks", "def_fg_blocks") if c in d.columns)
    d["stat_row"] = 1.0
    return d.drop_duplicates(PLAYER_WEEK_KEYS).reset_index(drop=True)


def roster_rows(seasons: Sequence[int], team_games: pd.DataFrame, statuses: Sequence[str] = _ROSTER_STATUSES_FOR_ROWS) -> pd.DataFrame:
    """Fantasy-position players on a weekly roster (``status`` in ``statuses``) whose team plays that week.

    Returns ``player_id, name, position, team, season, week, roster_status``; one row per key.
    """
    ro = load_weekly_rosters(seasons, columns=["season", "week", "team", "position", "status", "gsis_id", "full_name"])
    if ro.empty:
        return pd.DataFrame(columns=PLAYER_WEEK_KEYS + META_COLS + ["roster_status"])
    ro = ro[ro["gsis_id"].notna() & ro["team"].notna() & ro["week"].notna()].copy()
    ro["position"] = ro["position"].map(normalize_position)
    ro = ro[ro["position"].isin(["QB", "RB", "WR", "TE", "K"])]
    ro = ro[ro["status"].astype(str).isin(list(statuses))]
    ro = ro.rename(columns={"gsis_id": "player_id", "full_name": "name", "status": "roster_status"})
    ro["season"] = ro["season"].astype(int)
    ro["week"] = ro["week"].astype(int)
    playing = team_games[["season", "week", "team"]].drop_duplicates()
    ro = ro.merge(playing, on=["season", "week", "team"], how="inner")
    order = {"ACT": 0, "INA": 1}
    ro["_o"] = ro["roster_status"].map(order).fillna(9)
    ro = ro.sort_values("_o").drop_duplicates(PLAYER_WEEK_KEYS).drop(columns="_o")
    return ro[PLAYER_WEEK_KEYS + META_COLS + ["roster_status"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# attachments
# ---------------------------------------------------------------------------

def attach_roster_status(df: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Add ``roster_status`` (ACT/INA/RES/DEV/CUT/...) from the weekly roster of that (season, week)."""
    ro = load_weekly_rosters(seasons, columns=["season", "week", "gsis_id", "status", "team"])
    out = df.drop(columns=[c for c in ("roster_status_new",) if c in df.columns])
    if ro.empty:
        if "roster_status" not in out.columns:
            out["roster_status"] = None
        return out
    ro = ro[ro["gsis_id"].notna() & ro["week"].notna()].copy()
    ro["season"] = ro["season"].astype(int)
    ro["week"] = ro["week"].astype(int)
    ro = ro.rename(columns={"gsis_id": "player_id", "status": "roster_status_new"})
    # prefer the row matching the player's team that week, then ACT
    ro["_o"] = ro["roster_status_new"].map({"ACT": 0, "INA": 1, "RES": 2}).fillna(3)
    ro = ro.sort_values("_o")
    same_team = ro.drop_duplicates(["player_id", "season", "week", "team"])[["player_id", "season", "week", "team", "roster_status_new"]]
    any_team = ro.drop_duplicates(["player_id", "season", "week"])[["player_id", "season", "week", "roster_status_new"]].rename(
        columns={"roster_status_new": "roster_status_any"})
    out = out.merge(same_team, on=["player_id", "season", "week", "team"], how="left")
    out = out.merge(any_team, on=["player_id", "season", "week"], how="left")
    status = out["roster_status_new"].where(out["roster_status_new"].notna(), out["roster_status_any"])
    if "roster_status" in out.columns:
        status = status.where(status.notna(), out["roster_status"])
    out["roster_status"] = status.astype(object)
    return out.drop(columns=["roster_status_new", "roster_status_any"])


def attach_snap_counts(df: pd.DataFrame, seasons: Sequence[int], ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Add :data:`SNAP_COLS` (2013+). PFR ids are mapped through :class:`PlayerIdMap`; unmapped rows fall
    back to a normalised-name + team + week match against ``df``."""
    sc = load_snap_counts([s for s in seasons if s >= 2012])
    out = df.drop(columns=[c for c in SNAP_COLS if c in df.columns])
    if sc.empty:
        for c in SNAP_COLS:
            out[c] = np.nan
        return out
    sc = sc[sc["position"].astype(str).isin(["QB", "RB", "WR", "TE", "K", "FB", "HB", "P"])].copy()
    sc["season"] = sc["season"].astype(int)
    sc["week"] = sc["week"].astype(int)
    ids = ids or PlayerIdMap.load()
    sc["player_id"] = ids.map_ids(sc["pfr_player_id"], "pfr")
    unmapped = sc["player_id"].isna()
    if unmapped.any():
        key_df = df[["player_id", "name", "team", "season", "week"]].dropna(subset=["name"]).copy()
        key_df["_key"] = key_df["name"].map(normalize_name)
        key_df = key_df.drop_duplicates(["_key", "team", "season", "week"])
        um = sc[unmapped].copy()
        um["_key"] = um["player"].map(normalize_name)
        um = um.merge(key_df[["_key", "team", "season", "week", "player_id"]].rename(columns={"player_id": "_pid"}),
                      on=["_key", "team", "season", "week"], how="left")
        sc.loc[unmapped, "player_id"] = um["_pid"].to_numpy()
        log.info("snap counts: %d/%d unmapped PFR ids resolved by name", int(um["_pid"].notna().sum()), int(unmapped.sum()))
    sc = sc[sc["player_id"].notna()]
    agg = sc.groupby(["player_id", "season", "week"], as_index=False)[SNAP_COLS].max()
    out = out.merge(agg, on=["player_id", "season", "week"], how="left")
    return out


def attach_expected_points(df: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Add ffopportunity expected stats (:data:`EP_KEEP_COLS`, 2016+; NaN otherwise)."""
    ss = [s for s in seasons if s >= 2016]
    out = df.drop(columns=[c for c in EP_KEEP_COLS if c in df.columns])
    ep = load_ep_weekly(ss, columns=EP_KEEP_COLS) if ss else pd.DataFrame()
    if ep.empty:
        for c in EP_KEEP_COLS:
            out[c] = np.nan
        return out
    keep = [c for c in EP_KEEP_COLS if c in ep.columns]
    ep = ep[["player_id", "season", "week"] + keep].copy()
    ep["season"] = pd.to_numeric(ep["season"], errors="coerce").astype(int)
    ep["week"] = pd.to_numeric(ep["week"], errors="coerce").astype(int)
    ep = ep.drop_duplicates(["player_id", "season", "week"])
    out = out.merge(ep, on=["player_id", "season", "week"], how="left")
    for c in EP_KEEP_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


def attach_pbp_usage(df: pd.DataFrame, seasons: Sequence[int], refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Add player usage (:data:`PLAYER_USAGE_COLS`) and team context (``team_`` + :data:`TEAM_CONTEXT_COLS`).

    Returns ``(df, player_usage, team_context)``; the raw frames feed team totals / rolling team features.
    """
    ss = [s for s in seasons if s >= 2016]
    team_cols = [f"team_{c}" for c in TEAM_CONTEXT_COLS]
    out = df.drop(columns=[c for c in PLAYER_USAGE_COLS + team_cols if c in df.columns])
    pu, tc = load_pbp_usage(ss, refresh=refresh) if ss else (pd.DataFrame(), pd.DataFrame())
    if pu.empty:
        for c in PLAYER_USAGE_COLS + team_cols:
            out[c] = np.nan
        return out, pu, tc
    pux = pu.drop(columns=["game_id", "team"]).drop_duplicates(["player_id", "season", "week"])
    out = out.merge(pux, on=["player_id", "season", "week"], how="left")
    tcx = tc.drop(columns=["game_id"]).rename(columns={c: f"team_{c}" for c in TEAM_CONTEXT_COLS})
    tcx = tcx.drop_duplicates(["season", "week", "team"])
    out = out.merge(tcx, on=["season", "week", "team"], how="left")
    return out, pu, tc


def attach_team_totals(df: pd.DataFrame, seasons: Sequence[int], player_usage: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add :data:`TEAM_TOTAL_COLS` per (season, week, team) from ``stats_team_week`` (+ pbp usage sums)."""
    out = df.drop(columns=[c for c in TEAM_TOTAL_COLS if c in df.columns])
    tw = load_team_stats(seasons, columns=["season", "week", "team", "attempts", "completions", "passing_yards", "passing_tds",
                                           "carries", "rushing_yards", "rushing_tds", "targets", "receptions",
                                           "receiving_yards", "receiving_tds", "receiving_air_yards", "fg_att", "pat_att"])
    if not tw.empty:
        tw = tw.rename(columns={"receiving_air_yards": "air_yards"})
        num = {c: pd.to_numeric(tw[c], errors="coerce") for c in tw.columns if c not in ("season", "week", "team")}
        t = pd.DataFrame({"season": tw["season"].astype(int), "week": tw["week"].astype(int), "team": tw["team"].astype(object)})
        for c, s in num.items():
            t[f"tm_{c}"] = s
        t["tm_plays_stats"] = t["tm_attempts"].fillna(0) + t["tm_carries"].fillna(0)
        t["tm_yards"] = t["tm_passing_yards"].fillna(0) + t["tm_rushing_yards"].fillna(0)
        t = t.drop_duplicates(["season", "week", "team"])
        out = out.merge(t, on=["season", "week", "team"], how="left")
    if player_usage is not None and len(player_usage):
        pu = player_usage
        agg = pu.groupby(["season", "week", "team"], as_index=False).agg(
            tm_rz_targets=("rz_targets", "sum"), tm_rz_carries=("rz_carries", "sum"), tm_gl_carries=("gl_carries", "sum"),
            tm_i10_carries=("i10_carries", "sum"), tm_ez_targets=("ez_targets", "sum"), tm_deep_targets=("deep_targets", "sum"),
            tm_targets_pbp=("targets_pbp", "sum"), tm_carries_pbp=("carries_pbp", "sum"), tm_air_yards_pbp=("air_yards_pbp", "sum"))
        agg["season"] = agg["season"].astype(int)
        agg["week"] = agg["week"].astype(int)
        out = out.merge(agg, on=["season", "week", "team"], how="left")
    for c in TEAM_TOTAL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


def attach_injuries(df: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Add the game-week injury report (:data:`INJURY_COLS`; 2009+).

    ``inj_report_status`` ∈ {Out, Doubtful, Questionable, None}, ``inj_practice_status`` the last practice
    designation (``DNP``/``Limited``/``Full``/None), ``inj_primary`` the body part, ``inj_on_report`` 1/0.
    """
    out = df.drop(columns=[c for c in INJURY_COLS if c in df.columns])
    inj = load_injuries([s for s in seasons if s >= 2009])
    if inj.empty:
        out["inj_report_status"] = None
        out["inj_practice_status"] = None
        out["inj_primary"] = None
        out["inj_on_report"] = np.nan
        return out
    inj = inj[inj["gsis_id"].notna() & inj["week"].notna()].copy()
    inj["season"] = inj["season"].astype(int)
    inj["week"] = inj["week"].astype(int)
    inj["_o"] = inj["report_status"].map(_REPORT_ORDER).fillna(0)
    inj = inj.sort_values("_o", ascending=False).drop_duplicates(["gsis_id", "season", "week"])
    prac = inj["practice_status"].astype(object).map(
        lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else
        ("DNP" if "Did Not" in v else "Limited" if "Limited" in v else "Full" if "Full" in v else v))
    j = pd.DataFrame({
        "player_id": inj["gsis_id"].astype(object), "season": inj["season"], "week": inj["week"],
        "inj_report_status": inj["report_status"].astype(object).where(inj["report_status"].notna(), None),
        "inj_practice_status": prac,
        "inj_primary": inj["report_primary_injury"].astype(object).where(inj["report_primary_injury"].notna(),
                                                                          inj["practice_primary_injury"].astype(object)),
        "inj_on_report": 1.0,
    })
    out = out.merge(j, on=["player_id", "season", "week"], how="left")
    covered = out["season"] >= 2009
    out["inj_on_report"] = out["inj_on_report"].fillna(0.0).where(covered, np.nan)
    return out


def _fantasy_depth_positions() -> list[str]:
    return ["QB", "RB", "WR", "TE", "K", "FB"]


def attach_depth_rank(df: pd.DataFrame, seasons: Sequence[int], team_games: pd.DataFrame,
                      depth_charts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add :data:`DEPTH_COLS`: the player's rank on the latest depth chart published strictly before ``gameday``.

    Old-format charts (2001-2024) are weekly with ``as_of`` = week start − 1 day; new-format (2025+)
    snapshots are daily, and the latest snapshot with ``as_of < gameday`` (UTC midnight) is used.
    ``depth_rank`` is the best (lowest) rank across the player's fantasy-position slots (``FB``
    slots count for RBs), ``depth_position`` that slot, ``depth_as_of_days`` the chart age in days.
    """
    out = df.drop(columns=[c for c in DEPTH_COLS if c in df.columns])
    ss = [s for s in seasons if s >= 2001]
    dc = depth_charts if depth_charts is not None else (load_depth_charts(ss, schedules=None) if ss else pd.DataFrame())
    if dc is None or dc.empty or "gameday" not in out.columns:
        for c in DEPTH_COLS:
            out[c] = np.nan
        return out
    dc = dc[dc["gsis_id"].notna() & dc["team"].notna() & dc["as_of"].notna()]
    dc = dc[dc["position"].astype(str).isin(_fantasy_depth_positions())].copy()
    dc["season"] = dc["season"].astype(int)
    dc["depth_rank"] = pd.to_numeric(dc["depth_rank"], errors="coerce")
    # choose the snapshot per (season, team, gameday)
    snaps = dc[["season", "team", "as_of"]].drop_duplicates().sort_values("as_of")
    tg = team_games[["season", "week", "team", "gameday"]].drop_duplicates(["season", "week", "team"]).copy()
    tg = tg[tg["gameday"].notna()]
    tg["_gd"] = pd.to_datetime(tg["gameday"]).dt.tz_localize("UTC")
    tg = tg.sort_values("_gd")
    chosen = pd.merge_asof(tg, snaps.rename(columns={"as_of": "_as_of"}), left_on="_gd", right_on="_as_of",
                           by=["season", "team"], direction="backward", allow_exact_matches=False)
    chosen = chosen[chosen["_as_of"].notna()]
    chosen["depth_as_of_days"] = (chosen["_gd"] - chosen["_as_of"]).dt.total_seconds() / 86400.0
    dc = dc.rename(columns={"as_of": "_as_of", "gsis_id": "player_id"})
    m = chosen[["season", "week", "team", "_as_of", "depth_as_of_days"]].merge(
        dc[["season", "team", "_as_of", "player_id", "position", "depth_rank"]], on=["season", "team", "_as_of"], how="inner")
    m = m.sort_values("depth_rank").drop_duplicates(["player_id", "season", "week", "team"])
    m = m.rename(columns={"position": "depth_position"})[["player_id", "season", "week", "team", "depth_rank", "depth_position", "depth_as_of_days"]]
    out = out.merge(m, on=["player_id", "season", "week", "team"], how="left")
    return out


# ---------------------------------------------------------------------------
# scoring / labels / assembly
# ---------------------------------------------------------------------------

def compute_fp(df: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """Fantasy points for player-week rows: ``player_points`` for players, ``dst_points`` for DST rows."""
    fp = pd.Series(0.0, index=df.index)
    is_dst = df["position"].astype(str).eq("DST")
    if (~is_dst).any():
        fp.loc[~is_dst] = player_points(df.loc[~is_dst], cfg).to_numpy()
    if is_dst.any():
        fp.loc[is_dst] = dst_points(df.loc[is_dst], cfg).to_numpy()
    return fp.astype(float)


def _label_played(df: pd.DataFrame) -> pd.Series:
    """1 if a stat line exists or any offensive / special-teams snap was recorded; DST always 1."""
    stat = df.get("stat_row", pd.Series(0.0, index=df.index)).fillna(0.0).astype(float).eq(1.0)
    snaps = pd.to_numeric(df.get("offense_snaps"), errors="coerce").fillna(0) > 0
    st = pd.to_numeric(df.get("st_snaps"), errors="coerce").fillna(0) > 0
    dst = df["position"].astype(str).eq("DST")
    return (stat | snaps | st | dst).astype(float)


def player_week_path(cfg: LeagueConfig | None = None, seasons: Sequence[int] | None = None) -> "Path":
    """Cache location: ``player_week_<hash>.parquet`` (default seasons) or ``player_week_<hash>_<a>_<b>.parquet``."""
    tag = "base" if cfg is None else cfg.scoring_hash()
    if seasons is None:
        return Path(PROCESSED_DIR) / f"player_week_{tag}.parquet"
    ss = sorted(int(s) for s in seasons)
    return Path(PROCESSED_DIR) / f"player_week_{tag}_{ss[0]}_{ss[-1]}.parquet"


def _default_seasons() -> list[int]:
    return list(range(2002, current_season() + 1))


def _read_covering_cache(tag: str, seasons: Sequence[int], exact_path: "Path") -> pd.DataFrame | None:
    """Return the cached table for ``seasons`` from ``exact_path`` or from any cached range covering it.

    Caches are named ``player_week_<tag>[_<first>_<last>].parquet``; the default-range file (no suffix)
    covers 2002..current. The in-progress season is never served from a covering (superset) cache
    because its rows change as weeks are played.
    """
    import re

    lo, hi = int(min(seasons)), int(max(seasons))
    candidates: list[tuple[int, Path]] = []
    if exact_path.exists():
        candidates.append((0, exact_path))
    pat = re.compile(rf"^player_week_{re.escape(tag)}(?:_(\d{{4}})_(\d{{4}}))?\.parquet$")
    for p in Path(PROCESSED_DIR).glob(f"player_week_{tag}*.parquet"):
        m = pat.match(p.name)
        if not m or p == exact_path:
            continue
        a, b = (int(m.group(1)), int(m.group(2))) if m.group(1) else (2002, current_season())
        if a <= lo and b >= hi and hi < current_season():
            candidates.append((b - a, p))
    for _, p in sorted(candidates, key=lambda t: t[0]):
        try:
            df = pd.read_parquet(p)
        except Exception as exc:
            log.warning("player_week cache %s unreadable (%s)", p.name, exc)
            continue
        if p != exact_path:
            df = df[df["season"].isin(list(range(lo, hi + 1)))].reset_index(drop=True)
        return df
    return None


def build_player_week_base(seasons: Iterable[int] | None = None, refresh: bool = False,
                           ids: PlayerIdMap | None = None, include_roster_rows: bool = True) -> pd.DataFrame:
    """Scoring-independent player-week table (everything except ``fp``); cached per season range."""
    ss = sorted({int(s) for s in (_default_seasons() if seasons is None else seasons)})
    path = player_week_path(None, None if seasons is None else ss)
    if not refresh:
        cached = _read_covering_cache("base", ss, path)
        if cached is not None:
            return cached
    ids = ids or PlayerIdMap.load()
    with timer("player_week: schedule", log):
        tg = team_games_table(seasons=ss)
    with timer("player_week: stats", log):
        players = _player_stat_rows(ss)
        dst = _dst_stat_rows(ss, tg)
        pw = pd.concat([players, dst], ignore_index=True, sort=False)
    if include_roster_rows:
        with timer("player_week: roster rows", log):
            ro = roster_rows(ss, tg)
            have = pw[PLAYER_WEEK_KEYS].drop_duplicates()
            ro = ro.merge(have.assign(_have=1), on=PLAYER_WEEK_KEYS, how="left")
            ro = ro[ro["_have"].isna()].drop(columns="_have")
            ro["stat_row"] = 0.0
            log.info("player_week: %d roster-only rows added", len(ro))
            pw = pd.concat([pw, ro], ignore_index=True, sort=False)
    with timer("player_week: game context", log):
        pw = attach_game_context(pw, tg)
    with timer("player_week: roster status", log):
        pw = attach_roster_status(pw, ss)
    with timer("player_week: snap counts", log):
        pw = attach_snap_counts(pw, ss, ids=ids)
    with timer("player_week: expected points", log):
        pw = attach_expected_points(pw, ss)
    with timer("player_week: pbp usage", log):
        pw, pu, _tc = attach_pbp_usage(pw, ss)
    with timer("player_week: team totals", log):
        pw = attach_team_totals(pw, ss, player_usage=pu)
    with timer("player_week: injuries", log):
        pw = attach_injuries(pw, ss)
    with timer("player_week: depth charts", log):
        pw = attach_depth_rank(pw, ss, tg)
    pw = pw.copy()  # defragment after the many column insertions
    pw["y_played"] = _label_played(pw)
    pw["season"] = pw["season"].astype(int)
    pw["week"] = pw["week"].astype(int)
    pw["home"] = pd.to_numeric(pw["home"], errors="coerce").astype("Int64").astype(float)
    for c in PLAYER_STAT_COLS + DST_STAT_COLS:
        if c in pw.columns:
            pw[c] = pd.to_numeric(pw[c], errors="coerce").astype(float)
    pw = pw.drop(columns=[c for c in ("opponent_team",) if c in pw.columns])
    pw = pw.sort_values(["season", "week", "position", "player_id"]).reset_index(drop=True)
    assert not pw.duplicated(PLAYER_WEEK_KEYS).any(), "player_week keys must be unique"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pw.to_parquet(path, index=False)
    except Exception as exc:
        log.warning("could not cache %s: %s", path, exc)
    return pw


def build_player_week(cfg: LeagueConfig, seasons: Iterable[int] | None = None, refresh: bool = False,
                      ids: PlayerIdMap | None = None, include_roster_rows: bool = True) -> pd.DataFrame:
    """Player-week table for ``seasons`` (default 2002..current) scored with ``cfg`` (DESIGN.md §2.2).

    One row per ``(player_id, season, week)`` for QB/RB/WR/TE/K players and ``DST_<TEAM>`` rows, REG and
    POST. Columns: keys, ``name, position, team, opponent, game_id, home, season_type, gameday`` and the
    other :data:`GAME_CONTEXT_COLS`, raw stats (:data:`PLAYER_STAT_COLS` / :data:`DST_STAT_COLS`),
    expected stats (:data:`EP_KEEP_COLS`, 2016+), snaps (:data:`SNAP_COLS`, 2013+), usage
    (:data:`ff.features.pbp_usage.PLAYER_USAGE_COLS` and ``team_*`` context, 2016+), team totals
    (:data:`TEAM_TOTAL_COLS`), injury report (:data:`INJURY_COLS`), ``roster_status``, depth chart
    (:data:`DEPTH_COLS`), ``stat_row`` (1 if nflverse has a stat line), ``y_played`` and ``fp``.

    Cached at ``data/ff/processed/player_week_<scoring_hash>.parquet`` (``refresh`` rebuilds).
    """
    ss = None if seasons is None else sorted({int(s) for s in seasons})
    path = player_week_path(cfg, ss)
    if not refresh:
        cached = _read_covering_cache(cfg.scoring_hash(), ss or _default_seasons(), path)
        if cached is not None:
            return cached
    base = build_player_week_base(ss, refresh=refresh, ids=ids, include_roster_rows=include_roster_rows)
    out = base.copy()
    out["fp"] = compute_fp(out, cfg)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
    except Exception as exc:
        log.warning("could not cache %s: %s", path, exc)
    return out
