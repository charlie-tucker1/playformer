"""Assemble the modeling matrices (DESIGN.md §2.3).

* :func:`build_weekly_matrix` – one row per (player_id, season, week) with keys, meta, feature
  families ``r_`` (rolling usage), ``x_`` (expected points), ``t_`` (own team), ``o_`` (opponent),
  ``a_`` (availability), ``m_`` (season-start market priors), ``d_`` (demographics) and targets
  ``y_fp`` / ``y_played``. Cached at ``data/ff/processed/weekly_matrix_<scoring_hash>.parquet``.
* :func:`build_season_matrix` – one row per (player_id, season) with prior-season aggregates,
  demographics and market priors of that season; targets ``y_fppg, y_games, y_total`` from that
  season's regular-season games.
* :func:`build_prediction_rows` – feature rows (no targets) for every rostered player + K + DST
  for a given NFL week (2026 schedule / rosters / depth charts, history through the last played game).
* :func:`build_season_prediction_rows` – draft-time feature rows for the coming season.
* :func:`feature_columns` / :data:`FEATURE_FAMILIES` – helpers for the model code.

Every feature obeys the leakage rules: rolling stats are strictly prior games (``shift(1)`` inside
player / team ordered by (season, week)); market priors are season-start; Vegas lines, injury
reports, roster status and depth charts are the pre-kickoff values; opponent-allowed stats are
prior games only. ``tests/ff/test_features.py`` proves it by truncating history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.data.ids import PlayerIdMap
from ff.data.market import load_espn_projections, load_ffc_adp
from ff.data.nflverse import current_season, is_offline, load_players, load_rosters, load_weekly_rosters, normalize_position
from ff.features.availability import add_availability_features
from ff.features.market_features import attach_market_features, ffc_format_for, season_market_priors
from ff.features.pbp_usage import load_pbp_usage
from ff.features.player_week import (PLAYER_STAT_COLS, attach_depth_rank, attach_game_context, attach_injuries,
                                     build_player_week, team_games_table)
from ff.features.rolling import (RollingEngine, add_prior_season_features, add_rolling_features,
                                 add_rolling_share_features, season_aggregates)
from ff.features.team_context import (OFFENSE_ROLL_COLS, add_team_rolling, attach_team_context,
                                      build_team_week_table)
from ff.paths import PROCESSED_DIR
from ff.schemas import dst_player_id
from ff.utils import get_logger, timer

log = get_logger(__name__)

__all__ = [
    "build_weekly_matrix", "build_season_matrix", "build_prediction_rows", "build_season_prediction_rows",
    "feature_columns", "FEATURE_FAMILIES", "FEATURE_PREFIXES", "KEY_COLS", "META_COLS", "WEEKLY_TARGETS",
    "SEASON_TARGETS", "weekly_matrix_path", "season_matrix_path", "ROLL_COLS", "EXP_COLS", "SHARE_PAIRS",
]

FEATURE_FAMILIES: dict[str, str] = {
    "r": "rolling usage / production over strictly prior games (means, EWMs, career, season-to-date, shares, prior seasons)",
    "x": "ffopportunity expected-points based (2016+), rolled the same way",
    "t": "own-team context: Vegas implied total / spread / home / rest / roof + rolling offensive tendencies",
    "o": "opponent context: rolling fantasy points allowed by position, defensive EPA, opponent offense tendencies",
    "a": "availability: injury report, practice status, roster status, depth chart, snap / games-played history",
    "m": "season-start market priors: FFC ADP (2015+), ESPN projection + FantasyPros ECR (current season only)",
    "d": "demographics: age, experience, draft capital, size, rookie / new-team flags",
}
FEATURE_PREFIXES = tuple(f"{k}_" for k in FEATURE_FAMILIES)
KEY_COLS = ["player_id", "season", "week"]
META_COLS = ["name", "position", "team", "opponent", "game_id", "gameday", "home", "season_type"]
WEEKLY_TARGETS = ["y_fp", "y_played"]
SEASON_META = ["name", "position", "team"]
SEASON_TARGETS = ["y_fppg", "y_games", "y_total"]

#: Raw per-game columns rolled into ``r_`` features (masked to NaN on non-played weeks).
ROLL_COLS: list[str] = [
    "fp", "targets", "receptions", "receiving_yards", "receiving_tds", "receiving_air_yards", "receiving_yards_after_catch",
    "receiving_first_downs", "receiving_epa", "target_share", "air_yards_share", "wopr", "racr",
    "carries", "rushing_yards", "rushing_tds", "rushing_first_downs", "rushing_epa",
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "passing_air_yards", "passing_epa",
    "passing_cpoe", "sacks_suffered", "fumbles_lost", "touches", "opportunities", "tds", "yards_scrimmage",
    "offense_snaps", "offense_pct", "st_snaps",
    "rz_targets", "i10_targets", "gl_targets", "ez_targets", "deep_targets", "adot", "rec_yac_pbp",
    "rz_carries", "i10_carries", "gl_carries", "scrambles", "stuffed_carries", "explosive_carries",
    "dropbacks", "pass_adot", "deep_attempts", "rz_dropbacks", "rz_pass_attempts", "gl_pass_attempts", "qb_epa_pbp",
    "rz_touches", "gl_touches", "rz_opps",
    "fg_att", "fg_made", "fg_missed", "pat_att", "pat_made", "fg_made_40_49", "fg_made_50p", "fg_long",
    "points_allowed", "yards_allowed", "def_sacks", "def_interceptions", "def_tds", "def_fumbles_forced",
    "fumble_recovery_opp", "def_safeties", "def_blocks", "def_pass_defended", "def_qb_hits", "def_tackles_for_loss",
]
#: Expected-points columns rolled into ``x_`` features.
EXP_COLS: list[str] = [
    "total_fantasy_points_exp", "rec_fantasy_points_exp", "rush_fantasy_points_exp", "pass_fantasy_points_exp",
    "receptions_exp", "rec_yards_gained_exp", "rec_touchdown_exp", "rush_yards_gained_exp", "rush_touchdown_exp",
    "pass_yards_gained_exp", "pass_touchdown_exp", "pass_completions_exp", "total_touchdown_exp",
    "total_fantasy_points_diff", "rec_fantasy_points_diff", "rush_fantasy_points_diff",
]
#: (numerator, denominator, name) share features over the same prior games.
SHARE_PAIRS: list[tuple[str, str, str]] = [
    ("targets", "tm_targets", "tgt_share"), ("receiving_air_yards", "tm_air_yards", "ay_share"),
    ("carries", "tm_carries", "carry_share"), ("attempts", "tm_attempts", "att_share"),
    ("yards_scrimmage", "tm_yards", "yards_share"), ("tds", "tm_tds", "td_share"),
    ("receptions", "tm_receptions", "rec_share"), ("rz_targets", "tm_rz_targets", "rz_tgt_share"),
    ("rz_carries", "tm_rz_carries", "rz_carry_share"), ("gl_carries", "tm_gl_carries", "gl_carry_share"),
    ("i10_carries", "tm_i10_carries", "i10_carry_share"), ("ez_targets", "tm_ez_targets", "ez_tgt_share"),
    ("deep_targets", "tm_deep_targets", "deep_tgt_share"), ("rz_opps", "tm_rz_opps", "rz_opp_share"),
    ("opportunities", "tm_opportunities", "opp_share"),
]
EXP_SHARE_PAIRS: list[tuple[str, str, str]] = [
    ("total_fantasy_points_exp", "total_fantasy_points_exp_team", "exp_share"),
    ("rec_fantasy_points_exp", "rec_fantasy_points_exp_team", "rec_exp_share"),
    ("rush_fantasy_points_exp", "rush_fantasy_points_exp_team", "rush_exp_share"),
    ("rec_touchdown_exp", "rec_touchdown_exp_team", "rec_td_exp_share"),
    ("rush_touchdown_exp", "rush_touchdown_exp_team", "rush_td_exp_share"),
]
#: Per-(player, season) aggregates used for prior-season features (weekly) and the season matrix.
PRIOR_AGG: dict[str, str] = {
    "fp": "mean", "targets": "mean", "receptions": "mean", "receiving_yards": "mean", "receiving_tds": "mean",
    "receiving_air_yards": "mean", "target_share": "mean", "air_yards_share": "mean", "wopr": "mean",
    "carries": "mean", "rushing_yards": "mean", "rushing_tds": "mean", "attempts": "mean", "passing_yards": "mean",
    "passing_tds": "mean", "passing_interceptions": "mean", "touches": "mean", "opportunities": "mean", "tds": "mean",
    "yards_scrimmage": "mean", "offense_pct": "mean", "offense_snaps": "mean", "rz_touches": "mean", "gl_touches": "mean",
    "rz_opps": "mean", "ez_targets": "mean", "deep_targets": "mean", "adot": "mean", "dropbacks": "mean",
    "fg_att": "mean", "fg_made": "mean", "pat_att": "mean", "points_allowed": "mean", "yards_allowed": "mean",
    "def_sacks": "mean", "def_interceptions": "mean", "def_tds": "mean", "fumbles_lost": "mean",
}
PRIOR_EXP_AGG: dict[str, str] = {
    "total_fantasy_points_exp": "mean", "rec_fantasy_points_exp": "mean", "rush_fantasy_points_exp": "mean",
    "pass_fantasy_points_exp": "mean", "total_touchdown_exp": "mean", "total_fantasy_points_diff": "mean",
}
_STAT_MASK_COLS = list(dict.fromkeys(ROLL_COLS + EXP_COLS + ["total_fantasy_points_exp_team", "rec_fantasy_points_exp_team",
                                                              "rush_fantasy_points_exp_team", "rec_touchdown_exp_team",
                                                              "rush_touchdown_exp_team"]))
_DEMO_COLS = ["d_age", "d_years_exp", "d_draft_round", "d_draft_pick", "d_undrafted", "d_height", "d_weight", "d_rookie",
              "d_second_year", "d_new_team", "d_bmi"]


# ---------------------------------------------------------------------------
# paths / helpers
# ---------------------------------------------------------------------------

def weekly_matrix_path(cfg: LeagueConfig) -> Path:
    return Path(PROCESSED_DIR) / f"weekly_matrix_{cfg.scoring_hash()}.parquet"


def season_matrix_path(cfg: LeagueConfig) -> Path:
    return Path(PROCESSED_DIR) / f"season_matrix_{cfg.scoring_hash()}.parquet"


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every feature column (family-prefixed ``r_ x_ t_ o_ a_ m_ d_``) in ``df``."""
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _derive_columns(pw: pd.DataFrame) -> pd.DataFrame:
    """Add derived per-game columns (fumbles, touches, tds ...) and team denominators."""
    out = pw.copy()
    z = lambda c: _num(out, c).fillna(0.0)  # noqa: E731
    played = _num(out, "y_played").fillna(0.0).eq(1.0)
    stat_row = _num(out, "stat_row").fillna(0.0).eq(1.0)
    # players who played but have no stat line (blocking TE, K without an attempt): zero stats
    fill0 = played & ~stat_row & out["position"].astype(str).ne("DST")
    if fill0.any():
        for c in PLAYER_STAT_COLS:
            if c in out.columns:
                out.loc[fill0, c] = out.loc[fill0, c].fillna(0.0)
    out["fumbles_lost"] = z("sack_fumbles_lost") + z("rushing_fumbles_lost") + z("receiving_fumbles_lost")
    out["touches"] = z("carries") + z("receptions")
    out["opportunities"] = z("carries") + z("targets")
    out["tds"] = z("rushing_tds") + z("receiving_tds")
    out["yards_scrimmage"] = z("rushing_yards") + z("receiving_yards")
    out["fg_made_50p"] = z("fg_made_50_59") + z("fg_made_60_")
    out.loc[~stat_row & ~played, ["fumbles_lost", "touches", "opportunities", "tds", "yards_scrimmage", "fg_made_50p"]] = np.nan
    out["tm_tds"] = _num(out, "tm_passing_tds").fillna(0.0) + _num(out, "tm_rushing_tds").fillna(0.0)
    out["tm_rz_opps"] = _num(out, "tm_rz_targets") + _num(out, "tm_rz_carries")
    out["tm_opportunities"] = _num(out, "tm_targets") + _num(out, "tm_carries")
    # DST rows: usage columns are meaningless -> NaN; K/DST share denominators fine
    return out


def _mask_unplayed(pw: pd.DataFrame) -> pd.DataFrame:
    """Set per-game production to NaN where the player did not play so rolling means are per played game."""
    out = pw.copy()
    not_played = _num(out, "y_played").fillna(0.0).ne(1.0)
    cols = [c for c in _STAT_MASK_COLS if c in out.columns]
    out.loc[not_played, cols] = np.nan
    return out


# ---------------------------------------------------------------------------
# demographics
# ---------------------------------------------------------------------------

def _players_table() -> pd.DataFrame:
    p = load_players()
    if p.empty:
        return pd.DataFrame(columns=["player_id"])
    out = pd.DataFrame({
        "player_id": p["gsis_id"].astype(object),
        "_birth": pd.to_datetime(p["birth_date"], errors="coerce"),
        "_rookie": pd.to_numeric(p["rookie_season"], errors="coerce"),
        "_draft_year": pd.to_numeric(p["draft_year"], errors="coerce"),
        "_draft_round": pd.to_numeric(p["draft_round"], errors="coerce"),
        "_draft_pick": pd.to_numeric(p["draft_pick"], errors="coerce"),
        "_height": pd.to_numeric(p["height"], errors="coerce"),
        "_weight": pd.to_numeric(p["weight"], errors="coerce"),
        "_yoe": pd.to_numeric(p["years_of_experience"], errors="coerce"),
    })
    return out[out["player_id"].notna()].drop_duplicates("player_id")


def add_demographics(df: pd.DataFrame, players: pd.DataFrame | None = None, at: str = "gameday",
                     engine: RollingEngine | None = None) -> pd.DataFrame:
    """Add ``d_`` features: age at ``at`` (a date column, or Sept 1 of ``season`` when absent), years of
    experience (``season - rookie_season``), draft round / pick (undrafted → 8 / 300 + flag), height,
    weight, BMI, rookie / second-year flags and ``d_new_team`` (team differs from the previous row's).
    """
    pl = players if players is not None else _players_table()
    keys = df[["player_id", "season", "position"] + [c for c in (at, "week", "team") if c in df.columns]].copy()
    keys["player_id"] = keys["player_id"].astype(object)
    pl = pl.copy()
    pl["player_id"] = pl["player_id"].astype(object)
    out = keys.merge(pl, on="player_id", how="left")
    out.index = df.index
    if at in out.columns:
        when = pd.to_datetime(out[at], errors="coerce")
        when = when.fillna(pd.to_datetime(out["season"].astype(int).astype(str) + "-09-01"))
    else:
        when = pd.to_datetime(out["season"].astype(int).astype(str) + "-09-01")
    out["d_age"] = (when - out["_birth"]).dt.days / 365.25
    first = out["_rookie"].where(out["_rookie"].notna(), out["_draft_year"])
    yexp = out["season"].astype(float) - first
    out["d_years_exp"] = yexp.where(yexp.notna(), out["_yoe"]).clip(lower=0)
    out["d_undrafted"] = out["_draft_round"].isna().astype(float)
    out["d_draft_round"] = out["_draft_round"].fillna(8.0)
    out["d_draft_pick"] = out["_draft_pick"].fillna(300.0)
    out["d_height"] = out["_height"]
    out["d_weight"] = out["_weight"]
    out["d_bmi"] = 703.0 * out["_weight"] / (out["_height"] ** 2)
    out["d_rookie"] = out["d_years_exp"].eq(0).astype(float).where(out["d_years_exp"].notna())
    out["d_second_year"] = out["d_years_exp"].eq(1).astype(float).where(out["d_years_exp"].notna())
    is_dst = out["position"].astype(str).eq("DST")
    out.loc[is_dst, [c for c in _DEMO_COLS if c != "d_new_team"]] = np.nan
    if "d_new_team" in df.columns:
        out["d_new_team"] = df["d_new_team"].to_numpy()
    elif "week" in out.columns and "team" in out.columns:
        out["d_new_team"] = new_team_flag(out, engine=engine)
    else:
        out["d_new_team"] = np.nan
    base = df.drop(columns=[c for c in _DEMO_COLS if c in df.columns])
    return pd.concat([base, out[_DEMO_COLS].astype("float32")], axis=1)


def new_team_flag(df: pd.DataFrame, engine: RollingEngine | None = None) -> np.ndarray:
    """1 when the row's team differs from the player's previous row (NaN on a player's first row).

    Must be computed on the full history (before any row subsetting) to be meaningful.
    """
    eng = engine or RollingEngine(df, group="player_id", order=("season", "week"))
    team_codes = pd.factorize(df["team"].astype(object))[0].astype(float)
    prev_team = eng.unsort(eng.shifted(team_codes[eng.perm]))
    flag = (prev_team != team_codes).astype(float)
    flag[np.isnan(prev_team)] = np.nan
    return flag


# ---------------------------------------------------------------------------
# weekly matrix
# ---------------------------------------------------------------------------

def _player_features(pw: pd.DataFrame) -> pd.DataFrame:
    """``r_`` / ``x_`` rolling, share and prior-season features for player rows (already masked)."""
    eng = RollingEngine(pw, group="player_id", order=("season", "week"))
    out = add_rolling_features(pw, ROLL_COLS, windows=(1, 3, 5, 10), ewm_halflives=(2, 5), prefix="r_",
                               sd_cols=["fp", "targets", "carries"], sd_windows=(5, 10), engine=eng)
    out = add_rolling_features(out, EXP_COLS, windows=(3, 5, 10), ewm_halflives=(3,), prefix="x_", sd_cols=[],
                               count_col=None, engine=eng)
    out = add_rolling_share_features(out, SHARE_PAIRS, windows=(3, 5, 10), prefix="r_", engine=eng)
    out = add_rolling_share_features(out, EXP_SHARE_PAIRS, windows=(3, 5, 10), prefix="x_", engine=eng)
    out = add_prior_season_features(out, PRIOR_AGG, prefix="r_", lags=(1, 2), last_played=True)
    out = add_prior_season_features(out, PRIOR_EXP_AGG, prefix="x_", lags=(1,), last_played=False)
    # season-to-date position rank of fp per game (prior games only): a cheap "how good has he been" feature
    # (rounded so that floating-point noise in cumulative sums cannot break ties differently between runs)
    grp = [out["season"], out["week"], out["position"]]
    ranks = pd.DataFrame({
        "r_fp_ytd_pos_rank": out["r_fp_ytd"].round(6).groupby(grp).rank(ascending=False, method="min"),
        "r_fp_ewm5_pos_rank": out["r_fp_ewm5"].round(6).groupby(grp).rank(ascending=False, method="min"),
    }, index=out.index).astype("float32")
    return pd.concat([out, ranks], axis=1)


def _assemble_weekly(pw: pd.DataFrame, team_games: pd.DataFrame, team_ctx: pd.DataFrame | None, cfg: LeagueConfig,
                     ids: PlayerIdMap, keep: pd.Series | None = None, players: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full feature pipeline on a player-week frame (history + rows to predict).

    ``keep`` is a boolean mask (aligned to ``pw``) selecting the rows to return; player-level features
    are computed only for the players present in the kept rows (team tables use every row).
    """
    with timer("features: derive/mask", log):
        pw = _derive_columns(pw)
        masked = _mask_unplayed(pw)
    with timer("features: team tables", log):
        tw = build_team_week_table(pw, team_games, team_ctx)
        tw = add_team_rolling(tw)
    sub = masked
    if keep is not None:
        pids = set(pw.loc[keep, "player_id"])
        sub = masked[masked["player_id"].isin(pids)]
        keep = keep[sub.index]
    with timer("features: player rolling", log):
        out = _player_features(sub.reset_index(drop=True))
        keep = keep.reset_index(drop=True) if keep is not None else None
    with timer("features: availability", log):
        out = add_availability_features(out)
        out["d_new_team"] = new_team_flag(out)
    if keep is not None:  # history has done its job: shrink before the wide joins
        out = out[keep.to_numpy()].reset_index(drop=True)
        keep = None
    with timer("features: team/opponent", log):
        out = attach_team_context(out, tw)
    with timer("features: market", log):
        priors = season_market_priors(sorted(out["season"].unique()), cfg, ids=ids)
        out = attach_market_features(out, priors)
    with timer("features: demographics", log):
        out = add_demographics(out, players=players, at="gameday")
    out = out.copy()  # defragment before the final column selection
    out["y_fp"] = _num(out, "fp").fillna(0.0)
    out["y_played"] = _num(out, "y_played").fillna(0.0)
    feats = feature_columns(out)
    cols = KEY_COLS + META_COLS + feats + WEEKLY_TARGETS
    out = out[cols].copy()
    out[feats] = out[feats].astype("float32")
    out["home"] = _num(out, "home")
    return out.sort_values(["season", "week", "position", "player_id"]).reset_index(drop=True)


def build_weekly_matrix(cfg: LeagueConfig, seasons: Iterable[int] = range(2012, 2026), refresh: bool = False,
                        history_seasons: int = 4, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Weekly modeling matrix for ``seasons`` (DESIGN.md §2.3), cached per scoring hash.

    History from ``min(seasons) - history_seasons`` feeds the rolling features of the first season.
    Columns: :data:`KEY_COLS` + :data:`META_COLS` + features (see :data:`FEATURE_FAMILIES`) +
    :data:`WEEKLY_TARGETS`. REG and POST rows are included (``season_type`` tells them apart).
    """
    ss = sorted({int(s) for s in seasons})
    path = weekly_matrix_path(cfg)
    if path.exists() and not refresh:
        try:
            cached = pd.read_parquet(path)
            if set(ss) <= set(cached["season"].unique()):
                return cached[cached["season"].isin(ss)].reset_index(drop=True)
        except Exception as exc:
            log.warning("weekly matrix cache unreadable (%s); rebuilding", exc)
    ids = ids or PlayerIdMap.load()
    hist = list(range(ss[0] - history_seasons, ss[-1] + 1))
    with timer("weekly matrix: player_week", log):
        pw = build_player_week(cfg, seasons=hist, refresh=refresh, ids=ids)
    tg = team_games_table(seasons=hist)
    _, tc = load_pbp_usage([s for s in hist if s >= 2016])
    keep = pw["season"].isin(ss)
    out = _assemble_weekly(pw, tg, tc, cfg, ids, keep=keep)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
    except Exception as exc:
        log.warning("could not cache %s: %s", path, exc)
    log.info("weekly matrix: %d rows x %d features", len(out), len(feature_columns(out)))
    return out


# ---------------------------------------------------------------------------
# prediction rows (weekly)
# ---------------------------------------------------------------------------

def _roster_for_season(season: int, statuses: Sequence[str] = ("ACT",)) -> pd.DataFrame:
    """Latest weekly roster of ``season`` (or the season roster) for fantasy positions."""
    ro = load_weekly_rosters([season], columns=["season", "week", "team", "position", "status", "gsis_id", "full_name"])
    if ro.empty:
        ro = load_rosters([season])
    if ro.empty:
        return pd.DataFrame(columns=["player_id", "name", "position", "team", "roster_status"])
    ro = ro[ro["gsis_id"].notna() & ro["team"].notna()].copy()
    if "week" in ro.columns and ro["week"].notna().any():
        ro = ro[ro["week"] == ro["week"].max()]
    ro["position"] = ro["position"].map(normalize_position)
    ro = ro[ro["position"].isin(["QB", "RB", "WR", "TE", "K"])]
    ro = ro[ro["status"].astype(str).isin(list(statuses))]
    out = pd.DataFrame({"player_id": ro["gsis_id"].astype(object), "name": ro["full_name"].astype(object),
                        "position": ro["position"].astype(object), "team": ro["team"].astype(object),
                        "roster_status": ro["status"].astype(object)})
    return out.drop_duplicates("player_id").reset_index(drop=True)


def _prediction_skeleton(season: int, week: int, team_games: pd.DataFrame, ids: PlayerIdMap,
                         extra_statuses: Sequence[str] = ("ACT",)) -> pd.DataFrame:
    """Rows (no stats) for every rostered fantasy player + DST of teams playing in (season, week)."""
    ro = _roster_for_season(season, statuses=extra_statuses)
    playing = team_games[(team_games["season"] == season) & (team_games["week"] == week)][["season", "week", "team"]]
    teams = playing["team"].unique().tolist()
    sk = ro[ro["team"].isin(teams)].copy()
    dst = pd.DataFrame({"player_id": [dst_player_id(t) for t in teams], "name": [f"{t} DST" for t in teams],
                        "position": "DST", "team": teams, "roster_status": "ACT"})
    sk = pd.concat([sk, dst], ignore_index=True)
    sk["season"] = int(season)
    sk["week"] = int(week)
    sk["stat_row"] = 0.0
    sk = attach_game_context(sk, team_games)
    sk = attach_injuries(sk, [season])
    sk = attach_depth_rank(sk, [season], team_games)
    sk["y_played"] = np.nan
    sk["fp"] = np.nan
    return sk


def build_prediction_rows(cfg: LeagueConfig, season: int = 2026, week: int = 1, ids: PlayerIdMap | None = None,
                          refresh: bool = False, history_seasons: int = 4) -> pd.DataFrame:
    """Feature rows (same columns as the weekly matrix minus targets) for NFL ``week`` of ``season``.

    Every fantasy-position player on the season's latest roster (status ACT) of a team playing that
    week gets a row, plus ``DST_<TEAM>`` rows. Game context (opponent, home, Vegas) comes from the
    schedule, depth charts from the latest snapshot before the game day, the injury report from that
    week (when published), rolling history from every prior game (the new team's history feeds ``t_``
    for players who moved). Weeks of ``season`` already played contribute to the history.
    """
    ids = ids or PlayerIdMap.load()
    hist = list(range(season - history_seasons, season + 1))
    pw = build_player_week(cfg, seasons=hist, refresh=refresh, ids=ids)
    pw = pw[(pw["season"] < season) | (pw["week"] < week)]
    tg = team_games_table(seasons=hist)
    _, tc = load_pbp_usage([s for s in hist if s >= 2016])
    sk = _prediction_skeleton(season, week, tg, ids)
    if sk.empty:
        raise ValueError(f"no scheduled games / rosters for {season} week {week}")
    allrows = pd.concat([pw, sk], ignore_index=True, sort=False)
    keep = (allrows["season"] == season) & (allrows["week"] == week)
    out = _assemble_weekly(allrows, tg, tc, cfg, ids, keep=keep)
    out = out.drop(columns=WEEKLY_TARGETS)
    log.info("prediction rows %d w%d: %d rows (%s)", season, week, len(out), out["position"].value_counts().to_dict())
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# season matrix
# ---------------------------------------------------------------------------

_SEASON_ROLL = list(dict.fromkeys(list(PRIOR_AGG) + list(PRIOR_EXP_AGG)))


def _player_season_table(pw: pd.DataFrame) -> pd.DataFrame:
    """Per (player, season) regular-season aggregates: games, totals, per-game means, shares, sd, late-season form."""
    agg = {**PRIOR_AGG, **PRIOR_EXP_AGG}
    st = season_aggregates(pw, agg, played_col="y_played", reg_only=True)
    reg = pw[pw["season_type"].astype(str).eq("REG")]
    played = reg[_num(reg, "y_played").eq(1.0)]
    g = played.groupby(["player_id", "season"])
    reg_g = reg.groupby(["player_id", "season"])
    extra = pd.DataFrame({
        "fp_total": g["fp"].sum(), "fp_sd": g["fp"].std(), "fp_max": g["fp"].max(),
        "fp_last6": played.sort_values(["season", "week"]).groupby(["player_id", "season"]).tail(6).groupby(["player_id", "season"])["fp"].mean(),
        "fp_ge15": (played["fp"] >= 15).groupby([played["player_id"], played["season"]]).mean(),
        "team_games": reg_g.size().astype(float),
        "weeks_on_report": reg_g["inj_on_report"].sum() if "inj_on_report" in reg.columns else np.nan,
        "weeks_out": reg["inj_report_status"].astype(str).eq("Out").groupby([reg["player_id"], reg["season"]]).sum().astype(float) if "inj_report_status" in reg.columns else np.nan,
        "weeks_reserve": reg["roster_status"].astype(str).isin(["RES", "PUP"]).groupby([reg["player_id"], reg["season"]]).sum().astype(float) if "roster_status" in reg.columns else np.nan,
    }).reset_index()
    # season shares from sums over played games
    sums = g[[c for c in ("targets", "carries", "receiving_air_yards", "rz_targets", "rz_carries", "tm_targets", "tm_carries",
                          "tm_air_yards", "tm_rz_targets", "tm_rz_carries", "total_fantasy_points_exp", "total_fantasy_points_exp_team")
              if c in played.columns]].sum(min_count=1).reset_index()
    def share(a: str, b: str) -> pd.Series:
        if a in sums.columns and b in sums.columns:
            return sums[a] / sums[b].replace(0, np.nan)
        return pd.Series(np.nan, index=sums.index)
    sums["tgt_share"] = share("targets", "tm_targets")
    sums["carry_share"] = share("carries", "tm_carries")
    sums["ay_share"] = share("receiving_air_yards", "tm_air_yards")
    sums["rz_tgt_share"] = share("rz_targets", "tm_rz_targets")
    sums["rz_carry_share"] = share("rz_carries", "tm_rz_carries")
    sums["exp_share"] = share("total_fantasy_points_exp", "total_fantasy_points_exp_team")
    sums = sums[["player_id", "season", "tgt_share", "carry_share", "ay_share", "rz_tgt_share", "rz_carry_share", "exp_share"]]
    out = st.merge(extra, on=["player_id", "season"], how="left").merge(sums, on=["player_id", "season"], how="left")
    out["games_missed"] = (out["team_games"] - out["games"]).clip(lower=0)
    out["fppg"] = out["fp"]
    # positional rank of fppg among players with >= 6 games (that season)
    pos = pw.groupby(["player_id", "season"])["position"].first().reset_index()
    out = out.merge(pos, on=["player_id", "season"], how="left")
    ok = out["games"] >= 6
    out["fppg_pos_rank"] = out.loc[ok].groupby(["season", "position"])["fppg"].rank(ascending=False, method="min")
    out["total_pos_rank"] = out.loc[ok].groupby(["season", "position"])["fp_total"].rank(ascending=False, method="min")
    return out.drop(columns=["position"])


def _team_season_table(pw: pd.DataFrame, team_games: pd.DataFrame, team_ctx: pd.DataFrame | None) -> pd.DataFrame:
    """Per (team, season) regular-season means of the offensive context columns (for ``t_prev_*``)."""
    tw = build_team_week_table(pw, team_games, team_ctx)
    tw = tw[tw["season_type"].astype(str).eq("REG") & tw["team_points"].notna()]
    cols = [c for c in OFFENSE_ROLL_COLS if c in tw.columns]
    ts = tw.groupby(["team", "season"])[cols].mean().reset_index()
    ts["games"] = tw.groupby(["team", "season"]).size().to_numpy()
    return ts


def _season_universe(pw: pd.DataFrame, season: int, player_seasons: pd.DataFrame, cfg: LeagueConfig, ids: PlayerIdMap,
                     roster_statuses: Sequence[str] = ("ACT", "RES", "INA")) -> pd.DataFrame:
    """Candidate (player, season) rows: anyone with a row in ``season``, an ADP, an ESPN projection, on the roster,
    or who played the previous season. Returns ``player_id, season, name, position, team``."""
    frames = []
    cur = pw[pw["season"] == season].sort_values(["week"])
    if len(cur):
        frames.append(cur.groupby("player_id").agg(name=("name", "first"), position=("position", "first"), team=("team", "first")).reset_index())
    prev = pw[pw["season"] == season - 1].sort_values(["week"])
    if len(prev):
        pp = player_seasons[(player_seasons["season"] == season - 1) & (player_seasons["games"] > 0)]["player_id"]
        last = prev[prev["player_id"].isin(pp)].groupby("player_id").agg(name=("name", "last"), position=("position", "last"), team=("team", "last")).reset_index()
        frames.append(last)
    if season >= current_season() or not is_offline():
        ro = _roster_for_season(season, statuses=roster_statuses)
        if len(ro):
            frames.append(ro[["player_id", "name", "position", "team"]])
        adp = load_ffc_adp(season, fmt=ffc_format_for(cfg), ids=ids)
        if len(adp):
            a = adp[adp["player_id"].notna()][["player_id", "name", "position", "team"]]
            frames.append(a)
        if season >= current_season():
            e = load_espn_projections(season, ids=ids)
            if len(e):
                frames.append(e[e["player_id"].notna()][["player_id", "name", "position", "team"]])
    elif season >= 2015:
        adp = load_ffc_adp(season, fmt=ffc_format_for(cfg), ids=ids)
        if len(adp):
            frames.append(adp[adp["player_id"].notna()][["player_id", "name", "position", "team"]])
    if not frames:
        return pd.DataFrame(columns=["player_id", "season", "name", "position", "team"])
    u = pd.concat(frames, ignore_index=True)
    u = u[u["player_id"].notna()]
    u["position"] = u["position"].map(normalize_position)
    u = u[u["position"].notna()]
    u = u.drop_duplicates("player_id")  # first source wins (current-season rows > roster > ADP)
    u["season"] = int(season)
    # DST for every team
    team_list = sorted(set(u["team"].dropna()))
    dst = pd.DataFrame({"player_id": [dst_player_id(t) for t in team_list], "season": int(season), "name": [f"{t} DST" for t in team_list],
                        "position": "DST", "team": team_list})
    u = pd.concat([u[~u["player_id"].astype(str).str.startswith("DST_")], dst], ignore_index=True)
    return u[["player_id", "season", "name", "position", "team"]]


def _assemble_season(pw: pd.DataFrame, team_games: pd.DataFrame, team_ctx: pd.DataFrame | None, cfg: LeagueConfig,
                     ids: PlayerIdMap, target_seasons: Sequence[int], with_targets: bool = True) -> pd.DataFrame:
    pw = _derive_columns(pw)
    masked = _mask_unplayed(pw)
    with timer("season matrix: player seasons", log):
        ps = _player_season_table(masked)
    with timer("season matrix: team seasons", log):
        ts = _team_season_table(pw, team_games, team_ctx)
    rows = pd.concat([_season_universe(pw, s, ps, cfg, ids) for s in target_seasons], ignore_index=True)
    value_cols = [c for c in ps.columns if c not in ("player_id", "season")]
    out = rows.copy()
    # lags 1..3 and last played season
    for k, name in ((1, "prev"), (2, "prev2"), (3, "prev3")):
        tmp = ps.copy()
        tmp["season"] = tmp["season"] + k
        pref = {c: (f"x_{name}_{c}" if c in PRIOR_EXP_AGG or c == "exp_share" else f"r_{name}_{c}") for c in value_cols}
        out = out.merge(tmp.rename(columns=pref), on=["player_id", "season"], how="left")
    played_seasons = ps[ps["games"] > 0][["player_id", "season"] + value_cols].copy()
    played_seasons = played_seasons.rename(columns={"season": "_last_season", **{c: f"r_last_{c}" for c in value_cols}})
    played_seasons["_last_season"] = played_seasons["_last_season"].astype(float)
    want = out[["player_id", "season"]].copy()
    want["player_id"] = want["player_id"].astype(object)
    played_seasons["player_id"] = played_seasons["player_id"].astype(object)
    want["_t"] = (want["season"] - 1).astype(float)
    m = pd.merge_asof(want.sort_values("_t"), played_seasons.sort_values("_last_season"), left_on="_t", right_on="_last_season",
                      by="player_id", direction="backward")
    m["r_last_gap"] = m["season"] - m["_last_season"]
    m = m.drop(columns=["_t", "_last_season"]).drop_duplicates(["player_id", "season"])
    out = out.merge(m, on=["player_id", "season"], how="left")
    # career through S-1
    car = ps.sort_values(["player_id", "season"]).copy()
    car["_fp_total"] = car["fp_total"].fillna(0.0)
    car["_games"] = car["games"].fillna(0.0)
    car["r_car_games"] = car.groupby("player_id")["_games"].cumsum()
    car["r_car_fp_total"] = car.groupby("player_id")["_fp_total"].cumsum()
    car["r_car_seasons"] = car.groupby("player_id").cumcount() + 1
    car["r_car_fppg"] = car["r_car_fp_total"] / car["r_car_games"].replace(0, np.nan)
    car["r_car_best_fppg"] = car.groupby("player_id")["fppg"].cummax()
    car["r_car_best_total"] = car.groupby("player_id")["fp_total"].cummax()
    car = car[["player_id", "season", "r_car_games", "r_car_fp_total", "r_car_seasons", "r_car_fppg", "r_car_best_fppg", "r_car_best_total"]]
    car["season"] = car["season"] + 1
    # rows for S need the cumulative through S-1 -> the latest car row with season <= S
    car = car.sort_values("season")
    want = out[["player_id", "season"]].copy()
    want["player_id"] = want["player_id"].astype(object)
    car["player_id"] = car["player_id"].astype(object)
    want["_s"] = want["season"].astype(float)
    car["_s"] = car["season"].astype(float)
    m = pd.merge_asof(want.sort_values("_s"), car.drop(columns="season").sort_values("_s"), on="_s", by="player_id", direction="backward")
    out = out.merge(m.drop(columns="_s").drop_duplicates(["player_id", "season"]), on=["player_id", "season"], how="left")
    # team context: the new team's previous regular season
    tsx = ts.copy()
    tsx["season"] = tsx["season"] + 1
    tsx = tsx.rename(columns={c: f"t_prev_{c}" for c in tsx.columns if c not in ("team", "season")})
    out = out.merge(tsx, on=["team", "season"], how="left")
    # availability priors
    out["a_prev_games_missed"] = out["r_prev_games_missed"]
    out["a_prev_weeks_on_report"] = out["r_prev_weeks_on_report"]
    out["a_prev_weeks_out"] = out["r_prev_weeks_out"]
    out["a_prev_weeks_reserve"] = out["r_prev_weeks_reserve"]
    out["a_prev2_games_missed"] = out["r_prev2_games_missed"]
    out["a_last_gap"] = out["r_last_gap"]
    for c in ("r_prev_games_missed", "r_prev_weeks_on_report", "r_prev_weeks_out", "r_prev_weeks_reserve", "r_prev2_games_missed",
              "r_prev2_weeks_on_report", "r_prev2_weeks_out", "r_prev2_weeks_reserve", "r_prev3_games_missed",
              "r_prev3_weeks_on_report", "r_prev3_weeks_out", "r_prev3_weeks_reserve", "r_last_games_missed",
              "r_last_weeks_on_report", "r_last_weeks_out", "r_last_weeks_reserve"):
        if c in out.columns:
            out = out.drop(columns=c)
    # market + demographics
    priors = season_market_priors(sorted(out["season"].unique()), cfg, ids=ids)
    out = attach_market_features(out, priors)
    out = add_demographics(out, at="__none__")
    last_team = pw.sort_values(["season", "week"]).groupby(["player_id", "season"])["team"].last().reset_index()
    last_team["season"] = last_team["season"] + 1
    out = out.merge(last_team.rename(columns={"team": "_last_team"}), on=["player_id", "season"], how="left")
    out["d_new_team"] = (out["_last_team"] != out["team"]).astype(float).where(out["_last_team"].notna())
    out = out.drop(columns=["_last_team"])
    if with_targets:
        tgt = ps[["player_id", "season", "games", "fp_total", "fppg"]].rename(
            columns={"games": "y_games", "fp_total": "y_total", "fppg": "y_fppg"})
        out = out.merge(tgt, on=["player_id", "season"], how="left")
        has_season = out["season"].isin(pw["season"].unique())
        out.loc[has_season, "y_games"] = out.loc[has_season, "y_games"].fillna(0.0)
        out.loc[has_season, "y_total"] = out.loc[has_season, "y_total"].fillna(0.0)
    feats = feature_columns(out)
    cols = ["player_id", "season"] + SEASON_META + feats + (SEASON_TARGETS if with_targets else [])
    out = out[cols].copy()
    out[feats] = out[feats].astype("float32")
    return out.sort_values(["season", "position", "player_id"]).reset_index(drop=True)


def build_season_matrix(cfg: LeagueConfig, seasons: Iterable[int] = range(2006, 2026), refresh: bool = False,
                        ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Season matrix: one row per (player_id, season) with prior-season features and that season's targets.

    Features: ``r_prev_*`` / ``r_prev2_*`` / ``r_prev3_*`` (per-game means, games, totals, shares, sd,
    late-season form, positional rank of the previous seasons), ``r_last_*`` (most recent played season)
    + ``r_last_gap``, ``r_car_*`` (career through the previous season), ``x_prev_*`` expected points,
    ``t_prev_*`` (the player's *current* team's previous-season offense), ``a_prev_*`` (games missed,
    weeks on the injury report / out / on reserve), ``m_`` priors for that season, ``d_`` demographics.
    Targets: ``y_games`` (REG games played), ``y_total`` (REG fantasy points), ``y_fppg`` (NaN when 0 games).
    """
    ss = sorted({int(s) for s in seasons})
    path = season_matrix_path(cfg)
    if path.exists() and not refresh:
        try:
            cached = pd.read_parquet(path)
            if set(ss) <= set(cached["season"].unique()):
                return cached[cached["season"].isin(ss)].reset_index(drop=True)
        except Exception as exc:
            log.warning("season matrix cache unreadable (%s); rebuilding", exc)
    ids = ids or PlayerIdMap.load()
    hist = list(range(max(1999, ss[0] - 4), ss[-1] + 1))
    pw = build_player_week(cfg, seasons=hist, refresh=refresh, ids=ids)
    tg = team_games_table(seasons=hist)
    _, tc = load_pbp_usage([s for s in hist if s >= 2016])
    out = _assemble_season(pw, tg, tc, cfg, ids, ss, with_targets=True)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
    except Exception as exc:
        log.warning("could not cache %s: %s", path, exc)
    log.info("season matrix: %d rows x %d features", len(out), len(feature_columns(out)))
    return out


def build_season_prediction_rows(cfg: LeagueConfig, season: int = 2026, ids: PlayerIdMap | None = None,
                                 refresh: bool = False) -> pd.DataFrame:
    """Draft-time feature rows for ``season`` (same columns as the season matrix minus targets).

    Universe: the season's rosters (ACT/RES/INA), FFC ADP, ESPN projections and everyone who played the
    previous season, plus 32 DST rows; ``team`` is the roster team (falls back to the last known team).
    """
    ids = ids or PlayerIdMap.load()
    hist = list(range(season - 5, season))
    pw = build_player_week(cfg, seasons=hist + [season], refresh=refresh, ids=ids)
    pw = pw[pw["season"] < season]
    tg = team_games_table(seasons=hist + [season])
    _, tc = load_pbp_usage([s for s in hist if s >= 2016])
    out = _assemble_season(pw, tg, tc, cfg, ids, [season], with_targets=False)
    log.info("season prediction rows %d: %d rows (%s)", season, len(out), out["position"].value_counts().to_dict())
    return out
