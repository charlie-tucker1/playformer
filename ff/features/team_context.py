"""Team & opponent context per game (DESIGN.md §1 ``features/team_context.py``).

:func:`build_team_week_table` turns the player-week table + schedule + play-by-play team context
into one row per ``(season, week, team)`` holding that game's Vegas/home/rest/roof context and the
team's *results* (offensive volume, pace, PROE, EPA, points, fantasy points scored **by** position
and fantasy points **allowed** to each position by its defense). :func:`add_team_rolling` then
derives strictly-prior rolling features (``_l4, _l8, _ytd, _prev`` and, for points allowed,
``_blend`` = season-to-date shrunk toward the previous season and ``_rel`` = minus the league
average that week), and :func:`attach_team_context` joins them onto player rows as ``t_`` (own
team) and ``o_`` (opponent) columns.

Everything rolling is a function of prior games only: the same-week values (points, plays ...)
are never exposed as ``t_``/``o_`` features. Future rows (e.g. the 2026 schedule) get features
from the team's history, so the same table serves prediction.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ff.features.rolling import RollingEngine, add_prior_season_features, add_rolling_features
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = [
    "build_team_week_table", "add_team_rolling", "attach_team_context", "GAME_LEVEL_COLS", "OFFENSE_ROLL_COLS",
    "DEFENSE_ROLL_COLS", "T_ROLL_COLS", "O_ROLL_COLS", "FP_POSITIONS",
]

FP_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")

#: Pre-kickoff game-level context copied to ``t_`` for every player row.
GAME_LEVEL_COLS: list[str] = [
    "home", "spread", "total_line", "implied_total", "opp_implied", "favored", "moneyline", "rest", "opp_rest",
    "rest_diff", "dome", "grass", "temp", "wind", "div_game", "primetime", "kickoff_hour", "neutral_site",
]
#: Offensive result columns rolled per team.
OFFENSE_ROLL_COLS: list[str] = [
    "plays", "dropbacks", "rush_att", "pass_rate", "xpass", "pass_oe", "neutral_pass_rate", "neutral_pass_oe",
    "sec_per_play", "neutral_sec_per_play", "no_huddle_rate", "epa_per_play", "pass_epa_per_db", "rush_epa_per_att",
    "success_rate", "rz_drives", "rz_plays", "gl_plays", "drives", "yards_per_play", "explosive_rate",
    "air_yards_per_att", "sacks_taken", "turnovers",
    "tm_attempts", "tm_carries", "tm_pass_rate_stats", "tm_targets", "tm_yards", "tm_air_yards", "tm_passing_yards",
    "tm_rushing_yards", "tm_fg_att", "tm_pat_att", "team_points", "team_won",
    "fp_QB", "fp_RB", "fp_WR", "fp_TE", "fp_K",
]
#: Defensive result columns rolled per team (what the defense allowed / faced).
DEFENSE_ROLL_COLS: list[str] = [
    "def_plays", "def_dropbacks_faced", "def_pass_rate_faced", "def_neutral_pass_rate_faced", "def_epa_per_play",
    "def_pass_epa_per_db", "def_rush_epa_per_att", "def_success_rate", "def_rz_plays", "def_rz_drives", "def_sacks",
    "def_takeaways", "def_yards_per_play", "def_explosive_rate", "def_sec_per_play",
    "opp_points", "opp_yards", "opp_pass_yards", "opp_rush_yards", "opp_attempts", "opp_carries",
    "fp_allowed_QB", "fp_allowed_RB", "fp_allowed_WR", "fp_allowed_TE", "fp_allowed_K", "fp_allowed_DST",
]
#: Rolled columns exposed as ``t_`` (own team) / ``o_`` (opponent).
T_ROLL_COLS: list[str] = OFFENSE_ROLL_COLS + ["def_epa_per_play", "def_success_rate", "opp_points", "fp_allowed_DST"]
O_ROLL_COLS: list[str] = DEFENSE_ROLL_COLS + ["plays", "pass_rate", "pass_oe", "sec_per_play", "neutral_sec_per_play",
                                              "epa_per_play", "team_points", "turnovers", "sacks_taken", "success_rate",
                                              "rz_drives", "tm_pass_rate_stats", "team_won"]
_BLEND_COLS = ["fp_allowed_QB", "fp_allowed_RB", "fp_allowed_WR", "fp_allowed_TE", "fp_allowed_K", "fp_allowed_DST",
               "opp_points", "def_epa_per_play", "def_pass_epa_per_db", "def_rush_epa_per_att", "team_points",
               "epa_per_play", "pass_oe", "plays", "sec_per_play"]
TEAM_KEYS = ["season", "week", "team"]


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------

def _first_per_team_week(pw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in pw.columns]
    if not cols:
        return pd.DataFrame(columns=TEAM_KEYS)
    return pw.groupby(TEAM_KEYS, as_index=False)[cols].first()


def build_team_week_table(pw: pd.DataFrame, team_games: pd.DataFrame, team_ctx: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (season, week, team) with game context and same-game results.

    ``pw`` is the player-week table (needs ``fp, position, team, opponent`` and ``tm_*`` totals);
    ``team_games`` comes from :func:`ff.features.player_week.team_games_table` (may include future
    weeks); ``team_ctx`` is the raw pbp team context (``ff.features.pbp_usage.team_game_context``).
    Result columns: keys + :data:`GAME_LEVEL_COLS` + ``game_id, opponent, gameday, season_type`` +
    :data:`OFFENSE_ROLL_COLS` + :data:`DEFENSE_ROLL_COLS`.
    """
    base_cols = ["game_id", "opponent", "gameday", "season_type", "team_points", "opp_points", "team_won"] + GAME_LEVEL_COLS
    tw = team_games[TEAM_KEYS + [c for c in base_cols if c in team_games.columns]].drop_duplicates(TEAM_KEYS).copy()
    # fantasy points scored by position (offense) and allowed by position (defense = opponent's production)
    if "fp" in pw.columns and len(pw):
        played = pw[pw["fp"].notna()]
        scored = played.pivot_table(index=TEAM_KEYS, columns="position", values="fp", aggfunc="sum", fill_value=0.0)
        scored.columns = [f"fp_{c}" for c in scored.columns]
        scored = scored.reset_index()
        allowed = played.pivot_table(index=["season", "week", "opponent"], columns="position", values="fp", aggfunc="sum", fill_value=0.0)
        allowed.columns = [f"fp_allowed_{c}" for c in allowed.columns]
        allowed = allowed.reset_index().rename(columns={"opponent": "team"})
        tw = tw.merge(scored, on=TEAM_KEYS, how="left").merge(allowed, on=TEAM_KEYS, how="left")
    for pos in FP_POSITIONS:
        for c in (f"fp_{pos}", f"fp_allowed_{pos}"):
            if c not in tw.columns:
                tw[c] = np.nan
    # team stat totals (first row per team-week carries them)
    tm = _first_per_team_week(pw, ["tm_attempts", "tm_carries", "tm_targets", "tm_yards", "tm_air_yards", "tm_passing_yards",
                                   "tm_rushing_yards", "tm_fg_att", "tm_pat_att"])
    if len(tm.columns) > len(TEAM_KEYS):
        tw = tw.merge(tm, on=TEAM_KEYS, how="left")
        tw["tm_pass_rate_stats"] = tw["tm_attempts"] / (tw["tm_attempts"] + tw["tm_carries"]).replace(0, np.nan)
        # what the defense faced: the opponent's totals
        opp_tot = tm.rename(columns={"team": "opponent", "tm_yards": "opp_yards", "tm_passing_yards": "opp_pass_yards",
                                     "tm_rushing_yards": "opp_rush_yards", "tm_attempts": "opp_attempts", "tm_carries": "opp_carries"})
        opp_tot = opp_tot[["season", "week", "opponent", "opp_yards", "opp_pass_yards", "opp_rush_yards", "opp_attempts", "opp_carries"]]
        tw = tw.merge(opp_tot, on=["season", "week", "opponent"], how="left")
    # play-by-play context
    if team_ctx is not None and len(team_ctx):
        tc = team_ctx.drop(columns=[c for c in ("game_id",) if c in team_ctx.columns]).drop_duplicates(TEAM_KEYS)
        tw = tw.merge(tc, on=TEAM_KEYS, how="left")
    for c in OFFENSE_ROLL_COLS + DEFENSE_ROLL_COLS:
        if c not in tw.columns:
            tw[c] = np.nan
    tw = tw.sort_values(TEAM_KEYS).reset_index(drop=True)
    return tw


# ---------------------------------------------------------------------------
# rolling
# ---------------------------------------------------------------------------

def add_team_rolling(tw: pd.DataFrame, windows: Sequence[int] = (4, 8), prior_k: float = 4.0,
                     blend_cols: Sequence[str] | None = None) -> pd.DataFrame:
    """Strictly-prior rolling team features (prefix ``tf_``) for :data:`OFFENSE_ROLL_COLS` + :data:`DEFENSE_ROLL_COLS`.

    Adds ``tf_{c}_l{w}``, ``tf_{c}_ytd``, ``tf_{c}_prev`` (previous regular season mean) and, for
    ``blend_cols``, ``tf_{c}_blend`` (``(n·ytd + k·prev)/(n + k)`` with ``k = prior_k`` games) and
    ``tf_{c}_rel`` (blend minus the league mean of the blend that week).
    """
    cols = [c for c in OFFENSE_ROLL_COLS + DEFENSE_ROLL_COLS if c in tw.columns]
    tw = tw.copy()
    tw["_played"] = tw["team_points"].notna().astype(float) if "team_points" in tw.columns else 1.0
    # mask unplayed (future) rows so they never feed a window
    masked = tw.copy()
    unplayed = masked["_played"].eq(0.0)
    masked.loc[unplayed, cols] = np.nan
    eng = RollingEngine(masked, group="team", order=("season", "week"))
    out = add_rolling_features(masked, cols, windows=windows, ewm_halflives=(6,), group="team", prefix="tf_",
                               expanding=False, ytd=True, sd_windows=(), count_col="games", engine=eng)
    out = add_prior_season_features(out, {c: "mean" for c in cols}, group="team", prefix="tf_", played_col="_played",
                                    season_type_col="season_type", reg_only=True, lags=(1,), last_played=False)
    out = out.rename(columns={f"tf_prev_{c}": f"tf_{c}_prev" for c in cols + ["games"]})
    n_ytd = out["tf_games_ytd"].fillna(0.0)
    todo = [c for c in (blend_cols if blend_cols is not None else _BLEND_COLS) if c in cols]
    new: dict[str, pd.Series] = {}
    for c in todo:
        ytd = out[f"tf_{c}_ytd"]
        prev = out[f"tf_{c}_prev"]
        blend = (n_ytd * ytd.fillna(0.0) + prior_k * prev) / (n_ytd + prior_k)
        new[f"tf_{c}_blend"] = blend.where(prev.notna(), ytd)
    grp = [out["season"], out["week"]]
    for c in todo:
        new[f"tf_{c}_rel"] = new[f"tf_{c}_blend"] - new[f"tf_{c}_blend"].groupby(grp).transform("mean")
    out = pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)
    return out.drop(columns=["_played"])


def _feature_cols(tw: pd.DataFrame, base_cols: Sequence[str]) -> list[str]:
    out = []
    for c in tw.columns:
        if not c.startswith("tf_"):
            continue
        stem = c[3:]
        for b in base_cols:
            if stem == b or stem.startswith(b + "_"):
                # make sure "_l4" etc. belong to b, not to a longer name sharing the prefix
                rest = stem[len(b):]
                if rest == "" or rest.startswith("_l") or rest in ("_ytd", "_prev", "_blend", "_rel") or rest.startswith("_ewm"):
                    out.append(c)
                    break
    return list(dict.fromkeys(out))


def attach_team_context(df: pd.DataFrame, team_feats: pd.DataFrame, t_cols: Sequence[str] = T_ROLL_COLS,
                        o_cols: Sequence[str] = O_ROLL_COLS) -> pd.DataFrame:
    """Join ``t_`` (own team, by ``season, week, team``) and ``o_`` (opponent, by ``season, week, opponent``).

    ``t_`` also carries the pre-kickoff :data:`GAME_LEVEL_COLS` from ``df`` itself (``t_home,
    t_spread, t_implied_total`` ...) and ``t_games_ytd`` (team games played so far this season).
    """
    new = {f"t_{c}": pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in GAME_LEVEL_COLS if c in df.columns}
    tcols = _feature_cols(team_feats, t_cols) + ["tf_games_ytd"]
    ocols = _feature_cols(team_feats, o_cols) + ["tf_games_ytd"]
    t = team_feats[TEAM_KEYS + [c for c in dict.fromkeys(tcols) if c in team_feats.columns]].drop_duplicates(TEAM_KEYS)
    t = t.rename(columns={c: "t_" + c[3:] for c in t.columns if c.startswith("tf_")})
    o = team_feats[TEAM_KEYS + [c for c in dict.fromkeys(ocols) if c in team_feats.columns]].drop_duplicates(TEAM_KEYS)
    o = o.rename(columns={c: "o_" + c[3:] for c in o.columns if c.startswith("tf_")}).rename(columns={"team": "opponent"})
    keys = df[["season", "week", "team", "opponent"]].copy()
    keys["team"] = keys["team"].astype(object)
    keys["opponent"] = keys["opponent"].astype(object)
    t["team"] = t["team"].astype(object)
    o["opponent"] = o["opponent"].astype(object)
    joined = keys.merge(t, on=TEAM_KEYS, how="left").merge(o, on=["season", "week", "opponent"], how="left")
    joined.index = df.index
    block = pd.DataFrame(new, index=df.index)
    feats = joined.drop(columns=["season", "week", "team", "opponent"]).astype("float32")
    return pd.concat([df, block, feats], axis=1)
