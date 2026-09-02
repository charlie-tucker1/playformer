"""Synthetic 12-team league (rosters, schedule, weekly projection tables) for engine tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.platforms.base import LeagueSnapshot

NFL_TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND",
             "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF",
             "TB", "TEN", "WAS"]
POS_MEANS = {"QB": 18.0, "RB": 11.0, "WR": 10.0, "TE": 7.0, "K": 8.0, "DST": 7.0}
POS_CV = {"QB": 0.35, "RB": 0.5, "WR": 0.55, "TE": 0.6, "K": 0.45, "DST": 0.6}
TEAM_TEMPLATE = ["QB", "QB", "RB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "TE", "K", "DST", "WR"]


def make_players(rng: np.random.Generator, n_teams: int = 12) -> pd.DataFrame:
    """One row per fantasy player with position, NFL team and a season-level ``base`` mean."""
    recs = []
    pid = 0
    for t in range(n_teams):
        for pos in TEAM_TEMPLATE:
            nfl = NFL_TEAMS[pid % len(NFL_TEAMS)] if pos != "DST" else NFL_TEAMS[(t * 3) % len(NFL_TEAMS)]
            base = POS_MEANS[pos] * float(np.exp(rng.normal(0, 0.3)))
            recs.append({"player_id": f"00-{pid:07d}" if pos != "DST" else f"DST_{nfl}", "name": f"{pos}{pid}",
                         "position": pos, "team": nfl, "base": base, "fantasy_team": f"T{t + 1}"})
            pid += 1
    df = pd.DataFrame(recs).drop_duplicates("player_id").reset_index(drop=True)
    return df


def nfl_schedule(rng: np.random.Generator, weeks: int = 17) -> dict[int, dict[str, str | None]]:
    """Random NFL pairings per week; each team gets one bye between weeks 5 and 14."""
    byes = {}
    teams = list(NFL_TEAMS)
    bye_weeks = list(range(5, 15))
    for i, t in enumerate(teams):
        byes[t] = bye_weeks[i % len(bye_weeks)]
    out: dict[int, dict[str, str | None]] = {}
    for w in range(1, weeks + 1):
        active = [t for t in teams if byes[t] != w]
        rng.shuffle(active)
        m: dict[str, str | None] = {t: None for t in teams}
        for i in range(0, len(active) - 1, 2):
            m[active[i]] = active[i + 1]
            m[active[i + 1]] = active[i]
        out[w] = m
    return out


def projection_table(players: pd.DataFrame, week: int, opp_map: dict[str, str | None], season: int = 2026,
                     rng: np.random.Generator | None = None, boost: dict[str, float] | None = None) -> pd.DataFrame:
    """Weekly ProjectionTable rows for every player whose NFL team plays this week."""
    rng = np.random.default_rng(week) if rng is None else rng
    boost = boost or {}
    rows = []
    for r in players.itertuples():
        opp = opp_map.get(r.team)
        if opp is None:
            continue
        mult = boost.get(r.fantasy_team, 1.0)
        mip = float(r.base) * mult * float(np.exp(rng.normal(0, 0.1)))
        p_play = float(np.clip(rng.beta(20, 1.5), 0.5, 1.0))
        cv = POS_CV[r.position]
        sd_play = cv * mip
        z = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816])
        skew = np.where(z < 0, 0.85, 1.15)
        q = mip + sd_play * z * skew
        q = np.maximum(q, 0.0 if r.position in ("RB", "WR", "TE") else -5.0)
        var = p_play * sd_play ** 2 + p_play * (1 - p_play) * mip ** 2
        rows.append({"player_id": r.player_id, "name": r.name, "position": r.position, "team": r.team,
                     "season": season, "week": week, "opponent": opp, "p_play": p_play, "mean": p_play * mip,
                     "mean_if_play": mip, "sd": float(np.sqrt(var)), "q10": q[0], "q25": q[1], "q50": q[2],
                     "q75": q[3], "q90": q[4], "games": np.nan, "fppg": np.nan, "source": "synthetic"})
    return pd.DataFrame(rows)


def league_schedule(team_ids: list[str], weeks: int, rng: np.random.Generator) -> pd.DataFrame:
    """Round-robin-ish fantasy schedule: every team plays exactly one game per week."""
    recs = []
    for w in range(1, weeks + 1):
        order = list(team_ids)
        rng.shuffle(order)
        for i in range(0, len(order) - 1, 2):
            recs.append({"week": w, "home_team_id": order[i], "away_team_id": order[i + 1],
                         "home_score": np.nan, "away_score": np.nan, "playoff": False})
    return pd.DataFrame(recs)


def make_league(seed: int = 0, n_teams: int = 12, dominant: str | None = "T1", dominant_mult: float = 1.6,
                played_weeks: int = 0, current_week: int = 1):
    """Return ``(snapshot, projections_by_week, players)`` for a synthetic league.

    ``dominant`` gets every projection multiplied by ``dominant_mult``. Weeks
    ``1..played_weeks`` of the fantasy schedule get recorded scores and the
    teams table is updated accordingly.
    """
    rng = np.random.default_rng(seed)
    cfg = LeagueConfig.preset("ppr", teams=n_teams)
    players = make_players(rng, n_teams)
    nfl = nfl_schedule(rng, weeks=cfg.max_week)
    boost = {dominant: dominant_mult} if dominant else {}
    proj = {w: projection_table(players, w, nfl[w], rng=rng, boost=boost) for w in range(1, cfg.max_week + 1)}
    team_ids = [f"T{i + 1}" for i in range(n_teams)]
    teams = pd.DataFrame({"team_id": team_ids, "team_name": [f"Team {i + 1}" for i in range(n_teams)],
                          "owner": team_ids, "wins": 0, "losses": 0, "ties": 0, "points_for": 0.0,
                          "points_against": 0.0, "faab_left": 100, "waiver_priority": range(1, n_teams + 1)})
    rosters = pd.DataFrame({"team_id": players["fantasy_team"], "player_id": players["player_id"], "slot": "BN",
                            "acquired": "draft"})
    sched = league_schedule(team_ids, cfg.regular_season_weeks, rng)
    for w in range(1, played_weeks + 1):
        m = sched["week"] == w
        sched.loc[m, "home_score"] = rng.normal(120, 20, m.sum()).round(2)
        sched.loc[m, "away_score"] = rng.normal(120, 20, m.sum()).round(2)
    if played_weeks:
        played = sched[sched["home_score"].notna()]
        for g in played.itertuples():
            for tid, pf, pa in ((g.home_team_id, g.home_score, g.away_score), (g.away_team_id, g.away_score, g.home_score)):
                i = teams.index[teams["team_id"] == tid][0]
                teams.loc[i, "points_for"] += pf
                teams.loc[i, "points_against"] += pa
                teams.loc[i, "wins" if pf > pa else "losses"] += 1
    snap = LeagueSnapshot(config=cfg, season=2026, week=current_week, teams=teams, rosters=rosters, schedule=sched,
                          free_agents=pd.DataFrame({"player_id": []}), my_team_id="T1")
    return snap, proj, players
