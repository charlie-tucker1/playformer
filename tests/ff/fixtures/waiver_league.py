"""Synthetic league with free agents for waiver / trade engine tests (no network, no data files)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ff.engine.waivers import ros_from_weekly
from tests.ff.fixtures.synthetic_league import make_league

QUANT_COLS = ["mean", "mean_if_play", "q10", "q25", "q50", "q75", "q90"]


def league_with_free_agents(seed: int = 3, current_week: int = 3, n_fa_per_team: int = 3, boost_mult: float = 3.0,
                            boost_position: str = "WR", dominant: str | None = None):
    """``(snapshot, projections_by_week, proj_ros, boosted_id, players)``.

    The last ``n_fa_per_team`` players of every roster become free agents (so every team keeps a full
    starting core but has open bench spots), and one free agent at ``boost_position`` has every weekly
    projection multiplied by ``boost_mult`` — a clear upgrade over anyone on my roster.
    """
    snap, proj, players = make_league(seed=seed, current_week=current_week, dominant=dominant)
    ros = snap.rosters
    fa_ids: list[str] = []
    for t in snap.team_ids():
        fa_ids += ros.loc[ros["team_id"] == t, "player_id"].tolist()[-n_fa_per_team:]
    snap.rosters = ros[~ros["player_id"].isin(fa_ids)].reset_index(drop=True)
    snap.free_agents = pd.DataFrame({"player_id": fa_ids})
    pos_of = dict(zip(players["player_id"], players["position"]))
    boosted = next(p for p in fa_ids if pos_of[p] == boost_position)
    for w, t in proj.items():
        m = t["player_id"] == boosted
        if m.any():
            for c in QUANT_COLS:
                t.loc[m, c] = t.loc[m, c] * boost_mult
            t.loc[m, "sd"] = t.loc[m, "sd"] * boost_mult
    proj_ros = ros_from_weekly(proj, start_week=current_week)
    return snap, proj, proj_ros, boosted, players


def fill_rosters(snap, proj_ros: pd.DataFrame, rng: np.random.Generator | None = None, keep_top: int = 3):
    """Return a copy of ``snap`` whose rosters are full: free agents are distributed round-robin by value,
    except the ``keep_top`` most valuable ones, which stay on the wire (so upgrades remain available)."""
    rng = np.random.default_rng(0) if rng is None else rng
    size = snap.config.roster.roster_size()
    fa = snap.free_agents["player_id"].astype(str).tolist()
    vals = dict(zip(proj_ros["player_id"].astype(str), proj_ros["mean"].astype(float)))
    fa.sort(key=lambda p: -vals.get(p, 0.0))
    kept, fa = fa[:keep_top], fa[keep_top:]
    rosters = snap.rosters.copy()
    counts = rosters.groupby("team_id")["player_id"].count().to_dict()
    recs = []
    teams = list(snap.team_ids())
    i = 0
    for p in fa:
        for _ in range(len(teams)):
            t = teams[i % len(teams)]
            i += 1
            if counts.get(t, 0) < size:
                recs.append({"team_id": t, "player_id": p, "slot": "BN", "acquired": "waiver"})
                counts[t] = counts.get(t, 0) + 1
                break
    new = snap.__class__(config=snap.config, season=snap.season, week=snap.week, teams=snap.teams,
                         rosters=pd.concat([rosters, pd.DataFrame(recs)], ignore_index=True), schedule=snap.schedule,
                         free_agents=pd.DataFrame({"player_id": kept + [p for p in fa if p not in {r["player_id"] for r in recs}]}),
                         my_team_id=snap.my_team_id)
    return new
