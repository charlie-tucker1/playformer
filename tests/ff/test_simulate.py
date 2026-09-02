import time

import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.engine.lineup import optimize_lineup
from ff.engine.simulate import (
    ScoreSampler, SeasonSimulator, apply_roster_change, evaluate_roster_change, matchup_win_prob, sample_scores,
    simulate_week, weekly_from_season, weekly_matchup_table,
)
from ff.models.calibration import Distribution
from tests.ff.fixtures.synthetic_league import make_league


def _rows(spec, team="KC", opp="BUF"):
    recs = []
    for pid, pos, mip, p in spec:
        q = (0.45 * mip, 0.7 * mip, mip, 1.35 * mip, 1.8 * mip)
        sd_play = (q[4] - q[0]) / 2.563
        var = p * sd_play**2 + p * (1 - p) * mip**2
        recs.append({"player_id": pid, "name": pid, "position": pos, "team": team, "season": 2026, "week": 1,
                     "opponent": opp, "p_play": p, "mean": p * mip, "mean_if_play": mip, "sd": float(np.sqrt(var)),
                     "q10": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q90": q[4], "games": np.nan, "fppg": np.nan,
                     "source": "test"})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ sampling

def test_sample_scores_shape_and_correlation():
    rows = pd.concat([_rows([("qb", "QB", 20, 1.0), ("wr", "WR", 14, 1.0)], team="KC", opp="BUF"),
                      _rows([("dst", "DST", 8, 1.0)], team="BUF", opp="KC"),
                      _rows([("far", "WR", 12, 1.0)], team="DAL", opp="NYG")], ignore_index=True)
    rng = np.random.default_rng(0)
    S = sample_scores(rows, 40000, rng)
    assert S.shape == (40000, 4)
    C = np.corrcoef(S.T)
    assert 0.2 < C[0, 1] < 0.45                       # QB-WR same team positive
    assert -0.45 < C[0, 2] < -0.15                    # QB vs opposing DST negative
    assert abs(C[0, 3]) < 0.03 and abs(C[1, 3]) < 0.03
    assert S[:, 0].mean() == pytest.approx(Distribution.from_row(rows.iloc[0]).mean(), rel=0.03)
    assert S[:, 2].mean() == pytest.approx(Distribution.from_row(rows.iloc[2]).mean(), rel=0.03)
    Si = sample_scores(rows, 40000, np.random.default_rng(0), corr={})
    assert abs(np.corrcoef(Si.T)[0, 1]) < 0.03
    # a custom matrix is accepted; duplicates map to the same column
    M = np.eye(4); M[0, 1] = M[1, 0] = 0.6
    Sm = sample_scores(rows, 20000, np.random.default_rng(1), corr=M)
    assert np.corrcoef(Sm.T)[0, 1] > 0.45
    dup = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    Sd = sample_scores(dup, 100, np.random.default_rng(2))
    assert Sd.shape == (100, 5) and np.allclose(Sd[:, 0], Sd[:, 4])
    sampler = ScoreSampler.build(rows, sort=True)
    assert sampler.k == 4 and set(sampler.player_ids) == set(rows["player_id"])


def test_matchup_win_prob_symmetry_and_strength():
    cfg = LeagueConfig.preset("ppr")
    a = _rows([("a_qb", "QB", 20, 1.0), ("a_rb", "RB", 12, 0.95), ("a_wr", "WR", 12, 1.0)], team="KC", opp="BUF")
    b = _rows([("b_qb", "QB", 20, 1.0), ("b_rb", "RB", 12, 0.95), ("b_wr", "WR", 12, 1.0)], team="DAL", opp="NYG")
    p_ab = matchup_win_prob(a, b, cfg, n=60000, rng=np.random.default_rng(1))
    p_ba = matchup_win_prob(b, a, cfg, n=60000, rng=np.random.default_rng(2))
    assert p_ab[0] == pytest.approx(0.5, abs=0.015)
    assert p_ab[0] == pytest.approx(1 - p_ba[0], abs=0.02)
    assert p_ab[1] == pytest.approx(p_ab[2], rel=0.03) and p_ab[3] == pytest.approx(p_ab[4], rel=0.05)
    strong = _rows([("s_qb", "QB", 26, 1.0), ("s_rb", "RB", 16, 1.0), ("s_wr", "WR", 15, 1.0)], team="PHI", opp="WAS")
    p_sb = matchup_win_prob(strong, b, cfg, n=30000, rng=np.random.default_rng(3))
    assert p_sb[0] > 0.7 and p_sb[1] > p_sb[2]
    p_bs = matchup_win_prob(b, strong, cfg, n=30000, rng=np.random.default_rng(4))
    assert p_bs[0] == pytest.approx(1 - p_sb[0], abs=0.02)
    # shared-game correlation: my QB vs his DST from the same NFL game is negatively correlated,
    # which widens the margin distribution vs the independent case.
    me = _rows([("m_qb", "QB", 22, 1.0)], team="KC", opp="BUF")
    him = _rows([("h_dst", "DST", 8, 1.0), ("h_wr", "WR", 14, 1.0)], team="BUF", opp="KC")
    joint = pd.concat([me, him], ignore_index=True)
    S_corr = sample_scores(joint, 50000, np.random.default_rng(5))
    S_ind = sample_scores(joint, 50000, np.random.default_rng(5), corr={})
    assert (S_corr[:, 0] - S_corr[:, 1:].sum(1)).std() > (S_ind[:, 0] - S_ind[:, 1:].sum(1)).std() + 0.3


# ------------------------------------------------------------------ season sim

@pytest.fixture(scope="module")
def league():
    return make_league(seed=1)


def test_season_simulator_synthetic_league(league):
    snap, proj, players = league
    cfg = snap.config
    t0 = time.perf_counter()
    res = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(0)).run(2000)
    elapsed = time.perf_counter() - t0
    assert elapsed < 60
    per = res.per_team
    assert list(per.columns[:10]) == ["team_id", "team_name", "exp_wins", "exp_losses", "playoff_odds", "bye_odds",
                                      "title_odds", "finals_odds", "avg_seed", "exp_points"]
    assert len(per) == 12
    assert per["title_odds"].sum() == pytest.approx(1.0)            # exactly one champion per sim
    assert per["playoff_odds"].sum() == pytest.approx(cfg.playoffs.teams)
    assert per["bye_odds"].sum() == pytest.approx(cfg.playoffs.byes)
    assert per["finals_odds"].sum() == pytest.approx(2.0)
    assert per["exp_wins"].sum() == pytest.approx(6 * cfg.regular_season_weeks)   # every game has one winner
    assert per["avg_seed"].sum() == pytest.approx(sum(range(1, 13)))
    assert per.iloc[0]["team_id"] == "T1"                           # dominant roster
    assert per.iloc[0]["title_odds"] > 0.5 and per.iloc[0]["playoff_odds"] > 0.95
    assert (per["finals_odds"] >= per["title_odds"]).all()
    assert (per["playoff_odds"] >= per["finals_odds"]).all()
    assert (per["bye_odds"] <= per["playoff_odds"]).all()
    assert res.champion.shape == (2000,) and res.rank.shape == (2000, 12)
    assert np.array_equal(np.sort(res.rank, axis=1), np.tile(np.arange(12), (2000, 1)))
    assert res.meta["games_simulated"] == 6 * cfg.regular_season_weeks and res.meta["games_recorded"] == 0
    assert res.meta["round_weeks"] == [[15], [16], [17]] and res.meta["bracket_size"] == 8
    assert res.team("T1")["title_odds"] == per.iloc[0]["title_odds"]
    # deterministic given the seed
    res2 = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(0)).run(2000)
    assert np.array_equal(res.champion, res2.champion)


def test_season_simulator_bracket_variants(league):
    snap, proj, _ = league
    cfg = LeagueConfig.from_dict(snap.config.to_dict())
    cfg.playoffs.reseed = False
    res = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(1)).run(400)
    assert res.per_team["title_odds"].sum() == pytest.approx(1.0)
    assert res.per_team["finals_odds"].sum() == pytest.approx(2.0)
    assert res.per_team.iloc[0]["team_id"] == "T1"
    cfg.playoffs.teams = 4; cfg.playoffs.byes = 0; cfg.playoffs.two_week_championship = True; cfg.playoffs.end_week = 17
    res4 = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(1)).run(300)
    assert res4.meta["round_weeks"] == [[15], [16, 17]] and res4.meta["byes"] == 0
    assert res4.per_team["playoff_odds"].sum() == pytest.approx(4.0)
    assert res4.per_team["bye_odds"].sum() == 0.0
    assert res4.per_team["title_odds"].sum() == pytest.approx(1.0)
    cfg.playoffs.reseed = True
    res4b = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(1)).run(300)
    assert res4b.per_team["title_odds"].sum() == pytest.approx(1.0)
    # 12-team bracket (4 byes) still works
    cfg.playoffs.teams = 12; cfg.playoffs.byes = 4; cfg.playoffs.two_week_championship = False
    res12 = SeasonSimulator(snap, proj, cfg, rng=np.random.default_rng(1)).run(200)
    assert res12.meta["bracket_size"] == 16 and res12.per_team["playoff_odds"].min() == 1.0
    assert res12.per_team["title_odds"].sum() == pytest.approx(1.0)


def test_season_simulator_mid_season_records_and_fallbacks():
    snap, proj, _ = make_league(seed=2, played_weeks=8, current_week=9, dominant=None)
    res = SeasonSimulator(snap, proj, rng=np.random.default_rng(0)).run(300)
    assert res.meta["standings_from"] == "teams"
    assert res.meta["games_recorded"] == 48 and res.meta["games_simulated"] == 36
    assert res.meta["regular_season_weeks_simulated"] == list(range(9, 15))
    per = res.per_team.set_index("team_id")
    teams = snap.teams.set_index("team_id")
    for tid in teams.index:
        assert per.loc[tid, "exp_wins"] >= teams.loc[tid, "wins"] - 1e-9
        assert per.loc[tid, "exp_wins"] <= teams.loc[tid, "wins"] + 6 + 1e-9
        assert per.loc[tid, "exp_points"] >= teams.loc[tid, "points_for"]
    # standings recomputed from the schedule when the teams table is blank
    blank = snap.teams.copy(); blank[["wins", "losses", "ties"]] = 0; blank["points_for"] = 0.0
    snap_blank = apply_roster_change(snap, "T1")
    snap_blank.teams = blank
    res_b = SeasonSimulator(snap_blank, proj, rng=np.random.default_rng(0)).run(100)
    assert res_b.meta["standings_from"] == "schedule"
    assert res_b.per_team.set_index("team_id")["exp_wins"].sum() == pytest.approx(84)
    # missing weekly tables fall back to the nearest week / season rows
    partial = {w: proj[w] for w in (9, 10)}
    res_p = SeasonSimulator(snap, partial, rng=np.random.default_rng(0)).run(100)
    assert res_p.meta["fallbacks"][11] == "week 10 projections" and res_p.per_team["title_odds"].sum() == pytest.approx(1.0)
    season = proj[9].copy(); season["week"] = 0; season["games"] = 15; season["fppg"] = season["mean_if_play"]
    res_s = SeasonSimulator(snap, {0: season}, rng=np.random.default_rng(0)).run(100)
    assert res_s.meta["fallbacks"][12] == "season-long rows" and res_s.per_team["title_odds"].sum() == pytest.approx(1.0)
    wk = weekly_from_season(season)
    assert (wk["p_play"] <= 1).all() and (wk["q10"] <= wk["q90"]).all() and (wk["mean"] > 0).all()
    # recorded playoff games are honoured: a completed final fixes the champion
    snap_f, proj_f, _ = make_league(seed=3, played_weeks=14, current_week=17, dominant=None)
    res_f = SeasonSimulator(snap_f, proj_f, rng=np.random.default_rng(0)).run(50)
    seeds = res_f.per_team.sort_values("avg_seed")["team_id"].tolist()
    assert res_f.per_team["avg_seed"].nunique() == 12                       # standings are fixed
    # reseeded 6-team bracket: wk15 3v6, 4v5; wk16 1 v worst survivor, 2 v other; wk17 final
    def game(week, home, away, hs, as_):
        return {"week": week, "home_team_id": home, "away_team_id": away, "home_score": hs, "away_score": as_, "playoff": True}
    rec = pd.DataFrame([game(15, seeds[2], seeds[5], 120, 100), game(15, seeds[3], seeds[4], 110, 90),
                        game(16, seeds[0], seeds[3], 130, 100), game(16, seeds[1], seeds[2], 125, 100),
                        game(17, seeds[0], seeds[1], 100, 150)])
    snap_f.schedule = pd.concat([snap_f.schedule, rec], ignore_index=True)
    res_f2 = SeasonSimulator(snap_f, proj_f, rng=np.random.default_rng(0)).run(50)
    t = res_f2.per_team.set_index("team_id")
    assert t.loc[seeds[1], "title_odds"] == 1.0 and t.loc[seeds[0], "finals_odds"] == 1.0
    assert t.loc[seeds[0], "title_odds"] == 0.0
    # a partially recorded bracket (only week 15) still yields a proper distribution
    snap_f.schedule = snap_f.schedule[snap_f.schedule["week"] != 17]
    snap_f.schedule = snap_f.schedule[snap_f.schedule["week"] != 16]
    res_f3 = SeasonSimulator(snap_f, proj_f, rng=np.random.default_rng(0)).run(100)
    t3 = res_f3.per_team.set_index("team_id")
    assert t3["title_odds"].sum() == pytest.approx(1.0)
    assert t3.loc[seeds[5], "title_odds"] == 0.0 and t3.loc[seeds[4], "title_odds"] == 0.0


def test_evaluate_roster_change_common_random_numbers(league):
    snap, proj, players = league
    star_id = "00-9999999"
    proj2 = {}
    for w, df in proj.items():
        s = df[df["position"] == "RB"].sort_values("mean", ascending=False).iloc[:1].copy()
        s["player_id"] = star_id; s["name"] = "FA Star"; s["team"] = "SF"; s["opponent"] = "SEA"
        for c in ("mean", "mean_if_play", "q10", "q25", "q50", "q75", "q90"):
            s[c] = s[c] * 1.8
        nobody = s.copy(); nobody["player_id"] = "00-8888888"; nobody["name"] = "Nobody"
        for c in ("mean", "mean_if_play", "q10", "q25", "q50", "q75", "q90"):
            nobody[c] = 0.0
        proj2[w] = pd.concat([df, s, nobody], ignore_index=True)
    worst = proj2[1][proj2[1]["player_id"].isin(snap.roster_of("T6"))].sort_values("mean").iloc[0]["player_id"]
    out = evaluate_roster_change(snap, proj2, team_id="T6", add=[star_id], drop=[worst], n=600, rng=np.random.default_rng(5))
    assert set(out) == {"before", "after", "delta"}
    assert out["delta"]["exp_wins"] > 0.3
    assert out["delta"]["playoff_odds"] > 0.05
    assert out["delta"]["title_odds"] >= 0.0
    assert out["after"]["exp_points"] > out["before"]["exp_points"] + 50
    # adding a zero-projection player changes nothing under common random numbers
    null = evaluate_roster_change(snap, proj2, team_id="T6", add=["00-8888888"], n=200, rng=np.random.default_rng(5))
    assert all(v == 0.0 for v in null["delta"].values())
    new_snap = apply_roster_change(snap, "T6", add=[star_id], drop=[worst])
    assert star_id in new_snap.roster_of("T6") and worst not in new_snap.roster_of("T6")
    assert worst in set(new_snap.free_agents["player_id"]) and len(new_snap.rosters) == len(snap.rosters)


def test_weekly_matchup_table_and_simulate_week(league):
    snap, proj, _ = league
    tbl = weekly_matchup_table(snap, proj[1], n=3000, rng=np.random.default_rng(0))
    assert len(tbl) == 6
    assert np.allclose(tbl["home_win_prob"] + tbl["away_win_prob"], 1.0)
    row = tbl[(tbl["home_team_id"] == "T1") | (tbl["away_team_id"] == "T1")].iloc[0]
    p_t1 = row["home_win_prob"] if row["home_team_id"] == "T1" else row["away_win_prob"]
    assert p_t1 > 0.8
    assert set(tbl.columns) >= {"week", "home_team_id", "home_team_name", "away_team_id", "away_team_name", "home_exp",
                                "away_exp", "home_sd", "away_sd", "home_win_prob", "away_win_prob"}
    ws = simulate_week(proj[1], snap.rosters, snap.config, 500, np.random.default_rng(0), week=1)
    assert ws.team_scores.shape == (500, 12)
    for tid in ws.team_ids:
        lu = optimize_lineup(proj[1][proj[1]["player_id"].isin(snap.roster_of(tid))], snap.config)
        assert set(ws.lineups[tid]) == set(lu.starters())
        assert ws.expected[ws.team_ids.index(tid)] == pytest.approx(lu.expected_points)
    assert np.allclose(ws.team_scores.mean(0), ws.expected, rtol=0.1)
    # 'current' lineups honour set slots; players missing from the table score 0
    ros = snap.rosters.copy()
    t2 = ros["team_id"] == "T2"
    ros.loc[t2, "slot"] = "BN"
    qb = proj[1][(proj[1]["position"] == "QB") & proj[1]["player_id"].isin(snap.roster_of("T2"))].iloc[0]["player_id"]
    ros.loc[t2 & (ros["player_id"] == qb), "slot"] = "QB"
    ws2 = simulate_week(proj[1], ros, snap.config, 200, np.random.default_rng(0), lineups="current", week=1)
    assert ws2.lineups["T2"] == [qb]
    assert ws2.lineups["T3"] == ws.lineups["T3"]
    ros.loc[t2 & (ros["player_id"] == qb), "slot"] = "IR"
    ws3 = simulate_week(proj[1], ros, snap.config, 200, np.random.default_rng(0), week=1)
    assert qb not in ws3.lineups["T2"]
