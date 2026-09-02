import itertools

import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.engine.lineup import LineupResult, assign_slots, eligibility_matrix, lineup_delta_report, optimize_lineup
from ff.engine.simulate import matchup_win_prob


def _rows(spec, team="KC", opp="BUF", week=1):
    """spec: list of (player_id, position, mean_if_play[, p_play, q10, q90])."""
    recs = []
    for s in spec:
        pid, pos, mip = s[:3]
        p = s[3] if len(s) > 3 else 1.0
        q10 = s[4] if len(s) > 4 else max(0.0, 0.5 * mip)
        q90 = s[5] if len(s) > 5 else 1.6 * mip
        q50 = mip
        sd_play = (q90 - q10) / 2.563
        var = p * sd_play**2 + p * (1 - p) * mip**2
        recs.append({"player_id": pid, "name": pid.upper(), "position": pos, "team": team, "season": 2026, "week": week,
                     "opponent": opp, "p_play": p, "mean": p * mip, "mean_if_play": mip, "sd": float(np.sqrt(var)),
                     "q10": q10, "q25": 0.5 * (q10 + q50), "q50": q50, "q75": 0.5 * (q50 + q90), "q90": q90,
                     "games": np.nan, "fppg": np.nan, "source": "test"})
    return pd.DataFrame(recs)


def _tiny_cfg():
    return LeagueConfig.preset("ppr", roster={"slots": {"QB": 1, "RB": 1, "WR": 1, "FLEX": 1, "TE": 0, "K": 0, "DEF": 0, "BN": 4}})


def _brute_force(rows, cfg):
    """Enumerate every assignment (slots may stay empty via zero-value wildcards)."""
    slots = cfg.roster.starter_slots()
    pos = rows["position"].tolist() + ["*"] * len(slots)
    val = rows["mean"].tolist() + [0.0] * len(slots)
    best = -1.0
    for combo in itertools.permutations(range(len(pos)), len(slots)):
        ok = all(pos[i] == "*" or pos[i] in cfg.roster.eligible_positions(s) for i, s in zip(combo, slots))
        if ok:
            best = max(best, float(sum(val[i] for i in combo)))
    return best


def test_mean_mode_exact_vs_brute_force():
    cfg = _tiny_cfg()
    rows = _rows([("qb1", "QB", 18), ("qb2", "QB", 20), ("rb1", "RB", 12), ("rb2", "RB", 14), ("wr1", "WR", 9),
                  ("wr2", "WR", 13), ("te1", "TE", 15)])
    res = optimize_lineup(rows, cfg, mode="mean")
    assert res.expected_points == pytest.approx(_brute_force(rows, cfg))
    assert res.expected_points == pytest.approx(20 + 14 + 13 + 15)
    assert res.slots.loc[res.slots["slot"] == "FLEX", "player_id"].item() == "te1"
    assert set(res.bench["player_id"]) == {"qb1", "rb1", "wr1"}
    assert list(res.slots.columns[:8]) == ["slot", "player_id", "name", "position", "team", "opponent", "mean", "p_play"]
    # random rosters: always match brute force
    rng = np.random.default_rng(0)
    for _ in range(15):
        spec = [(f"p{i}", rng.choice(["QB", "RB", "WR", "TE"]), float(rng.uniform(2, 25))) for i in range(7)]
        rows = _rows(spec)
        res = optimize_lineup(rows, cfg)
        assert res.expected_points == pytest.approx(_brute_force(rows, cfg))


def test_eligibility_respected_and_empty_slots_noted():
    cfg = LeagueConfig.preset("ppr")     # QB RB RB WR WR TE FLEX K DEF
    rows = _rows([("qb1", "QB", 30), ("qb2", "QB", 29), ("rb1", "RB", 10), ("wr1", "WR", 9), ("wr2", "WR", 8),
                  ("te1", "TE", 5), ("k1", "K", 8), ("dst1", "DST", 7), ("k2", "K", 40)])
    res = optimize_lineup(rows, cfg)
    sm = res.slot_map()
    assert sm["QB"] == ["qb1"]
    assert "qb2" in set(res.bench["player_id"])                       # QB not FLEX-eligible
    assert sm["DEF"] == ["dst1"] and sm["K"] == ["k2"]
    assert any("no eligible player for slot RB" in n for n in res.notes)
    assert any("no eligible player for slot FLEX" in n for n in res.notes)
    assert res.expected_points == pytest.approx(30 + 10 + 9 + 8 + 5 + 40 + 7)
    empty = res.slots[res.slots["player_id"].isna()]
    assert len(empty) == 2 and (empty["mean"] == 0).all()
    E = eligibility_matrix(["QB", "DST", "K"], ["FLEX", "DEF", "K", "SUPER_FLEX"], cfg)
    assert E.tolist() == [[False, False, False, True], [False, True, False, False], [False, False, True, False]]


def test_superflex_starts_second_qb():
    cfg = LeagueConfig.preset("ppr", roster={"slots": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "SUPER_FLEX": 1, "K": 1, "DEF": 1, "BN": 5}})
    rows = _rows([("qb1", "QB", 22), ("qb2", "QB", 18), ("rb1", "RB", 12), ("rb2", "RB", 11), ("rb3", "RB", 9),
                  ("wr1", "WR", 12), ("wr2", "WR", 10), ("wr3", "WR", 9), ("te1", "TE", 7), ("k1", "K", 8), ("d1", "DST", 6)])
    res = optimize_lineup(rows, cfg)
    assert res.slot_map()["SUPER_FLEX"] == ["qb2"]
    assert res.slot_map()["FLEX"] == [max(["rb3", "wr3"], key=lambda p: rows.set_index("player_id").loc[p, "mean"])]


def test_locked_and_exclude():
    cfg = _tiny_cfg()
    rows = _rows([("qb1", "QB", 18), ("qb2", "QB", 20), ("rb1", "RB", 12), ("rb2", "RB", 14), ("wr1", "WR", 9),
                  ("wr2", "WR", 13), ("te1", "TE", 15)])
    res = optimize_lineup(rows, cfg, locked={"QB": "qb1"}, exclude={"te1"})
    assert res.slot_map()["QB"] == ["qb1"]
    assert "te1" not in res.starters()
    assert res.expected_points == pytest.approx(18 + 14 + 13 + 12)
    with pytest.raises(ValueError):
        optimize_lineup(rows, cfg, locked={"QB": "rb1"})
    with pytest.raises(ValueError):
        optimize_lineup(rows, cfg, locked={"RB": ["rb1", "rb2"]})   # only one RB slot
    assign, total = assign_slots(np.array([1.0, 2.0]), ["QB", "QB"], ["QB", "FLEX"], cfg)
    assert list(assign) == [-1, 0] and total == 2.0


def test_missing_and_duplicate_rows():
    cfg = _tiny_cfg()
    rows = _rows([("qb1", "QB", 18), ("qb1", "QB", 30), ("rb1", "RB", 12)])
    res = optimize_lineup(rows, cfg)
    assert res.expected_points == pytest.approx(30)
    assert res.starters() == ["qb1", "rb1"]
    assert len(res.notes) == 2


def _underdog_setup():
    cfg = _tiny_cfg()
    # opponent is far stronger: my only route is variance
    opp = _rows([("oqb", "QB", 30), ("orb", "RB", 22), ("owr", "WR", 22), ("ote", "TE", 16)], team="DAL", opp="NYG")
    me = _rows([("qb", "QB", 18, 1.0, 12, 24),
                ("rb", "RB", 12, 1.0, 8, 16),
                ("rb2", "RB", 11, 1.0, 8, 14),                    # consistent FLEX candidate
                ("wr_safe", "WR", 10.0, 1.0, 8.0, 12.0),          # consistent
                ("wr_boom", "WR", 9.6, 1.0, 1.0, 30.0),           # boom/bust, slightly lower mean
                ("te", "TE", 7, 1.0, 4, 11)], team="KC", opp="BUF")
    return cfg, me, opp


def test_win_prob_mode_prefers_variance_when_underdog_and_never_worse():
    cfg, me, opp = _underdog_setup()
    mean_res = optimize_lineup(me, cfg)
    assert "wr_safe" in mean_res.starters() and "wr_boom" not in mean_res.starters()
    assert mean_res.slot_map()["FLEX"] == ["rb2"]
    wp = optimize_lineup(me, cfg, opp_rows=opp, mode="win_prob", n=20000, rng=np.random.default_rng(1))
    assert wp.mode == "win_prob" and wp.win_prob is not None
    assert wp.win_prob >= wp.mean_lineup_win_prob                      # same CRN: monotone by construction
    assert "wr_boom" in wp.starters()
    assert any("underdog" in n for n in wp.notes)
    assert any(n.startswith("swap") for n in wp.notes)
    assert mean_res.expected_points - 1.5 <= wp.expected_points < mean_res.expected_points
    assert wp.mean_lineup_expected_points == pytest.approx(mean_res.expected_points)
    # independent re-evaluation: win-prob lineup at least as good as mean lineup (up to MC noise)
    opp_start = opp[opp["player_id"].isin(optimize_lineup(opp, cfg).starters())]
    p_wp = matchup_win_prob(me[me["player_id"].isin(wp.starters())], opp_start, cfg, n=40000, rng=np.random.default_rng(7))[0]
    p_mean = matchup_win_prob(me[me["player_id"].isin(mean_res.starters())], opp_start, cfg, n=40000, rng=np.random.default_rng(7))[0]
    assert p_wp >= p_mean - 0.01


def test_win_prob_mode_keeps_mean_lineup_when_favourite():
    cfg = _tiny_cfg()
    opp = _rows([("oqb", "QB", 12), ("orb", "RB", 6), ("owr", "WR", 6), ("ote", "TE", 4)], team="DAL", opp="NYG")
    me = _rows([("qb", "QB", 20), ("rb", "RB", 14), ("wr_safe", "WR", 10.0, 1.0, 8.0, 12.0),
                ("wr_boom", "WR", 9.0, 1.0, 1.0, 30.0), ("te", "TE", 8)])
    wp = optimize_lineup(me, cfg, opp_rows=opp, mode="win_prob", n=10000, rng=np.random.default_rng(2))
    assert "wr_safe" in wp.starters()
    assert wp.win_prob > 0.9
    assert any("favourite" in n for n in wp.notes)
    fallback = optimize_lineup(me, cfg, mode="win_prob")           # no opponent -> mean lineup
    assert fallback.win_prob is None and fallback.mode == "mean"
    with pytest.raises(ValueError):
        optimize_lineup(me, cfg, opp_rows=opp, mode="bogus")


def test_lineup_delta_report():
    cfg = _tiny_cfg()
    rows = _rows([("qb1", "QB", 18), ("qb2", "QB", 20), ("rb1", "RB", 12), ("rb2", "RB", 14), ("wr1", "WR", 9),
                  ("wr2", "WR", 13), ("te1", "TE", 15)])
    opt = optimize_lineup(rows, cfg)
    current = pd.DataFrame({"slot": ["QB", "RB", "WR", "FLEX", "BN", "BN", "BN"],
                            "player_id": ["qb1", "rb2", "te1", "wr2", "qb2", "rb1", "wr1"]})
    rep = lineup_delta_report(current, opt)
    actions = dict(zip(rep["player_id"], rep["action"]))
    assert actions == {"qb2": "start", "qb1": "bench", "te1": "move", "wr2": "move"}
    assert rep.loc[rep["player_id"] == "qb1", "name"].item() == "QB1"
    assert list(rep.columns) == ["action", "player_id", "name", "position", "from_slot", "to_slot", "mean"]
    assert lineup_delta_report(opt, opt).empty
    assert set(lineup_delta_report(["qb2", "rb2", "wr2", "te1"], opt)["action"]) == set()
    rep2 = lineup_delta_report({"QB": "qb1", "RB": "rb2", "WR": "wr2", "FLEX": "te1"}, opt)
    assert set(rep2["action"]) == {"start", "bench"}
    assert isinstance(opt, LineupResult) and "expected points" in opt.summary()
