"""Tests for ff.models.weekly / season / backtest.

Synthetic tests always run (small LightGBM / XGBoost fits); tests on the cached matrices and trained
models skip when the artefacts are absent. FF_OFFLINE=1 is set at import so nothing touches the network.
"""

from __future__ import annotations

import os

os.environ["FF_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ff.config import LeagueConfig  # noqa: E402
from ff.models import backtest, season, weekly  # noqa: E402
from ff.paths import PROCESSED_DIR  # noqa: E402
from ff.schemas import PROJ_COLS, validate_projection_table  # noqa: E402

CFG = LeagueConfig.preset("ppr")
POS = ["QB", "RB", "WR", "TE", "K", "DST"]


# ---------------------------------------------------------------------------
# synthetic matrices
# ---------------------------------------------------------------------------

def make_weekly_matrix(seed: int = 0, n_players: int = 24, seasons=range(2014, 2022), weeks: int = 17) -> pd.DataFrame:
    """Small weekly-matrix look-alike with a learnable signal and the columns the models rely on."""
    rng = np.random.default_rng(seed)
    rows = []
    for pos in POS:
        for i in range(n_players):
            pid = f"{pos}{i:03d}"
            talent = rng.gamma(2.0, 3.0)
            for s in seasons:
                for w in range(1, weeks + 1):
                    depth = 1 if i < n_players // 2 else 2
                    on_report = rng.random() < 0.08
                    status = 3 if (on_report and rng.random() < 0.4) else (1 if on_report else 0)
                    roster = 0 if rng.random() > 0.03 else 1
                    played = 1.0 if (pos == "DST" or (status < 3 and roster == 0 and rng.random() < (0.95 if depth == 1 else 0.6))) else 0.0
                    usage = talent * (1.0 if depth == 1 else 0.4) + rng.normal(0, 1)
                    fp = max(0.0, usage * 1.2 + rng.normal(0, 3)) if played else 0.0
                    rows.append({
                        "player_id": pid, "season": s, "week": w, "name": f"{pos} {i}", "position": pos, "team": f"T{i % 8}",
                        "opponent": f"T{(i + 1) % 8}", "game_id": f"{s}_{w:02d}", "gameday": pd.Timestamp(f"{s}-09-10") + pd.Timedelta(days=7 * (w - 1)),
                        "home": float(w % 2), "season_type": "REG",
                        "r_fp_ewm5": usage * 1.2 + rng.normal(0, 1.5), "r_fp_l3": usage * 1.2 + rng.normal(0, 2.5),
                        "r_fp_ytd": usage * 1.2 + rng.normal(0, 2.0) if w > 1 else np.nan,
                        "r_opportunities_ewm5": usage + rng.normal(0, 1), "r_prev_fp": talent * 1.2 + rng.normal(0, 1),
                        "r_games_car": float((s - 2014) * weeks + w), "r_offense_pct_l1": (0.9 if depth == 1 else 0.3) + rng.normal(0, 0.05),
                        "x_total_fantasy_points_exp_l5": (usage * 1.1 + rng.normal(0, 1.5)) if s >= 2016 else np.nan,
                        "t_implied_total": 24 + rng.normal(0, 3), "t_home": float(w % 2), "o_fp_allowed_blend": rng.normal(0, 1),
                        "a_report_status": float(status), "a_report_out": float(status == 3), "a_report_questionable": float(status == 1),
                        "a_roster_status": float(roster), "a_depth_rank": float(depth), "a_prev_snap_pct": (0.9 if depth == 1 else 0.3),
                        "a_played_prev": float(rng.random() < 0.9), "m_adp": (float(i * 6 + 1) if i < 10 else np.nan),
                        "m_has_adp": float(i < 10), "d_age": 25 + rng.normal(0, 3), "d_years_exp": float(s - 2010 + i % 5),
                        "y_fp": fp, "y_played": played,
                    })
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if c[:2] in ("r_", "x_", "t_", "o_", "a_", "m_", "d_")]
    df[feats] = df[feats].astype("float32")
    return df


def make_season_matrix(seed: int = 0, n_players: int = 40, seasons=range(2010, 2022)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pos in POS:
        for i in range(n_players):
            talent = rng.gamma(2.0, 4.0)
            for s in seasons:
                games = float(np.clip(rng.binomial(17, 0.85 if pos == "DST" else 0.7), 0, 17))
                fppg = max(0.0, talent + rng.normal(0, 2)) if games else np.nan
                adp = float(rng.integers(1, 200)) if (s >= 2015 and i < 15) else np.nan
                rows.append({
                    "player_id": f"{pos}{i:03d}", "season": s, "name": f"{pos} {i}", "position": pos, "team": f"T{i % 8}",
                    "r_prev_fppg": talent + rng.normal(0, 2), "r_prev_games": float(rng.integers(0, 18)),
                    "r_prev_fp_total": (talent + rng.normal(0, 2)) * 14, "r_car_fppg": talent + rng.normal(0, 1),
                    "a_prev_games_missed": float(rng.integers(0, 6)), "m_adp": adp, "m_has_adp": float(np.isfinite(adp)),
                    "m_ecr": adp * (1 + rng.normal(0, 0.1)) if np.isfinite(adp) else np.nan,
                    "d_age": 26 + rng.normal(0, 3), "d_rookie": 0.0,
                    "y_games": games, "y_fppg": fppg, "y_total": (fppg * games) if games else 0.0,
                })
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if c[:2] in ("r_", "x_", "t_", "o_", "a_", "m_", "d_")]
    df[feats] = df[feats].astype("float32")
    return df


@pytest.fixture(scope="module")
def weekly_fit():
    wm = make_weekly_matrix()
    proj = weekly.WeeklyProjector(CFG, n_features=20, num_threads=2).fit(wm[wm["season"] < 2021], holdout_season=2020, fast=True)
    return wm, proj


@pytest.fixture(scope="module")
def season_fit():
    sm = make_season_matrix()
    proj = season.SeasonProjector(CFG, num_threads=2).fit(sm[sm["season"] < 2021], holdout_season=2020, fast=True)
    return sm, proj


# ---------------------------------------------------------------------------
# weekly projector
# ---------------------------------------------------------------------------

def test_time_decay_weights():
    w = weekly.time_decay_weights(np.array([2025, 2021, 2017]), ref_season=2025)
    assert np.allclose(w, [1.0, 0.5, 0.25])


def test_classifier_features_subset():
    cols = ["a_report_out", "r_fp_ewm5", "r_targets_l3", "t_implied_total", "m_adp_filled", "d_age", "x_exp"]
    feats = weekly.classifier_features(cols)
    assert "a_report_out" in feats and "r_fp_ewm5" in feats and "m_adp_filled" in feats
    assert "r_targets_l3" not in feats and "x_exp" not in feats


def test_weekly_fit_predict_contract(weekly_fit):
    wm, proj = weekly_fit
    assert set(proj.models) == set(POS)
    test = wm[wm["season"] == 2021]
    out = proj.predict(test)
    validate_projection_table(out)
    assert len(out) == len(test)
    assert list(out.columns[:len(PROJ_COLS)]) == PROJ_COLS
    q = out[["q10", "q25", "q50", "q75", "q90"]].to_numpy()
    assert (np.diff(q, axis=1) >= -1e-9).all()
    assert out["p_play"].between(0, 1).all()
    assert (out["sd"] > 0).all()
    assert np.allclose(out["mean"], out["p_play"] * out["mean_if_play"])
    skill = out["position"].isin(["RB", "WR", "TE"])
    assert (out.loc[skill, "q10"] >= 0).all()
    assert (out.loc[out["position"] == "DST", "p_play"] == 1).all()


def test_weekly_learns_signal_and_p_play(weekly_fit):
    wm, proj = weekly_fit
    test = wm[wm["season"] == 2021]
    out = proj.predict(test)
    m = test[["player_id", "season", "week", "y_fp", "y_played"]].merge(out, on=["player_id", "season", "week"])
    played = m[m["y_played"] == 1]
    for pos in ["RB", "WR"]:
        p = played[played["position"] == pos]
        assert np.corrcoef(p["mean_if_play"], p["y_fp"])[0, 1] > 0.5
        base = np.abs(p["y_fp"] - p["y_fp"].mean()).mean()
        assert np.abs(p["mean_if_play"] - p["y_fp"]).mean() < base
    # play probability separates starters from non-players and honours the hard overrides
    skill = m[m["position"] != "DST"]
    assert skill.loc[skill["y_played"] == 1, "p_play"].mean() > skill.loc[skill["y_played"] == 0, "p_play"].mean() + 0.2
    out_rows = skill[test.set_index(["player_id", "season", "week"]).loc[list(zip(skill["player_id"], skill["season"], skill["week"])), "a_report_out"].to_numpy() == 1]
    assert (out_rows["p_play"] == 0).all()
    q_rows = test[(test["a_report_status"] == 1) & (test["position"] != "DST")]
    if len(q_rows):
        qq = out.merge(q_rows[["player_id", "season", "week"]], on=["player_id", "season", "week"])
        assert (qq["p_play"] <= weekly.QUESTIONABLE_CAP + 1e-9).all()


def test_weekly_status_overrides(weekly_fit):
    wm, proj = weekly_fit
    test = wm[(wm["season"] == 2021) & (wm["week"] == 1)]
    pid = test[test["position"] == "WR"]["player_id"].iloc[0]
    out = proj.predict(test, status_overrides={pid: "OUT"})
    assert float(out.loc[out["player_id"] == pid, "p_play"].iloc[0]) == 0.0
    out2 = proj.predict(test, status_overrides={pid: "QUESTIONABLE"})
    assert float(out2.loc[out2["player_id"] == pid, "p_play"].iloc[0]) <= weekly.QUESTIONABLE_CAP
    out3 = proj.predict(test, status_overrides={pid: "NOT_PROJECTED"})
    assert float(out3.loc[out3["player_id"] == pid, "p_play"].iloc[0]) <= weekly.NOT_PROJECTED_CAP


def test_free_agent_cap():
    t = pd.DataFrame({"player_id": ["a", "b"], "team": ["KC", None], "games": [15.0, 12.0], "mean": [150.0, 120.0],
                      "mean_if_play": [150.0, 120.0], "q10": [50.0, 40.0], "q25": [1.0, 1.0], "q50": [1.0, 1.0],
                      "q75": [1.0, 1.0], "q90": [200.0, 160.0], "sd": [30.0, 30.0]})
    out = season.apply_free_agent_cap(t, cap=4.0)
    assert out.loc[0, "games"] == 15.0 and out.loc[0, "mean"] == 150.0 and out.loc[0, "note"] == ""
    assert out.loc[1, "games"] == 4.0 and np.isclose(out.loc[1, "mean"], 40.0) and np.isclose(out.loc[1, "q90"], 160.0 / 3)
    assert out.loc[1, "note"] == "unsigned"


def test_weekly_save_load_roundtrip(weekly_fit, tmp_path):
    wm, proj = weekly_fit
    d = proj.save(tmp_path / "wk")
    assert (d / "meta.json").exists() and (d / "RB_mean.txt").exists() and (d / "RB_q90.txt").exists() and (d / "RB_xgb.json").exists()
    proj2 = weekly.WeeklyProjector.load(CFG, d)
    test = wm[wm["season"] == 2021]
    a, b = proj.predict(test), proj2.predict(test)
    assert np.allclose(a["mean"], b["mean"]) and np.allclose(a["q75"], b["q75"]) and np.allclose(a["p_play"], b["p_play"])
    imp = proj2.feature_importance(top=5)
    assert set(imp["position"]) == set(POS) and imp.groupby("position").size().max() <= 5
    md = proj2.write_feature_importance(tmp_path / "fi.md", top=5)
    assert "## RB" in md.read_text()


def test_missing_feature_columns_are_tolerated(weekly_fit):
    wm, proj = weekly_fit
    test = wm[(wm["season"] == 2021) & (wm["week"] == 2)].drop(columns=["x_total_fantasy_points_exp_l5", "t_implied_total"])
    out = proj.predict(test)
    assert len(out) == len(test) and out["mean"].notna().all()


def test_save_projection_table(weekly_fit, tmp_path):
    wm, proj = weekly_fit
    out = proj.predict(wm[(wm["season"] == 2021) & (wm["week"] == 3)])
    p = weekly.save_projection_table(out, tmp_path / "p.csv")
    df = pd.read_csv(p)
    assert list(df.columns[:2]) == ["rank", "pos_rank"] and df["rank"].iloc[0] == 1
    assert df["mean"].is_monotonic_decreasing


# ---------------------------------------------------------------------------
# season projector + market
# ---------------------------------------------------------------------------

def test_market_curve_monotone_and_serialisable():
    rng = np.random.default_rng(1)
    adp = rng.uniform(1, 200, 300)
    df = pd.DataFrame({"position": "RB", "m_adp": adp, "y_total": 300 - 1.2 * adp + rng.normal(0, 20, 300)})
    c = season.MarketCurve().fit(df)
    pred = c.predict(["RB"] * 3, [1.0, 50.0, 199.0])
    assert pred[0] >= pred[1] >= pred[2]
    assert np.isnan(c.predict(["WR"], [10.0]))[0] and np.isnan(c.predict(["RB"], [np.nan]))[0]
    c2 = season.MarketCurve.from_dict(c.to_dict())
    assert np.allclose(c2.predict(["RB"] * 3, [1.0, 50.0, 199.0]), pred)
    # ranks beyond the fitted range decay to the undrafted mean instead of clipping
    df2 = pd.concat([df, pd.DataFrame({"position": "RB", "m_adp": np.nan, "y_total": rng.normal(15, 5, 100)})], ignore_index=True)
    c3 = season.MarketCurve(tail_span=100).fit(df2)
    x_max = c3.breakpoints["RB"][0][-1]
    end = c3.predict(["RB"], [x_max])[0]
    mid = c3.predict(["RB"], [x_max + 50.0])[0]
    far = c3.predict(["RB"], [x_max + 300.0])[0]
    assert end > mid > far and np.isclose(far, c3.tail_value["RB"]) and 10 < far < 20
    assert np.isclose(mid, end + (far - end) * 0.5)


def test_espn_points_under_scoring():
    e = pd.DataFrame([
        {"position": "RB", "carries": 250, "rushing_yards": 1100, "rushing_tds": 9, "targets": 60, "receptions": 50,
         "receiving_yards": 400, "receiving_tds": 2, "fumbles_lost": 1},
        {"position": "K", "fg_made_0_39": 20, "fg_made_40_49": 8, "fg_made_50p": 5, "fg_missed": 3, "pat_made": 40, "pat_missed": 1},
        {"position": "DST", "def_sacks": 40, "def_interceptions": 12, "fumble_recovery_opp": 8, "def_fumbles_forced": 10,
         "def_safeties": 1, "blocked_kicks": 2, "def_tds": 3, "pa_0": 1, "pa_1_6": 1, "pa_7_13": 4, "pa_14_17": 4,
         "pa_18_21": 3, "pa_22_27": 2, "pa_28_34": 1, "pa_35_45": 1, "pa_46p": 0},
    ])
    ppr = season.espn_points_under_scoring(e, LeagueConfig.preset("ppr"))
    std = season.espn_points_under_scoring(e, LeagueConfig.preset("standard"))
    assert np.isclose(ppr.iloc[0], 110 + 54 + 50 + 40 + 12 - 2)
    assert np.isclose(std.iloc[0], ppr.iloc[0] - 50)
    assert np.isclose(ppr.iloc[1], 20 * 3 + 8 * 4 + 5 * 5 - 3 + 40 - 1)
    # DST: tiers 0:10, 1-6:7, 7-13:4, 14-20:1, 21-27:0, 28-34:-1, 35+:-4 ; ESPN 18-21 -> 3/4 in 14-20, 1/4 in 21-27
    tiers = 1 * 10 + 1 * 7 + 4 * 4 + 4 * 1 + 3 * (0.75 * 1 + 0.25 * 0) + 2 * 0 + 1 * -1 + 1 * -4
    assert np.isclose(ppr.iloc[2], 40 + 24 + 16 + 10 + 2 + 4 + 18 + tiers)


def test_season_fit_predict_blend(season_fit):
    sm, proj = season_fit
    assert set(proj.models) == set(POS)
    test = sm[sm["season"] == 2021]
    out = proj.predict(test)
    validate_projection_table(out)
    assert (out["week"] == 0).all() and len(out) == len(test)
    assert out["games"].between(0, 17).all() and (out["fppg"] >= 0).all()
    assert np.allclose(out["mean"], out["fppg"] * out["games"])
    assert (np.diff(out[["q10", "q25", "q50", "q75", "q90"]].to_numpy(), axis=1) >= -1e-9).all()
    m = test[["player_id", "y_total"]].merge(out, on="player_id")
    assert np.corrcoef(m["mean"], m["y_total"])[0, 1] > 0.5
    # blend: pure market row, pure model row, mixed
    proj.set_blend_weights({"model": 0.4, "market": 0.6})
    market = pd.DataFrame({"player_id": out["player_id"].astype(str), "adp_implied": np.nan, "ecr_implied": np.nan, "espn_scaled": np.nan})
    market.loc[0, "adp_implied"] = 300.0
    market.loc[0, "espn_scaled"] = 200.0
    bl = proj.blend(out, market)
    validate_projection_table(bl)
    r0 = bl.iloc[0]
    assert np.isclose(r0["market_mean"], 250.0) and np.isclose(r0["mean"], 0.4 * r0["model_mean"] + 0.6 * 250.0)
    assert np.isclose(r0["w_adp"], 0.3) and np.isclose(r0["w_espn"], 0.3) and r0["w_ecr"] == 0 and r0["source"] == "blend"
    assert (bl.iloc[1:]["source"] == "model").all() and np.allclose(bl.iloc[1:]["mean"], bl.iloc[1:]["model_mean"])
    assert np.isclose(r0["fppg"] * r0["games"], r0["mean"])


def test_season_save_load(season_fit, tmp_path):
    sm, proj = season_fit
    proj.set_blend_weights({"model": 0.35, "market": 0.65})
    d = proj.save(tmp_path / "season")
    p2 = season.SeasonProjector.load(CFG, d)
    assert p2.blend_weights == {"model": 0.35, "market": 0.65}
    test = sm[sm["season"] == 2021]
    assert np.allclose(proj.predict(test)["mean"], p2.predict(test)["mean"])
    assert p2.curve_total and "RB" in p2.curve_total.breakpoints
    assert 0 < p2.espn_games_factor["RB"] <= 1 and p2.espn_games_factor == proj.espn_games_factor


# ---------------------------------------------------------------------------
# backtest helpers
# ---------------------------------------------------------------------------

def test_fit_blend_weights():
    rng = np.random.default_rng(3)
    y = rng.normal(100, 20, 500)
    a = y + rng.normal(0, 5, 500)
    b = y + rng.normal(0, 25, 500)
    w = backtest.fit_blend(pd.DataFrame({"a": a, "b": b}), y)
    assert abs(sum(w.values()) - 1) < 1e-6 and w["a"] > 0.8 and w["b"] >= 0
    w1 = backtest.fit_blend(pd.DataFrame({"a": a}), y)
    assert w1 == {"a": 1.0}


def test_pinball_and_top_n():
    y = np.array([0.0, 10.0])
    assert np.isclose(backtest.pinball_loss(y, np.array([5.0, 5.0]), 0.9), np.mean([0.1 * 5, 0.9 * 5]))
    df = pd.DataFrame({"season": 2021, "week": [1] * 4 + [2] * 4, "eligible": True,
                       "y_fp": [10, 8, 2, 1, 1, 2, 8, 10], "score": [9, 7, 3, 0, 9, 7, 3, 0]})
    assert backtest.top_n_precision(df, "score", 2) == 0.5


def test_weekly_baselines_and_metrics():
    wm = make_weekly_matrix(seed=5, n_players=8, seasons=range(2016, 2019), weeks=6)
    base = backtest.compute_weekly_baselines(wm, (wm["season"] < 2018).to_numpy(), ep=None)
    assert set(base.columns) >= {"last4", "ytd", "prev_season", "xfp_l4", "market_prior"}
    assert base.notna().all().all()
    # last4 = mean of the previous 4 played games of the player (strictly prior)
    pid = wm["player_id"].iloc[0]
    s = wm[wm["player_id"] == pid].sort_values(["season", "week"])
    played = s[s["y_played"] == 1]
    if len(played) >= 6:
        idx = played.index[5]
        expected = played["y_fp"].iloc[1:5].mean()
        assert np.isclose(base.loc[idx, "last4"], expected)
    df = wm[wm["season"] == 2018].copy()
    df["pred"] = df["r_fp_ewm5"]
    df["eligible"] = True
    df["p"] = 0.9
    for c in ["q10", "q25", "q50", "q75", "q90"]:
        df[c] = df["pred"] + {"q10": -5, "q25": -2, "q50": 0, "q75": 2, "q90": 5}[c]
    m = backtest.weekly_metrics(df, "pred", quantile_cols=["q10", "q25", "q50", "q75", "q90"], uncond_col="pred", p_col="p")
    for k in ("mae", "rmse", "spearman_weekly", "top12", "pinball_q50", "cov_10_90", "mae_unconditional", "p_play_auc"):
        assert k in m and np.isfinite(m[k])


def test_run_backtests_synthetic(tmp_path):
    wm = make_weekly_matrix(seed=7, n_players=12, seasons=range(2015, 2020), weeks=8)
    res = backtest.run_weekly_backtest(CFG, matrix=wm, test_seasons=[2018, 2019], min_season=2015, fast=True,
                                       positions=["RB", "K"], write=False, ep=pd.DataFrame(), n_features=15)
    assert set(res["pooled"]) >= {"RB", "K", "ALL"} and "model" in res["pooled"]["RB"] and "last4" in res["pooled"]["RB"]
    assert set(res["by_season"]) == {"2018", "2019"}
    md = backtest.render_weekly_report(res)
    assert "## RB" in md and "market_prior" in md
    sm = make_season_matrix(seed=8, n_players=25, seasons=range(2012, 2020))
    rs = backtest.run_season_backtest(CFG, sm=sm, test_seasons=[2018, 2019], min_season=2012, write=False, fast=True)
    assert abs(sum(rs["blend_weights"].values()) - 1) < 1e-6
    assert "total_adp_rows" in rs["pooled"]["RB"] and "blend" in rs["pooled"]["RB"]["total_adp_rows"]
    assert "## WR" in backtest.render_season_report(rs)


# ---------------------------------------------------------------------------
# real artefacts (skip when absent)
# ---------------------------------------------------------------------------

def _weekly_matrix_cached() -> bool:
    p = PROCESSED_DIR / f"weekly_matrix_{CFG.scoring_hash()}.parquet"
    return p.exists()


@pytest.mark.skipif(not _weekly_matrix_cached(), reason="cached weekly matrix missing")
def test_real_matrix_position_fit_predict():
    wm = pd.read_parquet(PROCESSED_DIR / f"weekly_matrix_{CFG.scoring_hash()}.parquet")
    wm = wm[(wm["season_type"] == "REG") & (wm["position"] == "K") & (wm["season"] >= 2018)]
    proj = weekly.WeeklyProjector(CFG, n_features=60).fit(wm[wm["season"] < 2025], min_season=2018, holdout_season=2024, positions=["K"], fast=True)
    out = proj.predict(wm[wm["season"] == 2025])
    validate_projection_table(out)
    m = wm[wm["season"] == 2025][["player_id", "season", "week", "y_fp", "y_played"]].merge(out, on=["player_id", "season", "week"])
    p = m[m["y_played"] == 1]
    assert np.abs(p["mean_if_play"] - p["y_fp"]).mean() < np.abs(p["y_fp"] - p["y_fp"].mean()).mean()


@pytest.mark.skipif(not (weekly.weekly_model_dir(CFG) / "meta.json").exists(), reason="trained weekly models missing")
def test_project_week_with_trained_models():
    table = weekly.project_week(CFG, 2026, 1)
    validate_projection_table(table)
    assert len(table) > 300 and set(table["position"]) == set(POS)
    assert table["p_play"].between(0, 1).all() and (table["sd"] > 0).all()
    assert table["mean"].is_monotonic_decreasing
    top = table.head(15)
    assert top["position"].isin(["QB", "RB", "WR", "TE"]).all()


@pytest.mark.skipif(not (season.season_model_dir(CFG) / "meta.json").exists(), reason="trained season models missing")
def test_project_season_with_trained_models():
    table = season.project_season(CFG, 2026)
    validate_projection_table(table)
    assert (table["week"] == 0).all() and len(table) > 500
    assert set(table["source"]) <= {"model", "blend"} and (table["source"] == "blend").sum() > 300
    assert table["games"].between(0, 17).all()
    assert table.head(20)["position"].isin(["QB", "RB", "WR", "TE"]).all()
