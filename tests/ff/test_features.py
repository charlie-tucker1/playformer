"""Tests for the feature store (ff.features.*). Offline only: FF_OFFLINE=1 is set at import.

Synthetic tests always run; tests on the cached raw feeds (data/ff/raw) skip when the files are
missing. Cached feature artefacts are written to a temporary processed directory so the real
``data/ff/processed`` is never touched by the test-suite.
"""

from __future__ import annotations

import os

os.environ["FF_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ff.config import LeagueConfig  # noqa: E402
from ff.features import availability, build, market_features, pbp_usage, player_week, rolling, team_context  # noqa: E402
from ff.paths import RAW_DIR  # noqa: E402

CFG = LeagueConfig.preset("ppr")


def _raw(name: str) -> bool:
    p = RAW_DIR / name
    return p.exists() and p.stat().st_size > 0


def _need(*names: str) -> None:
    missing = [n for n in names if not _raw(n)]
    if missing:
        pytest.skip(f"cached raw files missing: {missing}")


# ---------------------------------------------------------------------------
# rolling engine (synthetic)
# ---------------------------------------------------------------------------

def _synthetic_games(seed: int = 0, n_players: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_players):
        for s in range(2019, 2024):
            weeks = sorted(rng.choice(range(1, 19), size=int(rng.integers(3, 17)), replace=False))
            for w in weeks:
                rows.append({"player_id": f"p{p}", "season": s, "week": int(w), "season_type": "REG",
                             "x": float(rng.normal()) if rng.random() > 0.1 else np.nan,
                             "y": float(rng.integers(0, 10)), "den": float(rng.integers(20, 40)),
                             "y_played": float(rng.random() > 0.2)})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def test_rolling_matches_pandas_reference():
    df = _synthetic_games()
    out = rolling.add_rolling_features(df, ["x"], windows=(1, 3), ewm_halflives=(2,), sd_windows=(5,))
    d = df.sort_values(["player_id", "season", "week"])
    g = d.groupby("player_id")["x"]
    ref = {
        "r_x_l1": g.transform(lambda s: s.shift(1)),
        "r_x_l3": g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()),
        "r_x_car": g.transform(lambda s: s.shift(1).expanding().mean()),
        "r_x_sd5": g.transform(lambda s: s.shift(1).rolling(5, min_periods=2).std()),
        "r_x_ytd": d.groupby(["player_id", "season"])["x"].transform(lambda s: s.shift(1).expanding().mean()),
    }
    for name, r in ref.items():
        got = out.loc[d.index, name]
        assert np.allclose(got.fillna(-99), r.fillna(-99)), name
    eng = rolling.RollingEngine(df)
    e = eng.unsort(eng.ewm(eng.sorted_values("x"), 2.0, season_gap_games=0.0)[:, 0])
    r_ewm = g.transform(lambda s: s.shift(1).ewm(halflife=2, ignore_na=False).mean())
    assert np.allclose(pd.Series(e, index=df.index).loc[d.index].fillna(-99), r_ewm.fillna(-99))
    # prior game counts
    assert (out.loc[d.index, "r_games_car"].to_numpy() == d.groupby("player_id").cumcount().to_numpy()).all()


def test_rolling_share_and_prior_season():
    df = _synthetic_games()
    sh = rolling.add_rolling_share_features(df, [("y", "den", "yshare")], windows=(3,))
    d = df.sort_values(["player_id", "season", "week"])
    ref = d.groupby("player_id").apply(
        lambda s: s["y"].shift(1).rolling(3, min_periods=1).sum() / s["den"].shift(1).rolling(3, min_periods=1).sum()
    ).reset_index(level=0, drop=True)
    assert np.allclose(sh.loc[d.index, "r_yshare_l3"].fillna(-9), ref.loc[d.index].fillna(-9))
    ps = rolling.add_prior_season_features(df, {"x": "mean", "y": "sum"})
    row = ps[(ps.player_id == "p1") & (ps.season == 2021)].iloc[0]
    prev = df[(df.player_id == "p1") & (df.season == 2020) & (df.y_played == 1)]
    assert row.r_prev_games == len(prev)
    assert np.isclose(row.r_prev_x, prev.x.mean(), equal_nan=True)
    assert np.isclose(row.r_prev_y, prev.y.sum())
    assert row.r_last_gap == 1.0
    first = ps[(ps.player_id == "p1") & (ps.season == 2019)].iloc[0]
    assert np.isnan(first.r_prev_games) and np.isnan(first.r_last_gap)


def test_rolling_is_leak_free_synthetic():
    df = _synthetic_games()
    cut = (2022, 5)
    sub = df[(df.season < cut[0]) | ((df.season == cut[0]) & (df.week <= cut[1]))]
    full = rolling.add_rolling_features(df, ["x", "y"])
    part = rolling.add_rolling_features(sub, ["x", "y"])
    full = rolling.add_prior_season_features(full, {"x": "mean"})
    part = rolling.add_prior_season_features(part, {"x": "mean"})
    m = (full.season == cut[0]) & (full.week == cut[1])
    a = full[m].set_index("player_id").sort_index()
    b = part[(part.season == cut[0]) & (part.week == cut[1])].set_index("player_id").sort_index()
    fc = [c for c in a.columns if c.startswith("r_")]
    assert a.index.equals(b.index)
    assert np.allclose(a[fc].fillna(-9).to_numpy(), b[fc].fillna(-9).to_numpy())


def test_ewm_season_gap_decays_more():
    df = pd.DataFrame({"player_id": "a", "season": [2020] * 3 + [2021] * 2, "week": [1, 2, 3, 1, 2],
                       "x": [10.0, 10.0, 10.0, 0.0, 0.0]})
    eng = rolling.RollingEngine(df)
    no_gap = eng.unsort(eng.ewm(eng.sorted_values("x"), 2.0, season_gap_games=0.0)[:, 0])
    gap = eng.unsort(eng.ewm(eng.sorted_values("x"), 2.0, season_gap_games=4.0)[:, 0])
    # row 4 (2021 wk2): prior = 10,10,10 (old season) and 0 (new season); the gap version weights the 0 more
    assert gap[4] < no_gap[4]
    assert np.isnan(gap[0]) and np.isclose(gap[1], 10.0)


# ---------------------------------------------------------------------------
# play-by-play usage (synthetic + cached)
# ---------------------------------------------------------------------------

def _synthetic_pbp() -> pd.DataFrame:
    base = dict(season=2025, week=1, game_id="2025_01_A_B", posteam="A", defteam="B", home_team="A", away_team="B",
                qtr=1, down=1, ydstogo=10, game_seconds_remaining=3000.0, wp=0.5, xpass=0.5, pass_oe=0.0, epa=0.1,
                success=1, no_huddle=0, shotgun=0, fixed_drive=1, two_point_attempt=0, interception=0, fumble_lost=0,
                first_down=0, touchdown=0, pass_touchdown=0, rush_touchdown=0, complete_pass=0, yards_after_catch=0.0,
                yards_gained=5.0, sack=0, qb_scramble=0)
    plays = [
        dict(play_id=1, play_type="pass", **{**base, "pass": 1, "rush": 0, "pass_attempt": 1, "rush_attempt": 0, "qb_dropback": 1,
                                             "passer_player_id": "QB1", "receiver_player_id": "WR1", "rusher_player_id": None,
                                             "air_yards": 25.0, "yardline_100": 60.0, "complete_pass": 1}),
        dict(play_id=2, play_type="pass", **{**base, "pass": 1, "rush": 0, "pass_attempt": 1, "rush_attempt": 0, "qb_dropback": 1,
                                             "passer_player_id": "QB1", "receiver_player_id": "WR1", "rusher_player_id": None,
                                             "air_yards": 12.0, "yardline_100": 10.0}),  # end-zone + red-zone target
        dict(play_id=3, play_type="no_play", **{**base, "pass": 1, "rush": 0, "pass_attempt": 1, "rush_attempt": 0, "qb_dropback": 0,
                                                "passer_player_id": "QB1", "receiver_player_id": "WR1", "rusher_player_id": None,
                                                "air_yards": 5.0, "yardline_100": 50.0}),  # nullified -> not a target
        dict(play_id=4, play_type="pass", **{**base, "pass": 1, "rush": 0, "pass_attempt": 1, "rush_attempt": 0, "qb_dropback": 0,
                                             "passer_player_id": "QB1", "receiver_player_id": "WR1", "rusher_player_id": None,
                                             "air_yards": 2.0, "yardline_100": 2.0, "two_point_attempt": 1}),  # 2-pt -> not a target
        dict(play_id=5, play_type="run", **{**base, "pass": 0, "rush": 1, "pass_attempt": 0, "rush_attempt": 1, "qb_dropback": 0,
                                            "passer_player_id": None, "receiver_player_id": None, "rusher_player_id": "RB1",
                                            "air_yards": np.nan, "yardline_100": 4.0}),  # goal-line carry
        dict(play_id=6, play_type="run", **{**base, "pass": 1, "rush": 0, "pass_attempt": 0, "rush_attempt": 1, "qb_dropback": 1,
                                            "passer_player_id": None, "receiver_player_id": None, "rusher_player_id": "QB1",
                                            "air_yards": np.nan, "yardline_100": 40.0, "qb_scramble": 1}),  # scramble
        dict(play_id=7, play_type="pass", **{**base, "pass": 1, "rush": 0, "pass_attempt": 0, "rush_attempt": 0, "qb_dropback": 1,
                                             "passer_player_id": "QB1", "receiver_player_id": None, "rusher_player_id": None,
                                             "air_yards": np.nan, "yardline_100": 45.0, "sack": 1}),
    ]
    return pd.DataFrame(plays)


def test_player_game_usage_definitions():
    pu = pbp_usage.player_game_usage(_synthetic_pbp()).set_index("player_id")
    wr = pu.loc["WR1"]
    assert wr.targets_pbp == 2 and wr.rz_targets == 1 and wr.ez_targets == 1 and wr.deep_targets == 1
    assert np.isclose(wr.adot, 18.5) and wr.receptions_pbp == 1
    rb = pu.loc["RB1"]
    assert rb.carries_pbp == 1 and rb.gl_carries == 1 and rb.rz_carries == 1 and rb.i10_carries == 1
    qb = pu.loc["QB1"]
    assert qb.dropbacks == 4 and qb.pass_attempts_pbp == 2 and qb.scrambles == 1 and qb.carries_pbp == 1
    assert qb.sacks_taken_pbp == 1 and qb.rz_dropbacks == 1
    assert list(pu.columns[:4]) == ["season", "week", "game_id", "team"]


def test_team_game_context_rates():
    tc = pbp_usage.team_game_context(_synthetic_pbp()).set_index("team")
    a = tc.loc["A"]
    assert a.plays == 6 and a.dropbacks == 4 and a.rush_att == 1  # the 2-pt try counts as a play
    assert np.isclose(a.pass_rate, 0.8)
    assert a.rz_plays == 3 and a.gl_plays == 2 and a.rz_drives == 1 and a.sacks_taken == 1
    b = tc.loc["B"]
    assert b.def_plays == 6 and b.def_dropbacks_faced == 4 and b.def_sacks == 1


def test_pbp_usage_matches_nflverse_targets_2025():
    _need("play_by_play_2025.parquet", "stats_player_week_2025.parquet")
    from ff.data.nflverse import load_pbp
    pbp = load_pbp([2025], columns=pbp_usage.PBP_USAGE_COLUMNS)
    pu = pbp_usage.player_game_usage(pbp)
    st = pd.read_parquet(RAW_DIR / "stats_player_week_2025.parquet", columns=["player_id", "week", "position", "targets", "carries"])
    m = st[st.position.isin(["WR", "RB", "TE"])].merge(pu, on=["player_id", "week"], how="left")
    assert (m.targets == m.targets_pbp.fillna(0)).mean() > 0.995
    assert (m.carries == m.carries_pbp.fillna(0)).mean() > 0.98


# ---------------------------------------------------------------------------
# availability (synthetic)
# ---------------------------------------------------------------------------

def test_availability_history_features():
    df = pd.DataFrame({
        "player_id": ["a"] * 6, "season": [2024] * 6, "week": [1, 2, 3, 4, 5, 6], "position": "RB",
        "y_played": [1, 1, 0, 0, 1, 1], "offense_pct": [0.8, 0.7, np.nan, np.nan, 0.5, 0.6], "st_snaps": 0.0,
        "stat_row": [1, 1, 0, 0, 1, 1], "inj_report_status": [None, None, "Out", "Questionable", None, None],
        "inj_practice_status": [None, None, "DNP", "Limited", "Full", None], "inj_primary": [None, None, "Hamstring", "Hamstring", None, None],
        "inj_on_report": [0, 0, 1, 1, 0, 0], "roster_status": ["ACT", "ACT", "INA", "ACT", "ACT", "ACT"],
        "depth_rank": [1, 1, 2, 2, 1, 1], "depth_position": "RB", "depth_as_of_days": 2.0,
    })
    out = availability.add_availability_features(df).set_index("week")
    assert out.loc[3, "a_report_status"] == 3 and out.loc[4, "a_report_questionable"] == 1
    assert out.loc[3, "a_practice_dnp"] == 1 and out.loc[3, "a_injury_soft"] == 1
    assert out.loc[3, "a_roster_inactive"] == 1
    assert out.loc[2, "a_prev_snap_pct"] == 0.8 and np.isnan(out.loc[1, "a_prev_snap_pct"])
    assert out.loc[5, "a_games_missed_l4"] == 2 and out.loc[5, "a_played_prev"] == 0
    assert out.loc[5, "a_rows_since_played"] == 3 and out.loc[5, "a_return_from_absence"] == 1
    assert out.loc[3, "a_play_streak"] == 2 and out.loc[5, "a_play_streak"] == 0 and out.loc[6, "a_play_streak"] == 1
    assert out.loc[4, "a_report_prev"] == 3 and out.loc[5, "a_report_streak"] == 2


# ---------------------------------------------------------------------------
# team context (synthetic)
# ---------------------------------------------------------------------------

def test_team_rolling_uses_prior_games_only():
    rows = []
    for w in range(1, 6):
        rows += [{"season": 2024, "week": w, "team": "A", "opponent": "B", "position": "RB", "player_id": "rbA", "fp": 10.0 * w},
                 {"season": 2024, "week": w, "team": "B", "opponent": "A", "position": "RB", "player_id": "rbB", "fp": 5.0}]
    pw = pd.DataFrame(rows)
    tg = pd.DataFrame([{"season": 2024, "week": w, "team": t, "opponent": o, "game_id": f"g{w}", "gameday": pd.Timestamp("2024-09-01") + pd.Timedelta(days=7 * w),
                        "season_type": "REG", "team_points": 20.0, "opp_points": 17.0, "team_won": 1.0, "home": 1, "spread": 3.0, "total_line": 45.0,
                        "implied_total": 24.0, "opp_implied": 21.0}
                       for w in range(1, 6) for t, o in (("A", "B"), ("B", "A"))])
    pw = pw.merge(tg[["season", "week", "team", "home", "spread", "total_line", "implied_total", "opp_implied"]], on=["season", "week", "team"])
    tw = team_context.build_team_week_table(pw, tg, None)
    tw = team_context.add_team_rolling(tw)
    b = tw[tw.team == "B"].set_index("week")
    # B's defense allowed 10, 20, 30 ... RB points; the week-4 window over the last 4 games is mean(10,20,30)
    assert np.isclose(b.loc[4, "tf_fp_allowed_RB_l4"], 20.0)
    assert np.isnan(b.loc[1, "tf_fp_allowed_RB_l4"])
    feats = team_context.attach_team_context(pw, tw)
    r = feats[(feats.player_id == "rbA") & (feats.week == 4)].iloc[0]
    assert np.isclose(r.o_fp_allowed_RB_l4, 20.0) and np.isclose(r.t_fp_RB_l4, 20.0) and r.t_implied_total == 24.0


# ---------------------------------------------------------------------------
# market priors (cached)
# ---------------------------------------------------------------------------

def test_market_priors_are_season_start_only():
    _need("ffc_adp_ppr_2015.json", "ffc_adp_ppr_2026.json")
    pri = market_features.season_market_priors([2015, 2026], CFG)
    assert set(pri.columns) >= {"season", "player_id"} | set(market_features.MARKET_COLS)
    a15 = pri[pri.season == 2015]
    assert len(a15) >= 150 and a15.m_adp.notna().all() and (a15.m_has_espn == 0).all() and (a15.m_has_ecr == 0).all()
    assert a15.m_adp_pos_rank.min() == 1
    a26 = pri[pri.season == 2026]
    assert a26.m_has_adp.sum() >= 150
    if _raw("espn_projections_2026_w0.json"):
        assert a26.m_espn_proj.notna().sum() >= 400
    assert not pri.duplicated(["season", "player_id"]).any()


# ---------------------------------------------------------------------------
# full pipeline on cached feeds
# ---------------------------------------------------------------------------

_HIST = [2022, 2023, 2024, 2025]
_OUT = [2024, 2025]
_RAW_NEEDED = [f"stats_player_week_{s}.parquet" for s in _HIST] + [f"stats_team_week_{s}.parquet" for s in _HIST] + \
    [f"play_by_play_{s}.parquet" for s in _HIST] + [f"roster_weekly_{s}.parquet" for s in _HIST] + \
    ["games.csv", "players.parquet"]


@pytest.fixture(scope="module")
def processed_dir(tmp_path_factory, monkeypatch_module):
    d = tmp_path_factory.mktemp("processed")
    for mod in (player_week, pbp_usage, build):
        monkeypatch_module.setattr(mod, "PROCESSED_DIR", d)
    return d


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def pipeline(processed_dir):
    _need(*_RAW_NEEDED)
    from ff.data.ids import PlayerIdMap
    ids = PlayerIdMap.load()
    pw = player_week.build_player_week(CFG, seasons=_HIST, refresh=True, ids=ids)
    tg = player_week.team_games_table(seasons=_HIST)
    _, tc = pbp_usage.load_pbp_usage(_HIST)
    keep = pw["season"].isin(_OUT)
    wm = build._assemble_weekly(pw, tg, tc, CFG, ids, keep=keep)
    return {"pw": pw, "tg": tg, "tc": tc, "wm": wm, "ids": ids}


def test_player_week_contract(pipeline):
    pw = pipeline["pw"]
    from ff.schemas import PLAYER_WEEK_REQUIRED
    assert not pw.duplicated(["player_id", "season", "week"]).any()
    assert set(PLAYER_WEEK_REQUIRED) <= set(pw.columns)
    assert set(pw.position.unique()) == {"QB", "RB", "WR", "TE", "K", "DST"}
    assert set(pw.season_type.unique()) == {"REG", "POST"}
    assert pw.opponent.notna().all() and pw.game_id.notna().all() and pw.gameday.notna().all()
    dst = pw[pw.position == "DST"]
    assert (dst.y_played == 1).all() and len(dst[dst.season == 2025]) == 32 * 17 + 26
    # roster-only rows exist and are labelled as not played unless they had snaps
    ro = pw[pw.stat_row == 0]
    assert len(ro) > 1000 and ro.y_played.mean() < 0.6
    assert set(ro.roster_status.dropna().unique()) <= {"ACT", "INA"}
    # points allowed comes from the schedule
    hou = pw[(pw.player_id == "DST_HOU") & (pw.season == 2025) & (pw.week == 4)].iloc[0]
    assert hou.points_allowed == 0.0 and hou.fp == 14.0 and hou.opponent == "TEN"
    # PPR points equal nflverse's for a played skill player
    chase = pw[(pw.name == "Ja'Marr Chase") & (pw.season == 2025) & (pw.week == 2)].iloc[0]
    assert np.isclose(chase.fp, chase.fantasy_points_ppr) and chase.targets == 16 and chase.targets_pbp == 16
    assert chase.home == 1 and chase.opponent == "JAX" and np.isclose(chase.implied_total, 26.5)


def test_weekly_matrix_contract_and_spot_checks(pipeline):
    wm = pipeline["wm"]
    assert not wm.duplicated(build.KEY_COLS).any()
    assert set(build.KEY_COLS + build.META_COLS + build.WEEKLY_TARGETS) <= set(wm.columns)
    fc = build.feature_columns(wm)
    assert len(fc) > 800
    fam = {k: sum(c.startswith(k + "_") for c in fc) for k in build.FEATURE_FAMILIES}
    assert all(fam[k] > 0 for k in build.FEATURE_FAMILIES), fam
    assert set(wm.season.unique()) == set(_OUT)
    # Ja'Marr Chase 2025: bye in week 10 -> week 11 r_targets_l3 is the mean of weeks 7-9 (23, 19, 8)
    ch = wm[(wm.name == "Ja'Marr Chase") & (wm.season == 2025)].set_index("week")
    assert 10 not in ch.index
    assert np.isclose(ch.loc[11, "r_targets_l3"], (23 + 19 + 8) / 3, atol=1e-4)
    assert np.isclose(ch.loc[2, "r_targets_l1"], 5.0) and np.isclose(ch.loc[2, "r_fp_ytd"], 4.6, atol=1e-4)
    assert np.isnan(ch.loc[1, "r_fp_ytd"]) and ch.loc[1, "r_games_ytd"] == 0
    assert np.isclose(ch.loc[1, "r_prev_games"], 17) and ch.loc[1, "m_adp"] < 5 and ch.loc[1, "a_depth_rank"] == 1
    assert ch.loc[6, "a_report_questionable"] == 1 and ch.loc[6, "a_report_status"] == 1
    assert np.isclose(ch.loc[1, "t_implied_total"], 26.5) and ch.loc[1, "t_home"] == 0
    assert (ch["y_played"] == 1).all() and np.isclose(ch.loc[2, "y_fp"], 36.5)
    # targets are the true same-week values, never leaked into features
    assert not any(c in ("fp", "targets") for c in fc)
    assert wm[fc].dtypes.map(lambda t: t == np.float32).all()


def test_weekly_matrix_is_leak_free(pipeline):
    """Dropping every row after (2025, 8) must not change any feature of the (2025, 8) rows."""
    pw, tg, tc, ids, wm = pipeline["pw"], pipeline["tg"], pipeline["tc"], pipeline["ids"], pipeline["wm"]
    cut = (2025, 8)
    trunc = pw[(pw.season < cut[0]) | ((pw.season == cut[0]) & (pw.week <= cut[1]))]
    keep = (trunc.season == cut[0]) & (trunc.week == cut[1])
    part = build._assemble_weekly(trunc, tg, tc, CFG, ids, keep=keep)
    full = wm[(wm.season == cut[0]) & (wm.week == cut[1])]
    fc = build.feature_columns(wm)
    a = full.set_index("player_id").sort_index()
    b = part.set_index("player_id").sort_index()
    assert a.index.equals(b.index) and len(a) > 400
    va = a[fc].to_numpy(dtype=float)
    vb = b[fc].to_numpy(dtype=float)
    same = np.isclose(va, vb, equal_nan=True, rtol=1e-5, atol=1e-5)
    bad = [fc[j] for j in np.where(~same.all(axis=0))[0]]
    assert not bad, f"features depend on future rows: {bad[:20]}"


def test_prediction_rows_2026_week1(processed_dir):
    _need("games.csv", "roster_weekly_2026.parquet", "depth_charts_2026.parquet", "ffc_adp_ppr_2026.json",
          *[f"stats_player_week_{s}.parquet" for s in (2023, 2024, 2025)])
    pr = build.build_prediction_rows(CFG, 2026, 1, history_seasons=3)
    assert not any(c.startswith("y_") for c in pr.columns)
    assert not pr.duplicated(build.KEY_COLS).any()
    counts = pr.position.value_counts()
    assert counts[["QB", "RB", "WR", "TE"]].sum() >= 250 and counts["K"] >= 32 and counts["DST"] >= 32
    assert (pr.season == 2026).all() and (pr.week == 1).all()
    assert pr.opponent.notna().all() and pr.gameday.notna().all()
    fc = build.feature_columns(pr)
    assert len(fc) > 800
    games = pd.read_csv(RAW_DIR / "games.csv", low_memory=False)
    g = games[(games.season == 2026) & (games.week == 1)]
    gibbs = pr[pr.name == "Jahmyr Gibbs"].iloc[0]
    row = g[(g.home_team == gibbs.team) | (g.away_team == gibbs.team)].iloc[0]
    home = row.home_team == gibbs.team
    assert gibbs.opponent == (row.away_team if home else row.home_team)
    assert gibbs.home == float(home)
    implied = row.total_line / 2 + (row.spread_line / 2 if home else -row.spread_line / 2)
    assert np.isclose(gibbs.t_implied_total, implied)
    assert gibbs.r_prev_games == 17 and gibbs.a_depth_rank == 1 and gibbs.m_adp < 5
    # a player who changed teams gets the new team's context
    assert pr.t_plays_l8.notna().mean() > 0.95 and pr.o_fp_allowed_RB_blend.notna().mean() > 0.95
    assert pr.r_fp_l5.notna().mean() > 0.5


def test_season_matrix_and_prediction_rows(processed_dir):
    _need("games.csv", "roster_weekly_2026.parquet", "ffc_adp_ppr_2026.json", "ffc_adp_ppr_2024.json",
          *[f"stats_player_week_{s}.parquet" for s in (2021, 2022, 2023, 2024, 2025)])
    sm = build.build_season_matrix(CFG, seasons=[2024, 2025], refresh=True)
    assert not sm.duplicated(["player_id", "season"]).any()
    assert set(build.SEASON_TARGETS) <= set(sm.columns)
    fc = build.feature_columns(sm)
    assert len(fc) > 150 and set(sm.season.unique()) == {2024, 2025}
    gibbs = sm[(sm.name == "Jahmyr Gibbs") & (sm.season == 2025)].iloc[0]
    assert gibbs.r_prev_games == 17 and gibbs.y_games == 17 and gibbs.y_total > 300 and np.isclose(gibbs.y_fppg, gibbs.y_total / 17)
    assert gibbs.r_prev_fppg_pos_rank <= 3 and gibbs.d_years_exp == 2
    # players without a game in the target season have y_games 0 and NaN fppg
    assert (sm.y_games >= 0).all() and sm.loc[sm.y_games == 0, "y_fppg"].isna().all()
    sp = build.build_season_prediction_rows(CFG, 2026)
    assert not any(c.startswith("y_") for c in sp.columns)
    assert (sp.season == 2026).all() and not sp.duplicated(["player_id"]).any()
    counts = sp.position.value_counts()
    assert counts["DST"] == 32 and counts["K"] >= 32 and counts[["QB", "RB", "WR", "TE"]].sum() >= 500
    top = sp.sort_values("m_adp").head(20)
    assert top.r_prev_fppg.notna().mean() > 0.8 and top.m_espn_proj.notna().mean() > 0.8
    assert set(build.feature_columns(sp)) == set(fc)
