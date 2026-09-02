import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.engine.lineup import optimize_lineup
from ff.engine.values import replacement_levels as values_replacement_levels
from ff.engine.waivers import (
    FA_COLS, MOVE_COLS, ValueContext, WaiverSettings, _fallback_replacement_levels, active_roster, faab_bid,
    faab_bid_range, free_agent_ids, market_heat_map, rank_free_agents, recommend_moves, ros_from_weekly,
    streaming_targets, waiver_report, weeks_left,
)
from tests.ff.fixtures.waiver_league import fill_rosters, league_with_free_agents


@pytest.fixture(scope="module")
def league():
    return league_with_free_agents(seed=3, current_week=3)


@pytest.fixture(scope="module")
def ranked(league):
    snap, proj, proj_ros, boosted, _ = league
    return rank_free_agents(snap, proj[snap.week], proj_ros, snap.config, trending={boosted: 5000, "00-0000012": 100})


# ------------------------------------------------------------------ helpers / ROS table

def test_ros_from_weekly_aggregates(league):
    snap, proj, proj_ros, boosted, _ = league
    pid = proj_ros["player_id"].iloc[0]
    total = sum(float(t.loc[t["player_id"] == pid, "mean"].sum()) for w, t in proj.items() if w >= snap.week)
    games = sum(float(t.loc[t["player_id"] == pid, "p_play"].sum()) for w, t in proj.items() if w >= snap.week)
    row = proj_ros[proj_ros["player_id"] == pid].iloc[0]
    assert row["mean"] == pytest.approx(total) and row["games"] == pytest.approx(games)
    assert row["fppg"] == pytest.approx(total / games) and row["week"] == 0
    assert (proj_ros[["q10", "q25", "q50", "q75", "q90"]].diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()
    assert weeks_left(snap, snap.config) == 17 - snap.week + 1


def test_free_agents_and_active_roster(league):
    snap, proj, proj_ros, boosted, _ = league
    fa = free_agent_ids(snap, proj_ros)
    assert boosted in fa and not (set(fa) & snap.rostered_ids())
    active, ir = active_roster(snap, "T1")
    assert len(active) == 12 and ir == []
    # without an explicit FA list every unrostered projected player is a free agent
    snap2 = fill_rosters(snap, proj_ros)
    snap2.free_agents = pd.DataFrame({"player_id": []})
    assert set(free_agent_ids(snap2, proj_ros)) == set(proj_ros["player_id"]) - snap2.rostered_ids()


def test_fallback_replacement_matches_values_module(season_proj, ppr_cfg):
    fb = _fallback_replacement_levels(season_proj, ppr_cfg)
    ref = values_replacement_levels(season_proj, ppr_cfg)
    for p in ["QB", "RB", "WR", "TE", "K", "DST"]:
        assert fb[p] == pytest.approx(ref[p])


def test_market_heat_map():
    adds, heat = market_heat_map(pd.DataFrame({"player_id": ["a", "b", "c"], "count": [1000, 100, 0]}))
    assert heat["a"] == 1.0 and 0 < heat["b"] < 1 and "c" not in heat and adds["a"] == 1000
    adds2, heat2 = market_heat_map({"x": 10})
    assert heat2 == {"x": 1.0}
    assert market_heat_map(None) == ({}, {})


# ------------------------------------------------------------------ ranking

def test_rank_free_agents_upgrade_first(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    assert list(ranked.columns) == FA_COLS
    assert ranked.iloc[0]["player_id"] == boosted
    assert bool(ranked.iloc[0]["starts_for_me"]) and ranked.iloc[0]["market_heat"] == 1.0
    assert ranked.iloc[0]["trending_adds"] == 5000 and ranked.iloc[0]["tier"] == 1
    assert ranked["score"].is_monotonic_decreasing
    assert ranked["tier"].is_monotonic_increasing
    assert (ranked["week_gain"] >= 0).all()
    assert set(ranked["player_id"]) == set(free_agent_ids(snap, proj_ros))
    vom = ranked["ros_mean"] - ranked["my_replacement"]
    ok = ranked["my_replacement"].notna()
    assert np.allclose(vom[ok], ranked.loc[ok, "value_over_mine"])
    assert ((ranked["need_score"] >= 0) & (ranked["need_score"] <= 1)).all()
    assert ranked["trending_adds"].sum() == 5100


def test_week_gain_matches_lineup_optimizer(league, ranked):
    """The probe-based gain equals the exact optimizer with and without the free agent."""
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    week = proj[snap.week]
    mine = week[week["player_id"].isin(snap.roster_of("T1"))]
    base = optimize_lineup(mine, cfg).expected_points
    for pid in list(ranked["player_id"].head(6)) + list(ranked["player_id"].tail(3)):
        fa_row = week[week["player_id"] == pid]
        gain = optimize_lineup(pd.concat([mine, fa_row]), cfg).expected_points - base if len(fa_row) else 0.0
        assert ranked.set_index("player_id").loc[pid, "week_gain"] == pytest.approx(gain, abs=1e-6)


def test_ros_gain_matches_lineup_on_ros_values(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    ctx = ValueContext.build(proj_ros, snap.config, weeks=15)
    mine = snap.roster_of("T1")
    base = ctx.lineup(mine)[1]
    for pid in ranked["player_id"].head(8):
        gain = ctx.lineup(mine + [pid])[1] - base
        vom = ranked.set_index("player_id").loc[pid, "value_over_mine"]
        assert max(vom, 0.0) == pytest.approx(gain, abs=1e-6)


def test_positional_needs(league):
    snap, proj, proj_ros, boosted, _ = league
    ctx = ValueContext.build(proj_ros, snap.config, weeks=15)
    needs = ctx.positional_needs(snap.roster_of("T1"))
    assert set(needs) == {"QB", "RB", "WR", "TE", "K", "DST"}
    assert all(0 <= v <= 1 for v in needs.values())
    # my roster lost its K and DST to free agency -> maximal need there
    assert needs["K"] == 1.0 and needs["DST"] == 1.0
    assert ctx.positional_needs([])["RB"] == 1.0


# ------------------------------------------------------------------ moves

def test_recommend_moves_upgrade_first_and_safe_drops(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    moves = recommend_moves(snap, proj[snap.week], proj_ros, cfg, max_moves=4, ranked=ranked)
    assert list(moves.columns) == MOVE_COLS
    assert len(moves) <= 4 and list(moves["priority"]) == list(range(1, len(moves) + 1))
    assert moves.iloc[0]["add_id"] == boosted and moves.iloc[0]["delta_ros_value"] > 0
    assert moves.iloc[0]["delta_week_points"] > 0
    assert moves["delta_title_odds"].isna().all()
    assert (moves["faab_bid"] >= 1).all() and (moves["faab_bid"] <= 100).all()
    assert (moves["faab_low"] <= moves["faab_bid"]).all() and (moves["faab_bid"] <= moves["faab_high"]).all()
    assert moves["add_id"].is_unique and sorted(moves["sequence"]) == list(range(1, len(moves) + 1))
    drops = [d for d in moves["drop_id"] if d is not None]
    assert len(drops) == len(set(drops))
    # my roster has 3 open spots -> the first three moves need no drop
    assert moves["drop_id"].head(3).isna().all() or all(d is None for d in moves["drop_id"].head(3))
    assert all(isinstance(r, str) and "Add " in r for r in moves["rationale"])


def test_recommend_moves_full_roster_never_drops_best(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    full = fill_rosters(snap, proj_ros)
    assert len(full.roster_of("T1")) == cfg.roster.roster_size()
    ctx = ValueContext.build(proj_ros, cfg, weeks=15)
    mine = full.roster_of("T1")
    best = max(mine, key=ctx.value)
    starters = set(ctx.lineup(mine)[0])
    moves = recommend_moves(full, proj[snap.week], proj_ros, cfg, max_moves=5)
    assert len(moves) >= 1
    assert all(isinstance(d, str) for d in moves["drop_id"])            # roster limit respected
    assert best not in set(moves["drop_id"])
    for r in moves.itertuples(index=False):
        assert r.drop_id in mine and r.add_id not in mine
        if r.drop_id in starters:                                       # a starter only goes for a better player
            assert ctx.value(r.add_id) > ctx.value(r.drop_id)
        assert r.delta_ros_value > 0 or r.delta_week_points > 0
    # sequential semantics: the sum of the marginal deltas equals the delta of executing every move together
    roster = list(mine)
    v0 = ctx.roster_value(roster, 0.35, fill=False)
    order = moves.sort_values("sequence")
    roster_after = [p for p in roster if p not in set(order["drop_id"])] + list(order["add_id"])
    assert ctx.roster_value(roster_after, 0.35, fill=False) - v0 == pytest.approx(order["delta_ros_value"].sum(), abs=1e-6)


def test_recommend_moves_with_simulation_ranks_by_title_odds(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    moves = recommend_moves(snap, None, proj_ros, snap.config, projections_by_week=proj, max_moves=3,
                            n_sims=200, rng=np.random.default_rng(1), ranked=ranked)
    assert len(moves) >= 2 and (moves["delta_week_points"] > 0).any()        # week table taken from the weekly dict
    assert moves["delta_title_odds"].notna().all()
    assert moves.iloc[0]["add_id"] == boosted and moves.iloc[0]["delta_title_odds"] > 0
    assert moves["delta_title_odds"].is_monotonic_decreasing
    assert "title odds" in moves.iloc[0]["rationale"]


def test_recommend_moves_non_faab_league(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    cfg = LeagueConfig.preset("ppr", waiver_type="rolling")
    moves = recommend_moves(snap, proj[snap.week], proj_ros, cfg, max_moves=2, ranked=ranked)
    assert (moves["faab_bid"] == 0).all() and "waiver claim" in moves.iloc[0]["rationale"]


def test_recommend_moves_no_free_agents(league):
    snap, proj, proj_ros, boosted, _ = league
    full = fill_rosters(snap, proj_ros)
    full.free_agents = pd.DataFrame({"player_id": []})
    proj_only_rostered = proj_ros[proj_ros["player_id"].isin(full.rostered_ids())]
    week = proj[snap.week]
    moves = recommend_moves(full, week[week["player_id"].isin(full.rostered_ids())], proj_only_rostered, snap.config)
    assert moves.empty and list(moves.columns) == MOVE_COLS


# ------------------------------------------------------------------ FAAB

def test_faab_bid_monotone_and_bounded():
    cfg = LeagueConfig.preset("ppr")
    bids = [faab_bid(v, 0.3, 100, 12, cfg) for v in [0, 5, 20, 60, 120, 300, 1000]]
    assert bids == sorted(bids) and bids[0] == 1 and bids[-1] <= 100
    heats = [faab_bid(60, h, 100, 12, cfg) for h in [0.0, 0.25, 0.5, 0.75, 1.0]]
    assert heats == sorted(heats) and heats[-1] > heats[0]
    assert faab_bid(1e9, 1.0, 37, 12, cfg) <= 37                        # never above the budget
    assert faab_bid(1e9, 1.0, 37, 2, cfg) == 37                         # league-winner, late season: all in
    assert faab_bid(60, 0.5, 0, 12, cfg) == 0                           # nothing left
    assert faab_bid(0.01, 0.0, 100, 12, cfg) == 1                       # minimum bid
    late = faab_bid(60, 0.5, 100, 3, cfg)
    early = faab_bid(60, 0.5, 100, 15, cfg)
    assert late > early                                                 # money is worthless after the season
    capped = faab_bid(1e9, 1.0, 100, 12, cfg, competition={"rival_budget": 20})
    assert capped == 21
    assert faab_bid(60, 0.5, 100, 12, cfg, competition={"n_bidders": 5}) >= faab_bid(60, 0.5, 100, 12, cfg, competition={"n_bidders": 1})
    assert faab_bid(60, 0.5, 100, 12, cfg, competition={"alternatives": 3}) <= faab_bid(60, 0.5, 100, 12, cfg)
    lo, hi = faab_bid_range(60, 0.5, 100, 12, cfg)
    mid = faab_bid(60, 0.5, 100, 12, cfg)
    assert 1 <= lo <= mid <= hi <= 100
    # scoring-aware reference: the same gain is a smaller share of a starter in PPR than in standard
    std = LeagueConfig.preset("standard")
    assert faab_bid(60, 0.5, 100, 12, std) >= faab_bid(60, 0.5, 100, 12, cfg)


# ------------------------------------------------------------------ streaming

def test_streaming_targets_plan_covers_horizon(league):
    snap, proj, proj_ros, boosted, _ = league
    for pos in ["DST", "K", "QB", "TE"]:
        st = streaming_targets(snap, proj, snap.config, position=pos, weeks_ahead=3)
        weeks = st.attrs["weeks"]
        assert weeks == [snap.week, snap.week + 1, snap.week + 2]
        assert len(st) > 0 and (st["position"] == pos).all()
        assert st["score"].is_monotonic_decreasing
        for plan in st["plan"]:
            assert all(f"wk{w} " in plan for w in weeks)
        for w in weeks:
            assert f"wk{w}_mean" in st.columns and f"wk{w}_opp" in st.columns
        assert st.attrs["plan"] == st.iloc[0]["plan"]
        assert np.allclose(st["score"], st["this_week"] + 0.5 * st["next_avg"])
        assert np.allclose(st["horizon_total"], st[[f"wk{w}_mean" for w in weeks]].sum(axis=1))
    st = streaming_targets(snap, proj, snap.config, position="DST", weeks_ahead=3)
    fa = set(free_agent_ids(snap, proj_ros))
    assert set(st.loc[~st["owned"], "player_id"]) <= fa
    only_fa = streaming_targets(snap, proj, snap.config, position="QB", include_mine=False)
    assert not only_fa["owned"].any() and set(only_fa["player_id"]) <= fa
    # long horizon is clipped to the available weeks; the top plan switches only for a clear gain
    long = streaming_targets(snap, proj, snap.config, position="K", weeks_ahead=30)
    assert long.attrs["weeks"][-1] == 17
    assert streaming_targets(snap, {}, snap.config, position="DST").empty


# ------------------------------------------------------------------ report

def test_waiver_report_markdown(league, ranked):
    snap, proj, proj_ros, boosted, _ = league
    md = waiver_report(snap, snap.config, ranked=ranked, proj_week=proj[snap.week], proj_ros=proj_ros,
                       projections_by_week=None, max_moves=3, stream_positions=("DST",))
    assert md.startswith("# Waiver report — week 3")
    assert "## Recommended moves" in md and "## Top free agents" in md
    assert ranked.iloc[0]["name"] in md
    md2 = waiver_report(snap, streams={"DST": streaming_targets(snap, proj, snap.config, "DST")},
                        ranked=ranked, moves=pd.DataFrame(columns=MOVE_COLS))
    assert "## Streaming: DST" in md2 and "Plan:" in md2 and "No move improves" in md2


def test_settings_change_scores(league):
    snap, proj, proj_ros, boosted, _ = league
    a = rank_free_agents(snap, proj[snap.week], proj_ros, snap.config, settings=WaiverSettings(week_weight=0.0))
    b = rank_free_agents(snap, proj[snap.week], proj_ros, snap.config, settings=WaiverSettings(week_weight=10.0))
    assert a.iloc[0]["player_id"] == boosted and b.iloc[0]["player_id"] == boosted
    assert b["score"].sum() > a["score"].sum()
