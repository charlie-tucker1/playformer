import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.engine.trades import (
    PROPOSAL_COLS, TradeEvaluation, TradeSettings, evaluate_trade, find_trade_targets, market_context,
    market_value_map, trade_report,
)
from ff.engine.waivers import ValueContext, active_roster, free_agent_ids
from tests.ff.fixtures.waiver_league import fill_rosters, league_with_free_agents


@pytest.fixture(scope="module")
def league():
    return league_with_free_agents(seed=5, current_week=4, n_fa_per_team=2)


@pytest.fixture(scope="module")
def ctx(league):
    snap, proj, proj_ros, boosted, _ = league
    return ValueContext.build(proj_ros, snap.config, weeks=14)


def _by_value(ctx, ids):
    return sorted(ids, key=lambda p: -ctx.value(p))


def _mirror_league(league, odd_pair_mult: float = 0.8):
    """Full rosters, no free agents, and T2's players valued exactly like T1's (position by position),
    except T2's RB1 who is worth ``odd_pair_mult`` × T1's RB1 — the one asymmetric pair used by the tests."""
    snap, proj, proj_ros, boosted, _ = league
    full = fill_rosters(snap, proj_ros)
    full.free_agents = pd.DataFrame({"player_id": []})
    ros = proj_ros.copy().set_index("player_id")
    ros = ros[ros.index.isin(full.rostered_ids())]          # nothing unrostered -> no free-agent effects
    ctx0 = ValueContext.build(ros.reset_index(), full.config, weeks=14)
    t1, t2 = full.roster_of("T1"), full.roster_of("T2")
    for pos in ["QB", "RB", "WR", "TE", "K", "DST"]:
        a = _by_value(ctx0, [p for p in t1 if ctx0.position(p) == pos])
        b = _by_value(ctx0, [p for p in t2 if ctx0.position(p) == pos])
        n = min(len(a), len(b))
        for pa, pb in zip(a[:n], b[:n]):
            for c in ["mean", "fppg", "games", "sd"]:
                ros.loc[pb, c] = ros.loc[pa, c]
        for extra in a[n:] + b[n:]:                        # unmatched players are worthless on both sides
            ros.loc[extra, ["mean", "fppg"]] = 0.0
        if pos == "RB":
            ros.loc[b[0], ["mean", "fppg"]] = ros.loc[a[0], ["mean", "fppg"]] * odd_pair_mult
    return full, ros.reset_index()


# ------------------------------------------------------------------ evaluate_trade

def test_evaluate_trade_symmetric(league):
    full, ros = _mirror_league(league)
    cfg = full.config
    ctx0 = ValueContext.build(ros, cfg, weeks=14)
    t1, t2 = full.roster_of("T1"), full.roster_of("T2")
    rb1 = _by_value(ctx0, [p for p in t1 if ctx0.position(p) == "RB"])
    rb2 = _by_value(ctx0, [p for p in t2 if ctx0.position(p) == "RB"])
    wr1 = _by_value(ctx0, [p for p in t1 if ctx0.position(p) == "WR"])
    wr2 = _by_value(ctx0, [p for p in t2 if ctx0.position(p) == "WR"])
    assert ctx0.value(rb2[0]) == pytest.approx(0.8 * ctx0.value(rb1[0]))
    # my RB1 for their (weaker) RB1: after the swap each roster is the mirror image of the other's before-state
    ev = evaluate_trade(full, ros, cfg, "T1", "T2", give=[rb1[0]], get=[rb2[0]])
    assert ev.value_delta_me < 0 < ev.value_delta_them
    assert ev.value_delta_me == pytest.approx(-ev.value_delta_them, abs=1e-6)
    assert ev.lineup_delta_me == pytest.approx(-ev.lineup_delta_them, abs=1e-6)
    assert ev.my_fill == [] and ev.their_fill == [] and ev.my_cut == [] and ev.their_cut == []
    assert ev.verdict == "decline" and ev.fairness < 0
    rev = evaluate_trade(full, ros, cfg, "T2", "T1", give=[rb2[0]], get=[rb1[0]])
    assert rev.value_delta_me == pytest.approx(ev.value_delta_them, abs=1e-6) and rev.verdict == "accept"
    assert rev.fairness == pytest.approx(-ev.fairness, abs=1e-9)
    # 2-for-1 without free agents: the receiving side cuts, the giving side's open spot stays empty
    ev2 = evaluate_trade(full, ros, cfg, "T1", "T2", give=[rb1[1], wr1[1]], get=[rb2[0]])
    assert ev2.my_fill == [] and len(ev2.their_cut) == 1
    # identical-value swap (mirrored WR1s) is a wash
    ev3 = evaluate_trade(full, ros, cfg, "T1", "T2", give=[wr1[0]], get=[wr2[0]])
    assert ev3.value_delta_me == pytest.approx(0.0, abs=1e-6) and ev3.verdict == "counter"
    assert ev3.fairness == pytest.approx(0.0, abs=1e-9)


def test_evaluate_trade_verdicts_and_validation(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    mine = _by_value(ctx, snap.roster_of("T1"))
    theirs = _by_value(ctx, snap.roster_of("T2"))
    best_mine, worst_mine = mine[0], mine[-1]
    best_theirs, worst_theirs = theirs[0], theirs[-1]
    steal = evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[worst_mine], get=[best_theirs])
    assert steal.verdict == "accept" and steal.value_delta_me > 0 and steal.fairness > 0
    assert steal.value_delta_them < 0
    dump = evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[best_mine], get=[worst_theirs])
    assert dump.verdict == "decline" and dump.value_delta_me < 0 and dump.fairness < 0
    assert isinstance(dump, TradeEvaluation) and any("verdict" in e for e in dump.explanation)
    assert set(dump.players["side"]) == {"give", "get"}
    assert "DECLINE" in dump.summary()
    with pytest.raises(ValueError):
        evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[best_theirs], get=[best_mine])   # not mine
    with pytest.raises(ValueError):
        evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[best_mine], get=[best_mine])
    with pytest.raises(ValueError):
        evaluate_trade(snap, proj_ros, cfg, "T1", "T1", give=[best_mine], get=[best_mine])


def test_two_for_one_uses_best_free_agent(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    full = fill_rosters(snap, proj_ros)                     # every roster full, a few FAs remain
    fa = [p for p in free_agent_ids(full, proj_ros) if ctx.has_projection(p)]
    assert fa
    best_fa = max(fa, key=ctx.vorp_of)
    mine = _by_value(ctx, full.roster_of("T1"))
    theirs = _by_value(ctx, full.roster_of("T2"))
    ev = evaluate_trade(full, proj_ros, cfg, "T1", "T2", give=mine[2:4], get=[theirs[0]])
    assert ev.my_fill == [best_fa]                          # my freed spot is worth the best free agent
    assert len(ev.their_cut) == 1 and ev.their_cut[0] in theirs
    ctx_full = ValueContext.build(proj_ros, cfg, weeks=14)
    starters = set(ctx_full.lineup(theirs)[0])
    assert ev.their_cut[0] not in starters                  # they cut a bench player
    # accounting: my delta equals the roster-value arithmetic done by hand
    before = ctx_full.roster_value(full.roster_of("T1"), 0.30, fill=False)
    after_ids = [p for p in full.roster_of("T1") if p not in mine[2:4]] + [theirs[0], best_fa]
    assert ev.value_delta_me == pytest.approx(ctx_full.roster_value(after_ids, 0.30, fill=False) - before, abs=1e-6)


def test_evaluate_trade_with_simulation(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    # T2 picks up the boosted free agent; then I try to pry him loose for my worst player
    ros = snap.rosters
    snap2 = snap.__class__(config=cfg, season=snap.season, week=snap.week, teams=snap.teams,
                           rosters=pd.concat([ros, pd.DataFrame([{"team_id": "T2", "player_id": boosted, "slot": "BN",
                                                                  "acquired": "waiver"}])], ignore_index=True),
                           schedule=snap.schedule,
                           free_agents=snap.free_agents[snap.free_agents["player_id"] != boosted], my_team_id="T1")
    worst_mine = _by_value(ctx, snap2.roster_of("T1"))[-1]
    ev = evaluate_trade(snap2, proj_ros, cfg, "T1", "T2", give=[worst_mine], get=[boosted], projections_by_week=proj,
                        n_sims=150, rng=np.random.default_rng(2))
    assert 0 <= ev.title_odds_before_me <= 1 and 0 <= ev.title_odds_after_me <= 1
    assert ev.title_odds_after_me > ev.title_odds_before_me
    assert ev.title_odds_after_them <= ev.title_odds_before_them + 0.02
    assert ev.verdict == "accept" and any("title odds" in e for e in ev.explanation)
    assert not np.isnan(ev.playoff_odds_after_me)


def test_counter_suggestion_and_market_view(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    mine = _by_value(ctx, snap.roster_of("T1"))
    theirs = _by_value(ctx, snap.roster_of("T2"))
    market = pd.DataFrame({"player_id": list(ctx.values), "value": [ctx.value(p) * 10 for p in ctx.values]})
    # slightly unfavourable 1-for-1: a counter should ask for an add-on
    give, get = mine[1], theirs[1]
    ev = evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[give], get=[get], market_values=market,
                        settings=TradeSettings(accept_margin=5.0))
    assert not np.isnan(ev.market_delta_me) and not np.isnan(ev.market_delta_them)
    assert ev.verdict in ("counter", "decline")
    if ev.counter:
        assert ev.counter[0] in snap.roster_of("T2") and ev.counter[0] != get
        assert any("counter: ask for" in e for e in ev.explanation)


# ------------------------------------------------------------------ market values

def test_market_value_map_forms():
    df = pd.DataFrame({"player_id": ["a", "b", "c"], "value_1qb": [5000, 1000, np.nan], "value_2qb": [4000, 3000, 10]})
    m = market_value_map(df, LeagueConfig.preset("ppr"))
    assert m == {"a": 5000.0, "b": 1000.0}
    sf = LeagueConfig.preset("ppr")
    sf.roster.slots["SUPER_FLEX"] = 1
    assert market_value_map(df, sf)["c"] == 10.0                              # superflex prefers value_2qb
    ranks = market_value_map(pd.DataFrame({"player_id": ["a", "b"], "ecr": [1, 50]}))
    assert ranks["a"] == pytest.approx(10000) and ranks["a"] > ranks["b"] > 0
    assert market_value_map({"x": 3, "y": None}) == {"x": 3.0}
    assert market_value_map(None) == {}
    with pytest.raises(ValueError):
        market_value_map(pd.DataFrame({"player_id": ["a"], "foo": [1]}))


def test_market_context_fallback_prices(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    ids = list(ctx.values)[:20]
    market = {p: ctx.value(p) * 20 for p in ids}
    mctx = market_context(ctx, market, snap.config)
    assert all(mctx.value(p) == pytest.approx(market[p]) for p in ids)
    other = [p for p in ctx.values if p not in market][0]
    assert mctx.value(other) > 0 and mctx.position(other) == ctx.position(other)
    assert set(mctx.replacement) == {"QB", "RB", "WR", "TE", "K", "DST"}


# ------------------------------------------------------------------ find_trade_targets

def test_find_trade_targets_only_my_players(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    mine = set(snap.roster_of("T1"))
    props = find_trade_targets(snap, proj_ros, cfg, "T1", max_results=8)
    assert list(props.columns) == PROPOSAL_COLS
    assert 0 < len(props) <= 8
    for r in props.itertuples(index=False):
        assert set(r.give_ids) <= mine
        assert set(r.get_ids) <= set(snap.roster_of(r.other_team_id)) and r.other_team_id != "T1"
        assert r.my_delta > 0 and r.their_market_delta >= -1e-6 - 0.05 * 1e4
        assert r.package in ("1x1", "2x1", "1x2")
        assert (len(r.give_ids), len(r.get_ids)) == {"1x1": (1, 1), "2x1": (2, 1), "1x2": (1, 2)}[r.package]
        assert " for " in r.rationale
    assert props["my_delta_title"].isna().all()
    assert props.groupby("other_team_id").size().max() <= 3
    # the per-team cap and the result cap are honoured
    few = find_trade_targets(snap, proj_ros, cfg, "T1", max_results=2, settings=TradeSettings(max_per_team=1))
    assert len(few) <= 2 and few["other_team_id"].is_unique


def test_find_trade_targets_market_and_simulation(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    rng = np.random.default_rng(0)
    market = pd.DataFrame({"player_id": list(ctx.values),
                           "value": [ctx.value(p) * float(np.exp(rng.normal(0, 0.4))) * 10 for p in ctx.values]})
    mctx = market_context(ctx, market_value_map(market), cfg)
    tol = 0.05 * np.mean([mctx.top_avg[p] - mctx.replacement[p] for p in ["QB", "RB", "WR", "TE"]])
    props = find_trade_targets(snap, proj_ros, cfg, "T1", market_values=market, max_results=6, projections_by_week=proj,
                               n_sims=100, rng=np.random.default_rng(1), settings=TradeSettings(sim_top=2))
    assert len(props) > 0
    assert (props["their_market_delta"] >= -tol - 1e-6).all()
    assert (props["my_delta"] > 0).all()
    assert props["my_delta_title"].notna().sum() == min(2, len(props))
    assert props["my_delta_title"].notna().head(min(2, len(props))).all()   # simulated rows are ranked first
    assert "market view" in props.iloc[0]["rationale"]
    only = find_trade_targets(snap, proj_ros, cfg, "T1", other_team_ids=["T3"], max_results=5)
    assert (only["other_team_id"] == "T3").all()


def test_trade_report_markdown(league, ctx):
    snap, proj, proj_ros, boosted, _ = league
    cfg = snap.config
    mine = _by_value(ctx, snap.roster_of("T1"))
    theirs = _by_value(ctx, snap.roster_of("T2"))
    ev = evaluate_trade(snap, proj_ros, cfg, "T1", "T2", give=[mine[-1]], get=[theirs[0]])
    props = find_trade_targets(snap, proj_ros, cfg, "T1", max_results=3)
    md = trade_report(ev, props, snap)
    assert md.startswith("# Trade report — week 4")
    assert "## Evaluation: ACCEPT" in md and "## Trade targets" in md
    assert "| roster value (VORP) |" in md and props.iloc[0]["get_names"] in md
    assert "No proposal" in trade_report(proposals=pd.DataFrame(columns=PROPOSAL_COLS))
