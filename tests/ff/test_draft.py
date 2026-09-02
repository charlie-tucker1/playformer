import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.engine.draft import (AssistantSettings, AuctionAssistant, DraftAssistant, DraftBoard, DraftState,
                             RosterValuer, interactive_draft, simulate_draft)


@pytest.fixture
def board(season_proj, ppr_cfg, synthetic_adp):
    return DraftBoard.build(season_proj, ppr_cfg, adp=synthetic_adp, bye_weeks={"KC": 6, "BUF": 7})


def test_snake_and_linear_orders():
    s = DraftState(n_teams=12, my_slot=6, rounds=3)
    order = s.pick_order()
    assert order[:12] == list(range(1, 13)) and order[12:24] == list(range(12, 0, -1)) and order[24:36] == list(range(1, 13))
    assert s.my_pick_numbers() == [6, 19, 30]
    assert s.team_on_clock(1) == 1 and s.team_on_clock(13) == 12
    lin = DraftState(n_teams=4, my_slot=2, rounds=2, draft_type="linear")
    assert lin.pick_order() == [1, 2, 3, 4, 1, 2, 3, 4]
    trr = DraftState(n_teams=4, my_slot=1, rounds=4, third_round_reversal=True)
    assert trr.pick_order() == [1, 2, 3, 4, 4, 3, 2, 1, 4, 3, 2, 1, 1, 2, 3, 4]


def test_state_picks_and_future():
    s = DraftState(n_teams=12, my_slot=6, rounds=15)
    for i in range(5):
        s.add_pick(f"P{i}")
    assert s.next_pick_no() == 6 and s.is_my_pick()
    assert s.my_next_pick() == 6 and s.my_future_picks()[:2] == [19, 30]
    s.add_pick("MINE")
    assert s.roster() == ["MINE"] and s.roster(1) == ["P0"]
    assert s.undo() == (6, 6, "MINE") and s.roster() == []
    with pytest.raises(ValueError):
        s.add_pick("P0")
    s.keepers[6] = ["KEEP"]
    assert "KEEP" in s.drafted_ids() and s.roster() == ["KEEP"]


def test_board_build(board, ppr_cfg):
    t = board.table
    assert t["player_id"].is_unique
    assert {"vorp", "tier", "auction_value", "market_pick", "market_sd", "market_rank"} <= set(t.columns)
    assert t["market_pick"].notna().all() and (t["market_sd"] > 0).all()
    assert board.replacement["RB"] > 0
    assert len(board.find("rb 3")) >= 1 and board.find("rb 3")["player_id"].iloc[0] == "RB3"
    assert board.find("zzz nobody").empty
    md = board.to_markdown(10)
    assert md.count("\n|") >= 12
    assert set(board.to_frame(5).columns) >= {"overall_rank", "name", "vorp", "adp", "value_vs_adp"}


def test_roster_valuer_fills_slots_at_replacement(ppr_cfg):
    repl = {"QB": 200.0, "RB": 100.0, "WR": 100.0, "TE": 80.0, "K": 110.0, "DST": 100.0}
    rv = RosterValuer(ppr_cfg, bench_weight=0.0, bye_penalty=0.0, replacement=repl)
    empty = rv.value([])
    assert empty == pytest.approx(200 + 200 + 200 + 80 + 100 + 110 + 100)     # 9 starter slots at replacement
    one_rb = rv.value([("RB", 300.0, 200.0, "KC", 6)])
    assert one_rb == pytest.approx(empty + 200)                                 # gain = 300 - replacement 100
    # flex takes the best eligible above replacement
    pts, starters = rv.lineup([("RB", 300, 0, "KC", 6), ("RB", 250, 0, "KC", 6), ("RB", 150, 0, "KC", 6),
                               ("WR", 120, 0, "KC", 6), ("WR", 110, 0, "KC", 6), ("TE", 90, 0, "KC", 6)])
    assert len(starters) == 6
    assert pts == pytest.approx(300 + 250 + 150 + 120 + 110 + 90 + 200 + 110 + 100)


def test_recommend_round_one_and_late(board, ppr_cfg):
    a = DraftAssistant(board, ppr_cfg, AssistantSettings(n_sims=40, n_candidates=8))
    s = DraftState.from_config(ppr_cfg, my_slot=1)
    rec = a.recommend(s, n=5)
    assert not rec.empty and rec.iloc[0]["position"] in {"RB", "WR"}
    assert rec["p_available_next"].between(0, 1).all()
    assert "K" not in set(rec["position"]) and "DST" not in set(rec["position"])
    # late rounds: K/DST become eligible, and forced fill kicks in
    while s.current_round() < 14:
        s.add_pick(board.available(s.drafted_ids()).nsmallest(1, "market_pick")["player_id"].iloc[0])
    rec = a.recommend(s, n=8)
    assert {"K", "DST"} & set(rec["position"])


def test_recommend_respects_position_caps(board, ppr_cfg):
    a = DraftAssistant(board, ppr_cfg, AssistantSettings(n_sims=20))
    s = DraftState.from_config(ppr_cfg, my_slot=1)
    s.keepers[1] = ["QB0", "QB1"]     # already at the QB cap for a 1-QB league
    rec = a.recommend(s, n=10)
    assert "QB" not in set(rec["position"])


def test_simulate_draft_completes(board, ppr_cfg):
    df = simulate_draft(board, ppr_cfg, "assistant", n_sims=1, assistant_sims=10,
                        settings=AssistantSettings(n_sims=10, n_candidates=6, m_next=20, m_next2=10))
    assert len(df) == 1
    roster = df.iloc[0]["player_ids"]
    assert len(roster) == ppr_cfg.draft.rounds and len(set(roster)) == len(roster)
    positions = board.table.set_index("player_id").loc[roster, "position"]
    assert (positions == "K").sum() == 1 and (positions == "DST").sum() == 1 and (positions == "QB").sum() <= 2
    assert len(df.iloc[0]["starters"]) == ppr_cfg.roster.n_starters()


def test_auction_assistant(board, ppr_cfg):
    au = AuctionAssistant(board, ppr_cfg)
    s = DraftState.from_config(ppr_cfg)
    assert abs(au.inflation(s) - 1.0) < 0.05
    s.add_pick("RB0", 1, price=90)
    assert au.inflation(s) < 1.0
    p = au.prices(s)
    assert "RB0" not in set(p["player_id"]) and (p["adjusted_value"] >= 1).all()
    assert au.max_bid("RB1", s, my_budget_left=30, my_spots_left=10) <= 21


def test_interactive_loop_scripted(board, ppr_cfg):
    cmds = iter(["status", "board rb 3", "rb 0", "wr 0", "undo", "wr 1", "me te 0", "roster", "quit"])
    out = []
    state = interactive_draft(board, ppr_cfg, DraftState.from_config(ppr_cfg, my_slot=3),
                              AssistantSettings(n_sims=5, n_candidates=4), input_fn=lambda _: next(cmds), print_fn=out.append)
    assert [p[2] for p in state.picks] == ["RB0", "WR1", "TE0"]
    assert state.roster(3) == ["TE0"]
    assert any("recommendations" in str(o) for o in out)
