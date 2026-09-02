"""Tests for ff.cli / ff.report / ff.projections.

Argument parsing and the ``run_*`` engine cores run on the synthetic league (no models, no network);
the end-to-end command smoke tests skip unless trained models and cached projections exist.
FF_OFFLINE=1 is set at import so nothing touches the network.
"""

from __future__ import annotations

import datetime as _dt
import os

os.environ["FF_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from ff import cli, projections, report  # noqa: E402
from ff.config import LeagueConfig  # noqa: E402
from ff.paths import EXAMPLE_LEAGUE_YAML, RAW_DIR, REPO_ROOT  # noqa: E402
from tests.ff.fixtures.synthetic_league import make_league  # noqa: E402
from tests.ff.fixtures.waiver_league import league_with_free_agents  # noqa: E402

EXAMPLE_ROSTERS = REPO_ROOT / "configs" / "rosters.example.csv"


# ---------------------------------------------------------------------------
# argument parsing / helpers
# ---------------------------------------------------------------------------

def test_parser_has_every_design_command():
    p = cli.build_parser()
    sub = next(a for a in p._actions if isinstance(a, type(p._subparsers._group_actions[0])))
    assert set(cli.COMMANDS) <= set(sub.choices)
    for name in cli.COMMANDS:
        assert name in cli._COMMANDS


def test_common_options_before_or_after_command():
    p = cli.build_parser()
    a = p.parse_args(["--week", "3", "--seed", "4", "project", "--top", "5"])
    assert a.command == "project" and a.week == 3 and a.seed == 4 and a.top == 5
    b = p.parse_args(["project", "--week", "7", "--n-sims", "50", "--out", "x"])
    assert b.week == 7 and b.n_sims == 50 and b.out == "x" and b.seed == 0 and b.league is None
    c = p.parse_args(["trade", "--give", "a", "b", "--get", "c", "--with-team", "T2"])
    assert c.give == ["a", "b"] and c.get == ["c"] and c.with_team == "T2" and not c.find
    d = p.parse_args(["draft", "--sim", "--slot", "6"])
    assert d.sim and not d.live and d.slot == 6
    with pytest.raises(SystemExit):
        p.parse_args(["draft", "--sim", "--live"])
    with pytest.raises(SystemExit):
        p.parse_args(["bogus-command"])


def test_parse_seasons_and_load_league(tmp_path):
    assert cli.parse_seasons("2024-2026", []) == [2024, 2025, 2026]
    assert cli.parse_seasons("2025, 2023", []) == [2023, 2025]
    assert cli.parse_seasons(None, [2026, 2026]) == [2026]
    cfg, used = cli.load_league(EXAMPLE_LEAGUE_YAML)
    assert used == EXAMPLE_LEAGUE_YAML and cfg.teams == 12
    cfg2, used2 = cli.load_league(None)
    assert used2.exists() and cfg2.scoring_preset in ("ppr", "half_ppr", "standard")
    with pytest.raises(FileNotFoundError):
        cli.load_league(tmp_path / "missing.yaml")


def test_main_help_and_missing_manual_csv(tmp_path, capsys):
    assert cli.main([]) == 0
    assert "update-data" in capsys.readouterr().out
    d = LeagueConfig.preset("ppr").to_dict()
    d["platform"] = {"platform": "manual", "rosters_csv": str(tmp_path / "nope.csv")}
    y = tmp_path / "league.yaml"
    y.write_text(yaml.safe_dump(d))
    assert cli.main(["--league", str(y), "sync", "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "rosters CSV" in err and "rosters.example.csv" in err
    assert cli.main(["--league", str(tmp_path / "missing.yaml"), "sync"]) == 2


def test_md_table_and_show(capsys):
    df = pd.DataFrame({"a": [1.2345, np.nan], "b": ["x|y", None], "c": [[1, 2], []]})
    md = cli.md_table(df)
    assert md.startswith("| a | b | c |") and "1.23" in md and "x/y" in md and "1, 2" in md
    assert cli.md_table(pd.DataFrame()) == "_none_"
    cli.show(df, "t", cols=["a", "b"], top=1)
    out = capsys.readouterr().out
    assert "== t ==" in out and "1.23" in out
    cli.show(None, "empty")
    assert "(none)" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# projection service (no models needed)
# ---------------------------------------------------------------------------

def test_projection_paths_and_cache(tmp_path):
    cfg = LeagueConfig.preset("ppr")
    p = projections.projection_cache_path(cfg, 2026, 3, cache_dir=tmp_path)
    assert p.name == f"projections_{cfg.scoring_hash()}_2026_w3.parquet"
    assert projections.remaining_weeks(cfg, 15) == [15, 16, 17]
    assert projections.remaining_weeks(LeagueConfig.preset("ppr", max_week=18, playoffs={"end_week": 18}), 17) == [17, 18]
    assert projections.clear_projection_cache(cfg, cache_dir=tmp_path) == 0
    pd.DataFrame({"x": [1]}).to_parquet(p)
    assert projections.clear_projection_cache(cfg, cache_dir=tmp_path) == 1 and not p.exists()


def test_ros_projection_from_tables():
    snap, tables, _ = make_league(seed=1, current_week=3)
    ros = projections.ros_projection(snap.config, 2026, 3, tables=tables)
    assert (ros["week"] == 0).all() and ros["player_id"].is_unique and (ros["season"] == 2026).all()
    pid = ros["player_id"].iloc[0]
    total = sum(float(t.loc[t["player_id"] == pid, "mean"].sum()) for w, t in tables.items() if w >= 3)
    assert ros.loc[ros["player_id"] == pid, "mean"].iloc[0] == pytest.approx(total)


@pytest.mark.skipif(not (RAW_DIR / "games.csv").exists(), reason="games.csv not cached")
def test_schedule_helpers():
    byes = projections.nfl_bye_weeks(2026)
    assert len(byes) == 32 and all(5 <= w <= 14 for w in byes.values())
    assert projections.current_nfl_week(2026, today=_dt.date(2026, 8, 1)) == 1
    assert projections.current_nfl_week(2026, today=_dt.date(2026, 9, 16)) == 2   # Wednesday after week 1
    assert projections.current_nfl_week(2026, today=_dt.date(2027, 2, 1)) == 18


# ---------------------------------------------------------------------------
# engine cores on the synthetic league
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def league():
    return make_league(seed=5, current_week=4, played_weeks=3)


@pytest.fixture(scope="module")
def fa_league():
    return league_with_free_agents(seed=3, current_week=3)


def test_resolve_team_and_players(league):
    snap, tables, players = league
    assert cli.resolve_team(snap, "T3") == "T3" and cli.resolve_team(snap, "team 4") == "T4"
    assert cli.resolve_team(snap, None) is None and cli.resolve_team(snap, "zzzz") is None
    pid = snap.my_roster()[0]
    name = players.set_index("player_id").loc[pid, "name"]
    assert cli.resolve_players([pid, name, name.lower()], snap, tables[4]) == [pid, pid, pid]
    dst = [p for p in snap.rostered_ids() if p.startswith("DST_")][0]
    assert cli.resolve_players([dst[4:]], snap, tables[4]) == [dst]
    with pytest.raises(ValueError):
        cli.resolve_players(["nobody at all"], snap, tables[4])


def test_run_lineup_never_starts_injured(league):
    snap, tables, _ = league
    cfg = snap.config
    t = tables[4].copy()
    mine = snap.my_roster()
    top = t[t["player_id"].isin(mine)].sort_values("mean", ascending=False)["player_id"].iloc[0]
    t.loc[t["player_id"] == top, ["p_play", "mean"]] = [0.0, 0.0]
    out = cli.run_lineup(cfg, snap, t, mode="win_prob", n_sims=400, rng=np.random.default_rng(1))
    res = out["result"]
    starters = res.starters()
    assert len(starters) == cfg.roster.n_starters() and top not in starters
    assert set(starters) <= set(mine) and res.win_prob is not None and 0 <= res.win_prob <= 1
    assert out["opponent"] == snap.opponent_of("T1") and len(out["delta"]) > 0   # everyone is on the bench in the fixture
    md = cli.lineup_markdown(cfg, snap, 4, out)
    assert md.startswith("# Lineup") and "## Starters" in md and "P(win)" in md
    mean_out = cli.run_lineup(cfg, snap, t, mode="mean")
    assert mean_out["result"].win_prob is None and mean_out["result"].expected_points > 0


def test_run_waivers_and_trades(fa_league):
    snap, tables, proj_ros, boosted, _ = fa_league
    cfg = snap.config
    wv = cli.run_waivers(cfg, snap, tables[snap.week], proj_ros, tables=tables, trending={boosted: 500}, max_moves=3,
                         n_sims=120, rng=np.random.default_rng(0), simulate=True)
    assert wv["ranked"]["player_id"].iloc[0] == boosted
    assert len(wv["moves"]) >= 1 and wv["moves"]["add_id"].iloc[0] == boosted
    assert wv["moves"]["faab_bid"].between(1, cfg.faab_budget).all()
    assert "DST" in wv["streams"] and "K" in wv["streams"] and "# Waiver report" in wv["markdown"]
    props = cli.run_trade_find(cfg, snap, proj_ros, tables=None, max_results=3, rng=np.random.default_rng(0))
    assert len(props) <= 3
    mine = set(snap.my_roster())
    for r in props.itertuples(index=False):
        assert set(r.give_ids) <= mine
    other = [t for t in snap.team_ids() if t != snap.my_team_id][0]
    give = [proj_ros[proj_ros["player_id"].isin(snap.my_roster())].sort_values("mean")["player_id"].iloc[0]]
    get = [proj_ros[proj_ros["player_id"].isin(snap.roster_of(other))].sort_values("mean")["player_id"].iloc[-1]]
    ev = cli.run_trade_eval(cfg, snap, proj_ros, other, give, get, tables=None, n_sims=50)
    assert ev.verdict in ("accept", "decline", "counter") and ev.value_delta_me > 0
    assert -1 <= ev.fairness <= 1 and "give" in ev.summary().lower()


def test_run_sim_and_markdown(league):
    snap, tables, _ = league
    res = cli.run_sim(snap.config, snap, tables, n=300, rng=np.random.default_rng(2))
    pt = res.per_team
    assert pt["title_odds"].sum() == pytest.approx(1.0, abs=1e-6)
    assert pt["playoff_odds"].sum() == pytest.approx(snap.config.playoffs.teams, abs=1e-6)
    assert pt["team_id"].iloc[0] == "T1"   # dominant roster in the fixture
    md = cli.sim_markdown(snap.config, snap, res)
    assert "# Season simulation" in md and "title %" in md


def test_injury_watch_and_outlook(league):
    snap, tables, _ = league
    t = tables[4].copy()
    mine = snap.my_roster()
    pid = t[t["player_id"].isin(mine)]["player_id"].iloc[0]
    t.loc[t["player_id"] == pid, "p_play"] = 0.3
    iw = report.injury_watch(snap, t, 4)
    assert pid in set(iw["player_id"]) and iw.loc[iw["player_id"] == pid, "reason"].iloc[0] == "doubtful/out"
    missing = [p for p in mine if p not in set(t["player_id"])]
    for p in missing:  # bye-week players (no row) are listed too
        assert p in set(iw["player_id"])
    ol = report.next_week_outlook(snap.config, snap, tables, 4)
    assert ol["week"] == 5 and ol["opponent"] == snap.opponent_of("T1", week=5)
    assert ol["my_points"] > 0 and ol["opp_points"] > 0 and len(ol["lineup"]) == snap.config.roster.n_starters()


def test_weekly_report_sections(league, tmp_path):
    snap, tables, _ = league
    out = tmp_path / "report.md"
    md = report.weekly_report(snap.config, snap, tables, n_sims=150, rng=np.random.default_rng(3), simulate=True,
                              out_path=out, bye_weeks={})
    assert out.exists() and out.read_text() == md
    for h in ("## 1. Lineup", "## 2. Matchups", "## 3. Waiver wire", "## 4. Streaming", "## 5. Trade targets",
              "## 6. Playoff and title odds", "## 7. Injury watch", "## 8. Next week outlook"):
        assert h in md, h
    assert "win probability" in md and "unavailable" not in md
    md2 = report.weekly_report(snap.config, snap, pd.concat(tables.values(), ignore_index=True), n_sims=50, simulate=False, bye_weeks={})
    assert "skipped (--no-sim)" in md2


def test_snapshot_summary(league):
    snap, _, _ = league
    md = cli.snapshot_summary(snap)
    assert md.startswith("# League snapshot") and "## Standings" in md and "(team T1)" in md


def test_draft_board_and_simulation(season_proj, ppr_cfg):
    board = cli.build_draft_board(ppr_cfg, season_proj, 2026, ids=None)
    assert len(board) == len(season_proj) and {"vorp", "tier", "auction_value", "market_pick"} <= set(board.table.columns)
    res, md = cli.run_draft_sim(board, ppr_cfg, slot=6, n_sims=1, assistant_sims=8, rng=np.random.default_rng(0),
                                strategies=("assistant", "adp"))
    assert set(res["strategy"]) == {"assistant", "adp"} and (res["lineup_points"] > 0).all()
    assert "# Draft simulation" in md and "## assistant" in md and "## adp" in md
    assert all(len(r) == ppr_cfg.draft.rounds for r in res["player_ids"])


# ---------------------------------------------------------------------------
# end-to-end command smoke tests (need trained models + cached projections)
# ---------------------------------------------------------------------------

def _manual_yaml(tmp_path, cfg: LeagueConfig | None = None):
    cfg = cfg or LeagueConfig.preset("ppr")
    d = cfg.to_dict()
    d["platform"] = {"platform": "manual", "rosters_csv": str(EXAMPLE_ROSTERS), "my_team_id": "1"}
    y = tmp_path / "league.yaml"
    y.write_text(yaml.safe_dump(d))
    return y


def _cached_weeks(cfg: LeagueConfig, season: int = 2026):
    return [w for w in projections.remaining_weeks(cfg, 1) if projections.projection_cache_path(cfg, season, w).exists()]


_CFG = LeagueConfig.preset("ppr")
_HAVE_MODELS = all(projections.models_available(_CFG).values()) if (RAW_DIR / "games.csv").exists() else False
_HAVE_WEEK1 = _HAVE_MODELS and projections.projection_cache_path(_CFG, 2026, 1).exists()
_HAVE_ALL_WEEKS = _HAVE_MODELS and len(_cached_weeks(_CFG)) == len(projections.remaining_weeks(_CFG, 1))
_HAVE_SEASON = _HAVE_MODELS and projections.projection_cache_path(_CFG, 2026, 0).exists()


@pytest.mark.skipif(not _HAVE_WEEK1, reason="trained models / cached week-1 projections missing")
def test_cli_sync_and_lineup_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "CACHE_SNAPSHOT_DIR", tmp_path, raising=False)
    y = _manual_yaml(tmp_path)
    out = tmp_path / "out"
    assert cli.main(["--league", str(y), "--out", str(out), "--week", "1", "sync"]) == 0
    assert (out / "league_2026_w1.md").exists()
    assert cli.main(["--league", str(y), "--out", str(out), "--week", "1", "--n-sims", "500", "lineup"]) == 0
    md = (out / "lineup_2026_w1.md").read_text()
    assert "## Starters" in md and "P(win)" in md or "expected points" in md
    proj = cli.main(["--league", str(y), "--out", str(out), "--week", "1", "project", "--top", "5"])
    assert proj == 0 and (out / "projections_2026_w1.csv").exists()
    df = pd.read_csv(out / "projections_2026_w1.csv")
    assert {"rank", "pos_rank", "player_id", "mean", "p_play", "q10", "q90"} <= set(df.columns) and len(df) > 400


@pytest.mark.skipif(not _HAVE_ALL_WEEKS, reason="cached projections for every remaining week missing")
def test_cli_waivers_trade_sim_report_end_to_end(tmp_path):
    y = _manual_yaml(tmp_path)
    out = tmp_path / "out"
    common = ["--league", str(y), "--out", str(out), "--week", "1", "--n-sims", "200"]
    assert cli.main(common + ["waivers", "--no-sim", "--max-moves", "2"]) == 0
    assert (out / "waivers_2026_w1.md").exists() and (out / "waivers_2026_w1.csv").exists()
    assert cli.main(common + ["trade", "--find", "--no-sim", "--max-results", "3"]) == 0
    assert (out / "trade_targets_2026_w1.md").exists()
    assert cli.main(common + ["sim"]) == 0
    sim = pd.read_csv(out / "sim_2026_w1.csv")
    assert sim["title_odds"].sum() == pytest.approx(1.0, abs=1e-3) and len(sim) == 12
    assert cli.main(common + ["report", "--no-sim"]) == 0
    md = (out / "report_2026_w1.md").read_text()
    assert "## 1. Lineup" in md and "## 8. Next week outlook" in md


@pytest.mark.skipif(not _HAVE_SEASON, reason="cached season projection missing")
def test_cli_draft_board_end_to_end(tmp_path):
    y = _manual_yaml(tmp_path)
    out = tmp_path / "out"
    assert cli.main(["--league", str(y), "--out", str(out), "draft-board", "--top", "5"]) == 0
    board = pd.read_csv(out / "draft_board_2026.csv")
    assert {"overall_rank", "name", "position", "vorp", "auction_value", "adp", "tier"} <= set(board.columns)
    assert board["position"].iloc[0] in ("QB", "RB", "WR", "TE") and (out / "draft_board_2026.md").exists()
