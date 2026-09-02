"""Tests for ff.data.nflverse / ff.data.ffopportunity (offline; skip when raw files are missing)."""

from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("FF_OFFLINE", "1")

from ff.data import nflverse as nv  # noqa: E402
from ff.data.ffopportunity import load_ep_weekly  # noqa: E402
from ff.paths import RAW_DIR  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("FF_OFFLINE", "1")


def _need(*names: str) -> None:
    for n in names:
        if not (RAW_DIR / n).exists():
            pytest.skip(f"raw file {n} not cached")


# ---------------------------------------------------------------- teams / positions

@pytest.mark.parametrize("raw,expected", [
    ("STL", "LA"), ("LAR", "LA"), ("SL", "LA"), ("LA", "LA"), ("LA Rams", "LA"), ("Los Angeles Rams", "LA"),
    ("SD", "LAC"), ("SDG", "LAC"), ("San Diego Chargers", "LAC"), ("OAK", "LV"), ("RAI", "LV"), ("LVR", "LV"),
    ("JAC", "JAX"), ("WSH", "WAS"), ("Washington Commanders", "WAS"), ("HST", "HOU"), ("BLT", "BAL"), ("CLV", "CLE"),
    ("ARZ", "ARI"), ("PHO", "ARI"), ("GNB", "GB"), ("KAN", "KC"), ("KCC", "KC"), ("NOR", "NO"), ("SFO", "SF"),
    ("NWE", "NE"), ("TAM", "TB"), ("TBB", "TB"), ("kc", "KC"), (" den ", "DEN"), ("Ravens Defense", "BAL"),
    ("Texans D/ST", "HOU"), ("Chiefs", "KC"), ("NY Giants", "NYG"), ("New York Jets", "NYJ"),
    ("Kansas City Chiefs", "KC"), ("LA Rams Defense", "LA"), ("Seattle Defense", "SEA"),
])
def test_normalize_team(raw, expected):
    assert nv.normalize_team(raw) == expected


@pytest.mark.parametrize("raw", [None, float("nan"), "", "FA", "FA*", pd.NA, "ZZZ"])
def test_normalize_team_missing(raw):
    assert nv.normalize_team(raw) is None


def test_current_teams_and_series():
    assert len(nv.CURRENT_TEAMS) == 32 and len(set(nv.CURRENT_TEAMS)) == 32
    assert all(nv.normalize_team(t) == t for t in nv.CURRENT_TEAMS)
    s = pd.Series(["STL", "SD", None, "LV", "oak"], dtype="str")
    assert nv.normalize_team_series(s).tolist() == ["LA", "LAC", None, "LV", "LV"]


def test_normalize_position_and_filter():
    assert nv.normalize_position("FB") == "RB"
    assert nv.normalize_position("HB") == "RB"
    assert nv.normalize_position("PK") == "K"
    assert nv.normalize_position("DEF") == "DST"
    assert nv.normalize_position("D/ST") == "DST"
    assert nv.normalize_position("OL") is None
    df = pd.DataFrame({"position": ["QB", "FB", "OL", "LB", "K", "WR", None]})
    out = nv.filter_fantasy_positions(df)
    assert out["position"].tolist() == ["QB", "RB", "K", "WR"]


def test_current_season():
    import datetime as dt
    assert nv.current_season(dt.date(2026, 9, 2)) == 2026
    assert nv.current_season(dt.date(2027, 1, 15)) == 2026
    assert nv.current_season(dt.date(2027, 3, 1)) == 2027


# ---------------------------------------------------------------- loaders

def test_weekly_stats_keys_and_no_dups():
    _need("stats_player_week_2025.parquet", "stats_player_week_2010.parquet")
    df = nv.load_weekly_stats([2010, 2025], columns=["player_id", "player_display_name", "position", "team",
                                                    "opponent_team", "season_type", "fantasy_points_ppr"])
    assert len(df) > 30_000
    for c in ("player_id", "season", "week", "team", "season_type", "position", "fantasy_points_ppr"):
        assert c in df.columns
    reg = df[df["season_type"].isin(["REG", "POST"])]
    assert not reg.duplicated(["player_id", "season", "week"]).any()
    assert set(df["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    assert set(df["season"].unique()) == {2010, 2025}


def test_weekly_stats_missing_season_skipped():
    _need("stats_player_week_2025.parquet")
    df = nv.load_weekly_stats([1990, 2025], columns=["player_id"])
    assert set(df["season"].unique()) == {2025}


def test_team_stats_and_dst_rows():
    _need("stats_team_week_2025.parquet")
    tw = nv.load_team_stats([2025])
    assert len(tw) > 500 and not tw.duplicated(["team", "season", "week"]).any()
    dst = nv.dst_weekly_rows(tw)
    assert dst["player_id"].str.startswith("DST_").all()
    assert (dst["position"] == "DST").all()
    assert {"points_allowed", "yards_allowed", "def_sacks", "season", "week", "team", "opponent_team"} <= set(dst.columns)
    # opponent's points show up as points_allowed
    g = dst[(dst["season"] == 2025) & (dst["week"] == 1)]
    assert g["points_allowed"].notna().all() and len(g) == 32


def test_pbp_default_columns_intersection():
    _need("play_by_play_2025.parquet")
    df = nv.load_pbp([2025], columns=["game_id", "play_id", "posteam", "yardline_100", "this_column_does_not_exist"])
    assert "this_column_does_not_exist" not in df.columns
    assert {"game_id", "play_id", "posteam", "yardline_100", "season", "week"} <= set(df.columns)
    assert len(df) > 40_000
    full = nv.load_pbp([2025])
    assert set(nv.DEFAULT_PBP_COLUMNS) <= set(full.columns)
    assert set(full["posteam"].dropna().unique()) <= set(nv.CURRENT_TEAMS)


def test_snap_counts_injuries_bounds():
    _need("snap_counts_2013.parquet", "injuries_2010.parquet")
    sn = nv.load_snap_counts([2005, 2013])  # 2005 predates the feed -> skipped with a warning
    assert set(sn["season"].unique()) == {2013}
    assert {"offense_snaps", "offense_pct", "pfr_player_id", "team", "week"} <= set(sn.columns)
    assert set(sn["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    inj = nv.load_injuries([2010])
    assert len(inj) > 1000 and {"gsis_id", "report_status", "practice_status", "week", "team"} <= set(inj.columns)
    assert set(inj["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)


def test_depth_charts_old_and_new_formats():
    _need("depth_charts_2020.parquet", "depth_charts_2025.parquet", "games.csv")
    d = nv.load_depth_charts([2020, 2025])
    assert list(d.columns) == nv.DEPTH_CHART_COLS
    assert set(d["source_format"].unique()) == {"old", "new"}
    old = d[d["season"] == 2020]
    new = d[d["season"] == 2025]
    assert old["week"].notna().mean() > 0.9 and new["week"].isna().all()
    assert d["as_of"].notna().all() and str(d["as_of"].dtype).startswith("datetime64") and d["as_of"].dt.tz is not None
    assert set(d["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    # HB slots map to RB and starters have depth_rank 1 in both formats
    assert "RB" in set(old["position"]) and "RB" in set(new["position"])
    assert (old["depth_rank"] == 1).any() and (new["depth_rank"] == 1).any()
    # old format: as_of is strictly before that week's first game
    starts = nv._week_start_dates(nv.load_schedules())
    wk1 = old[(old["week"] == 1) & (old["game_type"] == "REG")]["as_of"].iloc[0]
    assert wk1 < pd.Timestamp(starts.loc[(2020, 1)]).tz_localize("UTC")
    # new format: Gibbs is DET RB1 in the last 2025 snapshot
    det = new[(new["team"] == "DET") & (new["position"] == "RB")]
    last = det[det["as_of"] == det["as_of"].max()].sort_values("depth_rank")
    assert last.iloc[0]["gsis_id"] == "00-0039139"


def test_schedules_lines_and_sign_convention():
    _need("games.csv")
    g = nv.load_schedules()
    for c in ("home_implied", "away_implied", "home_favored", "favorite", "kickoff", "spread_line", "total_line"):
        assert c in g.columns
    assert set(g["home_team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    h = g[(g["season"].between(2020, 2025)) & g["result"].notna() & g["spread_line"].notna()]
    # positive spread_line = home favoured -> positive correlation with result = home - away
    assert h["result"].corr(h["spread_line"]) > 0.3
    row = h.iloc[0]
    assert row["home_implied"] + row["away_implied"] == pytest.approx(row["total_line"])
    assert row["home_implied"] - row["away_implied"] == pytest.approx(row["spread_line"])
    assert (g["season"] == 2026).sum() >= 272


def test_players_rosters_and_misc():
    _need("players.parquet", "roster_weekly_2026.parquet", "draft_picks.parquet", "combine.parquet", "ngs_rushing.parquet")
    pl = nv.load_players()
    assert len(pl) > 20_000 and pl["gsis_id"].is_unique
    ro = nv.load_weekly_rosters([2026], columns=["gsis_id", "espn_id", "sleeper_id", "team", "position"])
    assert len(ro) > 2_000 and {"gsis_id", "espn_id", "sleeper_id", "team", "position", "season", "week"} <= set(ro.columns)
    dp = nv.load_draft_picks()
    assert set(dp["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    cb = nv.load_combine()
    assert {"pfr_id", "forty", "pos"} <= set(cb.columns)
    ng = nv.load_ngs("rushing")
    assert {"player_gsis_id", "rush_yards_over_expected", "week", "season"} <= set(ng.columns)
    assert set(ng["team_abbr"].dropna().unique()) <= set(nv.CURRENT_TEAMS)


def test_ftn_and_pfr():
    _need("ftn_charting_2025.parquet", "advstats_week_rec_2025.parquet")
    ft = nv.load_ftn([2025])
    assert {"nflverse_game_id", "nflverse_play_id", "is_play_action", "n_defense_box"} <= set(ft.columns)
    adv = nv.load_pfr_advstats("rec", [2025])
    assert {"pfr_player_id", "receiving_drop", "team", "week"} <= set(adv.columns)
    with pytest.raises(ValueError):
        nv.load_pfr_advstats("nope", [2025])


def test_ep_weekly():
    _need("ep_weekly_2025.parquet")
    ep = load_ep_weekly([2025])
    assert len(ep) > 5000
    assert not ep.duplicated(["player_id", "season", "week"]).any()
    assert ep["player_id"].notna().all()
    assert {"team", "total_fantasy_points_exp", "rec_yards_gained_exp", "rush_touchdown_exp"} <= set(ep.columns)
    assert set(ep["team"].dropna().unique()) <= set(nv.CURRENT_TEAMS)
    assert ep["week"].dtype == "Int64"
    sub = load_ep_weekly([2025], columns=["total_fantasy_points_exp"])
    assert "total_fantasy_points_exp" in sub.columns and "rec_attempt" not in sub.columns


def test_offline_missing_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(nv, "RAW_DIR", tmp_path)
    monkeypatch.setattr("ff.data.cache.RAW_DIR", tmp_path)
    monkeypatch.setattr("ff.data.nflverse.raw_path", lambda name: tmp_path / name)
    df = nv.load_weekly_stats([2025])
    assert df.empty
    assert nv.load_schedules().empty
