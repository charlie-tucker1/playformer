"""Tests for ff.data.market (offline: fixtures + cached raw files; network never touched)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("FF_OFFLINE", "1")

from ff.data import market as mk  # noqa: E402
from ff.data.ids import PlayerIdMap  # noqa: E402
from ff.paths import CACHE_DIR, RAW_DIR  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
GIBBS = "00-0039139"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("FF_OFFLINE", "1")


@pytest.fixture(scope="module")
def ids() -> PlayerIdMap:
    os.environ["FF_OFFLINE"] = "1"
    if not (RAW_DIR / "players.parquet").exists():
        pytest.skip("players.parquet not cached")
    return PlayerIdMap.load()


# ---------------------------------------------------------------- ESPN

def test_espn_fixture_parse(ids):
    fx = json.load(open(FIX / "espn_kona_sample.json"))
    df = mk.parse_espn_players(fx["players"], 2026, None, ids)
    assert list(df.columns) == mk.ESPN_COLS
    assert len(df) == len(fx["players"]) and df["player_id"].notna().all()
    g = df[df["espn_id"] == "4429795"].iloc[0]
    assert g["player_id"] == GIBBS and g["position"] == "RB" and g["team"] == "DET"
    assert g["stat_id"] == "102026" and g["week"] == 0 and g["season"] == 2026
    assert 250 < g["proj_pts"] < 450 and g["prev_season_pts"] == pytest.approx(366.9, abs=0.1)
    assert g["rushing_yards"] > 800 and g["receptions"] > 40 and g["espn_adp"] < 5 and g["pct_owned"] > 99
    d = df[df["position"] == "DST"]
    assert set(d["player_id"]) == {"DST_HOU", "DST_DEN"}
    hou = d[d["player_id"] == "DST_HOU"].iloc[0]
    assert hou["espn_id"] == "-16034" and hou["def_sacks"] > 20 and hou["points_allowed"] > 200
    assert abs(hou[["pa_0", "pa_1_6", "pa_7_13", "pa_14_17", "pa_18_21", "pa_22_27", "pa_28_34", "pa_35_45", "pa_46p"]].sum() - 17) < 1
    k = df[df["position"] == "K"].iloc[0]
    assert k["fg_made"] > 20 and k["pat_made"] > 20
    qb = df[df["player_id"] == "00-0034857"].iloc[0]
    assert qb["passing_yards"] > 3000 and qb["passing_tds"] > 15 and qb["attempts"] > 300


def test_espn_weekly_parse(ids):
    """Weekly projections are the statSourceId 1 / statSplitTypeId 1 / scoringPeriodId == week entry."""
    fx = json.load(open(FIX / "espn_kona_sample.json"))
    players = json.loads(json.dumps(fx["players"]))
    for e in players:
        e["player"]["stats"].append({"id": "1120261", "statSourceId": 1, "statSplitTypeId": 1, "seasonId": 2026,
                                     "scoringPeriodId": 1, "appliedTotal": 12.5, "stats": {"24": 60.0, "53": 3.0}})
    df = mk.parse_espn_players(players, 2026, 1, ids)
    assert (df["week"] == 1).all() and (df["stat_id"] == "1120261").all()
    assert (df["proj_pts"] == 12.5).all() and (df["rushing_yards"] == 60.0).all() and (df["receptions"] == 3.0).all()
    # without the weekly entry there is no projection
    df0 = mk.parse_espn_players(fx["players"], 2026, 1, ids)
    assert df0["proj_pts"].isna().all()


def test_espn_stat_map_matches_nflverse(ids):
    """ESPN 2025 actuals (statSourceId 0) for Gibbs / Allen / Aubrey vs nflverse 2025 REG totals."""
    if not (RAW_DIR / "stats_player_week_2025.parquet").exists():
        pytest.skip("stats_player_week_2025 not cached")
    fx = json.load(open(FIX / "espn_kona_sample.json"))
    s = pd.read_parquet(RAW_DIR / "stats_player_week_2025.parquet")
    s = s[s["season_type"] == "REG"]
    checks = {
        4429795: (GIBBS, ["carries", "rushing_yards", "rushing_tds", "receptions", "targets", "receiving_yards",
                          "receiving_tds", "receiving_yards_after_catch", "rushing_first_downs", "receiving_first_downs"]),
        3918298: ("00-0034857", ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
                                 "passing_2pt_conversions", "sacks_suffered", "carries", "rushing_yards", "rushing_tds",
                                 "passing_first_downs"]),
        3953687: ("00-0037692", ["fg_made", "fg_att", "fg_missed", "fg_made_40_49", "fg_made_50_59", "fg_made_60_",
                                 "pat_made", "pat_att", "pat_missed", "fg_made_distance"]),
    }
    for espn_id, (gsis, cols) in checks.items():
        entry = next(p for p in fx["players"] if p["id"] == espn_id)
        act = next(st for st in entry["player"]["stats"] if st["id"] == "002025")["stats"]
        mapped = {mk.ESPN_STAT_MAP[int(k)]: v for k, v in act.items() if int(k) in mk.ESPN_STAT_MAP}
        sub = s[s["player_id"] == gsis]
        tot = sub[cols + ["fumbles_total", "fumbles_lost_total"]].sum()
        for c in cols:
            assert mapped[c] == pytest.approx(tot[c]), (gsis, c, mapped[c], tot[c])
        if gsis == GIBBS:
            assert mapped["fumbles"] == tot["fumbles_total"] and mapped["fumbles_lost"] == tot["fumbles_lost_total"]
        if gsis == "00-0037692":
            assert mapped["fg_made_50p"] == tot["fg_made_50_59"] + tot["fg_made_60_"]
            assert mapped["fg_made_0_39"] == s[s["player_id"] == gsis][["fg_made_0_19", "fg_made_20_29", "fg_made_30_39"]].sum().sum()
    # DST: Texans 2025 sacks / INT / fumble recoveries / forced fumbles / blocked kicks vs stats_team_week
    if (RAW_DIR / "stats_team_week_2025.parquet").exists():
        t = pd.read_parquet(RAW_DIR / "stats_team_week_2025.parquet")
        t = t[(t["season_type"] == "REG") & (t["team"] == "HOU")]
        entry = next(p for p in fx["players"] if p["id"] == -16034)
        act = next(st for st in entry["player"]["stats"] if st["id"] == "002025")["stats"]
        mapped = {mk.ESPN_STAT_MAP[int(k)]: v for k, v in act.items() if int(k) in mk.ESPN_STAT_MAP}
        assert mapped["def_sacks"] == t["def_sacks"].sum()
        assert mapped["def_interceptions"] == t["def_interceptions"].sum()
        assert mapped["fumble_recovery_opp"] == t["fumble_recovery_opp"].sum()
        assert mapped["def_fumbles_forced"] == t["def_fumbles_forced"].sum()
        assert mapped["blocked_kicks"] == (t["def_punt_blocks"] + t["def_pat_blocks"] + t["def_fg_blocks"]).sum()
        assert mapped["games"] == 17


def test_espn_loader_cached_or_empty(ids, tmp_path, monkeypatch):
    if (RAW_DIR / "espn_projections_2026_w0.json").exists():
        df = mk.load_espn_projections(2026, ids=ids)
        assert len(df) > 500 and df["player_id"].notna().mean() > 0.98
        assert (df["position"] == "DST").sum() == 32
        assert df[df["proj_pts"].notna()].groupby("position")["proj_pts"].max().min() > 100
    monkeypatch.setattr(mk, "raw_path", lambda name: tmp_path / name)
    empty = mk.load_espn_projections(2026, ids=ids)
    assert empty.empty and list(empty.columns) == mk.ESPN_COLS


# ---------------------------------------------------------------- FantasyPros

def test_fantasypros_pages():
    assert mk.fantasypros_page("draft", "ppr", None) == "ppr-cheatsheets.php"
    assert mk.fantasypros_page("draft", "half", None) == "half-point-ppr-cheatsheets.php"
    assert mk.fantasypros_page("draft", "std", None) == "consensus-cheatsheets.php"
    assert mk.fantasypros_page("draft", "ppr", "rb") == "ppr-rb-cheatsheets.php"
    assert mk.fantasypros_page("draft", "std", "rb") == "rb-cheatsheets.php"
    assert mk.fantasypros_page("draft", "half", "te") == "half-point-ppr-te-cheatsheets.php"
    assert mk.fantasypros_page("draft", "ppr", "qb") == "qb-cheatsheets.php"
    assert mk.fantasypros_page("weekly", "ppr", None) == "ppr-flex.php"
    assert mk.fantasypros_page("weekly", "half", None) == "half-point-ppr-flex.php"
    assert mk.fantasypros_page("weekly", "std", None) == "flex.php"
    assert mk.fantasypros_page("weekly", "ppr", "rb") == "ppr-rb.php"
    assert mk.fantasypros_page("weekly", "ppr", "k") == "k.php"
    assert mk.fantasypros_page("weekly", "ppr", "dst") == "dst.php"
    assert mk.fantasypros_page("ros", "ppr", None) == "ros-ppr-overall.php"
    assert mk.fantasypros_page("ros", "std", None) == "ros-overall.php"
    assert mk.fantasypros_page("ros", "half", "rb") == "ros-half-point-ppr-rb.php"
    assert mk.fantasypros_page("ros", "ppr", "qb") == "ros-qb.php"
    with pytest.raises(ValueError):
        mk.fantasypros_page("weekly", "bogus", None)


def test_fantasypros_fixture_parse(ids):
    html = open(FIX / "fantasypros_ppr_cheatsheets_sample.html").read()
    data = mk.parse_fantasypros_html(html)
    assert data is not None and data["players"]
    assert mk.parse_fantasypros_html("<html>no data</html>") is None
    df = mk.parse_fantasypros_ecr(data, "draft", "ppr", None, ids)
    assert list(df.columns) == mk.FP_COLS
    assert df["player_id"].notna().all()
    assert (df["kind"] == "draft").all() and (df["scoring"] == "ppr").all() and (df["week"] == 0).all()
    g = df[df["fp_id"] == "22968"].iloc[0]
    assert g["player_id"] == GIBBS and g["position"] == "RB" and g["pos_rank"].startswith("RB")
    assert df["rank_ecr"].is_monotonic_increasing or df["rank_ecr"].notna().all()
    dst = df[df["position"] == "DST"]
    assert len(dst) >= 1 and dst["player_id"].str.startswith("DST_").all()
    assert df["rank_ave"].dtype.kind == "f" and df["tier"].notna().any()


def test_fantasypros_loader_cached_or_empty(ids, tmp_path, monkeypatch):
    cached = CACHE_DIR / "fantasypros_draft_ppr_all_2026_w0.json"
    if cached.exists():
        df = mk.load_fantasypros_ecr("draft", "ppr", ids=ids)
        assert len(df) > 300 and df["player_id"].notna().mean() > 0.98
    monkeypatch.setattr(mk, "CACHE_DIR", tmp_path)
    empty = mk.load_fantasypros_ecr("draft", "ppr", ids=ids)
    assert empty.empty and list(empty.columns) == mk.FP_COLS


# ---------------------------------------------------------------- FFC

def test_ffc_adp_2026_top150_mapped(ids):
    if not (RAW_DIR / "ffc_adp_ppr_2026.json").exists():
        pytest.skip("ffc_adp_ppr_2026.json not cached")
    df = mk.load_ffc_adp(2026, "ppr", ids=ids)
    assert list(df.columns) == mk.FFC_COLS and len(df) > 150
    assert (df["source"] == "ffc").all() and (df["season"] == 2026).all()
    top = df.sort_values("adp").head(150)
    unmapped = top[top["player_id"].isna()][["name", "position", "team"]]
    print("\nunmapped FFC top-150:", unmapped.to_dict("records"))
    assert top["player_id"].notna().mean() > 0.90
    assert df[df["position"] == "DST"]["player_id"].str.startswith("DST_").all()
    assert (df["position"].dropna().isin(["QB", "RB", "WR", "TE", "K", "DST"])).all()
    assert df.loc[df["name"] == "Jahmyr Gibbs", "player_id"].iloc[0] == GIBBS
    assert set(df["team"].dropna()) <= set(__import__("ff.data.nflverse", fromlist=["CURRENT_TEAMS"]).CURRENT_TEAMS)


def test_ffc_adp_historical_and_empty(ids, tmp_path, monkeypatch):
    if (RAW_DIR / "ffc_adp_ppr_2015.json").exists():
        df = mk.load_ffc_adp(2015, "ppr", ids=ids)
        assert len(df) > 150 and df["player_id"].notna().mean() > 0.9
        assert df.sort_values("adp").iloc[0]["name"] == "Adrian Peterson"
    monkeypatch.setattr(mk, "raw_path", lambda name: tmp_path / name)
    empty = mk.load_ffc_adp(2026, "ppr", ids=ids)
    assert empty.empty and list(empty.columns) == mk.FFC_COLS


def test_ffc_parse_json_direct(ids):
    payload = {"meta": {"total_drafts": 3}, "players": [
        {"player_id": 1, "name": "Jahmyr Gibbs", "position": "RB", "team": "DET", "adp": 1.5, "stdev": 0.7, "times_drafted": 3, "high": 1, "low": 2, "bye": 6, "adp_formatted": "1.01"},
        {"player_id": 2, "name": "Ravens Defense", "position": "DEF", "team": "BAL", "adp": 90.0, "stdev": 5.0, "times_drafted": 3, "high": 80, "low": 100, "bye": 7, "adp_formatted": "8.06"},
        {"player_id": 3, "name": "Brandon Aubrey", "position": "PK", "team": "DAL", "adp": 100.0, "stdev": 5.0, "times_drafted": 3, "high": 80, "low": 120, "bye": 10, "adp_formatted": "9.04"},
    ]}
    df = mk.parse_ffc_json(payload, 2026, "ppr", 12, ids)
    assert df["player_id"].tolist() == [GIBBS, "DST_BAL", "00-0037692"]
    assert df["position"].tolist() == ["RB", "DST", "K"] and df["n_drafts"].iloc[0] == 3


# ---------------------------------------------------------------- DynastyProcess / Sleeper

def test_dynastyprocess_values(ids):
    if not (RAW_DIR / "values-players.csv").exists():
        pytest.skip("values-players.csv not cached")
    df = mk.load_dynastyprocess_values(ids=ids)
    assert list(df.columns) == mk.DP_COLS and len(df) > 300
    assert df["player_id"].notna().mean() > 0.95
    assert df["value_1qb"].max() > 5000


def test_fpecr_latest(ids):
    if not (RAW_DIR / "db_fpecr_latest.csv").exists():
        pytest.skip("db_fpecr_latest.csv not cached")
    df = mk.load_fpecr_latest(ids=ids)
    assert list(df.columns) == mk.FPECR_COLS and len(df) > 1000
    assert "redraft-overall" in set(df["page_type"])
    assert df[df["position"] == "DST"]["player_id"].str.startswith("DST_").all()
    assert df["player_id"].notna().mean() > 0.95


def test_sleeper_trending_cached_or_empty(ids, tmp_path, monkeypatch):
    if (RAW_DIR / "sleeper_trending_add.json").exists():
        df = mk.load_sleeper_trending("add", ids=ids)
        assert list(df.columns) == mk.TRENDING_COLS and len(df) > 10
        assert df["player_id"].notna().mean() > 0.9 and df["count"].is_monotonic_decreasing
    with pytest.raises(ValueError):
        mk.load_sleeper_trending("bogus")
    monkeypatch.setattr(mk, "raw_path", lambda name: tmp_path / name)
    empty = mk.load_sleeper_trending("add", ids=ids)
    assert empty.empty and list(empty.columns) == mk.TRENDING_COLS


def test_market_snapshot(ids):
    if not (RAW_DIR / "ffc_adp_ppr_2026.json").exists():
        pytest.skip("ffc_adp_ppr_2026.json not cached")
    snap = mk.market_snapshot(2026, "ppr", ids=ids)
    assert list(snap.columns) == mk.SNAPSHOT_COLS
    assert snap["player_id"].notna().all() and snap["player_id"].is_unique
    assert (snap["n_sources"] > 0).all()
    g = snap[snap["player_id"] == GIBBS].iloc[0]
    assert g["name"] == "Jahmyr Gibbs" and g["position"] == "RB" and g["team"] == "DET"
    assert g["adp"] < 5 and g["n_sources"] >= 2
    assert snap["position"].dropna().isin(["QB", "RB", "WR", "TE", "K", "DST"]).all()
    # sorted by ADP (then ECR) so the top row is a first-round pick
    assert snap.iloc[0]["adp"] <= 3
