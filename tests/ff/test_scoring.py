import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig
from ff.paths import RAW_DIR
from ff.scoring import attach_allowed, dst_points, kicking_points, offense_points, player_points


def _row(**kw):
    return pd.DataFrame([kw])


def test_qb_line_ppr():
    cfg = LeagueConfig.preset("ppr")
    df = _row(position="QB", passing_yards=300, passing_tds=3, passing_interceptions=1, rushing_yards=20)
    assert offense_points(df, cfg).iloc[0] == pytest.approx(12 + 12 - 2 + 2)


@pytest.mark.parametrize("preset,expected", [("ppr", 25.0), ("half_ppr", 22.5), ("standard", 20.0)])
def test_rb_line_presets(preset, expected):
    cfg = LeagueConfig.preset(preset)
    df = _row(position="RB", rushing_yards=100, rushing_tds=1, receptions=5, receiving_yards=40)
    assert player_points(df, cfg).iloc[0] == pytest.approx(expected)


def test_te_premium_and_bonuses():
    cfg = LeagueConfig.preset("ppr", scoring={"bonus_rec_te": 0.5, "bonus_rec_yd_100": 3})
    df = pd.DataFrame([
        {"position": "TE", "receptions": 5, "receiving_yards": 100},
        {"position": "WR", "receptions": 5, "receiving_yards": 99},
    ])
    pts = offense_points(df, cfg)
    assert pts.iloc[0] == pytest.approx(5 + 10 + 2.5 + 3)
    assert pts.iloc[1] == pytest.approx(5 + 9.9)


def test_kicker():
    cfg = LeagueConfig.preset("ppr")
    df = _row(position="K", fg_made_30_39=2, fg_made_50_59=1, pat_made=3, fg_missed=1)
    assert kicking_points(df, cfg).iloc[0] == pytest.approx(3 + 3 + 5 + 3 - 1)
    assert player_points(df, cfg).iloc[0] == pytest.approx(13)


def test_dst_tiers_and_attach_allowed():
    cfg = LeagueConfig.preset("ppr")
    tw = pd.DataFrame([
        {"game_id": "g1", "team": "KC", "opponent_team": "LV", "def_sacks": 3, "def_interceptions": 2, "def_tds": 1,
         "passing_yards": 250, "rushing_yards": 100, "points_scored": 30},
        {"game_id": "g1", "team": "LV", "opponent_team": "KC", "def_sacks": 0, "def_interceptions": 0, "def_tds": 0,
         "passing_yards": 150, "rushing_yards": 60, "points_scored": 10},
    ])
    tw = attach_allowed(tw)
    assert tw.loc[tw.team == "KC", "points_allowed"].iloc[0] == 10
    assert tw.loc[tw.team == "KC", "yards_allowed"].iloc[0] == 210
    pts = dst_points(tw, cfg)
    assert pts.iloc[0] == pytest.approx(3 + 4 + 6 + 4)      # 7-13 allowed tier = 4
    assert pts.iloc[1] == pytest.approx(-1)                 # 28-34 allowed tier = -1


def test_missing_columns_score_zero():
    cfg = LeagueConfig.preset("ppr")
    df = pd.DataFrame({"position": ["WR"]})
    assert player_points(df, cfg).iloc[0] == 0.0


@pytest.mark.skipif(not (RAW_DIR / "stats_player_week_2024.parquet").exists(), reason="raw data not cached")
def test_matches_nflverse_ppr_column():
    cfg = LeagueConfig.preset("ppr")
    df = pd.read_parquet(RAW_DIR / "stats_player_week_2024.parquet")
    df = df[df.position.isin(["QB", "RB", "WR", "TE"])]
    ours = player_points(df, cfg)
    diff = (ours - df["fantasy_points_ppr"]).abs()
    assert np.nanmean(diff) < 0.05
    assert (diff < 0.51).mean() > 0.99
