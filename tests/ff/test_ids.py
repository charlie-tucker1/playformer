"""Tests for ff.data.ids.PlayerIdMap (offline; needs cached players.parquet etc.)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("FF_OFFLINE", "1")

from ff.data import ids as idmod  # noqa: E402
from ff.data.ids import ESPN_PRO_TEAM_ID, FANTASYPROS_DST_ID, TEAM_NAME_TO_ABBREV, PlayerIdMap  # noqa: E402
from ff.data.nflverse import CURRENT_TEAMS  # noqa: E402
from ff.paths import RAW_DIR  # noqa: E402

GIBBS = "00-0039139"


@pytest.fixture(scope="module")
def ids() -> PlayerIdMap:
    os.environ["FF_OFFLINE"] = "1"
    if not (RAW_DIR / "players.parquet").exists():
        pytest.skip("players.parquet not cached")
    return PlayerIdMap.load()


def test_static_tables():
    assert len(ESPN_PRO_TEAM_ID) == 32 and set(ESPN_PRO_TEAM_ID.values()) == set(CURRENT_TEAMS)
    assert ESPN_PRO_TEAM_ID[14] == "LA" and ESPN_PRO_TEAM_ID[28] == "WAS" and ESPN_PRO_TEAM_ID[33] == "BAL"
    assert len(TEAM_NAME_TO_ABBREV) == 32 and set(TEAM_NAME_TO_ABBREV.values()) == set(CURRENT_TEAMS)
    assert TEAM_NAME_TO_ABBREV["Kansas City Chiefs"] == "KC" and TEAM_NAME_TO_ABBREV["Los Angeles Rams"] == "LA"
    assert set(FANTASYPROS_DST_ID) == set(CURRENT_TEAMS)
    assert idmod.espn_dst_id("KC") == -16012 and idmod.espn_dst_id("LAR") == -16014 and idmod.espn_dst_id("WSH") == -16028
    assert idmod.espn_team(8) == "DET" and idmod.espn_team(0) is None and idmod.espn_team(None) is None


def test_clean_id():
    assert idmod._clean_id(4429795.0) == "4429795"
    assert idmod._clean_id("4429795.0") == "4429795"
    assert idmod._clean_id(np.int64(7)) == "7"
    assert idmod._clean_id(float("nan")) is None
    assert idmod._clean_id(None) is None
    assert idmod._clean_id(" 00-0035057 ") == "00-0035057"
    assert idmod._clean_id("GibbJa01") == "GibbJa01"


def test_dst_id_from_name():
    assert idmod.dst_id_from_name("Ravens Defense") == "DST_BAL"
    assert idmod.dst_id_from_name("Kansas City Chiefs") == "DST_KC"
    assert idmod.dst_id_from_name("Texans D/ST") == "DST_HOU"
    assert idmod.dst_id_from_name("LA Rams Defense") == "DST_LA"
    assert idmod.dst_id_from_name("KC DST") == "DST_KC"
    assert idmod.dst_id_from_name("Not A Team") is None
    assert idmod.is_dst_id("DST_KC") and not idmod.is_dst_id("00-0039139") and idmod.dst_team("DST_LAC") == "LAC"


def test_table_shape(ids: PlayerIdMap):
    t = ids.table
    assert list(t.columns) == idmod.MAP_COLS
    assert t["gsis_id"].is_unique
    assert (t["position"] == "DST").sum() == 32
    assert t["espn_id"].notna().sum() > 10_000 and t["sleeper_id"].notna().sum() > 5_000
    assert t["fantasypros_id"].notna().sum() > 3_000 and t["yahoo_id"].notna().sum() > 3_000
    for c in idmod.ID_COLS:
        vals = t[c].dropna()
        assert vals.map(lambda v: isinstance(v, str)).all(), c
        assert not vals.str.endswith(".0").any(), c


def test_gibbs_crosswalk(ids: PlayerIdMap):
    assert ids.to_gsis(["4429795"], "espn") == [GIBBS]
    assert ids.to_gsis([4429795.0], "espn") == [GIBBS]
    assert ids.from_gsis([GIBBS], "espn") == ["4429795"]
    # sleeper id as published in roster_weekly_2026 / sleeper_players.json
    sleeper_expected = None
    ro = pd.read_parquet(RAW_DIR / "roster_weekly_2026.parquet", columns=["gsis_id", "sleeper_id"]) if (RAW_DIR / "roster_weekly_2026.parquet").exists() else None
    if ro is not None:
        hit = ro[ro["gsis_id"] == GIBBS]["sleeper_id"].dropna()
        if len(hit):
            sleeper_expected = str(hit.iloc[0])
    if sleeper_expected is None and (RAW_DIR / "sleeper_players.json").exists():
        sp = json.load(open(RAW_DIR / "sleeper_players.json"))
        sleeper_expected = next((k for k, v in sp.items() if v.get("full_name") == "Jahmyr Gibbs"), None)
    assert sleeper_expected == "9221"
    assert ids.from_gsis([GIBBS], "sleeper") == [sleeper_expected]
    assert ids.to_gsis([sleeper_expected], "sleeper") == [GIBBS]
    assert ids.from_gsis([GIBBS], "fantasypros") == ["22968"]
    assert ids.to_gsis(["22968"], "fantasypros") == [GIBBS]
    assert ids.from_gsis([GIBBS], "pfr") == ["GibbJa01"]
    assert ids.to_gsis(["GibbJa01"], "pfr") == [GIBBS]
    assert ids.from_gsis([GIBBS], "yahoo") == ["40059"]
    assert ids.to_gsis(["nope", None, float("nan")], "espn") == [None, None, None]
    with pytest.raises(ValueError):
        ids.to_gsis(["1"], "bogus")


def test_dst_mappings(ids: PlayerIdMap):
    assert ids.to_gsis(["KC", "LAR", "WSH"], "sleeper") == ["DST_KC", "DST_LA", "DST_WAS"]
    assert ids.to_gsis([-16012, "-16014", -16028], "espn") == ["DST_KC", "DST_LA", "DST_WAS"]
    assert ids.to_gsis(["8150", 8280], "fantasypros") == ["DST_KC", "DST_LA"]
    assert ids.from_gsis(["DST_KC"], "sleeper") == ["KC"]
    assert ids.from_gsis(["DST_KC"], "espn") == ["-16012"]
    assert ids.from_gsis(["DST_KC"], "fantasypros") == ["8150"]
    assert ids.lookup_name("Kansas City Chiefs") == "DST_KC"
    assert ids.lookup_name("Ravens Defense") == "DST_BAL"
    assert ids.lookup_name("Chiefs D/ST", position="DST") == "DST_KC"
    assert ids.lookup_name("Texans", position="DST") == "DST_HOU"
    assert ids.lookup_name("Defense", position="DST", team="SEA") == "DST_SEA"


def test_lookup_name(ids: PlayerIdMap):
    assert ids.lookup_name("Ja'Marr Chase") == "00-0036900"
    assert ids.lookup_name("JaMarr Chase", "WR", "CIN") == "00-0036900"
    assert ids.lookup_name("Jahmyr Gibbs", "RB") == GIBBS
    assert ids.lookup_name("Josh Allen", "QB") == "00-0034857"       # not the LB Josh Allen
    assert ids.lookup_name("Josh Allen") == "00-0034857"             # active/most recent wins the tie
    assert ids.lookup_name("Kenneth Walker III", "RB") == "00-0038134"
    assert ids.lookup_name("Michael Pittman Jr.", "WR") == "00-0036252"
    assert ids.lookup_name("D.J. Moore", "WR") == "00-0034827"
    assert ids.lookup_name("Patrick Mahomes II", "QB", "KC") == "00-0033873"
    assert ids.lookup_name("Hollywood Brown", "WR") == "00-0035662"  # alias table
    assert ids.lookup_name("J. Gibbs", "RB") == GIBBS                # last name + first initial
    assert ids.lookup_name("Jahmyr Gibs", "RB") == GIBBS             # difflib close match
    assert ids.lookup_name("Adrian Peterson", "RB", season=2015) == "00-0025394"
    assert ids.lookup_name("Totally Unknown Person") is None
    assert ids.lookup_name(None) is None
    assert ids.lookup_name("Jahmyr Gibbs", "QB") is None             # wrong position is rejected


def test_map_names(ids: PlayerIdMap):
    df = pd.DataFrame({"n": ["Jahmyr Gibbs", "Seattle Defense", "Ja'Marr Chase", "Nobody Here"],
                       "p": ["RB", "DEF", "WR", "WR"], "t": ["DET", "SEA", "CIN", None]})
    out = ids.map_names(df, "n", "p", "t")
    assert out.tolist() == [GIBBS, "DST_SEA", "00-0036900", None]
    assert out.index.equals(df.index)
    assert ids.name_of([GIBBS, "DST_KC", "zzz"]) == ["Jahmyr Gibbs", "Kansas City Chiefs", None]
    assert ids.info(GIBBS)["position"] == "RB" and ids.info("zzz") is None


def test_map_ids_series(ids: PlayerIdMap):
    s = pd.Series(["4429795", "-16012", None], index=[10, 11, 12])
    out = ids.map_ids(s, "espn")
    assert out.tolist() == [GIBBS, "DST_KC", None] and out.index.tolist() == [10, 11, 12]
