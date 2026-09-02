"""Tests for the platform adapters (Sleeper / ESPN / Yahoo stub / manual CSV / registry).

Everything runs offline: the Sleeper and ESPN fixtures under ``tests/ff/fixtures`` are served by
fake clients that subclass the real ones and intercept the single network method, and every
snapshot builder receives a fake id mapper (dependency injection), so nothing here needs
``ff.data.ids`` or the raw data files (tests that do use raw files skip when they are missing).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("FF_OFFLINE", "1")

from ff.config import LeagueConfig  # noqa: E402
from ff.data import espn_api, sleeper_api  # noqa: E402
from ff.data.cache import MissingResource  # noqa: E402
from ff.data.espn_api import EspnAuthError, EspnClient, EspnNotFound, fantasy_filter  # noqa: E402
from ff.data.sleeper_api import SleeperClient, players_frame  # noqa: E402
from ff.paths import RAW_DIR  # noqa: E402
from ff.platforms import espn as espn_mod  # noqa: E402
from ff.platforms import manual, registry, yahoo  # noqa: E402
from ff.platforms import sleeper as sleeper_mod  # noqa: E402
from ff.platforms.base import DRAFT_COLS, ROSTER_COLS, SCHEDULE_COLS, TEAM_COLS, TRANSACTION_COLS, LeagueSnapshot  # noqa: E402
from ff.utils import normalize_name  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("FF_OFFLINE", "1")
    monkeypatch.delenv("ESPN_S2", raising=False)
    monkeypatch.delenv("ESPN_SWID", raising=False)
    monkeypatch.delenv("YAHOO_CLIENT_ID", raising=False)
    monkeypatch.delenv("YAHOO_CLIENT_SECRET", raising=False)
    registry._ID_MAP_CACHE.clear()


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeIdMap:
    """Deterministic mapper: numeric platform ids -> ``00-<SRC><id>``; DST left to the adapters' fallback."""

    def __init__(self, names: dict[str, str] | None = None):
        self.names = names or {}
        self.calls: list[tuple] = []

    def to_gsis(self, ids, source):
        self.calls.append((source, len(list(ids)) if not isinstance(ids, list) else len(ids)))
        tag = {"sleeper": "S", "espn": "E", "yahoo": "Y"}[source]
        out = []
        for i in ids:
            s = None if i is None else str(i)
            if s and s.lstrip("-").isdigit() and int(s) > 0:
                out.append(f"00-{tag}{int(s):07d}")
            else:
                out.append(None)
        return out

    def lookup_name(self, name, position=None, team=None, season=None):
        key = normalize_name(name)
        if key in self.names:
            return self.names[key]
        if key.startswith("unknown"):
            return None
        return "00-N" + key.replace(" ", "_")


class FakeSleeperClient(SleeperClient):
    """Routes the real client's URL paths to the fixture (so method wiring is exercised)."""

    def __init__(self, fx):
        super().__init__(cache_dir=Path("/nonexistent/sleeper"))
        self.fx = fx
        self.calls: list[str] = []

    def _get(self, path, name, **kw):
        self.calls.append(path)
        fx = self.fx
        parts = path.strip("/").split("/")
        if parts[0] == "state":
            return copy.deepcopy(fx["state"])
        if parts[0] == "user":
            if len(parts) == 2:
                for u in fx["users"]:
                    if parts[1] in (u["user_id"], u["display_name"], u.get("username")):
                        return {"user_id": u["user_id"], "display_name": u["display_name"], "username": u.get("username")}
                return None
            if parts[2] == "leagues":
                return [copy.deepcopy(fx["league"])] if parts[1] in {u["user_id"] for u in fx["users"]} and parts[4] == "2026" else []
        if parts[0] == "league":
            if parts[1] != fx["league"]["league_id"]:
                return None
            if len(parts) == 2:
                return copy.deepcopy(fx["league"])
            sub = parts[2]
            if sub in ("rosters", "users", "drafts", "winners_bracket", "losers_bracket", "traded_picks"):
                return copy.deepcopy(fx[sub])
            if sub == "matchups":
                return copy.deepcopy(fx["matchups"].get(parts[3], []))
            if sub == "transactions":
                return copy.deepcopy(fx["transactions"].get(parts[3], []))
        if parts[0] == "draft":
            if parts[1] != fx["draft"]["draft_id"]:
                return None
            if len(parts) == 2:
                return copy.deepcopy(fx["draft"])
            if parts[2] == "picks":
                return copy.deepcopy(fx["picks"])
            if parts[2] == "traded_picks":
                return []
        if parts[0] == "players":
            if len(parts) == 2:
                return copy.deepcopy(fx["players"])
            if parts[2] == "trending":
                return copy.deepcopy(fx["trending_add"])
        raise KeyError(path)


class FakeEspnClient(EspnClient):
    def __init__(self, fx, cookies=None):
        super().__init__("424242", 2026, cookies=cookies if cookies is not None else {}, cache_dir=Path("/nonexistent/espn"))
        self.fx = fx
        self.calls: list[tuple] = []

    def get(self, views, *, params=None, headers=None, name=None, force=False, max_age_hours=None):
        vs = [views] if isinstance(views, str) else list(views)
        self.calls.append((vs, params, headers))
        if "kona_player_info" in vs:
            assert headers and "X-Fantasy-Filter" in headers
            flt = json.loads(headers["X-Fantasy-Filter"])
            assert flt["players"]["filterStatus"]["value"] == ["FREEAGENT", "WAIVERS"]
            return copy.deepcopy(self.fx["kona"])
        if "mTransactions2" in vs:
            return copy.deepcopy(self.fx["transactions"])
        if vs == ["mSettings"]:
            return copy.deepcopy(self.fx["settings_only"])
        return copy.deepcopy(self.fx["league"])


@pytest.fixture(scope="module")
def sleeper_fx():
    with open(FIX / "sleeper_league.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def espn_fx():
    with open(FIX / "espn_league.json") as f:
        return json.load(f)


@pytest.fixture
def sleeper_client(sleeper_fx):
    return FakeSleeperClient(copy.deepcopy(sleeper_fx))


@pytest.fixture
def espn_client(espn_fx):
    return FakeEspnClient(copy.deepcopy(espn_fx))


def _check_contract(snap: LeagueSnapshot):
    snap.validate()
    for cols, df in ((TEAM_COLS, snap.teams), (ROSTER_COLS, snap.rosters), (SCHEDULE_COLS, snap.schedule),
                     (TRANSACTION_COLS, snap.transactions), (DRAFT_COLS, snap.draft_picks), (["player_id"], snap.free_agents)):
        assert list(df.columns[:len(cols)]) == cols, (cols, list(df.columns))
    assert snap.teams["team_id"].is_unique
    assert snap.rosters["player_id"].notna().all()
    assert set(snap.rosters["team_id"]) <= set(snap.team_ids())
    assert not snap.rosters.duplicated(["team_id", "player_id"]).any()
    if not snap.schedule.empty:
        assert set(snap.schedule["home_team_id"]) | set(snap.schedule["away_team_id"]) <= set(snap.team_ids())


# ---------------------------------------------------------------------------
# Sleeper API client
# ---------------------------------------------------------------------------

def test_sleeper_client_urls_and_cache_policy(monkeypatch, tmp_path):
    calls = []

    def fake_cached_json(name, url, *, force=False, max_age_hours=24, headers=None, params=None, directory=None):
        calls.append({"name": name, "url": url, "force": force, "ttl": max_age_hours, "params": params, "dir": directory})
        return {"ok": True} if "players/nfl" not in url or "trending" in url else {"4046": {"full_name": "Patrick Mahomes"}}

    monkeypatch.setattr(sleeper_api, "cached_json", fake_cached_json)
    c = SleeperClient(cache_hours=2, cache_dir=tmp_path)
    c.get_state()
    c.get_user("someone")
    c.get_user_leagues("123", 2026)
    c.get_league("L1")
    c.get_rosters("L1")
    c.get_users("L1")
    c.get_matchups("L1", 3)
    c.get_transactions("L1", 1)
    c.get_traded_picks("L1")
    c.get_drafts("L1")
    c.get_draft("D1")
    c.get_draft_picks("D1")
    c.get_winners_bracket("L1")
    c.get_losers_bracket("L1")
    c.get_trending("add", hours=48, limit=10)
    players = c.get_players(force=True)
    urls = [x["url"] for x in calls]
    base = sleeper_api.SLEEPER_BASE
    assert urls[:3] == [f"{base}/state/nfl", f"{base}/user/someone", f"{base}/user/123/leagues/nfl/2026"]
    assert f"{base}/league/L1/matchups/3" in urls and f"{base}/league/L1/transactions/1" in urls
    assert f"{base}/draft/D1/picks" in urls and f"{base}/league/L1/winners_bracket" in urls
    trending = [x for x in calls if "trending" in x["url"]][0]
    assert trending["params"] == {"lookback_hours": 48, "limit": 10}
    league_call = [x for x in calls if x["url"].endswith("/league/L1")][0]
    assert league_call["ttl"] == 2 and league_call["dir"] == tmp_path
    pl = [x for x in calls if x["url"].endswith("/players/nfl")][0]
    assert pl["ttl"] == sleeper_api.PLAYERS_MAX_AGE_HOURS and pl["dir"] == RAW_DIR and pl["force"] is True and pl["name"] == "sleeper_players.json"
    assert players["4046"]["full_name"] == "Patrick Mahomes"
    with pytest.raises(ValueError):
        c.get_trending("bogus")


def test_sleeper_client_missing_resource(monkeypatch, tmp_path):
    def boom(name, url, **kw):
        raise MissingResource(url)

    monkeypatch.setattr(sleeper_api, "cached_json", boom)
    c = SleeperClient(cache_dir=tmp_path)
    assert c.get_league("nope") is None
    assert c.get_rosters("nope") == [] and c.get_matchups("nope", 1) == [] and c.get_players() == {}


def test_players_frame(sleeper_fx):
    df = players_frame(sleeper_fx["players"])
    assert {"sleeper_id", "name", "position", "team", "active", "search_rank", "gsis_id"} <= set(df.columns)
    assert (df["position"] == "DEF").sum() >= 12
    assert not df["sleeper_id"].duplicated().any()
    idp = sleeper_fx["meta"]["extras"]["idp"]
    assert idp not in set(df["sleeper_id"])  # fantasy_only drops IDP


# ---------------------------------------------------------------------------
# Sleeper adapter
# ---------------------------------------------------------------------------

def test_config_from_sleeper(sleeper_client):
    cfg = sleeper_mod.config_from_sleeper("999000111222333444", client=sleeper_client, platform={"sleeper_username": "owner3"})
    assert cfg.teams == 12 and cfg.platform.platform == "sleeper" and cfg.platform.league_id == "999000111222333444"
    assert cfg.roster.slots["K"] == 1 and cfg.roster.slots["DEF"] == 1 and cfg.roster.slots["IR"] == 1 and cfg.roster.slots["FLEX"] == 2
    assert cfg.waiver_type == "faab" and cfg.faab_budget == 100
    assert cfg.playoffs.start_week == 15 and cfg.regular_season_weeks == 14 and cfg.playoffs.teams == 6
    assert cfg.draft.type == "snake" and cfg.draft.rounds == 11  # from the draft object
    assert cfg.platform.sleeper_username == "owner3" and cfg.scoring["rec"] == 1.0 and cfg.scoring_preset == "ppr"
    assert set(k for k, v in cfg.scoring.items() if v) <= set(sleeper_client.fx["league"]["scoring_settings"])
    assert cfg.scoring["pass_int"] == -1.0 and cfg.scoring["fgm_50p"] == 0.0  # this league scores fgm_50_59/fgm_60p instead
    with pytest.raises(LookupError):
        sleeper_mod.config_from_sleeper("does-not-exist", client=sleeper_client)


def test_snapshot_from_sleeper(sleeper_client, sleeper_fx):
    idm = FakeIdMap()
    snap = sleeper_mod.snapshot_from_sleeper("999000111222333444", username="owner3", id_map=idm, client=sleeper_client)
    _check_contract(snap)
    fx = sleeper_fx
    meta = fx["meta"]
    assert snap.season == 2026 and snap.week == 2
    # teams
    assert len(snap.teams) == 12 and snap.teams["team_id"].tolist() == [str(i) for i in range(1, 13)]
    t = snap.teams.set_index("team_id")
    u3 = [u for u in fx["users"] if u["display_name"] == "owner3"][0]
    r3 = [r for r in fx["rosters"] if r["owner_id"] == u3["user_id"]][0]
    assert t.loc[str(r3["roster_id"]), "team_name"] == "The Gibbs Stans" and t.loc[str(r3["roster_id"]), "owner"] == "owner3"
    assert snap.my_team_id == str(r3["roster_id"]) and snap.config.platform.my_team_id == snap.my_team_id
    assert snap.config.draft.my_pick == fx["draft"]["draft_order"][u3["user_id"]]
    assert t.loc["1", "faab_left"] == 83 and (t["wins"] + t["losses"]).eq(1).all()
    assert (t["points_for"] > 0).all() and abs(t["points_for"].sum() - t["points_against"].sum()) < 1e-6
    # rosters / slots
    ro = snap.rosters
    r1 = ro[ro["team_id"] == "1"]
    assert r1["slot"].value_counts().to_dict()["IR"] == 1 and r1.loc[r1["slot"] == "IR", "platform_id"].iloc[0] == meta["ir_player"]
    r2 = ro[ro["team_id"] == "2"]
    assert r2.loc[r2["slot"] == "TAXI", "platform_id"].iloc[0] == meta["taxi_player"]
    lineup = [p for p in fx["league"]["roster_positions"] if p not in ("BN", "IR")]
    fr1 = [r for r in fx["rosters"] if r["roster_id"] == 1][0]
    for sid, slot in zip(fr1["starters"], lineup):
        assert r1.loc[r1["platform_id"] == sid, "slot"].iloc[0] == slot
    assert (r1["slot"] == "BN").sum() == len(fr1["players"]) - len(fr1["starters"]) - 1
    r3rows = ro[ro["team_id"] == "3"]
    assert (r3rows["slot"] == "FLEX").sum() == 1  # second FLEX empty ('0')
    dst_rows = ro[ro["slot"] == "DEF"]
    assert len(dst_rows) == 12 and dst_rows["player_id"].str.match(r"^DST_[A-Z]{2,3}$").all() and (dst_rows["position"] == "DST").all()
    assert ro[ro["slot"] == "K"]["position"].eq("K").all()
    assert snap.unmapped_players == []
    assert set(ro.loc[ro["platform_id"] == meta["waiver_add"], "acquired"]) == {"waiver"}
    assert (ro["acquired"] == "draft").sum() > 100
    # schedule
    sc = snap.schedule
    assert sorted(sc["week"].unique()) == list(range(1, 15)) and (sc.groupby("week").size() == 6).all()
    assert not sc["playoff"].any()
    w1, w2 = sc[sc["week"] == 1], sc[sc["week"] == 2]
    assert w1["home_score"].notna().all() and w2["home_score"].isna().all()
    for w in (1, 2, 14):
        sub = sc[sc["week"] == w]
        assert sorted(sub["home_team_id"].tolist() + sub["away_team_id"].tolist(), key=int) == [str(i) for i in range(1, 13)]
    assert snap.opponent_of(week=2) is not None and snap.opponent_of(week=2) != snap.my_team_id
    # free agents
    fa = snap.free_agents
    assert not fa.empty and fa["player_id"].is_unique
    assert not set(fa["player_id"]) & snap.rostered_ids()
    assert not set(fa["platform_id"]) & set(ro["platform_id"])
    ex = meta["extras"]
    assert not {ex["inactive"], ex["noteam"], ex["lowrank"], ex["idp"]} & set(fa["platform_id"])
    assert set(meta["fa_cands"][1:]) <= set(fa["platform_id"])
    fa_dst = fa[fa["position"] == "DST"]
    assert len(fa_dst) == 2 and fa_dst["player_id"].str.startswith("DST_").all()
    ranks = fa["search_rank"].dropna().tolist()
    assert ranks == sorted(ranks)
    # transactions
    tx = snap.transactions
    assert set(tx["week"]) == {1}
    wv = tx[tx["type"] == "waiver"]
    assert len(wv) == 1 and wv["faab_bid"].iloc[0] == 17 and wv["team_id"].iloc[0] == "1" and wv["platform_id"].iloc[0] == meta["waiver_add"]
    assert "1400000000000000002" not in set(tx["transaction_id"])  # failed claim dropped
    tr = tx[tx["type"] == "trade"]
    assert len(tr) == 4 and set(tr["direction"]) == {"in", "out"} and set(tr["team_id"]) == {"5", "6"}
    assert (tx[tx["type"] == "add"]["faab_bid"].isna()).all() and (tx["type"] == "drop").sum() >= 3
    # draft
    dp = snap.draft_picks
    assert len(dp) == 132 and dp["pick_no"].tolist() == list(range(1, 133)) and dp["round"].max() == 11
    assert set(dp["team_id"]) == set(snap.team_ids()) and dp["player_id"].str.startswith("00-S").all()
    assert idm.calls and all(src == "sleeper" for src, _ in idm.calls)


def test_snapshot_from_sleeper_cfg_and_overrides(sleeper_client, sleeper_fx):
    cfg = sleeper_mod.config_from_sleeper("999000111222333444", client=sleeper_client)
    cfg.platform.my_team_id = "7"
    snap = sleeper_mod.snapshot_from_sleeper(cfg, week=1, id_map=FakeIdMap(), client=sleeper_client, include_free_agents=False,
                                             include_future_playoffs=True, transaction_weeks=1)
    _check_contract(snap)
    assert snap.my_team_id == "7" and snap.week == 1 and snap.free_agents.empty
    sc = snap.schedule
    assert sc["week"].max() == 17 and sc.loc[sc["week"] >= 15, "playoff"].all() and not sc.loc[sc["week"] < 15, "playoff"].any()
    assert sc.loc[sc["week"] == 1, "home_score"].notna().all()  # week 1 has points -> recorded even as the current week
    assert set(snap.transactions["week"]) == {1}
    # my_team_name fallback and unknown username
    cfg2 = sleeper_mod.config_from_sleeper("999000111222333444", client=sleeper_client)
    cfg2.platform.my_team_name = "the gibbs stans"
    snap2 = sleeper_mod.snapshot_from_sleeper(cfg2, id_map=FakeIdMap(), client=sleeper_client, include_free_agents=False)
    assert snap2.my_team_id == snap2.teams.loc[snap2.teams["team_name"] == "The Gibbs Stans", "team_id"].iloc[0]
    cfg3 = sleeper_mod.config_from_sleeper("999000111222333444", client=sleeper_client)
    snap3 = sleeper_mod.snapshot_from_sleeper(cfg3, username="nobody-here", id_map=FakeIdMap(), client=sleeper_client, include_free_agents=False)
    assert snap3.my_team_id is None


def test_sleeper_unmapped_players_kept_as_placeholders(sleeper_client):
    class NoneMap(FakeIdMap):
        def to_gsis(self, ids, source):
            return [None for _ in ids]

    snap = sleeper_mod.snapshot_from_sleeper("999000111222333444", id_map=NoneMap(), client=sleeper_client, include_free_agents=False)
    ro = snap.rosters
    assert ro.loc[ro["slot"] != "DEF", "player_id"].str.startswith("sleeper_").all()
    assert ro.loc[ro["slot"] == "DEF", "player_id"].str.startswith("DST_").all()  # DST fallback still works
    assert len(snap.unmapped_players) == ro.loc[ro["slot"] != "DEF", "platform_id"].nunique()


def test_align_roster_slots_edge_cases():
    rp = ["QB", "RB", "WR", "FLEX", "BN", "BN", "IR"]
    r = {"roster_id": 1, "starters": ["10", "0", "30", "40"], "players": ["10", "30", "40", "50", "60"], "reserve": ["60"], "taxi": None}
    out = dict(sleeper_mod.align_roster_slots(r, rp))
    assert out == {"10": "QB", "30": "WR", "40": "FLEX", "50": "BN", "60": "IR"}
    # too many starters -> extras become BN; taxi id missing from players still listed
    r2 = {"roster_id": 2, "starters": ["1", "2", "3", "4", "5"], "players": ["1", "2", "3", "4", "5"], "taxi": ["9"]}
    out2 = dict(sleeper_mod.align_roster_slots(r2, rp))
    assert out2["5"] == "BN" and out2["9"] == "TAXI"
    assert sleeper_mod.align_roster_slots({"roster_id": 3, "players": None, "starters": None}, rp) == []


def test_sleeper_week_and_schedule_helpers():
    league = {"season": "2026", "settings": {"leg": 5, "last_scored_leg": 4}}
    assert sleeper_mod.sleeper_week({"season": "2026", "week": 7}, league) == 7
    assert sleeper_mod.sleeper_week({"season": "2027", "week": 1}, league) == 4
    assert sleeper_mod.sleeper_week(None, league) == 4
    ms = {1: [{"roster_id": 1, "matchup_id": 1, "points": 100.0}, {"roster_id": 2, "matchup_id": 1, "points": 90.0},
              {"roster_id": 3, "matchup_id": None, "points": 0.0}],
          2: [{"roster_id": 1, "matchup_id": 1, "points": 0.0}, {"roster_id": 2, "matchup_id": 1, "points": 0.0}],
          15: [{"roster_id": 1, "matchup_id": 1, "points": 0.0}, {"roster_id": 2, "matchup_id": 1, "points": 0.0}]}
    sc = sleeper_mod.build_schedule(ms, current_week=2, playoff_start=15, playoff_end=17)
    assert len(sc) == 2 and sc.loc[sc["week"] == 1, "home_score"].iloc[0] == 100.0 and np.isnan(sc.loc[sc["week"] == 2, "home_score"].iloc[0])
    sc2 = sleeper_mod.build_schedule(ms, current_week=15, playoff_start=15, playoff_end=17)
    assert len(sc2) == 3 and sc2.loc[sc2["week"] == 15, "playoff"].iloc[0]


def test_discover_leagues(sleeper_client):
    df = sleeper_mod.discover_leagues("owner1", 2026, client=sleeper_client)
    assert len(df) == 1 and df.iloc[0]["league_id"] == "999000111222333444" and df.iloc[0]["num_teams"] == 12
    assert df.iloc[0]["scoring"] == "ppr" and df.iloc[0]["waiver_type"] == "faab" and not df.iloc[0]["superflex"]
    with pytest.raises(LookupError):
        sleeper_mod.discover_leagues("ghost", 2026, client=sleeper_client)
    assert sleeper_mod.discover_leagues("owner1", 2019, client=sleeper_client).empty


# ---------------------------------------------------------------------------
# ESPN API client
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text or json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, cookies=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "cookies": cookies})
        return self.responses.pop(0)


def test_espn_client_requests_and_errors(tmp_path):
    sess = _Session([_Resp(200, {"settings": {"name": "x"}}), _Resp(200, {"players": []}), _Resp(401, {"messages": ["nope"]}),
                     _Resp(404, {"messages": ["Not Found"]}), _Resp(200, [{"settings": {"name": "hist"}}])])
    c = EspnClient(12345, 2026, cookies={"espn_s2": "abc", "swid": "1234-5678"}, cache_dir=tmp_path, session=sess)
    assert c.cookies == {"espn_s2": "abc", "SWID": "{1234-5678}"}
    assert c.league_url.endswith("/seasons/2026/segments/0/leagues/12345")
    data = c.get(["mSettings", "mTeam"])
    assert data["settings"]["name"] == "x"
    call = sess.calls[0]
    assert call["params"] == [("view", "mSettings"), ("view", "mTeam")] and call["cookies"]["SWID"] == "{1234-5678}"
    assert c.get(["mSettings", "mTeam"])["settings"]["name"] == "x" and len(sess.calls) == 1  # cache hit
    fas = c.get_free_agents(scoring_period=3, limit=50)
    assert fas == []
    call = sess.calls[1]
    flt = json.loads(call["headers"]["X-Fantasy-Filter"])
    assert flt["players"]["limit"] == 50 and flt["players"]["filterSlotIds"]["value"] == espn_api.DEFAULT_FA_SLOTS
    assert ("scoringPeriodId", 3) in call["params"] and ("view", "kona_player_info") in call["params"]
    with pytest.raises(EspnAuthError, match="ESPN_S2"):
        c.get("mTeam", force=True)
    with pytest.raises(EspnNotFound):
        c.get("mTeam", force=True)
    hist = EspnClient(12345, 2017, cookies={}, cache_dir=tmp_path, session=sess)
    assert hist.league_url.endswith("/leagueHistory/12345")
    assert hist.get("mSettings")["settings"]["name"] == "hist" and ("seasonId", 2017) in sess.calls[-1]["params"]


def test_espn_static_helpers():
    assert espn_api.espn_team(14) == "LA" and espn_api.espn_team(28) == "WAS" and espn_api.espn_team(0) is None
    assert espn_api.espn_dst_id("KC") == -16012 and espn_api.slot_name(23) == "FLEX" and espn_api.slot_name(7) == "SUPER_FLEX"
    assert espn_api.slot_name(None) == "BN" and espn_api.position_name(16) == "DST"
    f = fantasy_filter(limit=10)
    assert f["players"]["filterStatus"]["value"] == ["FREEAGENT", "WAIVERS"] and f["players"]["sortPercOwned"]["sortAsc"] is False
    assert "filterStatus" not in fantasy_filter(statuses=())["players"]
    assert registry.espn_team_from_dst_id(-16012) == "KC" and registry.espn_team_from_dst_id(4429795) is None


# ---------------------------------------------------------------------------
# ESPN adapter
# ---------------------------------------------------------------------------

def test_config_from_espn(espn_client):
    cfg = espn_mod.config_from_espn(424242, 2026, client=espn_client, platform={"my_team_name": "Bench Warmers"})
    assert cfg.teams == 4 and cfg.platform.platform == "espn" and cfg.platform.league_id == "424242"
    assert cfg.scoring["rec"] == 1.0 and cfg.scoring["fgm_20_29"] == 3 and cfg.scoring["pts_allow_0"] == 5
    assert cfg.roster.slots == {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "DEF": 1, "K": 1, "BN": 2, "IR": 1}
    assert cfg.regular_season_weeks == 3 and cfg.playoffs.teams == 2 and cfg.playoffs.start_week == 4
    assert cfg.waiver_type == "faab" and cfg.faab_budget == 100
    assert cfg.draft.type == "snake" and cfg.draft.rounds == 11 and cfg.platform.my_team_name == "Bench Warmers"
    # preset-only keys the league never configured are zeroed (no phantom DST tiers / bonuses)
    assert cfg.scoring["pts_allow_1_6"] == 0 and cfg.scoring["pts_allow_14_20"] == 0 and cfg.scoring["fgm_50p"] == 5
    assert cfg.scoring["pass_int"] == -2 and cfg.scoring["sack"] == 1 and cfg.scoring["safe"] == 0 and cfg.scoring["st_td"] == 0
    assert espn_mod.espn_scoring_keys(espn_client.fx["settings_only"]["settings"]) >= {"fgm_0_19", "fgm_20_29", "fgm_30_39", "rec", "pts_allow_0"}
    # explicit scoring overrides win and are not zeroed
    cfg2 = espn_mod.config_from_espn(424242, 2026, client=espn_client, scoring={"bonus_rec_te": 0.5})
    assert cfg2.scoring["bonus_rec_te"] == 0.5 and cfg2.is_te_premium()


def test_snapshot_from_espn(espn_client, espn_fx):
    cfg = espn_mod.config_from_espn(424242, 2026, client=espn_client)
    cfg.platform.my_team_id = "1"
    idm = FakeIdMap()
    snap = espn_mod.snapshot_from_espn(cfg, id_map=idm, client=espn_client)
    _check_contract(snap)
    assert snap.season == 2026 and snap.week == 2 and snap.my_team_id == "1"
    t = snap.teams.set_index("team_id")
    assert list(t.index) == ["1", "2", "3", "4"] and t.loc["1", "owner"] == "alice" and t.loc["3", "owner"] == "carol, carol2"
    assert t.loc["1", "faab_left"] == 88 and t.loc["2", "faab_left"] == 100 and t.loc["1", "wins"] == 1 and t.loc["2", "losses"] == 1
    assert t.loc["1", "points_for"] == 131.2 and t.loc["1", "waiver_priority"] == 1 and pd.isna(t.loc["4", "owner"])
    ro = snap.rosters
    r1 = ro[ro["team_id"] == "1"].set_index("name")
    assert r1.loc["Josh Allen", "slot"] == "QB" and r1.loc["Puka Nacua", "slot"] == "FLEX" and r1.loc["Brandon Aubrey", "slot"] == "K"
    assert r1.loc["Chiefs D/ST", "slot"] == "DEF" and r1.loc["Chiefs D/ST", "player_id"] == "DST_KC" and r1.loc["Chiefs D/ST", "position"] == "DST"
    assert r1.loc["Chase Brown", "slot"] == "BN" and r1.loc["Rashee Rice", "slot"] == "IR"
    assert r1.loc["Puka Nacua", "acquired"] == "trade" and r1.loc["Brandon Aubrey", "acquired"] == "add" and r1.loc["Josh Allen", "acquired"] == "draft"
    assert r1.loc["Josh Allen", "player_id"] == "00-E3918298" and r1.loc["Josh Allen", "nfl_team"] == "BUF" and r1.loc["Puka Nacua", "nfl_team"] == "LA"
    assert snap.unmapped_players == [] and len(ro) == 44
    sc = snap.schedule
    assert len(sc) == 7 and sc["week"].tolist() == [1, 1, 2, 2, 3, 3, 4]
    assert sc.loc[sc["week"] == 1, "home_score"].tolist() == [131.2, 120.0] and sc.loc[sc["week"] >= 2, "home_score"].isna().all()
    assert sc.loc[sc["week"] == 4, "playoff"].all() and not sc.loc[sc["week"] < 4, "playoff"].any()
    assert "LOSERS_CONSOLATION_LADDER" not in set(sc["tier"])
    assert snap.opponent_of("1", 2) == "3"
    fa = snap.free_agents
    assert len(fa) == 6 and "00-E4362238" not in set(fa["player_id"])  # Chase Brown is rostered
    assert {"DST_DEN", "DST_PHI"} <= set(fa["player_id"]) and fa["pct_owned"].tolist() == sorted(fa["pct_owned"], reverse=True)
    assert fa.loc[fa["player_id"] == "DST_DEN", "position"].iloc[0] == "DST" and fa.loc[fa["player_id"] == "DST_DEN", "team"].iloc[0] == "DEN"
    tx = snap.transactions
    assert set(tx["transaction_id"]) == {"tx1", "tx2", "tx5"}
    wv = tx[tx["transaction_id"] == "tx1"]
    assert set(wv["type"]) == {"waiver", "drop"} and wv.loc[wv["type"] == "waiver", "faab_bid"].iloc[0] == 12 and wv.loc[wv["type"] == "waiver", "team_id"].iloc[0] == "1"
    tr = tx[tx["transaction_id"] == "tx2"]
    assert (tr["type"] == "trade").all() and set(tr["team_id"]) == {"1", "2"} and set(tr["direction"]) == {"in"}
    assert tx.loc[tx["transaction_id"] == "tx5", "week"].tolist() == [2, 2]
    dp = snap.draft_picks
    assert len(dp) == 39 and dp["pick_no"].tolist() == list(range(1, 40)) and dp.loc[dp["pick_no"] == 1, "team_id"].iloc[0] == "2"
    assert snap.config.draft.my_pick == 2 and snap.config.platform.my_team_id == "1"
    assert idm.calls and all(src == "espn" for src, _ in idm.calls)


def test_espn_my_team_resolution(espn_client):
    cfg = espn_mod.config_from_espn(424242, 2026, client=espn_client)
    cfg.platform.my_team_name = "bnch"
    snap = espn_mod.snapshot_from_espn(cfg, id_map=FakeIdMap(), client=espn_client)
    assert snap.my_team_id == "3"
    # SWID cookie owner
    cfg2 = espn_mod.config_from_espn(424242, 2026, client=espn_client)
    cfg2.platform.espn_s2, cfg2.platform.swid = "s2", "a1b2c3d4-0000-0000-0000-000000000002"
    c2 = FakeEspnClient(espn_client.fx, cookies=cfg2.platform.espn_cookies())
    snap2 = espn_mod.snapshot_from_espn(cfg2, id_map=FakeIdMap(), client=c2)
    assert snap2.my_team_id == "2"
    cfg3 = espn_mod.config_from_espn(424242, 2026, client=espn_client)
    snap3 = espn_mod.snapshot_from_espn(cfg3, id_map=FakeIdMap(), client=espn_client, week=1)
    assert snap3.my_team_id is None and snap3.week == 1
    assert snap3.schedule.loc[snap3.schedule["week"] == 1, "home_score"].notna().all()


def test_espn_builders_on_empty_payloads():
    idm = FakeIdMap()
    assert espn_mod.build_teams({}).empty and espn_mod.build_rosters({}, idm)[0].empty
    assert espn_mod.build_schedule({}, 1).empty and espn_mod.build_free_agents([], set(), idm).empty
    assert espn_mod.build_transactions({}, idm).empty and espn_mod.build_draft_picks({}, idm).empty
    assert list(espn_mod.build_transactions({}, idm).columns[:5]) == TRANSACTION_COLS


# ---------------------------------------------------------------------------
# Manual CSV adapter
# ---------------------------------------------------------------------------

def test_snapshot_from_example_csv():
    cfg = LeagueConfig.preset("ppr")
    cfg.platform.platform = "manual"
    idm = FakeIdMap()
    snap = manual.snapshot_from_csv(cfg, ROOT / "configs" / "rosters.example.csv", id_map=idm)
    _check_contract(snap)
    assert len(snap.teams) == 12 and len(snap.rosters) == 180 and (snap.rosters.groupby("team_id").size() == 15).all()
    assert snap.my_team_id == "1" and snap.week == 1 and snap.season == 2026
    ro = snap.rosters
    assert ro["slot"].value_counts().to_dict() == {"BN": 72, "RB": 24, "WR": 24, "QB": 12, "TE": 12, "FLEX": 12, "K": 12, "DEF": 12}
    assert ro.loc[ro["slot"] == "DEF", "player_id"].str.match(r"^DST_[A-Z]{2,3}$").all()
    assert "DST_DEN" in set(ro["player_id"]) and ro.loc[ro["player_id"] == "DST_DEN", "position"].iloc[0] == "DST"
    assert ro.loc[ro["slot"] != "DEF", "player_id"].str.startswith("00-N").all() and snap.unmapped_players == []
    sc = snap.schedule
    assert sorted(sc["week"].unique()) == list(range(1, 15))
    for w, sub in sc.groupby("week"):
        assert sorted(sub["home_team_id"].tolist() + sub["away_team_id"].tolist()) == sorted(snap.team_ids())
    assert sc["home_score"].isna().all() and not sc["playoff"].any()
    assert (snap.teams["wins"] == 0).all() and (snap.teams["faab_left"] == 100).all()
    assert snap.teams.loc[snap.teams["team_id"] == "1", "team_name"].iloc[0] == "Gridiron Gang"


def test_manual_with_schedule_standings_and_unmapped(tmp_path):
    rosters = tmp_path / "rosters.csv"
    rosters.write_text(
        "team_id,team_name,player,position,team\n"
        "A,Alpha,Josh Allen,QB,BUF\nA,Alpha,Bijan Robinson,RB,ATL\nA,Alpha,Jahmyr Gibbs,RB,DET\nA,Alpha,Puka Nacua,WR,LAR\n"
        "A,Alpha,Ja'Marr Chase,WR,CIN\nA,Alpha,Trey McBride,TE,ARI\nA,Alpha,Unknown Player,WR,KC\nA,Alpha,Brandon Aubrey,K,DAL\n"
        "A,Alpha,Ravens Defense,D/ST,\nA,Alpha,Chase Brown,RB,CIN\n"
        "B,Bravo,Lamar Jackson,QB,BAL\nB,Bravo,Saquon Barkley,RB,PHI\nB,Bravo,CeeDee Lamb,WR,DAL\nB,Bravo,Kansas City Chiefs,DEF,KC\n"
        "C,Charlie,Jalen Hurts,QB,PHI\nC,Charlie,Derrick Henry,RB,BAL\n")
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("week,home_team_id,away_team_id,home_score,away_score,playoff\n1,A,B,120.5,99.0,0\n1,C,A,,,0\n2,A,C,,,\n2,B,C,,,\n")
    standings = tmp_path / "standings.csv"
    standings.write_text("team_id,faab_left,waiver_priority\nA,55,3\nB,100,1\n")
    cfg = LeagueConfig.preset("half_ppr", teams=3)
    cfg.platform.my_team_name = "bravo"
    snap = manual.snapshot_from_csv(cfg, rosters, schedule_csv=schedule, standings_csv=standings, id_map=FakeIdMap())
    _check_contract(snap)
    assert snap.my_team_id == "B" and snap.week == 2
    assert snap.unmapped_players == ["Unknown Player"]
    ro = snap.rosters
    a = ro[ro["team_id"] == "A"].set_index("name")
    assert a.loc["Unknown Player", "player_id"].startswith("manual_") and a.loc["Ravens Defense", "player_id"] == "DST_BAL"
    assert a.loc["Puka Nacua", "nfl_team"] == "LA"
    # auto slots: QB RB RB WR WR TE FLEX K DEF, then bench
    assert a.loc["Josh Allen", "slot"] == "QB" and a.loc["Bijan Robinson", "slot"] == "RB" and a.loc["Jahmyr Gibbs", "slot"] == "RB"
    assert a.loc["Puka Nacua", "slot"] == "WR" and a.loc["Trey McBride", "slot"] == "TE" and a.loc["Unknown Player", "slot"] == "FLEX"
    assert a.loc["Brandon Aubrey", "slot"] == "K" and a.loc["Ravens Defense", "slot"] == "DEF" and a.loc["Chase Brown", "slot"] == "BN"
    t = snap.teams.set_index("team_id")
    assert t.loc["A", "wins"] == 1 and t.loc["B", "losses"] == 1 and t.loc["A", "points_for"] == 120.5 and t.loc["C", "wins"] == 0
    assert t.loc["A", "faab_left"] == 55 and t.loc["B", "waiver_priority"] == 1 and t.loc["C", "faab_left"] == 100
    assert len(snap.schedule) == 4 and snap.schedule["playoff"].dtype == bool
    with pytest.raises(ValueError):
        manual.read_rosters_csv(schedule)  # wrong columns


def test_round_robin_schedule_properties():
    ids = [str(i) for i in range(1, 13)]
    sc = manual.round_robin_schedule(ids, 14, seed=1)
    assert (sc.groupby("week").size() == 6).all() and sorted(sc["week"].unique()) == list(range(1, 15))
    for _, sub in sc.groupby("week"):
        assert sorted(sub["home_team_id"].tolist() + sub["away_team_id"].tolist()) == sorted(ids)
    pairs = {frozenset((a, b)) for a, b in zip(sc.loc[sc["week"] <= 11, "home_team_id"], sc.loc[sc["week"] <= 11, "away_team_id"])}
    assert len(pairs) == 66  # every pairing exactly once in the first full cycle
    odd = manual.round_robin_schedule(["a", "b", "c"], 3, seed=None)
    assert (odd.groupby("week").size() == 1).all() and len(odd) == 3
    assert manual.normalize_slot("W/R/T") == "FLEX" and manual.normalize_slot("d/st") == "DEF" and manual.normalize_slot("") is None


# ---------------------------------------------------------------------------
# Registry / cache / id-map fallback
# ---------------------------------------------------------------------------

def test_registry_dispatch_and_cache(tmp_path, monkeypatch):
    cfg = LeagueConfig.preset("ppr")
    cfg.platform.platform = "manual"
    idm = FakeIdMap()
    snap = registry.load_snapshot(cfg, id_map=idm, cache_dir=tmp_path, rosters_csv=ROOT / "configs" / "rosters.example.csv")
    p = registry.snapshot_cache_path(cfg, snap.week, tmp_path)
    assert p.exists() and p.name == "manual_local_w1.pkl"
    assert isinstance(registry.load_cached_snapshot(cfg, cache_dir=tmp_path), LeagueSnapshot)
    assert registry.load_cached_snapshot(cfg, week=7, cache_dir=tmp_path) is None

    def boom(*a, **k):
        raise AssertionError("builder must not run on a cache hit")

    monkeypatch.setitem(registry._BUILDERS, "manual", boom)
    cached = registry.load_snapshot(cfg, id_map=idm, cache_dir=tmp_path)
    assert cached.my_team_id == snap.my_team_id and len(cached.rosters) == 180
    with pytest.raises(AssertionError):
        registry.load_snapshot(cfg, id_map=idm, cache_dir=tmp_path, refresh=True)
    with pytest.raises(AssertionError):
        registry.load_snapshot(cfg, id_map=idm, cache_dir=tmp_path, max_age_hours=0)
    cfg.platform.platform = "nope"
    with pytest.raises(ValueError):
        registry.build_snapshot(cfg, id_map=idm)


def test_registry_sleeper_and_espn_dispatch(sleeper_client, espn_client, tmp_path):
    cfg = sleeper_mod.config_from_sleeper("999000111222333444", client=sleeper_client)
    snap = registry.load_snapshot(cfg, id_map=FakeIdMap(), cache_dir=tmp_path, client=sleeper_client, username="owner3", include_free_agents=False)
    assert snap.config.platform.platform == "sleeper" and snap.my_team_id is not None
    assert registry.snapshot_cache_path(cfg, snap.week, tmp_path).exists()
    ecfg = espn_mod.config_from_espn(424242, 2026, client=espn_client)
    esnap = registry.load_snapshot(ecfg, id_map=FakeIdMap(), cache_dir=tmp_path, client=espn_client, cache=False)
    assert esnap.season == 2026 and not registry.snapshot_cache_path(ecfg, esnap.week, tmp_path).exists()


def test_registry_map_platform_ids_dst_fallback():
    idm = FakeIdMap()
    assert registry.map_platform_ids(["4046", "KC", "LAR", None], "sleeper", idm) == ["00-S0004046", "DST_KC", "DST_LA", None]
    assert registry.map_platform_ids(["4429795", "-16012", -16028], "espn", idm) == ["00-E4429795", "DST_KC", "DST_WAS"]
    assert registry.map_platform_ids([], "espn", idm) == []


def test_resolve_id_map_prefers_injected_and_falls_back(monkeypatch):
    idm = FakeIdMap()
    assert registry.resolve_id_map(idm) is idm
    fake_local = FakeIdMap({"x": "y"})
    monkeypatch.setattr(registry.LocalIdMap, "load", classmethod(lambda cls, *a, **k: fake_local))
    import builtins
    real_import = builtins.__import__

    def no_ids(name, *a, **k):
        if name == "ff.data.ids":
            raise ImportError("ids missing")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_ids)
    registry._ID_MAP_CACHE.clear()
    assert registry.resolve_id_map() is fake_local
    assert registry.resolve_id_map() is fake_local  # cached


@pytest.mark.skipif(not (RAW_DIR / "roster_weekly_2026.parquet").exists(), reason="roster_weekly_2026 not cached")
def test_local_id_map_real_rosters():
    m = registry.LocalIdMap.load()
    assert len(m) > 2000
    assert m.to_gsis(["4046"], "sleeper") == ["00-0033873"]
    assert m.to_gsis(["KC", "-16012"], "sleeper")[0] == "DST_KC" and m.to_gsis(["-16012"], "espn") == ["DST_KC"]
    assert m.to_gsis(["3139477"], "espn") == ["00-0033873"] and m.to_gsis([3139477.0], "espn") == ["00-0033873"]
    assert m.lookup_name("Patrick Mahomes", "QB", "KC") == "00-0033873" and m.lookup_name("Patrick Mahomes") == "00-0033873"
    assert m.lookup_name("Chiefs D/ST", "DST") == "DST_KC" and m.lookup_name("Kansas City Chiefs", "DEF", "KC") == "DST_KC"
    assert m.lookup_name("Nobody Realname", "WR") is None
    assert m.from_gsis(["00-0033873"], "sleeper") == ["4046"]
    # the example rosters resolve almost entirely through the fallback map
    df = pd.read_csv(ROOT / "configs" / "rosters.example.csv")
    ids, unmapped = manual.map_roster_players(manual.read_rosters_csv(ROOT / "configs" / "rosters.example.csv"), m)
    assert len(unmapped) <= 3, unmapped
    assert len(set(ids)) == len(df)


# ---------------------------------------------------------------------------
# Yahoo stub
# ---------------------------------------------------------------------------

def test_yahoo_requires_credentials(tmp_path):
    cfg = LeagueConfig.preset("ppr")
    cfg.platform.platform, cfg.platform.league_id = "yahoo", "12345"
    client = yahoo.YahooClient(token_file=tmp_path / "token.json")
    assert not client.has_credentials() and not client.has_token()
    with pytest.raises(NotImplementedError, match="YAHOO_CLIENT_ID"):
        yahoo.snapshot_from_yahoo(cfg, client=client)
    with pytest.raises(NotImplementedError):
        registry.build_snapshot(cfg, client=client)
    with pytest.raises(yahoo.YahooAuthError):
        client.authorization_url()
    c2 = yahoo.YahooClient(client_id="cid", client_secret="sec", token_file=tmp_path / "token.json")
    url = c2.authorization_url(state="xyz")
    assert url.startswith(yahoo.YAHOO_AUTH_URL) and "client_id=cid" in url and "redirect_uri=oob" in url and "state=xyz" in url
    with pytest.raises(yahoo.YahooAuthError, match="No Yahoo token"):
        c2.access_token()


def test_yahoo_flatten_and_config():
    raw = {"league": [{"league_key": "449.l.1", "name": "Y League", "num_teams": 10, "current_week": "3"},
                      {"settings": [{"uses_faab": "1", "num_playoff_teams": "4", "playoff_start_week": "15", "is_auction_draft": "0",
                                     "roster_positions": [{"roster_position": {"position": "QB", "count": 1}}, {"roster_position": {"position": "W/R/T", "count": 1}},
                                                          {"roster_position": {"position": "RB", "count": 2}}, {"roster_position": {"position": "BN", "count": 5}},
                                                          {"roster_position": {"position": "DEF", "count": 1}}, {"roster_position": {"position": "IR", "count": 1}}],
                                     "stat_categories": {"stats": [{"stat": {"stat_id": 4, "name": "Passing Yards", "position_type": "O"}},
                                                                   {"stat": {"stat_id": 11, "name": "Receptions", "position_type": "O"}},
                                                                   {"stat": {"stat_id": 33, "name": "Interception", "position_type": "DT"}},
                                                                   {"stat": {"stat_id": 16, "name": "2-Point Conversions", "position_type": "O"}}]},
                                     "stat_modifiers": {"stats": [{"stat": {"stat_id": 4, "value": "0.04"}}, {"stat": {"stat_id": 11, "value": "0.5"}},
                                                                  {"stat": {"stat_id": 33, "value": "2"}}, {"stat": {"stat_id": 16, "value": "2"}}]}}]}]}
    flat = yahoo.yflatten(raw)
    assert flat["league"]["name"] == "Y League" and flat["league"]["settings"]["uses_faab"] == "1"
    assert yahoo.yflatten({"0": {"a": 1}, "1": {"a": 2}, "count": 2}) == [{"a": 1}, {"a": 2}]
    cfg = yahoo.league_config_from_yahoo(flat["league"], 1, 2026)
    assert cfg.scoring_preset == "half_ppr" and cfg.scoring["pass_yd"] == 0.04 and cfg.scoring["int"] == 2 and cfg.scoring["rush_2pt"] == 2
    assert cfg.roster.slots == {"QB": 1, "FLEX": 1, "RB": 2, "BN": 5, "DEF": 1, "IR": 1}
    assert cfg.waiver_type == "faab" and cfg.playoffs.teams == 4 and cfg.playoffs.start_week == 15 and cfg.playoffs.end_week == 16
    assert cfg.teams == 10 and cfg.platform.platform == "yahoo"
    # roster builder on a flattened team payload
    team = {"roster": {"players": [
        {"player": {"player_key": "449.p.30123", "player_id": "30123", "name": {"full": "Patrick Mahomes"}, "display_position": "QB",
                    "editorial_team_abbr": "KC", "selected_position": {"position": "QB"}}},
        {"player": {"player_key": "449.p.100012", "name": {"full": "Kansas City"}, "display_position": "DEF", "editorial_team_abbr": "KC",
                    "selected_position": {"position": "DEF"}}},
        {"player": {"player_id": "40000", "name": {"full": "Some RB"}, "display_position": "RB", "editorial_team_abbr": "DAL",
                    "selected_position": {"position": "W/R/T"}}}]}}
    df, unmapped = yahoo.build_rosters({"5": team}, FakeIdMap())
    assert df["player_id"].tolist() == ["00-Y0030123", "DST_KC", "00-Y0040000"] and df["slot"].tolist() == ["QB", "DEF", "FLEX"] and unmapped == []
