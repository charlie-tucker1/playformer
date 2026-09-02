"""Yahoo Fantasy adapter (OAuth2 + Fantasy Sports API v2, JSON format).

**Status: implemented best-effort, untested against a live league.** Yahoo's API needs a
registered app (https://developer.yahoo.com/apps/) and a 3-legged OAuth2 flow, so nothing
here can run without credentials:

* ``YAHOO_CLIENT_ID`` / ``YAHOO_CLIENT_SECRET`` env vars (or constructor args),
* a token file (default ``CACHE_DIR/yahoo_token.json``; env ``YAHOO_TOKEN_FILE``) written by
  :meth:`YahooClient.exchange_code` after the user visits :meth:`YahooClient.authorization_url`
  and pastes the verifier code (``redirect_uri='oob'``). Tokens auto-refresh.

Endpoints (``https://fantasysports.yahooapis.com/fantasy/v2/...?format=json``):
``games;game_codes=nfl;seasons={season}`` (game key), ``users;use_login=1/games;game_keys={gk}/leagues``,
``league/{gk}.l.{id}/settings|standings|teams|scoreboard;week=N|players;status=FA|transactions|draftresults``,
``team/{team_key}/roster;week=N/players``.

Yahoo's JSON is a list-of-single-key-dicts encoding of XML; :func:`yflatten` turns it into
plain dicts/lists so the builders can read ``team['name']`` etc. Ids: Yahoo ``player_id``
(numeric; ``player_key = '{gk}.p.{player_id}'``) maps through ``id_map.to_gsis(..., 'yahoo')``;
team defenses (``display_position == 'DEF'``) become ``DST_<editorial_team_abbr>``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from ff.config import DEFAULT_ROSTER_SLOTS, LeagueConfig
from ff.paths import CACHE_DIR
from ff.platforms.base import DRAFT_COLS, ROSTER_COLS, SCHEDULE_COLS, TEAM_COLS, TRANSACTION_COLS, LeagueSnapshot
from ff.platforms.registry import resolve_id_map
from ff.schemas import dst_player_id, normalize_position
from ff.utils import get_logger

log = get_logger(__name__)

YAHOO_AUTH_URL = "https://api.login.yahoo.com/oauth2/request_auth"
YAHOO_TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"
YAHOO_API = "https://fantasysports.yahooapis.com/fantasy/v2"
DEFAULT_TOKEN_FILE = CACHE_DIR / "yahoo_token.json"

__all__ = ["YahooClient", "YahooAuthError", "yflatten", "league_config_from_yahoo", "config_from_yahoo",
           "snapshot_from_yahoo", "YAHOO_POSITION_TO_SLOT", "YAHOO_STAT_NAME_TO_KEY", "YAHOO_STAT_ID_TO_KEY",
           "build_teams", "build_rosters", "build_schedule", "build_free_agents", "build_transactions", "build_draft_picks"]

#: Yahoo roster position labels -> Sleeper-style slot names.
YAHOO_POSITION_TO_SLOT: dict[str, str] = {
    "QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "K": "K", "DEF": "DEF", "D/ST": "DEF", "DST": "DEF",
    "W/R/T": "FLEX", "W/R": "WRRB_FLEX", "W/T": "REC_FLEX", "R/T": "FLEX", "Q/W/R/T": "SUPER_FLEX", "BN": "BN",
    "IR": "IR", "IL": "IR", "IR+": "IR", "NA": "IR", "D": "IDP_FLEX", "DB": "IDP_FLEX", "DL": "IDP_FLEX", "LB": "IDP_FLEX",
}
#: Yahoo stat names (``stat_categories.stats[].stat.name``) -> scoring keys. Position-type aware for
#: the names Yahoo reuses between offense and D/ST (``Interception``, ``Touchdown`` ...).
YAHOO_STAT_NAME_TO_KEY: dict[str, str] = {
    "passing yards": "pass_yd", "passing touchdowns": "pass_td", "interceptions": "pass_int",
    "passing attempts": "pass_att", "completions": "pass_cmp", "incomplete": "pass_inc", "sacks": "pass_sack",
    "rushing yards": "rush_yd", "rushing touchdowns": "rush_td", "rushing attempts": "rush_att",
    "receptions": "rec", "receiving yards": "rec_yd", "receiving touchdowns": "rec_td", "targets": "rec_tgt",
    "return touchdowns": "st_td", "2-point conversions": "two_pt", "fumbles lost": "fum_lost", "fumbles": "fum",
    "field goals 0-19 yards": "fgm_0_19", "field goals 20-29 yards": "fgm_20_29", "field goals 30-39 yards": "fgm_30_39",
    "field goals 40-49 yards": "fgm_40_49", "field goals 50+ yards": "fgm_50p",
    "field goals missed 0-19 yards": "fgmiss_0_19", "field goals missed 20-29 yards": "fgmiss_20_29",
    "field goals missed 30-39 yards": "fgmiss_30_39", "field goals missed 40-49 yards": "fgmiss_40_49",
    "field goals missed 50+ yards": "fgmiss_50p", "field goals missed": "fgmiss",
    "point after attempt made": "xpm", "point after attempt missed": "xpmiss",
    "sack": "sack", "interception": "int", "fumble recovery": "fum_rec", "touchdown": "def_td", "safety": "safe",
    "block kick": "blk_kick", "kickoff and punt return touchdowns": "def_st_td",
    "points allowed 0 points": "pts_allow_0", "points allowed 1-6 points": "pts_allow_1_6",
    "points allowed 7-13 points": "pts_allow_7_13", "points allowed 14-20 points": "pts_allow_14_20",
    "points allowed 21-27 points": "pts_allow_21_27", "points allowed 28-34 points": "pts_allow_28_34",
    "points allowed 35+ points": "pts_allow_35p", "extra point returned": "def_2pt",
}
#: Secondary lookup by Yahoo ``stat_id`` (NFL) for the standard categories.
YAHOO_STAT_ID_TO_KEY: dict[int, str] = {
    1: "pass_att", 2: "pass_cmp", 3: "pass_inc", 4: "pass_yd", 5: "pass_td", 6: "pass_int", 7: "pass_sack",
    8: "rush_att", 9: "rush_yd", 10: "rush_td", 11: "rec", 12: "rec_yd", 13: "rec_td", 15: "st_td", 16: "two_pt",
    17: "fum", 18: "fum_lost", 19: "fgm_0_19", 20: "fgm_20_29", 21: "fgm_30_39", 22: "fgm_40_49", 23: "fgm_50p",
    24: "fgmiss_0_19", 25: "fgmiss_20_29", 26: "fgmiss_30_39", 27: "fgmiss_40_49", 28: "fgmiss_50p", 29: "xpm",
    30: "xpmiss", 32: "sack", 33: "int", 34: "fum_rec", 35: "def_td", 36: "safe", 37: "blk_kick",
    49: "pts_allow_0", 50: "pts_allow_1_6", 51: "pts_allow_7_13", 52: "pts_allow_14_20", 53: "pts_allow_21_27",
    54: "pts_allow_28_34", 55: "pts_allow_35p", 78: "rec_tgt",
}


class YahooAuthError(RuntimeError):
    """Missing / invalid Yahoo OAuth credentials or token."""


# ---------------------------------------------------------------------------
# JSON flattening
# ---------------------------------------------------------------------------

def yflatten(obj: Any) -> Any:
    """Turn Yahoo's XML-ish JSON into plain Python.

    * a list whose items are dicts (or empty lists) is merged into one dict (Yahoo emits
      ``[{"team_key": ..}, {"team_id": ..}, [], {"name": ..}]``);
    * a dict with numeric string keys plus ``count`` becomes a list of its numbered values;
    * everything is flattened recursively.
    """
    if isinstance(obj, list):
        items = [yflatten(x) for x in obj]
        if items and all(isinstance(x, dict) or (isinstance(x, list) and not x) for x in items):
            dicts = [x for x in items if isinstance(x, dict)]
            keys = [k for d in dicts for k in d]
            if len(keys) == len(set(keys)):  # disjoint keys -> fragments of one object; repeated keys -> a real list
                merged: dict[str, Any] = {}
                for d in dicts:
                    merged.update(d)
                return merged
        return items
    if isinstance(obj, dict):
        keys = [k for k in obj if k != "count"]
        if keys and all(str(k).isdigit() for k in keys) and ("count" in obj or len(keys) > 0):
            return [yflatten(obj[k]) for k in sorted(keys, key=int)]
        return {k: yflatten(v) for k, v in obj.items()}
    return obj


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        return [x]
    return [x]


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class YahooClient:
    """OAuth2 client for the Yahoo Fantasy Sports API (read-only helpers).

    Usage (one-time authorization)::

        c = YahooClient.from_env()
        print(c.authorization_url())      # open in a browser, approve, copy the code
        c.exchange_code("<code>")         # stores the token file; refreshes automatically later
        c.get("users;use_login=1/games;game_keys=nfl/leagues")
    """

    def __init__(self, client_id: str | None = None, client_secret: str | None = None,
                 token_file: str | Path | None = None, redirect_uri: str = "oob", cache_hours: float = 1.0,
                 cache_dir: str | Path | None = None, session: requests.Session | None = None, timeout: int = 60) -> None:
        self.client_id = client_id or os.environ.get("YAHOO_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("YAHOO_CLIENT_SECRET")
        self.token_file = Path(token_file or os.environ.get("YAHOO_TOKEN_FILE") or DEFAULT_TOKEN_FILE)
        self.redirect_uri = redirect_uri
        self.cache_hours = float(cache_hours)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR / "yahoo"
        self.timeout = int(timeout)
        self._session = session
        self._token: dict[str, Any] | None = None

    @classmethod
    def from_env(cls, **kw: Any) -> "YahooClient":
        return cls(**kw)

    def has_credentials(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def has_token(self) -> bool:
        return self.token_file.exists() or self._token is not None

    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers["User-Agent"] = "playformer-ff/0.1"
        return self._session

    # ---------------------------------------------------------------- oauth
    def authorization_url(self, state: str | None = None) -> str:
        """URL the user opens to grant access (``redirect_uri='oob'`` shows a code to paste back)."""
        if not self.client_id:
            raise YahooAuthError("YAHOO_CLIENT_ID is not set")
        q = {"client_id": self.client_id, "redirect_uri": self.redirect_uri, "response_type": "code", "language": "en-us"}
        if state:
            q["state"] = state
        return f"{YAHOO_AUTH_URL}?{urlencode(q)}"

    def _token_request(self, data: dict[str, str]) -> dict[str, Any]:
        if not self.has_credentials():
            raise YahooAuthError("Set YAHOO_CLIENT_ID and YAHOO_CLIENT_SECRET (https://developer.yahoo.com/apps/)")
        r = self.session.post(YAHOO_TOKEN_URL, data=data, auth=(self.client_id, self.client_secret),
                              headers={"Accept": "application/json"}, timeout=self.timeout)
        if r.status_code != 200:
            raise YahooAuthError(f"Yahoo token endpoint returned {r.status_code}: {r.text[:300]}")
        tok = r.json()
        tok["obtained_at"] = time.time()
        self._token = tok
        self.save_token()
        return tok

    def exchange_code(self, code: str) -> dict[str, Any]:
        """Exchange the verifier ``code`` for access + refresh tokens (saved to ``token_file``)."""
        return self._token_request({"grant_type": "authorization_code", "redirect_uri": self.redirect_uri,
                                    "code": code.strip()})

    def refresh(self) -> dict[str, Any]:
        tok = self.load_token()
        if not tok or not tok.get("refresh_token"):
            raise YahooAuthError("no refresh token; run the authorization flow (authorization_url / exchange_code)")
        return self._token_request({"grant_type": "refresh_token", "redirect_uri": self.redirect_uri,
                                    "refresh_token": tok["refresh_token"]})

    def load_token(self) -> dict[str, Any] | None:
        if self._token is None and self.token_file.exists():
            with open(self.token_file) as f:
                self._token = json.load(f)
        return self._token

    def save_token(self) -> None:
        if self._token is None:
            return
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.token_file, "w") as f:
            json.dump(self._token, f)
        try:
            os.chmod(self.token_file, 0o600)
        except OSError:  # pragma: no cover
            pass

    def access_token(self) -> str:
        tok = self.load_token()
        if not tok:
            raise YahooAuthError(
                "No Yahoo token. Set YAHOO_CLIENT_ID / YAHOO_CLIENT_SECRET, open YahooClient().authorization_url() "
                "in a browser, then call YahooClient().exchange_code('<code>') once.")
        if time.time() - float(tok.get("obtained_at", 0)) > float(tok.get("expires_in", 3600)) - 60:
            tok = self.refresh()
        return str(tok["access_token"])

    # ------------------------------------------------------------------ api
    def get(self, path: str, params: dict[str, Any] | None = None, force: bool = False,
            max_age_hours: float | None = None) -> dict[str, Any]:
        """GET ``{YAHOO_API}/{path}?format=json`` -> flattened ``fantasy_content`` dict (cached)."""
        import hashlib

        key = hashlib.sha1(f"{path}|{json.dumps(params or {}, sort_keys=True)}".encode()).hexdigest()[:12]
        cache = self.cache_dir / f"{path.split('/')[0].split(';')[0]}_{key}.json"
        ttl = self.cache_hours if max_age_hours is None else max_age_hours
        if not force and cache.exists() and cache.stat().st_size > 0 and time.time() - cache.stat().st_mtime < ttl * 3600:
            with open(cache) as f:
                return json.load(f)
        q = dict(params or {})
        q["format"] = "json"
        r = self.session.get(f"{YAHOO_API}/{path.lstrip('/')}", params=q,
                             headers={"Authorization": f"Bearer {self.access_token()}", "Accept": "application/json"},
                             timeout=self.timeout)
        if r.status_code == 401:
            self.refresh()
            r = self.session.get(f"{YAHOO_API}/{path.lstrip('/')}", params=q,
                                 headers={"Authorization": f"Bearer {self.access_token()}", "Accept": "application/json"},
                                 timeout=self.timeout)
        if r.status_code in (401, 403):
            raise YahooAuthError(f"Yahoo API returned {r.status_code}: {r.text[:300]}")
        r.raise_for_status()
        data = yflatten(r.json().get("fantasy_content") or {})
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, cache)
        return data

    def game_key(self, season: int) -> str:
        """Yahoo game key of the NFL season (e.g. ``'449'`` for 2024)."""
        data = self.get(f"games;game_codes=nfl;seasons={int(season)}")
        games = _as_list((data.get("games") or []))
        for g in games:
            g = g.get("game", g) if isinstance(g, dict) else g
            if isinstance(g, dict) and str(g.get("season")) == str(season):
                return str(g.get("game_key"))
        raise LookupError(f"Yahoo game key for NFL {season} not found")

    def get_user_leagues(self, game_key: str) -> list[dict[str, Any]]:
        data = self.get(f"users;use_login=1/games;game_keys={game_key}/leagues")
        out: list[dict[str, Any]] = []
        for u in _as_list(data.get("users")):
            u = u.get("user", u)
            for g in _as_list(u.get("games")):
                g = g.get("game", g)
                for L in _as_list(g.get("leagues")):
                    out.append(L.get("league", L))
        return out

    def get_settings(self, league_key: str) -> dict[str, Any]:
        return self.get(f"league/{league_key}/settings").get("league") or {}

    def get_standings(self, league_key: str) -> dict[str, Any]:
        return self.get(f"league/{league_key}/standings").get("league") or {}

    def get_teams(self, league_key: str) -> list[dict[str, Any]]:
        L = self.get(f"league/{league_key}/teams").get("league") or {}
        return [t.get("team", t) for t in _as_list(L.get("teams"))]

    def get_team_roster(self, team_key: str, week: int | None = None) -> dict[str, Any]:
        wk = f";week={int(week)}" if week is not None else ""
        return self.get(f"team/{team_key}/roster{wk}/players").get("team") or {}

    def get_scoreboard(self, league_key: str, week: int) -> dict[str, Any]:
        return self.get(f"league/{league_key}/scoreboard;week={int(week)}").get("league") or {}

    def get_free_agents(self, league_key: str, position: str | None = None, start: int = 0, count: int = 25,
                        status: str = "FA", sort: str = "AR") -> list[dict[str, Any]]:
        pos = f";position={position}" if position else ""
        L = self.get(f"league/{league_key}/players;status={status}{pos};sort={sort};start={int(start)};count={int(count)}").get("league") or {}
        return [p.get("player", p) for p in _as_list(L.get("players"))]

    def get_transactions(self, league_key: str, types: str = "add,drop,trade", count: int = 100) -> list[dict[str, Any]]:
        L = self.get(f"league/{league_key}/transactions;types={types};count={int(count)}").get("league") or {}
        return [t.get("transaction", t) for t in _as_list(L.get("transactions"))]

    def get_draft_results(self, league_key: str) -> list[dict[str, Any]]:
        L = self.get(f"league/{league_key}/draftresults").get("league") or {}
        return [d.get("draft_result", d) for d in _as_list(L.get("draft_results"))]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def league_config_from_yahoo(league: dict[str, Any], league_id: str | int, season: int, **overrides: Any) -> LeagueConfig:
    """``LeagueConfig`` from a flattened Yahoo ``league`` (with ``settings``) dict. Best effort, untested."""
    settings = league.get("settings") or league
    stats = {}
    for s in _as_list((settings.get("stat_categories") or {}).get("stats")):
        s = s.get("stat", s)
        try:
            stats[int(s.get("stat_id"))] = s
        except (TypeError, ValueError):
            continue
    scoring: dict[str, float] = {}
    for m in _as_list((settings.get("stat_modifiers") or {}).get("stats")):
        m = m.get("stat", m)
        try:
            sid, val = int(m.get("stat_id")), float(m.get("value"))
        except (TypeError, ValueError):
            continue
        meta = stats.get(sid, {})
        name = str(meta.get("name") or meta.get("display_name") or "").strip().lower()
        ptype = str(meta.get("position_type") or "").upper()
        key = YAHOO_STAT_NAME_TO_KEY.get(name) or YAHOO_STAT_ID_TO_KEY.get(sid)
        if key is None:
            continue
        if ptype == "DT" and key == "pass_int":  # D/ST 'Interceptions'
            key = "int"
        if key == "two_pt":
            for k in ("pass_2pt", "rush_2pt", "rec_2pt"):
                scoring[k] = val
            continue
        scoring[key] = val
    slots: dict[str, int] = {}
    for rp in _as_list(settings.get("roster_positions")):
        rp = rp.get("roster_position", rp)
        name = YAHOO_POSITION_TO_SLOT.get(str(rp.get("position") or "").upper())
        if name and name != "IDP_FLEX":
            slots[name] = slots.get(name, 0) + int(rp.get("count") or 0)
    rec = scoring.get("rec", 0.0)
    preset = "ppr" if rec >= 1 else ("half_ppr" if rec > 0 else "standard")
    playoff_teams = int(settings.get("num_playoff_teams") or 6)
    start_week = int(settings.get("playoff_start_week") or 15)
    n_rounds = {2: 1, 4: 2, 6: 3, 8: 3}.get(playoff_teams, 3)
    faab = str(settings.get("uses_faab") or "0") == "1"
    d: dict[str, Any] = {
        "name": settings.get("name") or league.get("name") or "Yahoo League",
        "season": int(season), "teams": int(settings.get("num_teams") or league.get("num_teams") or 12),
        "scoring_preset": preset, "scoring": scoring, "roster": {"slots": slots or dict(DEFAULT_ROSTER_SLOTS)},
        "draft": {"type": "auction" if str(settings.get("is_auction_draft") or "0") == "1" else "snake"},
        "playoffs": {"teams": playoff_teams, "start_week": start_week, "end_week": start_week + n_rounds - 1,
                     "byes": 2 if playoff_teams == 6 else 0},
        "platform": {"platform": "yahoo", "league_id": str(league_id)},
        "regular_season_weeks": start_week - 1,
        "faab_budget": 100, "waiver_type": "faab" if faab else "rolling",
    }
    d.update(overrides)
    return LeagueConfig.from_dict(d)


def config_from_yahoo(league_id: str | int, season: int, *, game_key: str | None = None,
                      client: YahooClient | None = None, **overrides: Any) -> LeagueConfig:
    client = client or YahooClient()
    gk = game_key or client.game_key(season)
    league = client.get_settings(f"{gk}.l.{league_id}")
    return league_config_from_yahoo(league, league_id, season, **overrides)


# ---------------------------------------------------------------------------
# Builders (flattened payloads)
# ---------------------------------------------------------------------------

def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


def _yahoo_player_id(p: dict[str, Any]) -> str | None:
    pid = p.get("player_id")
    if pid is None and p.get("player_key"):
        pid = str(p["player_key"]).split(".")[-1]
    return None if pid is None else str(pid)


def _map_yahoo_players(players: list[dict[str, Any]], id_map: Any) -> list[str | None]:
    out: list[str | None] = [None] * len(players)
    numeric_idx = []
    for i, p in enumerate(players):
        pos = str(p.get("display_position") or "").upper()
        if pos in ("DEF", "D/ST", "DST"):
            team = p.get("editorial_team_abbr")
            out[i] = dst_player_id(str(team).upper()) if team else None
        else:
            numeric_idx.append(i)
    if numeric_idx:
        mapped = id_map.to_gsis([_yahoo_player_id(players[i]) for i in numeric_idx], "yahoo")
        for i, g in zip(numeric_idx, mapped):
            out[i] = g
    return out


def build_teams(standings_league: dict[str, Any], faab_budget: int = 100) -> pd.DataFrame:
    teams = [t.get("team", t) for t in _as_list((standings_league.get("standings") or {}).get("teams") or standings_league.get("teams"))]
    rows = []
    for t in teams:
        st = t.get("team_standings") or {}
        ot = st.get("outcome_totals") or {}
        managers = [m.get("manager", m) for m in _as_list(t.get("managers"))]
        rows.append({"team_id": str(t.get("team_id")), "team_name": t.get("name"),
                     "owner": ", ".join(str(m.get("nickname")) for m in managers if m.get("nickname")) or None,
                     "wins": int(ot.get("wins") or 0), "losses": int(ot.get("losses") or 0), "ties": int(ot.get("ties") or 0),
                     "points_for": float(st.get("points_for") or 0.0), "points_against": float(st.get("points_against") or 0.0),
                     "faab_left": int(t.get("faab_balance")) if t.get("faab_balance") not in (None, "") else faab_budget,
                     "waiver_priority": t.get("waiver_priority"), "team_key": t.get("team_key"),
                     "manager_guids": [m.get("guid") for m in managers], "is_me": any(str(m.get("is_current_login")) == "1" for m in managers)})
    return pd.DataFrame(rows) if rows else _empty(TEAM_COLS)


def build_rosters(rosters_by_team: dict[str, dict[str, Any]], id_map: Any) -> tuple[pd.DataFrame, list[str]]:
    entries = []
    for tid, team in rosters_by_team.items():
        roster = team.get("roster") or {}
        for p in _as_list(roster.get("players")):
            p = p.get("player", p)
            sel = p.get("selected_position") or {}
            slot = YAHOO_POSITION_TO_SLOT.get(str(sel.get("position") or "BN").upper(), "BN")
            name = (p.get("name") or {}).get("full") if isinstance(p.get("name"), dict) else p.get("name")
            entries.append({"team_id": str(tid), "platform_id": _yahoo_player_id(p), "slot": slot, "acquired": "unknown",
                            "name": name, "position": normalize_position(p.get("display_position")),
                            "nfl_team": str(p.get("editorial_team_abbr") or "").upper() or None, "_p": p})
    if not entries:
        return _empty(ROSTER_COLS + ["platform_id", "name", "position", "nfl_team"]), []
    mapped = _map_yahoo_players([e["_p"] for e in entries], id_map)
    unmapped = sorted({str(e["platform_id"]) for e, m in zip(entries, mapped) if m is None})
    for e, m in zip(entries, mapped):
        e["player_id"] = m if m is not None else f"yahoo_{e['platform_id']}"
        e.pop("_p")
    return pd.DataFrame(entries)[ROSTER_COLS + ["platform_id", "name", "position", "nfl_team"]], unmapped


def build_schedule(scoreboards: dict[int, dict[str, Any]], current_week: int) -> pd.DataFrame:
    rows = []
    for week, L in sorted(scoreboards.items()):
        sb = L.get("scoreboard") or {}
        for m in _as_list(sb.get("matchups")):
            m = m.get("matchup", m)
            teams = [t.get("team", t) for t in _as_list(m.get("teams"))]
            if len(teams) != 2:
                continue
            pts = [float((t.get("team_points") or {}).get("total") or 0.0) for t in teams]
            done = str(m.get("status") or "") == "postevent" or int(week) < current_week
            rows.append({"week": int(week), "home_team_id": str(teams[0].get("team_id")), "away_team_id": str(teams[1].get("team_id")),
                         "home_score": pts[0] if done else np.nan, "away_score": pts[1] if done else np.nan,
                         "playoff": str(m.get("is_playoffs") or "0") == "1"})
    return pd.DataFrame(rows) if rows else _empty(SCHEDULE_COLS)


def build_free_agents(players: list[dict[str, Any]], rostered_player_ids: Iterable[str], id_map: Any) -> pd.DataFrame:
    if not players:
        return _empty(["player_id"])
    mapped = _map_yahoo_players(players, id_map)
    rostered = {str(x) for x in rostered_player_ids}
    rows = []
    for p, g in zip(players, mapped):
        if g is None or g in rostered:
            continue
        name = (p.get("name") or {}).get("full") if isinstance(p.get("name"), dict) else p.get("name")
        own = p.get("percent_owned") or {}
        rows.append({"player_id": g, "platform_id": _yahoo_player_id(p), "name": name,
                     "position": normalize_position(p.get("display_position")), "team": str(p.get("editorial_team_abbr") or "").upper() or None,
                     "pct_owned": own.get("value", np.nan) if isinstance(own, dict) else np.nan, "status": p.get("status")})
    return pd.DataFrame(rows).drop_duplicates("player_id") if rows else _empty(["player_id"])


def build_transactions(transactions: list[dict[str, Any]], id_map: Any) -> pd.DataFrame:
    recs = []
    for tx in transactions:
        ttype = str(tx.get("type") or "")
        bid = tx.get("faab_bid")
        ts = tx.get("timestamp")
        for p in _as_list((tx.get("players") or [])):
            p = p.get("player", p)
            td = (p.get("transaction_data") or {})
            if isinstance(td, list):
                td = td[0] if td else {}
            kind = str(td.get("type") or "").lower()
            tid = td.get("destination_team_id") if kind == "add" else td.get("source_team_id")
            recs.append({"week": None, "team_id": None if tid is None else str(tid),
                         "type": ("trade" if ttype == "trade" else ("waiver" if bid is not None and kind == "add" else kind)),
                         "faab_bid": float(bid) if bid is not None and kind == "add" else np.nan, "direction": "in" if kind == "add" else "out",
                         "created": _dt.datetime.fromtimestamp(int(ts), tz=_dt.timezone.utc).isoformat() if ts else None, "_p": p})
    if not recs:
        return _empty(TRANSACTION_COLS)
    mapped = _map_yahoo_players([r["_p"] for r in recs], id_map)
    for r, m in zip(recs, mapped):
        r["player_id"] = m if m is not None else f"yahoo_{_yahoo_player_id(r['_p'])}"
        r.pop("_p")
    return pd.DataFrame(recs)[TRANSACTION_COLS + ["direction", "created"]]


def build_draft_picks(draft_results: list[dict[str, Any]], id_map: Any) -> pd.DataFrame:
    if not draft_results:
        return _empty(DRAFT_COLS)
    rows = []
    for d in draft_results:
        pk = str(d.get("player_key") or "")
        rows.append({"pick_no": int(d.get("pick") or 0), "round": int(d.get("round") or 0),
                     "team_id": str(d.get("team_key") or "").split(".")[-1].replace("t", "") or None,
                     "platform_id": pk.split(".")[-1] if pk else None, "cost": d.get("cost")})
    df = pd.DataFrame(rows)
    mapped = id_map.to_gsis(df["platform_id"].tolist(), "yahoo")
    df["player_id"] = [g if g is not None else f"yahoo_{s}" for g, s in zip(mapped, df["platform_id"])]
    return df[DRAFT_COLS + ["platform_id", "cost"]].sort_values("pick_no").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def snapshot_from_yahoo(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, *,
                        client: YahooClient | None = None, game_key: str | None = None, fa_count: int = 100) -> LeagueSnapshot:
    """Best-effort :class:`LeagueSnapshot` for a Yahoo league (untested against a live league).

    Raises :class:`NotImplementedError` with setup instructions when OAuth credentials or a token
    are missing, so callers get a clear message instead of an HTTP failure.
    """
    client = client or YahooClient()
    if not client.has_credentials() or not client.has_token():
        raise NotImplementedError(
            "Yahoo support needs OAuth2 credentials: create an app at https://developer.yahoo.com/apps/ "
            "(Fantasy Sports read scope), export YAHOO_CLIENT_ID / YAHOO_CLIENT_SECRET, then run\n"
            "  from ff.platforms.yahoo import YahooClient; c = YahooClient(); print(c.authorization_url())\n"
            "open the URL, approve, and call c.exchange_code('<code>') once. Until then use platform: manual "
            "with configs/rosters.csv (see ff.platforms.manual).")
    league_id = str(cfg.platform.league_id or "")
    if not league_id:
        raise ValueError("cfg.platform.league_id is required for a Yahoo snapshot")
    gk = game_key or client.game_key(cfg.season)
    lk = f"{gk}.l.{league_id}"
    idm = resolve_id_map(id_map)
    league = client.get_settings(lk)
    settings = league.get("settings") or {}
    cur_week = int(league.get("current_week") or settings.get("current_week") or 1)
    week_i = int(week) if week is not None else cur_week
    standings = client.get_standings(lk)
    teams = build_teams(standings, faab_budget=cfg.faab_budget)
    rosters_by_team = {str(t.team_id): client.get_team_roster(str(t.team_key), week=week_i) for t in teams.itertuples()}
    roster_df, unmapped = build_rosters(rosters_by_team, idm)
    start_week = int(league.get("start_week") or settings.get("start_week") or 1)
    end_week = int(league.get("end_week") or settings.get("end_week") or cfg.playoffs.end_week)
    scoreboards = {w: client.get_scoreboard(lk, w) for w in range(start_week, end_week + 1)}
    schedule = build_schedule(scoreboards, week_i)
    fas: list[dict[str, Any]] = []
    for start in range(0, fa_count, 25):
        page = client.get_free_agents(lk, start=start, count=25)
        fas.extend(page)
        if len(page) < 25:
            break
    fa = build_free_agents(fas, roster_df["player_id"].tolist(), idm)
    tx = build_transactions(client.get_transactions(lk), idm)
    draft = build_draft_picks(client.get_draft_results(lk), idm)
    my_tid = cfg.platform.my_team_id
    if my_tid is None and "is_me" in teams.columns and teams["is_me"].any():
        my_tid = str(teams.loc[teams["is_me"], "team_id"].iloc[0])
    if my_tid is None and cfg.platform.my_team_name:
        hit = teams[teams["team_name"].astype(str).str.lower() == str(cfg.platform.my_team_name).lower()]
        my_tid = str(hit["team_id"].iloc[0]) if not hit.empty else None
    cfg.platform.platform = "yahoo"
    cfg.platform.my_team_id = my_tid
    snap = LeagueSnapshot(config=cfg, season=int(cfg.season), week=week_i, teams=teams[TEAM_COLS + [c for c in teams.columns if c not in TEAM_COLS]],
                          rosters=roster_df, schedule=schedule, free_agents=fa, transactions=tx, draft_picks=draft,
                          my_team_id=my_tid, unmapped_players=unmapped,
                          fetched_at=_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"))
    return snap.validate()
