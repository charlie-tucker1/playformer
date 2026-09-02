"""ESPN Fantasy Football API client (``lm-api-reads.fantasy.espn.com`` v3).

Public leagues need no auth; private leagues need the ``espn_s2`` and ``SWID``
browser cookies (env ``ESPN_S2`` / ``ESPN_SWID`` via
:meth:`ff.config.PlatformConfig.espn_cookies`). Responses are cached as JSON
under ``CACHE_DIR/espn/`` for ``cache_hours`` (default 1h); ``force=True`` bypasses.

Endpoint::

    {ESPN_BASE}/seasons/{season}/segments/0/leagues/{league_id}?view=mTeam&view=mRoster...

Views: ``mSettings`` (settings incl. scoring/roster/schedule), ``mTeam`` (teams +
members), ``mRoster`` (``teams[].roster.entries``), ``mMatchup`` / ``mMatchupScore`` /
``mSchedule`` (``schedule[]``), ``mStandings``, ``mDraftDetail`` (``draftDetail.picks``),
``mTransactions2`` (``transactions[]``), ``kona_player_info`` (``players[]``; use the
``X-Fantasy-Filter`` header to select free agents). Seasons before 2018 live under
``leagueHistory/{league_id}?seasonId=`` and return a list (handled).

ESPN id conventions: ``player.id`` is the ESPN player id (matches nflverse
``espn_id``); team defenses are negative: ``-16000 - proTeamId``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ff.paths import CACHE_DIR
from ff.utils import get_logger

log = get_logger(__name__)

ESPN_BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl"
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36")

#: ESPN ``proTeamId`` -> nflverse team code (ESPN's LAR/WSH become LA/WAS).
ESPN_PRO_TEAM: dict[int, str] = {
    1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET", 9: "GB", 10: "TEN",
    11: "IND", 12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ",
    21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX",
    33: "BAL", 34: "HOU",
}
ESPN_TEAM_TO_PRO: dict[str, int] = {v: k for k, v in ESPN_PRO_TEAM.items()}

#: ``lineupSlotId`` -> roster slot name (Sleeper naming used by :class:`ff.config.RosterConfig`).
ESPN_LINEUP_SLOT: dict[int, str] = {
    0: "QB", 1: "TQB", 2: "RB", 3: "WRRB_FLEX", 4: "WR", 5: "REC_FLEX", 6: "TE", 7: "SUPER_FLEX", 8: "DT", 9: "DE",
    10: "LB", 11: "DL", 12: "CB", 13: "S", 14: "DB", 15: "DP", 16: "DEF", 17: "K", 18: "P", 19: "HC", 20: "BN",
    21: "IR", 22: "UNKNOWN", 23: "FLEX", 24: "EDR", 25: "RB_WR_TE_QB",
}
#: ``defaultPositionId`` -> fantasy position.
ESPN_POSITION: dict[int, str] = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 7: "P", 9: "DT", 10: "DE", 11: "LB",
                                 12: "CB", 13: "S", 14: "HC", 16: "DST"}
#: Slot ids used to pull the fantasy-relevant free-agent pool (QB RB WR TE K DST).
DEFAULT_FA_SLOTS: list[int] = [0, 2, 4, 6, 17, 16]
LEAGUE_VIEWS: tuple[str, ...] = ("mSettings", "mTeam", "mRoster", "mMatchup", "mMatchupScore", "mSchedule",
                                 "mStandings", "mDraftDetail")

__all__ = ["EspnClient", "EspnAuthError", "EspnNotFound", "ESPN_BASE", "ESPN_PRO_TEAM", "ESPN_TEAM_TO_PRO",
           "ESPN_LINEUP_SLOT", "ESPN_POSITION", "DEFAULT_FA_SLOTS", "LEAGUE_VIEWS", "espn_team", "espn_dst_id",
           "slot_name", "position_name", "fantasy_filter", "cookies_from_env"]


class EspnAuthError(RuntimeError):
    """401/403 from ESPN: the league is private and cookies are missing/invalid."""


class EspnNotFound(RuntimeError):
    """404 from ESPN: wrong league id or season."""


def espn_team(pro_team_id: object) -> str | None:
    """``proTeamId`` -> nflverse code (``None`` for 0 / free agent / unknown)."""
    try:
        return ESPN_PRO_TEAM.get(int(pro_team_id))
    except (TypeError, ValueError):
        return None


def espn_dst_id(team: str) -> int | None:
    """nflverse team code -> ESPN DST player id (``KC -> -16012``)."""
    pid = ESPN_TEAM_TO_PRO.get(str(team).upper())
    return None if pid is None else -16000 - pid


def slot_name(lineup_slot_id: object) -> str:
    try:
        return ESPN_LINEUP_SLOT.get(int(lineup_slot_id), "BN")
    except (TypeError, ValueError):
        return "BN"


def position_name(default_position_id: object) -> str | None:
    try:
        return ESPN_POSITION.get(int(default_position_id))
    except (TypeError, ValueError):
        return None


def fantasy_filter(statuses: Sequence[str] = ("FREEAGENT", "WAIVERS"), slot_ids: Sequence[int] | None = None,
                   limit: int = 400, offset: int = 0, sort_perc_owned: bool = True,
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the ``X-Fantasy-Filter`` JSON for ``kona_player_info``.

    ``statuses=None``/empty removes the status filter (all players incl. rostered);
    ``slot_ids`` defaults to :data:`DEFAULT_FA_SLOTS`.
    """
    players: dict[str, Any] = {
        "filterSlotIds": {"value": list(slot_ids if slot_ids is not None else DEFAULT_FA_SLOTS)},
        "limit": int(limit),
        "offset": int(offset),
    }
    if statuses:
        players["filterStatus"] = {"value": list(statuses)}
    if sort_perc_owned:
        players["sortPercOwned"] = {"sortPriority": 1, "sortAsc": False}
    if extra:
        players.update(extra)
    return {"players": players}


def cookies_from_env() -> dict[str, str] | None:
    """``{'espn_s2': ..., 'SWID': ...}`` from ``ESPN_S2`` / ``ESPN_SWID`` env vars (``None`` if unset)."""
    s2, swid = os.environ.get("ESPN_S2"), os.environ.get("ESPN_SWID")
    if s2 and swid:
        return {"espn_s2": s2, "SWID": swid}
    return None


def _normalize_cookies(cookies: dict[str, str] | None) -> dict[str, str] | None:
    if not cookies:
        return None
    out = {}
    for k, v in cookies.items():
        if v is None:
            continue
        key = "SWID" if k.lower() == "swid" else ("espn_s2" if k.lower() == "espn_s2" else k)
        val = str(v).strip()
        if key == "SWID" and val and not val.startswith("{"):
            val = "{" + val.strip("{}") + "}"
        out[key] = val
    return out or None


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": BROWSER_UA, "Accept": "application/json"})
    return s


class EspnClient:
    """Cached client for one ESPN league-season.

    ``cookies`` is ``{'espn_s2': ..., 'SWID': ...}`` (private leagues); ``None`` uses the
    ``ESPN_S2``/``ESPN_SWID`` env vars when present. All methods accept ``force=True``.
    """

    def __init__(self, league_id: str | int, season: int, cookies: dict[str, str] | None = None,
                 cache_hours: float = 1.0, cache_dir: str | Path | None = None, timeout: int = 60,
                 session: requests.Session | None = None, base: str = ESPN_BASE) -> None:
        self.league_id = str(league_id)
        self.season = int(season)
        self.cookies = _normalize_cookies(cookies if cookies is not None else cookies_from_env())
        self.cache_hours = float(cache_hours)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR / "espn"
        self.timeout = int(timeout)
        self.base = base.rstrip("/")
        self._session = session

    # ------------------------------------------------------------------ core
    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = _session()
        return self._session

    @property
    def league_url(self) -> str:
        if self.season >= 2018:
            return f"{self.base}/seasons/{self.season}/segments/0/leagues/{self.league_id}"
        return f"{self.base}/leagueHistory/{self.league_id}"

    def _cache_file(self, views: Sequence[str], params: dict[str, Any] | None, headers: dict[str, str] | None,
                    name: str | None) -> Path:
        if name is None:
            key = json.dumps({"v": list(views), "p": params or {}, "h": headers or {}}, sort_keys=True, default=str)
            digest = hashlib.sha1(key.encode()).hexdigest()[:10]
            name = f"league_{self.league_id}_{self.season}_{'_'.join(views)[:60]}_{digest}.json"
        return self.cache_dir / name

    def get(self, views: str | Sequence[str], *, params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None, name: str | None = None, force: bool = False,
            max_age_hours: float | None = None) -> dict[str, Any]:
        """GET the league endpoint with one or more ``view`` params; cached JSON dict.

        Raises :class:`EspnAuthError` (401/403 -> private league; set ``ESPN_S2``/``ESPN_SWID``),
        :class:`EspnNotFound` (404) or ``requests.HTTPError`` for other failures.
        """
        vs = [views] if isinstance(views, str) else list(views)
        path = self._cache_file(vs, params, headers, name)
        ttl = self.cache_hours if max_age_hours is None else max_age_hours
        if not force and path.exists() and path.stat().st_size > 0 and (ttl is None or time.time() - path.stat().st_mtime < ttl * 3600):
            with open(path) as f:
                return json.load(f)
        q: list[tuple[str, Any]] = [("view", v) for v in vs]
        if self.season < 2018:
            q.append(("seasonId", self.season))
        for k, v in (params or {}).items():
            q.append((k, v))
        r = self.session.get(self.league_url, params=q, headers=headers, cookies=self.cookies, timeout=self.timeout)
        if r.status_code in (401, 403):
            raise EspnAuthError(
                f"ESPN returned {r.status_code} for league {self.league_id} ({self.season}). The league is private: "
                "log in to fantasy.espn.com in a browser, copy the 'espn_s2' and 'SWID' cookies and export them as "
                "ESPN_S2 and ESPN_SWID environment variables (or set platform.espn_s2 / platform.swid in league.yaml)."
                + ("" if self.cookies else " No cookies were sent with this request."))
        if r.status_code == 404:
            raise EspnNotFound(f"ESPN league {self.league_id} not found for season {self.season} (check league_id/season).")
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list):  # leagueHistory returns a list of seasons
            data = data[0] if data else {}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        return data

    # ----------------------------------------------------------------- views
    def get_league(self, views: Iterable[str] = LEAGUE_VIEWS, scoring_period: int | None = None,
                   force: bool = False) -> dict[str, Any]:
        """One combined request with every view needed for a snapshot (settings, teams, rosters, schedule,
        standings, draft). ``scoring_period`` selects the roster week (default: current)."""
        params = {"scoringPeriodId": int(scoring_period)} if scoring_period is not None else None
        return self.get(list(views), params=params, force=force)

    def get_settings(self, force: bool = False) -> dict[str, Any]:
        """``resp['settings']`` of ``mSettings`` (feed to :func:`ff.config.league_config_from_espn`)."""
        return self.get("mSettings", force=force).get("settings") or {}

    def get_teams(self, force: bool = False) -> dict[str, Any]:
        return self.get("mTeam", force=force)

    def get_rosters(self, scoring_period: int | None = None, force: bool = False) -> dict[str, Any]:
        params = {"scoringPeriodId": int(scoring_period)} if scoring_period is not None else None
        return self.get(["mRoster", "mTeam"], params=params, force=force)

    def get_matchups(self, force: bool = False) -> dict[str, Any]:
        return self.get(["mMatchup", "mMatchupScore"], force=force)

    def get_schedule(self, force: bool = False) -> dict[str, Any]:
        return self.get("mSchedule", force=force)

    def get_standings(self, force: bool = False) -> dict[str, Any]:
        return self.get("mStandings", force=force)

    def get_draft(self, force: bool = False) -> dict[str, Any]:
        return self.get("mDraftDetail", force=force)

    def get_transactions(self, scoring_period: int | None = None, force: bool = False) -> dict[str, Any]:
        params = {"scoringPeriodId": int(scoring_period)} if scoring_period is not None else None
        return self.get("mTransactions2", params=params, force=force)

    def get_boxscore(self, scoring_period: int, force: bool = False) -> dict[str, Any]:
        """``mMatchupScore`` + ``mBoxscore`` for one scoring period (per-player points in ``schedule[]``)."""
        return self.get(["mMatchupScore", "mBoxscore", "mScoreboard"], params={"scoringPeriodId": int(scoring_period)}, force=force)

    def get_free_agents(self, scoring_period: int | None = None, limit: int = 400, offset: int = 0,
                        slot_ids: Sequence[int] | None = None, statuses: Sequence[str] = ("FREEAGENT", "WAIVERS"),
                        force: bool = False) -> list[dict[str, Any]]:
        """``kona_player_info`` entries (``id, onTeamId, status, player{...}``) for the free-agent pool,
        sorted by ownership. Returns the ``players`` list."""
        flt = fantasy_filter(statuses, slot_ids, limit, offset)
        params = {"scoringPeriodId": int(scoring_period)} if scoring_period is not None else None
        data = self.get("kona_player_info", params=params, headers={"X-Fantasy-Filter": json.dumps(flt)}, force=force)
        return list(data.get("players") or [])

    def get_players(self, scoring_period: int | None = None, limit: int = 1500, slot_ids: Sequence[int] | None = None,
                    force: bool = False) -> list[dict[str, Any]]:
        """Every fantasy-relevant player (rostered + free) via ``kona_player_info`` without a status filter."""
        return self.get_free_agents(scoring_period, limit=limit, slot_ids=slot_ids, statuses=(), force=force)
