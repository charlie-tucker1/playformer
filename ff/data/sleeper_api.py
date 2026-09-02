"""Sleeper public API client (https://docs.sleeper.com).

Sleeper's read API needs no authentication. Every GET is cached as JSON under
``CACHE_DIR/sleeper/`` through :func:`ff.data.cache.cached_json` with a short
TTL (``cache_hours``, default 1h) so repeated CLI runs in one sitting do not
re-download; ``force=True`` bypasses the cache. The 14 MB player dump is cached
for 24 hours at ``RAW_DIR/sleeper_players.json`` (the same file
:mod:`ff.data.ids` uses).

Verified against live 2026 leagues on 2026-09-02:

* ``GET /league/{id}/matchups/{week}`` returns ``roster_id, matchup_id, points,
  starters, players, starters_points, players_points`` rows for *every* week
  1..18, including future weeks (``points`` = 0.0 until played). Leagues that
  have not drafted yet return ``[]``; ``matchup_id`` is ``null`` on byes.
* ``GET /league/{id}/transactions/{round}`` -> ``type`` in ``free_agent,
  waiver, trade, commissioner``; ``adds``/``drops`` are ``{player_id: roster_id}``
  (or ``null``); ``settings.waiver_bid`` carries the FAAB bid; ``leg`` = week;
  ``draft_picks`` lists traded picks; ``status`` in ``complete, failed, ...``.
* Rosters: ``settings`` may lack ``fpts_decimal``/``fpts_against``;
  ``reserve``, ``taxi`` and even ``players`` may be ``null``.
* Unknown users/leagues answer ``200 null`` or ``404 null`` (both become ``None``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ff.data.cache import MissingResource, cached_json
from ff.paths import CACHE_DIR, RAW_DIR
from ff.utils import get_logger

log = get_logger(__name__)

SLEEPER_BASE = "https://api.sleeper.app/v1"
SLEEPER_FANTASY_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")
PLAYERS_MAX_AGE_HOURS = 24.0

__all__ = ["SleeperClient", "SLEEPER_BASE", "SLEEPER_FANTASY_POSITIONS", "players_frame"]


def _safe(s: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


class SleeperClient:
    """Thin cached wrapper over the Sleeper v1 read API.

    Every method returns the decoded JSON (``dict``/``list``) or ``None`` when
    Sleeper answers ``null``/404 (unknown user, league, draft ...). Pass
    ``force=True`` to any method to bypass the cache.
    """

    def __init__(self, base: str = SLEEPER_BASE, cache_hours: float = 1.0,
                 cache_dir: str | Path | None = None, sport: str = "nfl") -> None:
        self.base = base.rstrip("/")
        self.cache_hours = float(cache_hours)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR / "sleeper"
        self.sport = sport

    # ------------------------------------------------------------------ core
    def _get(self, path: str, name: str, *, force: bool = False, max_age_hours: float | None = None,
             params: dict[str, Any] | None = None, directory: Path | None = None) -> Any:
        url = f"{self.base}/{path.lstrip('/')}"
        ttl = self.cache_hours if max_age_hours is None else max_age_hours
        try:
            return cached_json(name, url, force=force, max_age_hours=ttl, params=params,
                               directory=directory or self.cache_dir)
        except MissingResource:
            log.warning("sleeper: %s not found", url)
            return None

    # ----------------------------------------------------------------- state
    def get_state(self, sport: str | None = None, force: bool = False) -> dict[str, Any] | None:
        """``GET /state/{sport}``: ``week, leg, season, season_type, display_week, season_start_date``."""
        sp = sport or self.sport
        return self._get(f"state/{sp}", f"state_{sp}.json", force=force)

    # ----------------------------------------------------------------- users
    def get_user(self, username_or_id: str, force: bool = False) -> dict[str, Any] | None:
        """``GET /user/{username_or_id}`` -> ``user_id, username, display_name, avatar`` (``None`` if unknown)."""
        return self._get(f"user/{username_or_id}", f"user_{_safe(username_or_id)}.json", force=force)

    def get_user_leagues(self, user_id: str, season: int | str, sport: str | None = None,
                         force: bool = False) -> list[dict[str, Any]]:
        """``GET /user/{user_id}/leagues/{sport}/{season}`` -> list of league objects (may be empty)."""
        sp = sport or self.sport
        out = self._get(f"user/{user_id}/leagues/{sp}/{season}", f"user_{_safe(user_id)}_leagues_{sp}_{season}.json",
                        force=force)
        return list(out or [])

    def get_user_drafts(self, user_id: str, season: int | str, sport: str | None = None,
                        force: bool = False) -> list[dict[str, Any]]:
        sp = sport or self.sport
        out = self._get(f"user/{user_id}/drafts/{sp}/{season}", f"user_{_safe(user_id)}_drafts_{sp}_{season}.json",
                        force=force)
        return list(out or [])

    # ---------------------------------------------------------------- league
    def get_league(self, league_id: str, force: bool = False) -> dict[str, Any] | None:
        """``GET /league/{league_id}`` (settings, scoring_settings, roster_positions, draft_id, ...)."""
        return self._get(f"league/{league_id}", f"league_{_safe(league_id)}.json", force=force)

    def get_rosters(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/rosters`` -> ``roster_id, owner_id, co_owners, players, starters,
        reserve, taxi, settings{wins,losses,ties,fpts,fpts_decimal,fpts_against,...}``."""
        return list(self._get(f"league/{league_id}/rosters", f"league_{_safe(league_id)}_rosters.json", force=force) or [])

    def get_users(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/users`` -> ``user_id, display_name, metadata{team_name,...}, is_owner``."""
        return list(self._get(f"league/{league_id}/users", f"league_{_safe(league_id)}_users.json", force=force) or [])

    def get_matchups(self, league_id: str, week: int, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/matchups/{week}`` (see module docstring; ``[]`` when unavailable)."""
        return list(self._get(f"league/{league_id}/matchups/{int(week)}",
                              f"league_{_safe(league_id)}_matchups_w{int(week)}.json", force=force) or [])

    def get_all_matchups(self, league_id: str, weeks: Iterable[int], force: bool = False) -> dict[int, list[dict[str, Any]]]:
        """Matchups for several weeks: ``{week: [...]}`` (weeks with no data map to ``[]``)."""
        return {int(w): self.get_matchups(league_id, int(w), force=force) for w in weeks}

    def get_transactions(self, league_id: str, round_week: int, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/transactions/{round}`` (``round`` = NFL week / leg)."""
        return list(self._get(f"league/{league_id}/transactions/{int(round_week)}",
                              f"league_{_safe(league_id)}_transactions_w{int(round_week)}.json", force=force) or [])

    def get_traded_picks(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/traded_picks`` -> ``season, round, roster_id, previous_owner_id, owner_id``."""
        return list(self._get(f"league/{league_id}/traded_picks", f"league_{_safe(league_id)}_traded_picks.json",
                              force=force) or [])

    def get_drafts(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/drafts`` -> draft objects (``draft_id, type, status, settings, draft_order``)."""
        return list(self._get(f"league/{league_id}/drafts", f"league_{_safe(league_id)}_drafts.json", force=force) or [])

    def get_winners_bracket(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /league/{league_id}/winners_bracket`` -> ``[{r, m, t1, t2, w, l, p, t1_from, t2_from}]``."""
        return list(self._get(f"league/{league_id}/winners_bracket", f"league_{_safe(league_id)}_winners_bracket.json",
                              force=force) or [])

    def get_losers_bracket(self, league_id: str, force: bool = False) -> list[dict[str, Any]]:
        return list(self._get(f"league/{league_id}/losers_bracket", f"league_{_safe(league_id)}_losers_bracket.json",
                              force=force) or [])

    # ----------------------------------------------------------------- draft
    def get_draft(self, draft_id: str, force: bool = False) -> dict[str, Any] | None:
        """``GET /draft/{draft_id}`` -> ``type, status, settings{rounds,teams,...}, draft_order{user_id: slot},
        slot_to_roster_id{slot: roster_id}``."""
        return self._get(f"draft/{draft_id}", f"draft_{_safe(draft_id)}.json", force=force)

    def get_draft_picks(self, draft_id: str, force: bool = False) -> list[dict[str, Any]]:
        """``GET /draft/{draft_id}/picks`` -> ``pick_no, round, draft_slot, roster_id, picked_by, player_id,
        is_keeper, metadata{first_name,last_name,position,team}``."""
        return list(self._get(f"draft/{draft_id}/picks", f"draft_{_safe(draft_id)}_picks.json", force=force) or [])

    def get_traded_draft_picks(self, draft_id: str, force: bool = False) -> list[dict[str, Any]]:
        return list(self._get(f"draft/{draft_id}/traded_picks", f"draft_{_safe(draft_id)}_traded_picks.json",
                              force=force) or [])

    # --------------------------------------------------------------- players
    def get_players(self, sport: str | None = None, force: bool = False) -> dict[str, dict[str, Any]]:
        """``GET /players/{sport}`` (~14 MB, cached 24h in ``RAW_DIR/sleeper_players.json``).

        Returns ``{sleeper_id: player}`` where a player has ``full_name, position, fantasy_positions,
        team, active, status, search_rank, injury_status, gsis_id, espn_id, yahoo_id, ...``. Team
        defenses are keyed by team code (``'KC'``) with ``position == 'DEF'``.
        """
        sp = sport or self.sport
        name = "sleeper_players.json" if sp == "nfl" else f"sleeper_players_{sp}.json"
        out = self._get(f"players/{sp}", name, force=force, max_age_hours=PLAYERS_MAX_AGE_HOURS, directory=RAW_DIR)
        return dict(out or {})

    def get_trending(self, kind: str = "add", hours: int = 24, limit: int = 25, sport: str | None = None,
                     force: bool = False) -> list[dict[str, Any]]:
        """``GET /players/{sport}/trending/{add|drop}`` -> ``[{player_id, count}]``."""
        sp = sport or self.sport
        if kind not in ("add", "drop"):
            raise ValueError("kind must be 'add' or 'drop'")
        out = self._get(f"players/{sp}/trending/{kind}", f"trending_{sp}_{kind}_{int(hours)}h_{int(limit)}.json",
                        force=force, params={"lookback_hours": int(hours), "limit": int(limit)})
        return list(out or [])


def players_frame(players: dict[str, dict[str, Any]], fantasy_only: bool = True) -> pd.DataFrame:
    """Flatten the Sleeper player dump to one row per ``sleeper_id``.

    Columns: ``sleeper_id, name, position, fantasy_positions, team, active, status, search_rank,
    injury_status, age, years_exp, depth_chart_order, gsis_id, espn_id, yahoo_id``. Team defenses get
    ``name = '<City> <Nickname>'`` and ``position = 'DEF'``. ``fantasy_only`` keeps QB/RB/WR/TE/K/DEF.
    """
    rows = []
    for sid, p in players.items():
        if not isinstance(p, dict):
            continue
        fps = [str(x) for x in (p.get("fantasy_positions") or [])]
        pos = p.get("position")
        if fantasy_only and pos not in SLEEPER_FANTASY_POSITIONS and not any(f in SLEEPER_FANTASY_POSITIONS for f in fps):
            continue
        name = p.get("full_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x)
        gsis = p.get("gsis_id")
        rows.append({
            "sleeper_id": str(sid), "name": name, "position": pos, "fantasy_positions": fps,
            "team": p.get("team"), "active": bool(p.get("active", False)), "status": p.get("status"),
            "search_rank": p.get("search_rank"), "injury_status": p.get("injury_status"), "age": p.get("age"),
            "years_exp": p.get("years_exp"), "depth_chart_order": p.get("depth_chart_order"),
            "gsis_id": gsis.strip() if isinstance(gsis, str) else None,
            "espn_id": None if p.get("espn_id") is None else str(p.get("espn_id")),
            "yahoo_id": None if p.get("yahoo_id") is None else str(p.get("yahoo_id")),
        })
    cols = ["sleeper_id", "name", "position", "fantasy_positions", "team", "active", "status", "search_rank",
            "injury_status", "age", "years_exp", "depth_chart_order", "gsis_id", "espn_id", "yahoo_id"]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
    return pd.DataFrame(rows)[cols]
