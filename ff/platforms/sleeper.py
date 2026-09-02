"""Sleeper adapter: :class:`~ff.config.LeagueConfig` + :class:`~ff.platforms.base.LeagueSnapshot` from a league.

Verified against live 2026 leagues (see :mod:`ff.data.sleeper_api`). Conventions:

* ``team_id`` = ``str(roster_id)``; ``owner`` = the owner's ``display_name``; ``team_name`` =
  ``users[].metadata.team_name`` when set, else the display name.
* Roster slots come from aligning ``roster.starters`` with the non-bench entries of
  ``league.roster_positions`` (``'0'`` = empty slot); everything else is ``BN`` unless the id
  sits in ``reserve`` (``IR``) or ``taxi`` (``TAXI``).
* The schedule is the per-week ``matchups`` feed paired by ``matchup_id`` (lower ``roster_id``
  is "home"; Sleeper has no home/away). Regular-season weeks ``start_week..playoff_week_start-1``
  are always included; playoff weeks are included with ``playoff=True`` once the week has
  arrived (Sleeper publishes placeholder pairings for future playoff weeks — ignored unless
  ``include_future_playoffs=True``).
* Free agents = every active QB/RB/WR/TE/K/DEF in the player dump with an NFL team and
  ``search_rank < max_search_rank`` (default 2000) that is rostered nowhere.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ff.config import NON_LINEUP_SLOTS, LeagueConfig, league_config_from_sleeper
from ff.data.sleeper_api import SLEEPER_FANTASY_POSITIONS, SleeperClient
from ff.platforms.base import DRAFT_COLS, ROSTER_COLS, SCHEDULE_COLS, TEAM_COLS, TRANSACTION_COLS, LeagueSnapshot
from ff.platforms.registry import map_platform_ids, resolve_id_map, sleeper_team_code, zero_unspecified_scoring
from ff.schemas import normalize_position
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["config_from_sleeper", "snapshot_from_sleeper", "discover_leagues", "align_roster_slots", "build_teams",
           "build_rosters", "build_schedule", "build_free_agents", "build_transactions", "build_draft_picks",
           "resolve_my_roster", "sleeper_week", "SLEEPER_TX_TYPES"]

SLEEPER_TX_TYPES = {"free_agent": "add", "waiver": "waiver", "trade": "trade", "commissioner": "commissioner"}
_EMPTY = ("0", "", None)


def _placeholder(sleeper_id: object) -> str:
    return f"sleeper_{sleeper_id}"


def _fantasy_position(p: dict[str, Any]) -> str | None:
    """Canonical position for a Sleeper player record (``FB -> RB``; falls back to ``fantasy_positions``)."""
    pos = normalize_position(p.get("position"))
    if pos:
        return pos
    for fp in p.get("fantasy_positions") or []:
        pos = normalize_position(fp)
        if pos:
            return pos
    return p.get("position")


def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def config_from_sleeper(league_id: str, *, client: SleeperClient | None = None, **overrides: Any) -> LeagueConfig:
    """``LeagueConfig`` for a Sleeper league via :func:`ff.config.league_config_from_sleeper`.

    Adds draft type/rounds/budget from the league's draft when available. ``overrides`` are
    top-level ``LeagueConfig.from_dict`` keys (e.g. ``platform={'sleeper_username': 'me'}``).
    """
    client = client or SleeperClient()
    league = client.get_league(str(league_id))
    if not league:
        raise LookupError(f"Sleeper league {league_id!r} not found")
    cfg = league_config_from_sleeper(league, **overrides)
    if "scoring" not in overrides:
        zero_unspecified_scoring(cfg, (league.get("scoring_settings") or {}).keys())
    draft = _league_draft(client, league)
    if draft:
        _apply_draft_settings(cfg, draft)
    if "platform" in overrides:
        for k, v in (overrides["platform"] or {}).items():
            setattr(cfg.platform, k, v)
    cfg.platform.platform = "sleeper"
    cfg.platform.league_id = str(league.get("league_id") or league_id)
    return cfg


def _league_draft(client: SleeperClient, league: dict[str, Any]) -> dict[str, Any] | None:
    draft_id = league.get("draft_id")
    draft = client.get_draft(str(draft_id)) if draft_id else None
    if draft:
        return draft
    drafts = client.get_drafts(str(league.get("league_id")))
    season = str(league.get("season"))
    for d in drafts:
        if str(d.get("season")) == season:
            return d
    return drafts[0] if drafts else None


def _apply_draft_settings(cfg: LeagueConfig, draft: dict[str, Any], my_user_id: str | None = None) -> None:
    dtype = str(draft.get("type") or "snake").lower()
    if dtype in ("snake", "linear", "auction"):
        cfg.draft.type = dtype
    settings = draft.get("settings") or {}
    if settings.get("rounds"):
        cfg.draft.rounds = int(settings["rounds"])
    if dtype == "auction" and settings.get("budget"):
        cfg.draft.budget = int(settings["budget"])
    if int(settings.get("reversal_round", 0) or 0) == 3:
        cfg.draft.third_round_reversal = True
    order = draft.get("draft_order") or {}
    if my_user_id and str(my_user_id) in order:
        cfg.draft.my_pick = int(order[str(my_user_id)])


# ---------------------------------------------------------------------------
# Building blocks (pure functions of the JSON payloads; unit-tested on fixtures)
# ---------------------------------------------------------------------------

def sleeper_week(state: dict[str, Any] | None, league: dict[str, Any]) -> int:
    """Current fantasy week for ``league``: the NFL state week while the league season is current,
    else the league's last scored leg."""
    settings = league.get("settings") or {}
    state = state or {}
    if state and str(state.get("season")) == str(league.get("season")):
        wk = state.get("week") or state.get("display_week") or settings.get("leg") or 1
    else:
        wk = settings.get("last_scored_leg") or settings.get("leg") or 1
    return max(1, int(wk))


def align_roster_slots(roster: dict[str, Any], roster_positions: list[str]) -> list[tuple[str, str]]:
    """``[(sleeper_id, slot)]`` for one roster: starters aligned to the lineup slots, then IR / TAXI / BN."""
    lineup = [p for p in roster_positions if p not in NON_LINEUP_SLOTS]
    starters = [str(s) if s is not None else "0" for s in (roster.get("starters") or [])]
    if starters and len(starters) != len(lineup):
        log.warning("roster %s: %d starters vs %d lineup slots; aligning by index",
                    roster.get("roster_id"), len(starters), len(lineup))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for i, sid in enumerate(starters):
        if sid in _EMPTY:
            continue
        slot = lineup[i] if i < len(lineup) else "BN"
        out.append((sid, slot))
        seen.add(sid)
    reserve = {str(x) for x in (roster.get("reserve") or []) if x not in _EMPTY}
    taxi = {str(x) for x in (roster.get("taxi") or []) if x not in _EMPTY}
    players = [str(x) for x in (roster.get("players") or []) if x not in _EMPTY]
    for sid in players + sorted((reserve | taxi) - set(players)):
        if sid in seen:
            continue
        seen.add(sid)
        out.append((sid, "IR" if sid in reserve else ("TAXI" if sid in taxi else "BN")))
    return out


def build_teams(rosters: list[dict[str, Any]], users: list[dict[str, Any]], league: dict[str, Any]) -> pd.DataFrame:
    """:data:`~ff.platforms.base.TEAM_COLS` frame (+ ``owner_id, co_owners, total_moves, roster_id``)."""
    umap = {str(u.get("user_id")): u for u in users}
    budget = int((league.get("settings") or {}).get("waiver_budget", 100) or 0)
    rows = []
    for r in sorted(rosters, key=lambda x: int(x.get("roster_id", 0))):
        s = r.get("settings") or {}
        owner_id = r.get("owner_id")
        user = umap.get(str(owner_id), {}) if owner_id is not None else {}
        display = user.get("display_name") or (f"Team {r.get('roster_id')}" if owner_id is None else str(owner_id))
        team_name = (user.get("metadata") or {}).get("team_name") or display
        pf = float(s.get("fpts", 0) or 0) + float(s.get("fpts_decimal", 0) or 0) / 100.0
        pa = float(s.get("fpts_against", 0) or 0) + float(s.get("fpts_against_decimal", 0) or 0) / 100.0
        rows.append({
            "team_id": str(r.get("roster_id")), "team_name": team_name, "owner": display,
            "wins": int(s.get("wins", 0) or 0), "losses": int(s.get("losses", 0) or 0), "ties": int(s.get("ties", 0) or 0),
            "points_for": pf, "points_against": pa,
            "faab_left": budget - int(s.get("waiver_budget_used", 0) or 0),
            "waiver_priority": s.get("waiver_position"),
            "owner_id": None if owner_id is None else str(owner_id),
            "co_owners": [str(x) for x in (r.get("co_owners") or [])],
            "total_moves": int(s.get("total_moves", 0) or 0), "roster_id": int(r.get("roster_id", 0)),
        })
    if not rows:
        return _empty(TEAM_COLS)
    return pd.DataFrame(rows)


def build_rosters(rosters: list[dict[str, Any]], roster_positions: list[str], id_map: Any,
                  players: dict[str, dict[str, Any]] | None = None, acquired: dict[tuple[str, str], str] | None = None,
                  keep_unmapped: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """:data:`~ff.platforms.base.ROSTER_COLS` frame (+ ``platform_id, name, position, nfl_team``) and the
    Sleeper ids that could not be mapped (kept with ``player_id = 'sleeper_<id>'`` when ``keep_unmapped``)."""
    entries: list[tuple[str, str, str]] = []  # team_id, sleeper_id, slot
    for r in rosters:
        tid = str(r.get("roster_id"))
        for sid, slot in align_roster_slots(r, roster_positions):
            entries.append((tid, sid, slot))
    if not entries:
        return _empty(ROSTER_COLS + ["platform_id", "name", "position", "nfl_team"]), []
    sids = [e[1] for e in entries]
    mapped = map_platform_ids(sids, "sleeper", id_map)
    unmapped = sorted({s for s, m in zip(sids, mapped) if m is None})
    players = players or {}
    acquired = acquired or {}
    rows = []
    for (tid, sid, slot), gsis in zip(entries, mapped):
        if gsis is None:
            if not keep_unmapped:
                continue
            gsis = _placeholder(sid)
        p = players.get(sid) or {}
        team_code = sleeper_team_code(sid) if p.get("position") == "DEF" or (not sid.isdigit()) else None
        name = p.get("full_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x) or (f"{team_code} DST" if team_code else sid)
        pos = "DST" if p.get("position") == "DEF" or team_code else _fantasy_position(p)
        rows.append({"team_id": tid, "player_id": gsis, "slot": slot, "acquired": acquired.get((tid, sid), "unknown"),
                     "platform_id": sid, "name": name, "position": pos, "nfl_team": p.get("team") or team_code})
    if unmapped:
        log.warning("sleeper: %d rostered ids unmapped (e.g. %s)", len(unmapped), unmapped[:5])
    return pd.DataFrame(rows), unmapped


def build_schedule(matchups_by_week: dict[int, list[dict[str, Any]]], current_week: int, playoff_start: int,
                   playoff_end: int | None = None, include_future_playoffs: bool = False) -> pd.DataFrame:
    """:data:`~ff.platforms.base.SCHEDULE_COLS` frame (+ ``matchup_id``) from per-week matchup lists."""
    rows = []
    for week in sorted(matchups_by_week):
        ms = matchups_by_week[week] or []
        is_playoff = week >= playoff_start
        if is_playoff and playoff_end is not None and week > playoff_end:
            continue
        if is_playoff and week > current_week and not include_future_playoffs:
            continue
        groups: dict[Any, list[dict[str, Any]]] = {}
        for m in ms:
            mid = m.get("matchup_id")
            if mid is None:
                continue  # bye
            groups.setdefault(mid, []).append(m)
        for mid, pair in groups.items():
            pair = sorted(pair, key=lambda x: int(x.get("roster_id", 0)))
            if len(pair) != 2:
                log.debug("week %s matchup %s has %d rosters; skipped", week, mid, len(pair))
                continue
            home, away = pair
            hp, ap = float(home.get("points") or 0.0), float(away.get("points") or 0.0)
            if week < current_week:
                hs, as_ = hp, ap
            elif week == current_week and (hp > 0 or ap > 0):
                hs, as_ = hp, ap
            else:
                hs, as_ = np.nan, np.nan
            rows.append({"week": int(week), "home_team_id": str(home["roster_id"]), "away_team_id": str(away["roster_id"]),
                         "home_score": hs, "away_score": as_, "playoff": bool(is_playoff), "matchup_id": mid})
    if not rows:
        return _empty(SCHEDULE_COLS + ["matchup_id"])
    return pd.DataFrame(rows)


def build_free_agents(players: dict[str, dict[str, Any]], rostered_platform_ids: Iterable[str], id_map: Any,
                      rostered_player_ids: Iterable[str] = (), max_search_rank: int = 2000,
                      positions: Iterable[str] = SLEEPER_FANTASY_POSITIONS) -> pd.DataFrame:
    """Unrostered, active, on-a-team QB/RB/WR/TE/K/DEF players with ``search_rank < max_search_rank``.

    Columns: ``player_id, platform_id, name, position, team, search_rank, injury_status, status, age,
    years_exp, depth_chart_order``; sorted by ``search_rank``. Team defenses map to ``DST_<TEAM>``.
    """
    rostered = {str(x) for x in rostered_platform_ids}
    rostered_gsis = {str(x) for x in rostered_player_ids}
    pos_set = set(positions)
    cands: list[tuple[str, dict[str, Any]]] = []
    for sid, p in players.items():
        if not isinstance(p, dict) or str(sid) in rostered:
            continue
        pos = p.get("position")
        fps = set(p.get("fantasy_positions") or [])
        if pos not in pos_set and not (fps & pos_set):
            continue
        if not p.get("active", False) or not p.get("team"):
            continue
        if pos != "DEF":
            rank = p.get("search_rank")
            if rank is None or int(rank) >= max_search_rank:
                continue
        cands.append((str(sid), p))
    if not cands:
        return _empty(["player_id", "platform_id", "name", "position", "team", "search_rank", "injury_status",
                       "status", "age", "years_exp", "depth_chart_order"])
    mapped = map_platform_ids([s for s, _ in cands], "sleeper", id_map)
    rows = []
    n_unmapped = 0
    for (sid, p), gsis in zip(cands, mapped):
        if gsis is None:
            n_unmapped += 1
            continue
        if gsis in rostered_gsis:
            continue
        is_def = p.get("position") == "DEF"
        name = p.get("full_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x)
        rows.append({"player_id": gsis, "platform_id": sid, "name": name, "position": "DST" if is_def else _fantasy_position(p),
                     "team": p.get("team"), "search_rank": np.nan if is_def else p.get("search_rank"),
                     "injury_status": p.get("injury_status"), "status": p.get("status"), "age": p.get("age"),
                     "years_exp": p.get("years_exp"), "depth_chart_order": p.get("depth_chart_order")})
    if n_unmapped:
        log.info("sleeper: %d free agents skipped (no gsis id)", n_unmapped)
    df = pd.DataFrame(rows)
    df["search_rank"] = pd.to_numeric(df["search_rank"], errors="coerce")
    return df.sort_values(["search_rank", "name"], na_position="last").drop_duplicates("player_id").reset_index(drop=True)


def build_transactions(tx_by_week: dict[int, list[dict[str, Any]]], id_map: Any) -> pd.DataFrame:
    """:data:`~ff.platforms.base.TRANSACTION_COLS` frame (+ ``direction, platform_id, transaction_id, status,
    created``). ``type`` in ``add, drop, waiver, trade, commissioner``; ``faab_bid`` = ``settings.waiver_bid``."""
    recs: list[dict[str, Any]] = []
    for week, txs in sorted(tx_by_week.items()):
        for tx in txs or []:
            status = tx.get("status")
            if status not in ("complete", None):
                continue
            ttype = str(tx.get("type") or "")
            base = SLEEPER_TX_TYPES.get(ttype, ttype)
            bid = (tx.get("settings") or {}).get("waiver_bid")
            created = tx.get("created")
            created_iso = _dt.datetime.fromtimestamp(created / 1000, tz=_dt.timezone.utc).isoformat() if created else None
            wk = int(tx.get("leg") or week)
            for sid, rid in (tx.get("adds") or {}).items():
                recs.append({"week": wk, "team_id": str(rid), "type": base,
                             "platform_id": str(sid), "faab_bid": float(bid) if bid is not None and base == "waiver" else np.nan,
                             "direction": "in", "transaction_id": tx.get("transaction_id"), "status": status, "created": created_iso})
            for sid, rid in (tx.get("drops") or {}).items():
                recs.append({"week": wk, "team_id": str(rid), "type": "trade" if base == "trade" else "drop",
                             "platform_id": str(sid), "faab_bid": np.nan, "direction": "out",
                             "transaction_id": tx.get("transaction_id"), "status": status, "created": created_iso})
    if not recs:
        return _empty(TRANSACTION_COLS + ["direction", "platform_id", "transaction_id", "status", "created"])
    df = pd.DataFrame(recs)
    df["player_id"] = map_platform_ids(df["platform_id"].tolist(), "sleeper", id_map)
    df["player_id"] = [g if g is not None else _placeholder(s) for g, s in zip(df["player_id"], df["platform_id"])]
    return df[TRANSACTION_COLS + ["direction", "platform_id", "transaction_id", "status", "created"]]


def build_draft_picks(picks: list[dict[str, Any]], id_map: Any, draft: dict[str, Any] | None = None) -> pd.DataFrame:
    """:data:`~ff.platforms.base.DRAFT_COLS` frame (+ ``draft_slot, picked_by, is_keeper, name, position``)."""
    if not picks:
        return _empty(DRAFT_COLS + ["draft_slot", "picked_by", "is_keeper", "name", "position"])
    slot_to_roster = {str(k): v for k, v in ((draft or {}).get("slot_to_roster_id") or {}).items()}
    rows = []
    for p in picks:
        rid = p.get("roster_id")
        if rid is None:
            rid = slot_to_roster.get(str(p.get("draft_slot")))
        md = p.get("metadata") or {}
        rows.append({"pick_no": int(p.get("pick_no", 0) or 0), "round": int(p.get("round", 0) or 0),
                     "team_id": None if rid is None else str(rid), "platform_id": str(p.get("player_id")),
                     "draft_slot": p.get("draft_slot"), "picked_by": p.get("picked_by"), "is_keeper": bool(p.get("is_keeper") or False),
                     "name": " ".join(x for x in (md.get("first_name"), md.get("last_name")) if x) or None,
                     "position": md.get("position")})
    df = pd.DataFrame(rows).sort_values("pick_no")
    mapped = map_platform_ids(df["platform_id"].tolist(), "sleeper", id_map)
    df["player_id"] = [g if g is not None else _placeholder(s) for g, s in zip(mapped, df["platform_id"])]
    return df[DRAFT_COLS + ["draft_slot", "picked_by", "is_keeper", "name", "position", "platform_id"]].reset_index(drop=True)


def resolve_my_roster(rosters: list[dict[str, Any]], users: list[dict[str, Any]], *, my_team_id: str | None = None,
                      username: str | None = None, my_team_name: str | None = None,
                      client: SleeperClient | None = None) -> tuple[str | None, str | None]:
    """``(roster_id, user_id)`` of my team: explicit ``my_team_id`` > ``username`` (owner or co-owner)
    > ``my_team_name`` (team name or display name, case-insensitive)."""
    if my_team_id is not None and str(my_team_id) != "":
        rid = str(my_team_id)
        for r in rosters:
            if str(r.get("roster_id")) == rid:
                return rid, (None if r.get("owner_id") is None else str(r.get("owner_id")))
        log.warning("my_team_id %s is not a roster in this league", rid)
    user_id: str | None = None
    if username:
        uname = str(username).strip()
        for u in users:
            if uname.lower() in {str(u.get("display_name", "")).lower(), str(u.get("username", "")).lower(), str(u.get("user_id"))}:
                user_id = str(u.get("user_id"))
                break
        if user_id is None and client is not None:
            u = client.get_user(uname)
            if u:
                user_id = str(u.get("user_id"))
        if user_id is None:
            log.warning("Sleeper user %r not found among league members", username)
    if user_id is not None:
        for r in rosters:
            if str(r.get("owner_id")) == user_id or user_id in {str(x) for x in (r.get("co_owners") or [])}:
                return str(r.get("roster_id")), user_id
        log.warning("user %s has no roster in this league", user_id)
    if my_team_name:
        want = str(my_team_name).strip().lower()
        for u in users:
            names = {str((u.get("metadata") or {}).get("team_name", "")).lower(), str(u.get("display_name", "")).lower()}
            if want in names:
                uid = str(u.get("user_id"))
                for r in rosters:
                    if str(r.get("owner_id")) == uid:
                        return str(r.get("roster_id")), uid
    return None, user_id


def _acquisition_map(picks_df: pd.DataFrame, tx_df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """``(team_id, sleeper_id) -> 'draft' | 'add' | 'waiver' | 'trade'`` (latest transaction wins over the draft)."""
    out: dict[tuple[str, str], str] = {}
    if not picks_df.empty:
        for r in picks_df.itertuples():
            if r.team_id is not None:
                out[(str(r.team_id), str(r.platform_id))] = "draft"
    if not tx_df.empty:
        ins = tx_df[tx_df["direction"] == "in"].sort_values("created")
        for r in ins.itertuples():
            out[(str(r.team_id), str(r.platform_id))] = str(r.type)
    return out


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def snapshot_from_sleeper(cfg_or_league_id: LeagueConfig | str, username: str | None = None,
                          my_team_id: str | None = None, week: int | None = None, id_map: Any = None, *,
                          client: SleeperClient | None = None, transaction_weeks: int = 3,
                          include_free_agents: bool = True, max_search_rank: int = 2000,
                          include_future_playoffs: bool = False, force: bool = False) -> LeagueSnapshot:
    """Full :class:`LeagueSnapshot` for a Sleeper league (DESIGN.md §2.5).

    ``cfg_or_league_id`` is a ``LeagueConfig`` (platform sleeper) or a league id (config is built).
    ``username`` / ``my_team_id`` override ``cfg.platform.sleeper_username`` / ``my_team_id``.
    ``week`` defaults to the current NFL week from ``/state/nfl``. ``id_map`` is any object with
    ``to_gsis`` (default: :func:`ff.platforms.registry.resolve_id_map`). ``client`` allows injection
    (tests). The returned snapshot's ``config`` has ``platform.my_team_id`` and the draft slot filled.
    """
    client = client or SleeperClient()
    if isinstance(cfg_or_league_id, LeagueConfig):
        cfg = cfg_or_league_id
        league_id = str(cfg.platform.league_id or "")
        if not league_id:
            raise ValueError("cfg.platform.league_id is required for a Sleeper snapshot")
        league = client.get_league(league_id, force=force)
        if not league:
            raise LookupError(f"Sleeper league {league_id!r} not found")
    else:
        league_id = str(cfg_or_league_id)
        league = client.get_league(league_id, force=force)
        if not league:
            raise LookupError(f"Sleeper league {league_id!r} not found")
        cfg = league_config_from_sleeper(league)
        zero_unspecified_scoring(cfg, (league.get("scoring_settings") or {}).keys())
    cfg.platform.platform = "sleeper"
    cfg.platform.league_id = str(league.get("league_id") or league_id)
    settings = league.get("settings") or {}
    roster_positions = list(league.get("roster_positions") or [])
    season = int(league.get("season") or cfg.season)
    state = client.get_state(force=force) or {}
    cur_week = sleeper_week(state, league)
    week_i = int(week) if week is not None else cur_week
    idm = resolve_id_map(id_map)

    rosters = client.get_rosters(league_id, force=force)
    users = client.get_users(league_id, force=force)
    teams = build_teams(rosters, users, league)

    # my team
    username = username or cfg.platform.sleeper_username
    my_team_id = my_team_id or cfg.platform.my_team_id
    my_rid, my_uid = resolve_my_roster(rosters, users, my_team_id=my_team_id, username=username,
                                       my_team_name=cfg.platform.my_team_name, client=client)
    if my_rid is None:
        log.warning("could not resolve my team (set platform.sleeper_username or platform.my_team_id)")
    cfg.platform.my_team_id = my_rid
    if username and not cfg.platform.sleeper_username:
        cfg.platform.sleeper_username = str(username)

    # draft
    draft = _league_draft(client, league)
    picks = client.get_draft_picks(str(draft["draft_id"]), force=force) if draft and draft.get("draft_id") else []
    draft_df = build_draft_picks(picks, idm, draft)
    if draft:
        _apply_draft_settings(cfg, draft, my_uid)

    # transactions (last `transaction_weeks` weeks incl. current)
    tx_weeks = list(range(max(1, week_i - int(transaction_weeks) + 1), week_i + 1))
    tx_by_week = {w: client.get_transactions(league_id, w, force=force) for w in tx_weeks}
    tx_df = build_transactions(tx_by_week, idm)

    # rosters (the player dump also supplies names/positions for roster rows)
    players = client.get_players(force=False)
    roster_df, unmapped = build_rosters(rosters, roster_positions, idm, players=players,
                                        acquired=_acquisition_map(draft_df, tx_df))

    # schedule
    start_week = int(settings.get("start_week", 1) or 1)
    playoff_start = int(settings.get("playoff_week_start") or cfg.playoffs.start_week or (cfg.regular_season_weeks + 1))
    if playoff_start <= 0:  # Sleeper uses 0 for "no playoffs" (e.g. best-ball/chopped formats)
        playoff_start = cfg.regular_season_weeks + 1
    playoff_end = int(cfg.playoffs.end_week or (playoff_start + 2))
    last_week = max(playoff_end, week_i) if include_future_playoffs else max(playoff_start - 1, min(week_i, playoff_end))
    weeks = list(range(start_week, last_week + 1))
    matchups = client.get_all_matchups(league_id, weeks, force=force)
    schedule = build_schedule(matchups, week_i, playoff_start, playoff_end, include_future_playoffs)

    # free agents
    rostered_platform = set(roster_df["platform_id"].astype(str)) if not roster_df.empty else set()
    if include_free_agents:
        fa = build_free_agents(players, rostered_platform, idm, rostered_player_ids=roster_df["player_id"].tolist(),
                               max_search_rank=max_search_rank)
    else:
        fa = _empty(["player_id"])

    snap = LeagueSnapshot(config=cfg, season=season, week=week_i, teams=teams, rosters=roster_df, schedule=schedule,
                          free_agents=fa, transactions=tx_df, draft_picks=draft_df, my_team_id=my_rid,
                          unmapped_players=unmapped,
                          fetched_at=_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"))
    log.info("sleeper snapshot: league %s season %s week %s: %d teams, %d roster rows, %d schedule rows, %d FAs, my team %s",
             league_id, season, week_i, len(teams), len(roster_df), len(schedule), len(fa), my_rid)
    return snap.validate()


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_leagues(username: str, season: int = 2026, *, client: SleeperClient | None = None,
                     sport: str = "nfl") -> pd.DataFrame:
    """Leagues of a Sleeper user for ``season``: ``league_id, name, status, season, num_teams, scoring
    (ppr/half_ppr/standard), superflex, te_premium, roster_positions, playoff_teams, playoff_week_start,
    waiver_type, faab_budget, draft_id, previous_league_id, dynasty (bool), user_id``."""
    client = client or SleeperClient()
    user = client.get_user(str(username))
    if not user:
        raise LookupError(f"Sleeper user {username!r} not found")
    uid = str(user.get("user_id"))
    rows = []
    for L in client.get_user_leagues(uid, season, sport=sport):
        s = L.get("settings") or {}
        sc = L.get("scoring_settings") or {}
        rec = float(sc.get("rec", 0) or 0)
        rp = list(L.get("roster_positions") or [])
        rows.append({
            "league_id": str(L.get("league_id")), "name": L.get("name"), "status": L.get("status"),
            "season": int(L.get("season") or season), "num_teams": int(s.get("num_teams") or L.get("total_rosters") or 0),
            "scoring": "ppr" if rec >= 1 else ("half_ppr" if rec > 0 else "standard"),
            "superflex": "SUPER_FLEX" in rp, "te_premium": float(sc.get("bonus_rec_te", 0) or 0) > 0,
            "roster_positions": rp, "playoff_teams": s.get("playoff_teams"), "playoff_week_start": s.get("playoff_week_start"),
            "waiver_type": "faab" if int(s.get("waiver_type", 0) or 0) == 2 else "rolling", "faab_budget": s.get("waiver_budget"),
            "draft_id": L.get("draft_id"), "previous_league_id": L.get("previous_league_id"),
            "dynasty": int(s.get("type", 0) or 0) == 2 or bool(s.get("taxi_slots")), "user_id": uid,
        })
    cols = ["league_id", "name", "status", "season", "num_teams", "scoring", "superflex", "te_premium", "roster_positions",
            "playoff_teams", "playoff_week_start", "waiver_type", "faab_budget", "draft_id", "previous_league_id", "dynasty", "user_id"]
    return pd.DataFrame(rows, columns=cols)
