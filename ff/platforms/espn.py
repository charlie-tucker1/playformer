"""ESPN adapter: :class:`~ff.config.LeagueConfig` + :class:`~ff.platforms.base.LeagueSnapshot` from an ESPN league.

Built on :class:`ff.data.espn_api.EspnClient`. No public ESPN league was reachable while this was
written (every probed id answered 401/404), so the payload shapes follow ESPN's documented v3
JSON (as used by the ``espn-api`` project) and the live ``kona_player_info`` feed:

* ``teams[]``: ``id, abbrev, name`` (older seasons: ``location`` + ``nickname``), ``owners`` (SWIDs),
  ``record.overall{wins, losses, ties, pointsFor, pointsAgainst}``, ``waiverRank``,
  ``transactionCounter.acquisitionBudgetSpent``, ``roster.entries[]{playerId, lineupSlotId,
  acquisitionType, playerPoolEntry.player{id, fullName, defaultPositionId, proTeamId, injuryStatus}}``.
* ``members[]``: ``id`` (SWID), ``displayName``.
* ``schedule[]``: ``matchupPeriodId, home{teamId, totalPoints}, away{...}, winner, playoffTierType``.
* ``status``: ``currentMatchupPeriod, latestScoringPeriod, finalScoringPeriod``.
* ``draftDetail.picks[]``: ``overallPickNumber, roundId, roundPickNumber, teamId, playerId, bidAmount, keeper``.
* ``transactions[]`` (``mTransactions2``): ``type, status, teamId, scoringPeriodId, bidAmount,
  items[]{playerId, fromTeamId, toTeamId, type}``.

Conventions: ``team_id = str(teams[].id)``; DST ids ``-16000 - proTeamId`` -> ``DST_<TEAM>``;
``lineupSlotId`` -> Sleeper-style slot names via :data:`ff.data.espn_api.ESPN_LINEUP_SLOT`.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ff.config import ESPN_STAT_TO_KEY, LeagueConfig, league_config_from_espn
from ff.data.espn_api import EspnClient, espn_team, position_name, slot_name
from ff.platforms.base import DRAFT_COLS, ROSTER_COLS, SCHEDULE_COLS, TEAM_COLS, TRANSACTION_COLS, LeagueSnapshot
from ff.platforms.registry import map_platform_ids, resolve_id_map, zero_unspecified_scoring
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["config_from_espn", "snapshot_from_espn", "build_teams", "build_rosters", "build_schedule",
           "build_free_agents", "build_transactions", "build_draft_picks", "resolve_my_team", "espn_scoring_keys",
           "ESPN_TX_TYPES", "ESPN_ACQUISITION"]

ESPN_TX_TYPES = {"WAIVER": "waiver", "FREEAGENT": "add", "TRADE": "trade", "TRADE_ACCEPT": "trade", "ROSTER": None,
                 "DRAFT": None, "FUTURE_ROSTER": None, "WAIVER_ERROR": None, "TRADE_DECLINE": None, "TRADE_VETO": None}
ESPN_ACQUISITION = {"DRAFT": "draft", "ADD": "add", "TRADE": "trade", "WAIVER": "waiver", "UNDRAFTED_FREE_AGENT": "add",
                    "KEEPER": "keeper"}
_PLAYOFF_TIERS = {"WINNERS_BRACKET"}


def _placeholder(espn_id: object) -> str:
    return f"espn_{espn_id}"


def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


def _team_name(t: dict[str, Any]) -> str:
    name = t.get("name")
    if not name:
        name = " ".join(x for x in (t.get("location"), t.get("nickname")) if x)
    return name or f"Team {t.get('id')}"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def config_from_espn(league_id: str | int, season: int, *, cookies: dict[str, str] | None = None,
                     client: EspnClient | None = None, **overrides: Any) -> LeagueConfig:
    """``LeagueConfig`` from the league's ``mSettings`` view via :func:`ff.config.league_config_from_espn`.

    Adds draft type / rounds / auction budget from ``settings.draftSettings``. ``cookies`` are the
    ``espn_s2``/``SWID`` pair for private leagues (default: ``ESPN_S2``/``ESPN_SWID`` env vars).
    """
    client = client or EspnClient(league_id, season, cookies=cookies)
    settings = client.get_settings()
    cfg = league_config_from_espn(settings, league_id=league_id, season=season, **overrides)
    if "scoring" not in overrides:
        zero_unspecified_scoring(cfg, espn_scoring_keys(settings))
    _apply_draft_settings(cfg, settings)
    if "platform" in overrides:
        for k, v in (overrides["platform"] or {}).items():
            setattr(cfg.platform, k, v)
    cfg.platform.platform = "espn"
    cfg.platform.league_id = str(league_id)
    return cfg


_ESPN_KEY_EXPANSION = {"fgm_0_39": ("fgm_0_19", "fgm_20_29", "fgm_30_39"), "blk_kick_td": ("def_td",), "fum_rec_td": ("def_td",),
                       "int_td": ("def_td",), "kr_td": ("def_st_td",), "pr_td": ("def_st_td",)}


def espn_scoring_keys(settings: dict[str, Any]) -> set[str]:
    """Scoring keys an ESPN ``mSettings`` payload actually defines (after the converter's renames)."""
    keys: set[str] = set()
    for item in (settings.get("scoringSettings") or {}).get("scoringItems") or []:
        key = ESPN_STAT_TO_KEY.get(int(item.get("statId", -1)))
        if key:
            keys.update(_ESPN_KEY_EXPANSION.get(key, (key,)))
    return keys


def _apply_draft_settings(cfg: LeagueConfig, settings: dict[str, Any], my_team_id: str | None = None) -> None:
    ds = settings.get("draftSettings") or {}
    dtype = str(ds.get("type") or "").upper()
    if dtype == "AUCTION":
        cfg.draft.type = "auction"
        if ds.get("auctionBudget"):
            cfg.draft.budget = int(ds["auctionBudget"])
    elif dtype in ("SNAKE", "OFFLINE", "AUTOPICK"):
        cfg.draft.type = "snake"
    elif dtype == "LINEAR":
        cfg.draft.type = "linear"
    rs = settings.get("rosterSettings") or {}
    counts = rs.get("lineupSlotCounts") or {}
    n_slots = sum(int(v) for k, v in counts.items() if str(k) != "21")  # exclude IR
    if n_slots:
        cfg.draft.rounds = int(n_slots)
    order = [str(x) for x in (ds.get("pickOrder") or [])]
    if my_team_id is not None and str(my_team_id) in order:
        cfg.draft.my_pick = order.index(str(my_team_id)) + 1


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def build_teams(data: dict[str, Any], faab_budget: int | None = None) -> pd.DataFrame:
    """:data:`~ff.platforms.base.TEAM_COLS` frame (+ ``abbrev, owners, playoff_seed, budget_spent``)."""
    members = {str(m.get("id")): m for m in (data.get("members") or [])}
    settings = data.get("settings") or {}
    budget = faab_budget if faab_budget is not None else int((settings.get("acquisitionSettings") or {}).get("acquisitionBudget", 100) or 0)
    rows = []
    for t in sorted(data.get("teams") or [], key=lambda x: int(x.get("id", 0))):
        rec = ((t.get("record") or {}).get("overall") or {})
        owners = [str(o) for o in (t.get("owners") or [])]
        owner_names = [members.get(o, {}).get("displayName") or " ".join(x for x in (members.get(o, {}).get("firstName"), members.get(o, {}).get("lastName")) if x) or o for o in owners]
        spent = int((t.get("transactionCounter") or {}).get("acquisitionBudgetSpent", 0) or 0)
        rows.append({
            "team_id": str(t.get("id")), "team_name": _team_name(t), "owner": ", ".join(n for n in owner_names if n) or None,
            "wins": int(rec.get("wins", 0) or 0), "losses": int(rec.get("losses", 0) or 0), "ties": int(rec.get("ties", 0) or 0),
            "points_for": float(rec.get("pointsFor", 0.0) or 0.0), "points_against": float(rec.get("pointsAgainst", 0.0) or 0.0),
            "faab_left": budget - spent, "waiver_priority": t.get("waiverRank"),
            "abbrev": t.get("abbrev"), "owners": owners, "playoff_seed": t.get("playoffSeed"), "budget_spent": spent,
        })
    if not rows:
        return _empty(TEAM_COLS)
    return pd.DataFrame(rows)


def build_rosters(data: dict[str, Any], id_map: Any, keep_unmapped: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """:data:`~ff.platforms.base.ROSTER_COLS` frame (+ ``platform_id, name, position, nfl_team, injury_status``)
    from ``teams[].roster.entries`` and the ESPN ids that could not be mapped."""
    entries = []
    for t in data.get("teams") or []:
        tid = str(t.get("id"))
        for e in ((t.get("roster") or {}).get("entries") or []):
            p = ((e.get("playerPoolEntry") or {}).get("player") or {})
            pid = e.get("playerId", p.get("id"))
            if pid is None:
                continue
            entries.append({
                "team_id": tid, "platform_id": str(pid), "slot": slot_name(e.get("lineupSlotId")),
                "acquired": ESPN_ACQUISITION.get(str(e.get("acquisitionType") or "").upper(), str(e.get("acquisitionType") or "unknown").lower()),
                "name": p.get("fullName") or " ".join(x for x in (p.get("firstName"), p.get("lastName")) if x) or str(pid),
                "position": position_name(p.get("defaultPositionId")), "nfl_team": espn_team(p.get("proTeamId")),
                "injury_status": p.get("injuryStatus"),
            })
    if not entries:
        return _empty(ROSTER_COLS + ["platform_id", "name", "position", "nfl_team", "injury_status"]), []
    df = pd.DataFrame(entries)
    mapped = map_platform_ids(df["platform_id"].tolist(), "espn", id_map)
    unmapped = sorted({s for s, m in zip(df["platform_id"], mapped) if m is None})
    df["player_id"] = [g if g is not None else _placeholder(s) for g, s in zip(mapped, df["platform_id"])]
    if not keep_unmapped:
        df = df[~df["platform_id"].isin(unmapped)]
    if unmapped:
        log.warning("espn: %d rostered ids unmapped (e.g. %s)", len(unmapped), unmapped[:5])
    return df[ROSTER_COLS + ["platform_id", "name", "position", "nfl_team", "injury_status"]].reset_index(drop=True), unmapped


def build_schedule(data: dict[str, Any], current_week: int, include_consolation: bool = False) -> pd.DataFrame:
    """:data:`~ff.platforms.base.SCHEDULE_COLS` frame (+ ``matchup_id, tier``) from ``schedule[]``.

    ``week`` is the ESPN ``matchupPeriodId`` (equal to the NFL week during the regular season; a two-week
    playoff matchup keeps its first period id). Consolation-bracket games are dropped unless requested;
    ``playoff`` is True for ``WINNERS_BRACKET`` games. Scores are NaN for matchups not yet decided.
    """
    rows = []
    for m in data.get("schedule") or []:
        home, away = m.get("home") or {}, m.get("away") or {}
        if home.get("teamId") is None or away.get("teamId") is None:
            continue  # bye / TBD playoff slot
        tier = str(m.get("playoffTierType") or "NONE")
        if tier not in ("NONE", *_PLAYOFF_TIERS) and not include_consolation:
            continue
        week = int(m.get("matchupPeriodId") or 0)
        winner = str(m.get("winner") or "UNDECIDED")
        hp, ap = float(home.get("totalPoints") or 0.0), float(away.get("totalPoints") or 0.0)
        if winner != "UNDECIDED" or week < current_week or (week == current_week and (hp > 0 or ap > 0)):
            hs, as_ = hp, ap
        else:
            hs, as_ = np.nan, np.nan
        rows.append({"week": week, "home_team_id": str(home["teamId"]), "away_team_id": str(away["teamId"]),
                     "home_score": hs, "away_score": as_, "playoff": tier in _PLAYOFF_TIERS, "matchup_id": m.get("id"), "tier": tier})
    if not rows:
        return _empty(SCHEDULE_COLS + ["matchup_id", "tier"])
    return pd.DataFrame(rows).sort_values(["week", "matchup_id"]).reset_index(drop=True)


def build_free_agents(players: list[dict[str, Any]], rostered_platform_ids: Iterable[str], id_map: Any,
                      rostered_player_ids: Iterable[str] = ()) -> pd.DataFrame:
    """Free agents from ``kona_player_info`` entries: ``player_id, platform_id, name, position, team, status,
    pct_owned, pct_started, adp, injury_status, waiver_process_date`` (sorted by ownership)."""
    rostered = {str(x) for x in rostered_platform_ids}
    rostered_gsis = {str(x) for x in rostered_player_ids}
    cands = []
    for e in players:
        p = e.get("player") or {}
        pid = e.get("id", p.get("id"))
        if pid is None or str(pid) in rostered:
            continue
        if int(e.get("onTeamId", 0) or 0) != 0 or str(e.get("status") or "FREEAGENT") == "ONTEAM":
            continue
        cands.append((str(pid), e, p))
    cols = ["player_id", "platform_id", "name", "position", "team", "status", "pct_owned", "pct_started", "adp",
            "injury_status", "waiver_process_date"]
    if not cands:
        return _empty(cols)
    mapped = map_platform_ids([c[0] for c in cands], "espn", id_map)
    rows = []
    n_unmapped = 0
    for (pid, e, p), gsis in zip(cands, mapped):
        if gsis is None:
            n_unmapped += 1
            continue
        if gsis in rostered_gsis:
            continue
        own = p.get("ownership") or {}
        wpd = e.get("waiverProcessDate")
        rows.append({"player_id": gsis, "platform_id": pid, "name": p.get("fullName"),
                     "position": position_name(p.get("defaultPositionId")), "team": espn_team(p.get("proTeamId")),
                     "status": e.get("status"), "pct_owned": own.get("percentOwned", np.nan),
                     "pct_started": own.get("percentStarted", np.nan), "adp": own.get("averageDraftPosition", np.nan),
                     "injury_status": p.get("injuryStatus"),
                     "waiver_process_date": _dt.datetime.fromtimestamp(wpd / 1000, tz=_dt.timezone.utc).isoformat() if wpd else None})
    if n_unmapped:
        log.info("espn: %d free agents skipped (no gsis id)", n_unmapped)
    if not rows:
        return _empty(cols)
    df = pd.DataFrame(rows)[cols]
    df["pct_owned"] = pd.to_numeric(df["pct_owned"], errors="coerce")
    return df.sort_values("pct_owned", ascending=False, na_position="last").drop_duplicates("player_id").reset_index(drop=True)


def build_transactions(data: dict[str, Any], id_map: Any, weeks: Iterable[int] | None = None) -> pd.DataFrame:
    """:data:`~ff.platforms.base.TRANSACTION_COLS` frame (+ ``direction, platform_id, transaction_id, status``)
    from ``mTransactions2``. Only ``EXECUTED`` add/drop/waiver/trade transactions are kept (lineup moves,
    failed claims and declined trades are ignored)."""
    keep_weeks = None if weeks is None else {int(w) for w in weeks}
    recs = []
    for tx in data.get("transactions") or []:
        if str(tx.get("status") or "EXECUTED") != "EXECUTED":
            continue
        base = ESPN_TX_TYPES.get(str(tx.get("type") or "").upper(), None)
        if base is None:
            continue
        week = int(tx.get("scoringPeriodId") or 0)
        if keep_weeks is not None and week not in keep_weeks:
            continue
        bid = tx.get("bidAmount")
        for it in tx.get("items") or []:
            itype = str(it.get("type") or "").upper()
            pid = it.get("playerId")
            if pid is None or itype not in ("ADD", "DROP"):
                continue
            if itype == "ADD":
                tid, direction = it.get("toTeamId", tx.get("teamId")), "in"
                ttype = base
                faab = float(bid) if (bid is not None and base == "waiver") else np.nan
            else:
                tid, direction = it.get("fromTeamId", tx.get("teamId")), "out"
                ttype = "trade" if base == "trade" else "drop"
                faab = np.nan
            recs.append({"week": week, "team_id": str(tid), "type": ttype, "platform_id": str(pid), "faab_bid": faab,
                         "direction": direction, "transaction_id": tx.get("id"), "status": tx.get("status")})
    cols = TRANSACTION_COLS + ["direction", "platform_id", "transaction_id", "status"]
    if not recs:
        return _empty(cols)
    df = pd.DataFrame(recs)
    mapped = map_platform_ids(df["platform_id"].tolist(), "espn", id_map)
    df["player_id"] = [g if g is not None else _placeholder(s) for g, s in zip(mapped, df["platform_id"])]
    return df[cols]


def build_draft_picks(data: dict[str, Any], id_map: Any) -> pd.DataFrame:
    """:data:`~ff.platforms.base.DRAFT_COLS` frame (+ ``round_pick, bid_amount, keeper, platform_id``)."""
    dd = data.get("draftDetail") or {}
    picks = dd.get("picks") or []
    cols = DRAFT_COLS + ["round_pick", "bid_amount", "keeper", "platform_id"]
    if not picks:
        return _empty(cols)
    rows = [{"pick_no": int(p.get("overallPickNumber", 0) or 0), "round": int(p.get("roundId", 0) or 0),
             "team_id": str(p.get("teamId")), "platform_id": str(p.get("playerId")), "round_pick": p.get("roundPickNumber"),
             "bid_amount": p.get("bidAmount"), "keeper": bool(p.get("keeper") or False)} for p in picks if p.get("playerId") is not None]
    df = pd.DataFrame(rows).sort_values("pick_no")
    mapped = map_platform_ids(df["platform_id"].tolist(), "espn", id_map)
    df["player_id"] = [g if g is not None else _placeholder(s) for g, s in zip(mapped, df["platform_id"])]
    return df[cols].reset_index(drop=True)


def resolve_my_team(teams: pd.DataFrame, *, my_team_id: str | None = None, my_team_name: str | None = None,
                    swid: str | None = None) -> str | None:
    """My ``team_id``: explicit id > team name / abbrev (case-insensitive) > the SWID cookie among ``owners``."""
    if teams.empty:
        return None
    ids = teams["team_id"].astype(str).tolist()
    if my_team_id is not None and str(my_team_id) != "":
        if str(my_team_id) in ids:
            return str(my_team_id)
        log.warning("my_team_id %s is not a team in this league", my_team_id)
    if my_team_name:
        want = str(my_team_name).strip().lower()
        for r in teams.itertuples():
            if want in {str(r.team_name).lower(), str(getattr(r, "abbrev", "")).lower()}:
                return str(r.team_id)
    if swid and "owners" in teams.columns:
        s = "{" + str(swid).strip().strip("{}") + "}"
        for r in teams.itertuples():
            if s.upper() in {str(o).upper() for o in (r.owners or [])}:
                return str(r.team_id)
    return None


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def snapshot_from_espn(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, *,
                       client: EspnClient | None = None, transaction_weeks: int = 3, fa_limit: int = 400,
                       include_consolation: bool = False, force: bool = False) -> LeagueSnapshot:
    """Full :class:`LeagueSnapshot` for an ESPN league (DESIGN.md §2.5).

    ``cfg.platform.league_id`` and ``cfg.season`` identify the league; cookies come from
    ``cfg.platform.espn_cookies()`` (env ``ESPN_S2``/``ESPN_SWID``). ``week`` defaults to ESPN's
    ``status.currentMatchupPeriod``. My team: ``cfg.platform.my_team_id`` > ``my_team_name`` > the
    SWID owner. ``client`` allows injection (tests).
    """
    league_id = str(cfg.platform.league_id or "")
    if not league_id:
        raise ValueError("cfg.platform.league_id is required for an ESPN snapshot")
    cookies = cfg.platform.espn_cookies()
    client = client or EspnClient(league_id, cfg.season, cookies=cookies)
    idm = resolve_id_map(id_map)

    data = client.get_league(force=force)
    status = data.get("status") or {}
    settings = data.get("settings") or {}
    cur_week = int(status.get("currentMatchupPeriod") or status.get("latestScoringPeriod") or 1)
    week_i = int(week) if week is not None else cur_week
    if week is not None and int(week) != int(status.get("latestScoringPeriod") or week):
        # roster as of the requested week
        data = client.get_league(scoring_period=week_i, force=force)
    season = int(data.get("seasonId") or cfg.season)

    teams = build_teams(data, faab_budget=cfg.faab_budget)
    roster_df, unmapped = build_rosters(data, idm)
    schedule = build_schedule(data, week_i, include_consolation=include_consolation)
    draft_df = build_draft_picks(data, idm)

    try:
        tx_data = client.get_transactions(scoring_period=week_i, force=force)
    except Exception as exc:  # transactions are optional
        log.warning("espn transactions unavailable: %s", exc)
        tx_data = {}
    tx_weeks = range(max(1, week_i - int(transaction_weeks) + 1), week_i + 1)
    tx_df = build_transactions(tx_data, idm, weeks=tx_weeks)

    try:
        fa_players = client.get_free_agents(scoring_period=week_i, limit=fa_limit, force=force)
    except Exception as exc:
        log.warning("espn free agents unavailable: %s", exc)
        fa_players = []
    rostered_platform = set(roster_df["platform_id"].astype(str)) if not roster_df.empty else set()
    fa = build_free_agents(fa_players, rostered_platform, idm, rostered_player_ids=roster_df["player_id"].tolist())

    swid = (cookies or {}).get("SWID")
    my_tid = resolve_my_team(teams, my_team_id=cfg.platform.my_team_id, my_team_name=cfg.platform.my_team_name, swid=swid)
    if my_tid is None:
        log.warning("could not resolve my team (set platform.my_team_id / my_team_name, or ESPN cookies)")
    cfg.platform.platform = "espn"
    cfg.platform.my_team_id = my_tid
    if settings:
        _apply_draft_settings(cfg, settings, my_tid)

    snap = LeagueSnapshot(config=cfg, season=season, week=week_i, teams=teams, rosters=roster_df, schedule=schedule,
                          free_agents=fa, transactions=tx_df, draft_picks=draft_df, my_team_id=my_tid,
                          unmapped_players=unmapped,
                          fetched_at=_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"))
    log.info("espn snapshot: league %s season %s week %s: %d teams, %d roster rows, %d schedule rows, %d FAs, my team %s",
             league_id, season, week_i, len(teams), len(roster_df), len(schedule), len(fa), my_tid)
    return snap.validate()
