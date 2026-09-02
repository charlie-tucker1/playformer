"""Market signals: FFC ADP, ESPN projections/ownership, FantasyPros ECR, DynastyProcess values, Sleeper trends.

Every network loader caches its JSON/CSV on disk, falls back to the cached copy when the fetch fails and
returns an *empty DataFrame with the documented columns* (plus a logged warning) when nothing is available.
Set ``FF_OFFLINE=1`` to forbid network access entirely (tests).

All frames carry ``player_id`` = canonical gsis id (``DST_<TEAM>`` for defenses) resolved through
:class:`ff.data.ids.PlayerIdMap`; rows that could not be mapped keep ``player_id = None``.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from ff.data.cache import DYNASTYPROCESS_BASE, download, raw_path, session
from ff.data.ids import PlayerIdMap, dst_id_from_name, espn_team
from ff.data.nflverse import current_season, is_offline, normalize_position, normalize_team
from ff.paths import CACHE_DIR
from ff.schemas import dst_player_id
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = [
    "load_ffc_adp", "load_espn_projections", "load_fantasypros_ecr", "load_fantasypros_positions",
    "load_dynastyprocess_values", "load_fpecr_latest", "load_sleeper_trending", "load_sleeper_players",
    "market_snapshot", "parse_espn_players", "parse_fantasypros_html", "parse_ffc_json",
    "ESPN_STAT_MAP", "ESPN_POSITION_ID", "FFC_COLS", "ESPN_COLS", "FP_COLS", "DP_COLS", "FPECR_COLS",
    "TRENDING_COLS", "SNAPSHOT_COLS",
]

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0.0.0 Safari/537.36")
_ids_cache: PlayerIdMap | None = None


def _ids(ids: PlayerIdMap | None = None) -> PlayerIdMap:
    global _ids_cache
    if ids is not None:
        return ids
    if _ids_cache is None:
        _ids_cache = PlayerIdMap.load()
    return _ids_cache


def _is_fresh(path: Path, max_age_hours: float | None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if max_age_hours is None:
        return True
    return (time.time() - path.stat().st_mtime) < max_age_hours * 3600


def _fetch_json(url: str, path: Path, *, max_age_hours: float | None, headers: dict[str, str] | None = None,
                refresh: bool = False, timeout: int = 90) -> Any | None:
    """GET ``url`` as JSON into ``path`` (atomic), honouring the cache policy; return parsed JSON or ``None``.

    Any failure falls back to the cached file regardless of age.
    """
    if not refresh and _is_fresh(path, max_age_hours):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            log.warning("cached %s unreadable (%s); refetching", path.name, exc)
    if not is_offline():
        try:
            hdrs = {"User-Agent": BROWSER_UA, "Accept": "application/json"}
            if headers:
                hdrs.update(headers)
            r = session().get(url, headers=hdrs, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "w") as f:
                json.dump(data, f)
            tmp.replace(path)
            return data
        except Exception as exc:
            log.warning("fetch %s failed: %s", url, exc)
    if path.exists() and path.stat().st_size > 0:
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            log.warning("cached %s unreadable: %s", path.name, exc)
    return None


def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


# ---------------------------------------------------------------------------
# FantasyFootballCalculator ADP
# ---------------------------------------------------------------------------

FFC_COLS = ["player_id", "ffc_id", "name", "position", "team", "adp", "adp_sd", "times_drafted", "high", "low",
            "bye", "adp_formatted", "season", "fmt", "teams", "n_drafts", "source"]
_FFC_FMT = {"ppr": "ppr", "half": "half-ppr", "half-ppr": "half-ppr", "half_ppr": "half-ppr", "std": "standard",
            "standard": "standard", "2qb": "2qb", "superflex": "2qb", "dynasty": "dynasty", "rookie": "rookie"}


def parse_ffc_json(payload: dict[str, Any], season: int, fmt: str, teams: int, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """FFC ``/api/v1/adp`` JSON -> :data:`FFC_COLS` frame with gsis ``player_id``."""
    players = payload.get("players") or []
    if not players:
        return _empty(FFC_COLS)
    meta = payload.get("meta") or {}
    df = pd.DataFrame(players)
    out = pd.DataFrame({
        "ffc_id": df["player_id"].map(lambda v: str(v)),
        "name": df["name"].astype(object),
        "position": df["position"].map(normalize_position),
        "team": df["team"].map(normalize_team),
        "adp": pd.to_numeric(df["adp"], errors="coerce"),
        "adp_sd": pd.to_numeric(df.get("stdev"), errors="coerce"),
        "times_drafted": pd.to_numeric(df.get("times_drafted"), errors="coerce"),
        "high": pd.to_numeric(df.get("high"), errors="coerce"),
        "low": pd.to_numeric(df.get("low"), errors="coerce"),
        "bye": pd.to_numeric(df.get("bye"), errors="coerce"),
        "adp_formatted": df.get("adp_formatted"),
    })
    out["season"] = int(season)
    out["fmt"] = fmt
    out["teams"] = int(teams)
    out["n_drafts"] = meta.get("total_drafts")
    out["source"] = "ffc"
    pid = _ids(ids).map_names(out, "name", "position", "team", season=int(season))
    is_dst = out["position"].eq("DST")
    pid = pid.where(~is_dst, out["team"].map(lambda t: dst_player_id(t) if t else None))
    out.insert(0, "player_id", pid.astype(object))
    return out[FFC_COLS]


def load_ffc_adp(season: int | None = None, fmt: str = "ppr", teams: int = 12, refresh: bool = False,
                 ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """FantasyFootballCalculator ADP for ``season`` (2015+ cached; current season refreshed every 12h).

    ``fmt``: ``'ppr' | 'half' | 'standard' | '2qb'``. Returns :data:`FFC_COLS`:
    ``player_id, ffc_id, name, position (QB/RB/WR/TE/K/DST), team, adp, adp_sd, times_drafted, high, low, bye,
    adp_formatted, season, fmt, teams, n_drafts, source='ffc'``. DST rows (``'Ravens Defense'``) map to ``DST_BAL``.
    """
    season = int(season or current_season())
    f = _FFC_FMT.get(fmt.lower(), fmt.lower())
    url = f"https://fantasyfootballcalculator.com/api/v1/adp/{f}?teams={int(teams)}&year={season}"
    name = f"ffc_adp_{f}_{season}.json" if teams == 12 else f"ffc_adp_{f}_{season}_{int(teams)}tm.json"
    max_age = 12.0 if season >= current_season() else None
    data = _fetch_json(url, raw_path(name), max_age_hours=max_age, refresh=refresh)
    if not isinstance(data, dict) or not data.get("players"):
        log.warning("FFC ADP unavailable for %s %s", f, season)
        return _empty(FFC_COLS)
    return parse_ffc_json(data, season, f, teams, ids)


# ---------------------------------------------------------------------------
# ESPN projections (kona_player_info)
# ---------------------------------------------------------------------------

#: ESPN stat id -> nflverse-style stat name. Verified against 2025 actuals (statSourceId 0) for
#: J. Gibbs (RB), J. Allen (QB), B. Aubrey (K) and HOU/DEN D/ST vs nflverse stats_player_week /
#: stats_team_week 2025 REG totals (see tests/ff/test_market.py::test_espn_stat_map_matches_nflverse).
ESPN_STAT_MAP: dict[int, str] = {
    0: "attempts", 1: "completions", 2: "incompletions", 3: "passing_yards", 4: "passing_tds",
    19: "passing_2pt_conversions", 20: "passing_interceptions", 64: "sacks_suffered",
    23: "carries", 24: "rushing_yards", 25: "rushing_tds", 26: "rushing_2pt_conversions",
    41: "receptions_alt",  # duplicates 53 in every payload inspected; kept for transparency
    42: "receiving_yards", 43: "receiving_tds", 44: "receiving_2pt_conversions", 53: "receptions",
    58: "targets", 59: "receiving_yards_after_catch",
    68: "fumbles", 72: "fumbles_lost", 73: "turnovers",
    211: "passing_first_downs", 212: "rushing_first_downs", 213: "receiving_first_downs",
    # kicking (74/77/80 = made 50+/40-49/0-39; 75/78/81 = attempts; 76/79/82 = missed; 198-203 = 50-59 / 60+)
    74: "fg_made_50p", 75: "fg_att_50p", 76: "fg_missed_50p",
    77: "fg_made_40_49", 78: "fg_att_40_49", 79: "fg_missed_40_49",
    80: "fg_made_0_39", 81: "fg_att_0_39", 82: "fg_missed_0_39",
    83: "fg_made", 84: "fg_att", 85: "fg_missed", 86: "pat_made", 87: "pat_att", 88: "pat_missed",
    198: "fg_made_50_59", 199: "fg_att_50_59", 200: "fg_missed_50_59",
    201: "fg_made_60_", 202: "fg_att_60_", 203: "fg_missed_60_", 214: "fg_made_distance",
    # team defense / special teams
    99: "def_sacks", 95: "def_interceptions", 96: "fumble_recovery_opp", 106: "def_fumbles_forced",
    98: "def_safeties", 97: "blocked_kicks", 105: "def_tds", 103: "int_return_tds", 104: "fumble_return_tds",
    101: "kick_return_tds", 102: "punt_return_tds", 187: "points_allowed", 127: "yards_allowed",
    # points-allowed tiers (games / probabilities): 0, 1-6, 7-13, 14-17, 18-21, 22-27, 28-34, 35-45, 46+
    89: "pa_0", 90: "pa_1_6", 91: "pa_7_13", 92: "pa_14_17", 121: "pa_18_21", 122: "pa_22_27",
    123: "pa_28_34", 124: "pa_35_45", 125: "pa_46p",
    # yards-allowed tiers: <100, 100-199, 200-299, 300-349, 350-399, 400-449, 450-499, 500-549, 550+
    128: "ya_lt100", 129: "ya_100_199", 130: "ya_200_299", 131: "ya_300_349", 132: "ya_350_399",
    133: "ya_400_449", 134: "ya_450_499", 135: "ya_500_549", 136: "ya_550p",
    210: "games",
}
ESPN_POSITION_ID: dict[int, str] = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
ESPN_PROJ_STATS = [
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "passing_2pt_conversions",
    "carries", "rushing_yards", "rushing_tds", "rushing_2pt_conversions", "targets", "receptions",
    "receiving_yards", "receiving_tds", "receiving_2pt_conversions", "fumbles_lost",
    "fg_made", "fg_att", "fg_missed", "fg_made_0_39", "fg_made_40_49", "fg_made_50p", "pat_made", "pat_missed",
    "def_sacks", "def_interceptions", "fumble_recovery_opp", "def_fumbles_forced", "def_safeties",
    "blocked_kicks", "def_tds", "points_allowed", "yards_allowed",
    "pa_0", "pa_1_6", "pa_7_13", "pa_14_17", "pa_18_21", "pa_22_27", "pa_28_34", "pa_35_45", "pa_46p",
]
ESPN_COLS = ["player_id", "espn_id", "name", "position", "team", "proj_pts", *ESPN_PROJ_STATS,
             "prev_season_pts", "espn_adp", "espn_auction", "pct_owned", "pct_started", "pct_owned_change",
             "espn_rank_ppr", "espn_rank_std", "injury_status", "injured", "eligible_slots", "season", "week",
             "stat_id", "source"]
_ESPN_SLOTS = [0, 2, 4, 6, 17, 16]


def _espn_url(season: int, week: int | None) -> str:
    url = f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3?view=kona_player_info"
    if week:
        url += f"&scoringPeriodId={int(week)}"
    return url


def _espn_filter(season: int, week: int | None, limit: int, offset: int) -> dict[str, Any]:
    players: dict[str, Any] = {
        "filterSlotIds": {"value": _ESPN_SLOTS},
        "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
        "limit": int(limit), "offset": int(offset),
    }
    if week:
        # verified: returns only the '11{season}{week}' (statSourceId 1, statSplitTypeId 1) projection entries
        players["filterStatsForCurrentSeasonScoringPeriodId"] = {"value": [int(week)]}
    else:
        players["filterStatsForExternalIds"] = {"value": [season - 1, season]}
    return {"players": players}


def parse_espn_players(players: list[dict[str, Any]], season: int, week: int | None = None,
                       ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """``kona_player_info`` player entries -> :data:`ESPN_COLS` frame.

    Season projection = stats entry with ``statSourceId==1, statSplitTypeId==0, seasonId==season``
    (id ``'10{season}'``); weekly projection = ``statSourceId==1, statSplitTypeId==1,
    scoringPeriodId==week`` (id ``'11{season}{week}'``). ``prev_season_pts`` = actual ``appliedTotal`` of
    ``season-1`` (statSourceId 0) when present.
    """
    week_i = int(week) if week else 0
    rows: list[dict[str, Any]] = []
    for entry in players:
        p = entry.get("player") or {}
        if not p:
            continue
        pos = ESPN_POSITION_ID.get(int(p.get("defaultPositionId", -1)))
        team = espn_team(p.get("proTeamId"))
        proj: dict[str, Any] | None = None
        prev_pts = np.nan
        for s in p.get("stats") or []:
            src, split, sid, spid = s.get("statSourceId"), s.get("statSplitTypeId"), s.get("seasonId"), s.get("scoringPeriodId")
            if week_i:
                if src == 1 and split == 1 and sid == season and spid == week_i:
                    proj = s
            else:
                if src == 1 and split == 0 and sid == season:
                    proj = s
            if src == 0 and split == 0 and sid == season - 1:
                prev_pts = s.get("appliedTotal", np.nan)
        own = p.get("ownership") or {}
        ranks = p.get("draftRanksByRankType") or {}
        stats = {ESPN_STAT_MAP[int(k)]: v for k, v in ((proj or {}).get("stats") or {}).items() if int(k) in ESPN_STAT_MAP}
        if "points_allowed" not in stats and 120 in [int(k) for k in ((proj or {}).get("stats") or {})]:
            stats["points_allowed"] = ((proj or {}).get("stats") or {}).get("120")
        row = {
            "espn_id": str(entry.get("id", p.get("id"))),
            "name": p.get("fullName"),
            "position": pos,
            "team": team,
            "proj_pts": (proj or {}).get("appliedTotal", np.nan) if proj is not None else np.nan,
            "prev_season_pts": prev_pts,
            "espn_adp": own.get("averageDraftPosition", np.nan),
            "espn_auction": own.get("auctionValueAverage", np.nan),
            "pct_owned": own.get("percentOwned", np.nan),
            "pct_started": own.get("percentStarted", np.nan),
            "pct_owned_change": own.get("percentChange", np.nan),
            "espn_rank_ppr": (ranks.get("PPR") or {}).get("rank", np.nan),
            "espn_rank_std": (ranks.get("STANDARD") or {}).get("rank", np.nan),
            "injury_status": p.get("injuryStatus"),
            "injured": bool(p.get("injured", False)),
            "eligible_slots": json.dumps(p.get("eligibleSlots") or []),
            "season": int(season),
            "week": week_i,
            "stat_id": (proj or {}).get("id"),
            "source": "espn",
        }
        for k in ESPN_PROJ_STATS:
            row[k] = stats.get(k, np.nan)
        rows.append(row)
    if not rows:
        return _empty(ESPN_COLS)
    df = pd.DataFrame(rows)
    pid = pd.Series(_ids(ids).to_gsis(df["espn_id"].tolist(), "espn"), index=df.index, dtype=object)
    is_dst = df["position"].eq("DST")
    pid = pid.where(~is_dst, df["team"].map(lambda t: dst_player_id(t) if t else None))
    missing = pid.isna() & ~is_dst
    if missing.any():
        pid[missing] = _ids(ids).map_names(df[missing], "name", "position", "team", season=int(season))
    df.insert(0, "player_id", pid.astype(object))
    for c in ESPN_PROJ_STATS + ["proj_pts", "prev_season_pts", "espn_adp", "espn_auction", "pct_owned", "pct_started",
                                "pct_owned_change", "espn_rank_ppr", "espn_rank_std"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[ESPN_COLS]


def load_espn_projections(season: int | None = None, week: int | None = None, limit: int = 1500, refresh: bool = False,
                          ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """ESPN season (``week=None``) or weekly projections + ownership/ADP for QB/RB/WR/TE/K/DST.

    Cached at ``RAW_DIR/espn_projections_{season}_w{week or 0}.json`` (12h for the current season; forever for
    past seasons). Paginates when ESPN returns exactly ``limit`` rows. Returns :data:`ESPN_COLS`:
    ``player_id, espn_id, name, position, team, proj_pts, <proj stats in nflverse names>, prev_season_pts,
    espn_adp, espn_auction, pct_owned, pct_started, pct_owned_change, espn_rank_ppr, espn_rank_std,
    injury_status, injured, eligible_slots, season, week (0 = season), stat_id, source='espn'``.
    ``proj_pts`` is ESPN's *PPR* applied total (league default 3 = PPR).
    """
    season = int(season or current_season())
    week_i = int(week) if week else 0
    path = raw_path(f"espn_projections_{season}_w{week_i}.json")
    max_age = 12.0 if season >= current_season() else None
    players: list[dict[str, Any]] | None = None
    if not refresh and _is_fresh(path, max_age):
        try:
            with open(path) as f:
                players = json.load(f).get("players")
        except Exception as exc:
            log.warning("cached %s unreadable (%s)", path.name, exc)
    if players is None and not is_offline():
        try:
            players = []
            offset = 0
            while True:
                flt = _espn_filter(season, week_i or None, limit, offset)
                r = session().get(_espn_url(season, week_i or None),
                                  headers={"X-Fantasy-Filter": json.dumps(flt), "User-Agent": BROWSER_UA,
                                           "Accept": "application/json"}, timeout=120)
                r.raise_for_status()
                page = r.json().get("players") or []
                players.extend(page)
                if len(page) < limit or offset > 20 * limit:
                    break
                offset += limit
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "w") as f:
                json.dump({"players": players, "season": season, "week": week_i,
                           "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}, f)
            tmp.replace(path)
        except Exception as exc:
            log.warning("ESPN projections fetch failed: %s", exc)
            players = None
    if players is None and path.exists():
        try:
            with open(path) as f:
                players = json.load(f).get("players")
        except Exception as exc:
            log.warning("cached %s unreadable (%s)", path.name, exc)
    if not players:
        log.warning("ESPN projections unavailable for %s week %s", season, week_i)
        return _empty(ESPN_COLS)
    return parse_espn_players(players, season, week_i or None, ids)


# ---------------------------------------------------------------------------
# FantasyPros ECR
# ---------------------------------------------------------------------------

FP_COLS = ["player_id", "fp_id", "name", "position", "team", "rank_ecr", "rank_ave", "rank_std", "rank_min", "rank_max",
           "pos_rank", "tier", "bye", "opponent", "pct_owned", "week", "kind", "scoring", "season", "position_id",
           "n_experts", "last_updated", "source"]
_FP_SCORING = {"ppr": "ppr", "half": "half", "half_ppr": "half", "half-ppr": "half", "std": "std", "standard": "std"}
_FP_PREFIX = {"ppr": "ppr-", "half": "half-point-ppr-", "std": ""}
_FP_SCORING_INDEPENDENT = {"qb", "k", "dst"}
_ECR_RE = re.compile(r"var\s+ecrData\s*=\s*(\{.*?\})\s*;\s*\n", re.S)


def fantasypros_page(kind: str, scoring: str, position: str | None) -> str:
    """Ranking page file name on fantasypros.com/nfl/rankings/ (verified 2026-09-01).

    draft:  ``ppr-cheatsheets.php`` / ``half-point-ppr-cheatsheets.php`` / ``consensus-cheatsheets.php``;
            ``ppr-rb-cheatsheets.php`` / ``half-point-ppr-rb-cheatsheets.php`` / ``rb-cheatsheets.php``;
            ``qb-cheatsheets.php`` / ``k-cheatsheets.php`` / ``dst-cheatsheets.php`` (scoring independent).
    weekly: ``ppr-flex.php`` / ``half-point-ppr-flex.php`` / ``flex.php`` (RB/WR/TE only);
            ``ppr-rb.php`` / ``half-point-ppr-rb.php`` / ``rb.php``; ``qb.php`` / ``k.php`` / ``dst.php``.
    ros:    ``ros-ppr-overall.php`` / ``ros-half-point-ppr-overall.php`` / ``ros-overall.php``;
            ``ros-ppr-rb.php`` / ``ros-half-point-ppr-rb.php`` / ``ros-rb.php``; ``ros-qb.php`` ...
    """
    sc = _FP_SCORING.get(scoring.lower())
    if sc is None:
        raise ValueError("scoring must be ppr|half|std")
    pos = (position or "").lower() or None
    pre = _FP_PREFIX[sc]
    if kind == "draft":
        if pos is None:
            return f"{pre}cheatsheets.php" if sc != "std" else "consensus-cheatsheets.php"
        if pos in _FP_SCORING_INDEPENDENT:
            return f"{pos}-cheatsheets.php"
        return f"{pre}{pos}-cheatsheets.php"
    if kind == "weekly":
        if pos is None:
            return f"{pre}flex.php"
        if pos in _FP_SCORING_INDEPENDENT:
            return f"{pos}.php"
        return f"{pre}{pos}.php"
    if kind == "ros":
        if pos is None:
            return f"ros-{pre}overall.php"
        if pos in _FP_SCORING_INDEPENDENT:
            return f"ros-{pos}.php"
        return f"ros-{pre}{pos}.php"
    raise ValueError("kind must be draft|weekly|ros")


def parse_fantasypros_html(html: str) -> dict[str, Any] | None:
    """Extract the embedded ``var ecrData = {...};`` JSON from a FantasyPros rankings page."""
    m = _ECR_RE.search(html)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        log.warning("ecrData JSON decode failed: %s", exc)
        return None


def _fp_num(v: object) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_fantasypros_ecr(data: dict[str, Any], kind: str, scoring: str, week: int | None,
                          ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """ecrData dict -> :data:`FP_COLS` frame (fp_id -> gsis via the crosswalk, name fallback)."""
    players = data.get("players") or []
    if not players:
        return _empty(FP_COLS)
    season = int(data.get("year") or current_season())
    wk = int(data.get("week") or 0) if week is None else int(week)
    rows = []
    for p in players:
        rows.append({
            "fp_id": str(p.get("player_id")),
            "name": p.get("player_name"),
            "position": normalize_position(p.get("player_position_id")),
            "team": normalize_team(p.get("player_team_id")),
            "rank_ecr": _fp_num(p.get("rank_ecr")),
            "rank_ave": _fp_num(p.get("rank_ave")),
            "rank_std": _fp_num(p.get("rank_std")),
            "rank_min": _fp_num(p.get("rank_min")),
            "rank_max": _fp_num(p.get("rank_max")),
            "pos_rank": p.get("pos_rank"),
            "tier": _fp_num(p.get("tier")),
            "bye": _fp_num(p.get("player_bye_week")),
            "opponent": normalize_team(p.get("player_opponent_id")) if p.get("player_opponent_id") else None,
            "pct_owned": _fp_num(p.get("player_owned_avg")),
        })
    df = pd.DataFrame(rows)
    df["week"] = wk
    df["kind"] = kind
    df["scoring"] = _FP_SCORING.get(scoring.lower(), scoring)
    df["season"] = season
    df["position_id"] = data.get("position_id")
    df["n_experts"] = data.get("total_experts")
    df["last_updated"] = data.get("last_updated")
    df["source"] = "fantasypros"
    idm = _ids(ids)
    pid = pd.Series(idm.to_gsis(df["fp_id"].tolist(), "fantasypros"), index=df.index, dtype=object)
    is_dst = df["position"].eq("DST")
    pid = pid.where(~is_dst, df["team"].map(lambda t: dst_player_id(t) if t else None))
    missing = pid.isna() & ~is_dst
    if missing.any():
        pid[missing] = idm.map_names(df[missing], "name", "position", "team", season=season)
    df.insert(0, "player_id", pid.astype(object))
    return df[FP_COLS]


def load_fantasypros_ecr(kind: str = "draft", scoring: str = "ppr", position: str | None = None, week: int | None = None,
                         season: int | None = None, refresh: bool = False, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """FantasyPros expert-consensus rankings scraped from the ranking page's embedded ``ecrData``.

    ``kind``: ``'draft'`` (preseason cheat sheet), ``'weekly'`` (needs ``week``; ``position=None`` = FLEX
    page with RB/WR/TE only — use :func:`load_fantasypros_positions` for QB/K/DST too) or ``'ros'``.
    ``scoring``: ``'ppr' | 'half' | 'std'``; ``position``: ``None | 'qb' | 'rb' | 'wr' | 'te' | 'k' | 'dst'``.
    Cached at ``CACHE_DIR/fantasypros_{kind}_{scoring}_{position}_{season}_w{week}.json`` for 6 hours.
    Returns :data:`FP_COLS`: ``player_id, fp_id, name, position, team, rank_ecr, rank_ave, rank_std, rank_min,
    rank_max, pos_rank ('RB1'), tier, bye, opponent, pct_owned, week (0 for draft/ros), kind, scoring, season,
    position_id, n_experts, last_updated, source='fantasypros'``.
    """
    if kind not in {"draft", "weekly", "ros"}:
        raise ValueError("kind must be draft|weekly|ros")
    sc = _FP_SCORING.get(scoring.lower())
    if sc is None:
        raise ValueError("scoring must be ppr|half|std")
    season = int(season or current_season())
    wk = int(week) if (kind == "weekly" and week) else 0
    pos = (position or "all").lower()
    page = fantasypros_page(kind, sc, position)
    url = f"https://www.fantasypros.com/nfl/rankings/{page}"
    if kind == "weekly" and wk:
        url += f"?week={wk}"
    path = CACHE_DIR / f"fantasypros_{kind}_{sc}_{pos}_{season}_w{wk}.json"
    data: dict[str, Any] | None = None
    if not refresh and _is_fresh(path, 6.0):
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as exc:
            log.warning("cached %s unreadable (%s)", path.name, exc)
    if data is None and not is_offline():
        try:
            r = requests.get(url, headers={"User-Agent": BROWSER_UA, "Accept": "text/html,application/xhtml+xml",
                                           "Accept-Language": "en-US,en;q=0.9"}, timeout=90)
            r.raise_for_status()
            data = parse_fantasypros_html(r.text)
            if data is None:
                raise RuntimeError("ecrData not found in page")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "w") as f:
                json.dump(data, f)
            tmp.replace(path)
        except Exception as exc:
            log.warning("FantasyPros fetch of %s failed: %s", page, exc)
            data = None
    if data is None and path.exists():
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as exc:
            log.warning("cached %s unreadable (%s)", path.name, exc)
    if not data:
        log.warning("FantasyPros %s/%s/%s unavailable", kind, sc, pos)
        return _empty(FP_COLS)
    df = parse_fantasypros_ecr(data, kind, sc, wk or None, ids)
    if kind == "weekly" and wk and not df.empty and int(data.get("week") or wk) != wk:
        log.warning("FantasyPros served week %s while week %s was requested", data.get("week"), wk)
    return df


def load_fantasypros_positions(kind: str = "weekly", scoring: str = "ppr", week: int | None = None,
                               positions: Iterable[str] = ("qb", "rb", "wr", "te", "k", "dst"),
                               season: int | None = None, refresh: bool = False,
                               ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Concatenate per-position FantasyPros pages (positional ``rank_ecr`` etc.), one row per player."""
    frames = [load_fantasypros_ecr(kind, scoring, p, week, season, refresh, ids) for p in positions]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return _empty(FP_COLS)
    return pd.concat(frames, ignore_index=True).drop_duplicates(["fp_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# DynastyProcess
# ---------------------------------------------------------------------------

DP_COLS = ["player_id", "fp_id", "name", "position", "team", "age", "draft_year", "ecr_1qb", "ecr_2qb", "ecr_pos",
           "value_1qb", "value_2qb", "scrape_date", "source"]
FPECR_COLS = ["player_id", "fp_id", "name", "position", "team", "fp_page", "page_type", "ecr_type", "ecr", "sd", "best",
              "worst", "bye", "pct_owned", "scrape_date", "source"]


def _dp_csv(name: str, max_age_hours: float = 24.0, refresh: bool = False) -> pd.DataFrame | None:
    path = raw_path(name)
    if not is_offline():
        try:
            download(f"{DYNASTYPROCESS_BASE}/{name}", path, force=refresh, max_age_hours=max_age_hours)
        except Exception as exc:
            log.warning("DynastyProcess %s fetch failed (%s); using cache if present", name, exc)
    if not path.exists():
        log.warning("DynastyProcess %s unavailable", name)
        return None
    return pd.read_csv(path, low_memory=False)


def load_dynastyprocess_values(refresh: bool = False, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """DynastyProcess ``values-players.csv`` (dynasty trade values; refreshed daily) -> :data:`DP_COLS`:
    ``player_id, fp_id, name, position, team, age, draft_year, ecr_1qb, ecr_2qb, ecr_pos, value_1qb, value_2qb,
    scrape_date, source='dynastyprocess'``."""
    raw = _dp_csv("values-players.csv", refresh=refresh)
    if raw is None or raw.empty:
        return _empty(DP_COLS)
    df = pd.DataFrame({
        "fp_id": raw["fp_id"].map(lambda v: None if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)),
        "name": raw["player"].astype(object),
        "position": raw["pos"].map(normalize_position),
        "team": raw["team"].map(normalize_team),
        "age": pd.to_numeric(raw.get("age"), errors="coerce"),
        "draft_year": pd.to_numeric(raw.get("draft_year"), errors="coerce"),
        "ecr_1qb": pd.to_numeric(raw.get("ecr_1qb"), errors="coerce"),
        "ecr_2qb": pd.to_numeric(raw.get("ecr_2qb"), errors="coerce"),
        "ecr_pos": pd.to_numeric(raw.get("ecr_pos"), errors="coerce"),
        "value_1qb": pd.to_numeric(raw.get("value_1qb"), errors="coerce"),
        "value_2qb": pd.to_numeric(raw.get("value_2qb"), errors="coerce"),
        "scrape_date": raw.get("scrape_date"),
    })
    df["source"] = "dynastyprocess"
    df.insert(0, "player_id", _map_fp_then_name(df, ids))
    return df[DP_COLS]


def _map_fp_then_name(df: pd.DataFrame, ids: PlayerIdMap | None, season: int | None = None) -> pd.Series:
    idm = _ids(ids)
    pid = pd.Series(idm.to_gsis(df["fp_id"].tolist(), "fantasypros"), index=df.index, dtype=object)
    is_dst = df["position"].eq("DST")
    pid = pid.where(~is_dst, df["team"].map(lambda t: dst_player_id(t) if t else None))
    pid = pid.where(pid.notna() | ~is_dst, df["name"].map(dst_id_from_name))
    missing = pid.isna() & ~is_dst
    if missing.any():
        pid[missing] = idm.map_names(df[missing], "name", "position", "team", season=season)
    return pid.astype(object)


def load_fpecr_latest(refresh: bool = False, ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """DynastyProcess ``db_fpecr_latest.csv`` (latest scrape of every FantasyPros ECR page) -> :data:`FPECR_COLS`:
    ``player_id, fp_id, name, position, team, fp_page, page_type ('redraft-overall', 'dynasty-rb', ...), ecr_type,
    ecr, sd, best, worst, bye, pct_owned, scrape_date, source='fpecr'``. Filter on ``page_type`` (e.g.
    ``'redraft-overall'`` = PPR draft cheat sheet)."""
    raw = _dp_csv("db_fpecr_latest.csv", refresh=refresh)
    if raw is None or raw.empty:
        return _empty(FPECR_COLS)
    df = pd.DataFrame({
        "fp_id": raw["id"].map(lambda v: None if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)),
        "name": raw["player"].astype(object),
        "position": raw["pos"].map(normalize_position),
        "team": raw["team"].map(normalize_team),
        "fp_page": raw["fp_page"], "page_type": raw["page_type"], "ecr_type": raw["ecr_type"],
        "ecr": pd.to_numeric(raw["ecr"], errors="coerce"), "sd": pd.to_numeric(raw["sd"], errors="coerce"),
        "best": pd.to_numeric(raw["best"], errors="coerce"), "worst": pd.to_numeric(raw["worst"], errors="coerce"),
        "bye": pd.to_numeric(raw.get("bye"), errors="coerce"),
        "pct_owned": pd.to_numeric(raw.get("player_owned_avg"), errors="coerce"),
        "scrape_date": raw.get("scrape_date"),
    })
    df["source"] = "fpecr"
    df.insert(0, "player_id", _map_fp_then_name(df, ids))
    return df[FPECR_COLS]


# ---------------------------------------------------------------------------
# Sleeper
# ---------------------------------------------------------------------------

TRENDING_COLS = ["player_id", "sleeper_id", "count", "name", "position", "team", "kind", "hours", "fetched_at"]


def load_sleeper_players(refresh: bool = False) -> dict[str, Any]:
    """Sleeper ``GET /v1/players/nfl`` (~12k players keyed by sleeper id; cached 24h at ``RAW_DIR/sleeper_players.json``)."""
    data = _fetch_json("https://api.sleeper.app/v1/players/nfl", raw_path("sleeper_players.json"), max_age_hours=24.0,
                       refresh=refresh, timeout=120)
    return data if isinstance(data, dict) else {}


def load_sleeper_trending(kind: str = "add", hours: int = 48, limit: int = 200, refresh: bool = False,
                          ids: PlayerIdMap | None = None) -> pd.DataFrame:
    """Sleeper trending adds/drops -> :data:`TRENDING_COLS` ``player_id, sleeper_id, count, name, position, team,
    kind, hours, fetched_at`` (cached 1h at ``RAW_DIR/sleeper_trending_{kind}.json``)."""
    if kind not in {"add", "drop"}:
        raise ValueError("kind must be add|drop")
    path = raw_path(f"sleeper_trending_{kind}.json")
    data = _fetch_json(f"https://api.sleeper.app/v1/players/nfl/trending/{kind}?lookback_hours={int(hours)}&limit={int(limit)}",
                       path, max_age_hours=1.0, refresh=refresh)
    if not data:
        log.warning("Sleeper trending %s unavailable", kind)
        return _empty(TRENDING_COLS)
    df = pd.DataFrame(data)
    if df.empty or "player_id" not in df.columns:
        return _empty(TRENDING_COLS)
    df = df.rename(columns={"player_id": "sleeper_id"})
    df["sleeper_id"] = df["sleeper_id"].astype(str)
    df["count"] = pd.to_numeric(df["count"], errors="coerce")
    idm = _ids(ids)
    df.insert(0, "player_id", pd.Series(idm.to_gsis(df["sleeper_id"].tolist(), "sleeper"), index=df.index, dtype=object))
    players = {}
    try:
        with open(raw_path("sleeper_players.json")) as f:
            players = json.load(f)
    except Exception:
        players = {}
    df["name"] = df["sleeper_id"].map(lambda s: (players.get(s) or {}).get("full_name") or
                                      " ".join(x for x in ((players.get(s) or {}).get("first_name"), (players.get(s) or {}).get("last_name")) if x) or None)
    df["position"] = df["sleeper_id"].map(lambda s: normalize_position((players.get(s) or {}).get("position")))
    df["team"] = df["sleeper_id"].map(lambda s: normalize_team((players.get(s) or {}).get("team")))
    df["kind"] = kind
    df["hours"] = int(hours)
    df["fetched_at"] = _dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat() if path.exists() else None
    return df[TRENDING_COLS]


# ---------------------------------------------------------------------------
# Draft-time market snapshot
# ---------------------------------------------------------------------------

SNAPSHOT_COLS = ["player_id", "name", "position", "team", "season", "scoring",
                 "adp", "adp_sd", "adp_high", "adp_low", "times_drafted", "bye",
                 "espn_proj_pts", "espn_prev_pts", "espn_adp", "espn_auction", "pct_owned", "pct_started", "injury_status",
                 "ecr", "ecr_ave", "ecr_sd", "ecr_min", "ecr_max", "ecr_tier", "ecr_pos_rank",
                 "dp_value_1qb", "dp_value_2qb", "dp_ecr_1qb", "dp_age", "n_sources"]


def market_snapshot(season: int | None = None, scoring: str = "ppr", refresh: bool = False,
                    ids: PlayerIdMap | None = None, include_unmapped: bool = False) -> pd.DataFrame:
    """Draft-time market prior: FFC ADP + ESPN season projection + FantasyPros draft ECR + DynastyProcess values,
    merged on ``player_id``. One row per player; :data:`SNAPSHOT_COLS`.

    ``name/position/team`` come from the crosswalk when the player is known, else from the first source that
    has them (FantasyPros > ESPN > FFC > DP). Rows that no source could map to a gsis id are dropped unless
    ``include_unmapped`` (then ``player_id`` is ``'<source>:<vendor id>'``).
    """
    season = int(season or current_season())
    sc = _FP_SCORING.get(scoring.lower(), "ppr")
    idm = _ids(ids)
    adp = load_ffc_adp(season, {"ppr": "ppr", "half": "half-ppr", "std": "standard"}[sc], refresh=refresh, ids=idm)
    espn = load_espn_projections(season, None, refresh=refresh, ids=idm)
    fp = load_fantasypros_ecr("draft", sc, None, None, season, refresh=refresh, ids=idm)
    dp = load_dynastyprocess_values(refresh=refresh, ids=idm)

    def keyed(df: pd.DataFrame, src: str, id_col: str) -> pd.DataFrame:
        if df.empty:
            return df
        d = df.copy()
        if include_unmapped:
            d["player_id"] = d["player_id"].where(d["player_id"].notna(), src + ":" + d[id_col].astype(str))
        else:
            d = d[d["player_id"].notna()]
        return d.drop_duplicates("player_id")

    adp_k = keyed(adp, "ffc", "ffc_id")
    espn_k = keyed(espn, "espn", "espn_id")
    fp_k = keyed(fp, "fp", "fp_id")
    dp_k = keyed(dp, "dp", "fp_id")

    parts = []
    if not adp_k.empty:
        parts.append(adp_k[["player_id", "name", "position", "team", "adp", "adp_sd", "high", "low", "times_drafted", "bye"]]
                     .rename(columns={"high": "adp_high", "low": "adp_low", "name": "name_ffc", "position": "position_ffc", "team": "team_ffc"}))
    if not espn_k.empty:
        parts.append(espn_k[["player_id", "name", "position", "team", "proj_pts", "prev_season_pts", "espn_adp", "espn_auction", "pct_owned", "pct_started", "injury_status"]]
                     .rename(columns={"proj_pts": "espn_proj_pts", "prev_season_pts": "espn_prev_pts", "name": "name_espn", "position": "position_espn", "team": "team_espn"}))
    if not fp_k.empty:
        parts.append(fp_k[["player_id", "name", "position", "team", "rank_ecr", "rank_ave", "rank_std", "rank_min", "rank_max", "tier", "pos_rank", "bye"]]
                     .rename(columns={"rank_ecr": "ecr", "rank_ave": "ecr_ave", "rank_std": "ecr_sd", "rank_min": "ecr_min", "rank_max": "ecr_max",
                                      "tier": "ecr_tier", "pos_rank": "ecr_pos_rank", "bye": "bye_fp", "name": "name_fp", "position": "position_fp", "team": "team_fp"}))
    if not dp_k.empty:
        parts.append(dp_k[["player_id", "name", "position", "team", "value_1qb", "value_2qb", "ecr_1qb", "age"]]
                     .rename(columns={"value_1qb": "dp_value_1qb", "value_2qb": "dp_value_2qb", "ecr_1qb": "dp_ecr_1qb", "age": "dp_age",
                                      "name": "name_dp", "position": "position_dp", "team": "team_dp"}))
    if not parts:
        log.warning("market_snapshot: no market source available")
        return _empty(SNAPSHOT_COLS)
    m = parts[0]
    for p in parts[1:]:
        m = m.merge(p, on="player_id", how="outer")
    if "bye" in m.columns and "bye_fp" in m.columns:
        m["bye"] = m["bye"].where(m["bye"].notna(), m["bye_fp"])
    elif "bye_fp" in m.columns:
        m["bye"] = m["bye_fp"]
    # reconcile identity: crosswalk first, then sources
    canon = idm.table.set_index("gsis_id")[["name", "position", "team"]]
    for col in ("name", "position", "team"):
        c = canon[col].reindex(m["player_id"]).to_numpy(dtype=object)
        val = pd.Series(c, index=m.index, dtype=object)
        for src in ("fp", "espn", "ffc", "dp"):
            sc_col = f"{col}_{src}"
            if sc_col in m.columns:
                val = val.where(val.notna(), m[sc_col])
        m[col] = val
    m["season"] = season
    m["scoring"] = sc
    m["n_sources"] = sum((m[c].notna()).astype(int) for c in ("adp", "espn_proj_pts", "ecr", "dp_value_1qb") if c in m.columns)
    for c in SNAPSHOT_COLS:
        if c not in m.columns:
            m[c] = np.nan
    out = m[SNAPSHOT_COLS].copy()
    out = out[out["position"].isin(["QB", "RB", "WR", "TE", "K", "DST"]) | out["position"].isna()]
    out = out[out["n_sources"] > 0]  # no ADP / projection / ECR / value -> no market prior
    sort_key = out["adp"].fillna(out["ecr"].fillna(9999) + 0.5)
    out = out.assign(_k=sort_key).sort_values(["_k", "ecr"]).drop(columns="_k").reset_index(drop=True)
    log.info("market_snapshot %s/%s: %d players (adp=%d espn=%d ecr=%d dp=%d)", season, sc, len(out),
             out["adp"].notna().sum(), out["espn_proj_pts"].notna().sum(), out["ecr"].notna().sum(), out["dp_value_1qb"].notna().sum())
    return out
