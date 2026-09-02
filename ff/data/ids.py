"""Player-id crosswalk (DESIGN.md §2.1): canonical id = nflverse ``gsis_id``; defenses = ``DST_<TEAM>``.

:class:`PlayerIdMap` merges nflverse ``players.parquet``, recent ``roster_weekly`` files (which carry
``espn_id / sleeper_id / yahoo_id / pfr_id / sportradar_id / rotowire_id``), DynastyProcess
``db_playerids.csv`` (``fantasypros_id / mfl_id / ktc_id`` ...) and Sleeper's player dump, then offers
id-to-id translation and fuzzy name lookup. The merged table is cached at
``data/ff/processed/player_ids.parquet``.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ff.data.cache import DYNASTYPROCESS_BASE, download, raw_path
from ff.data.nflverse import (CURRENT_TEAMS, TEAM_FULL_NAMES, current_season, is_offline, load_players,
                              load_weekly_rosters, normalize_position, normalize_team, team_from_name)
from ff.paths import PROCESSED_DIR
from ff.schemas import dst_player_id
from ff.utils import get_logger, normalize_name

log = get_logger(__name__)

__all__ = [
    "PlayerIdMap", "ID_SOURCES", "ID_COLS", "ESPN_PRO_TEAM_ID", "ESPN_TEAM_TO_PRO_ID", "TEAM_NAME_TO_ABBREV",
    "FANTASYPROS_DST_ID", "espn_dst_id", "espn_team", "dst_id_from_name", "is_dst_id", "dst_team",
]

#: Verified ESPN ``proTeamId`` -> nflverse code (ESPN uses LAR/WSH; we return LA/WAS).
ESPN_PRO_TEAM_ID: dict[int, str] = {
    1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET", 9: "GB", 10: "TEN",
    11: "IND", 12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ",
    21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX",
    33: "BAL", 34: "HOU",
}
ESPN_TEAM_TO_PRO_ID: dict[str, int] = {v: k for k, v in ESPN_PRO_TEAM_ID.items()}

_HISTORICAL_NAMES = {"St. Louis Rams", "San Diego Chargers", "Oakland Raiders", "Washington Redskins",
                     "Washington Football Team", "Washington"}
#: Full team name -> nflverse code for the 32 current franchises.
TEAM_NAME_TO_ABBREV: dict[str, str] = {k: v for k, v in TEAM_FULL_NAMES.items() if k not in _HISTORICAL_NAMES}
ABBREV_TO_TEAM_NAME: dict[str, str] = {v: k for k, v in TEAM_NAME_TO_ABBREV.items()}

#: FantasyPros ids of the 32 team defenses (from the FP DST ranking pages).
FANTASYPROS_DST_ID: dict[str, int] = {
    "ARI": 8000, "ATL": 8010, "BAL": 8020, "BUF": 8030, "CAR": 8040, "CHI": 8050, "CIN": 8060, "CLE": 8070,
    "DAL": 8080, "DEN": 8090, "DET": 8100, "GB": 8110, "HOU": 8120, "IND": 8130, "JAX": 8140, "KC": 8150,
    "MIA": 8160, "MIN": 8170, "NE": 8180, "NO": 8190, "NYG": 8200, "NYJ": 8210, "LV": 8220, "PHI": 8230,
    "PIT": 8240, "LAC": 8250, "SEA": 8260, "SF": 8270, "LA": 8280, "TB": 8290, "TEN": 8300, "WAS": 8310,
}

#: Nicknames / vendor spellings that normalize_name cannot reconcile (normalized form -> normalized form).
NAME_ALIASES: dict[str, str] = {
    "hollywood brown": "marquise brown",
    "mitch trubisky": "mitchell trubisky",
    "josh palmer": "joshua palmer",
    "jeff wilson": "jeffery wilson",
    "gabe davis": "gabriel davis",
    "ken walker": "kenneth walker",
    "tank dell": "nathaniel dell",
    "scotty miller": "scott miller",
    "chig okonkwo": "chigoziem okonkwo",
    "dj chark": "d j chark",
    "cam akers": "cameron akers",
    "bam knight": "zonovan knight",
    "will fuller": "william fuller",
    "robbie chosen": "robbie anderson",
    "robby anderson": "robbie anderson",
    "chosen anderson": "robbie anderson",
    "tim boyle": "timothy boyle",
    "dee eskridge": "dwayne eskridge",
    "pat freiermuth": "patrick freiermuth",
    "nate dell": "nathaniel dell",
}

ID_SOURCES = ("sleeper", "espn", "yahoo", "fantasypros", "pfr", "mfl", "sportradar", "rotowire", "ktc", "gsis")
ID_COLS = ["espn_id", "sleeper_id", "yahoo_id", "fantasypros_id", "pfr_id", "mfl_id", "sportradar_id", "rotowire_id", "ktc_id"]
MAP_COLS = ["gsis_id", "name", "merge_name", "position", "team", "birth_date", "draft_year", "rookie_season",
            "last_season", "status", "active"] + ID_COLS

_DST_RE = re.compile(r"^DST_([A-Z]{2,3})$")


def is_dst_id(player_id: object) -> bool:
    return isinstance(player_id, str) and bool(_DST_RE.match(player_id))


def dst_team(player_id: str) -> str | None:
    m = _DST_RE.match(str(player_id))
    return m.group(1) if m else None


def espn_dst_id(team: str) -> int | None:
    """ESPN DST player id = ``-16000 - proTeamId`` (e.g. ``KC -> -16012``)."""
    t = normalize_team(team)
    pid = ESPN_TEAM_TO_PRO_ID.get(t) if t else None
    return None if pid is None else -16000 - pid


def espn_team(pro_team_id: object) -> str | None:
    """ESPN ``proTeamId`` -> nflverse code (``None`` for 0 / free agents / unknown)."""
    try:
        return ESPN_PRO_TEAM_ID.get(int(pro_team_id))
    except (TypeError, ValueError):
        return None


def dst_id_from_name(name: object) -> str | None:
    """``'Ravens Defense' / 'Kansas City Chiefs' / 'Texans D/ST' / 'KC DST' / 'LA Rams Defense' -> 'DST_<TEAM>'``."""
    team = team_from_name(name)
    return dst_player_id(team) if team else None


def _clean_id(v: object) -> str | None:
    """Canonical string form of a vendor id (``4429795.0 -> '4429795'``; NaN/''/'None' -> None)."""
    if v is None:
        return None
    if isinstance(v, float):
        if np.isnan(v):
            return None
        if v.is_integer():
            return str(int(v))
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "null", "<na>"}:
        return None
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _clean_series(s: pd.Series) -> pd.Series:
    return s.map(_clean_id).astype(object)


class PlayerIdMap:
    """Crosswalk between nflverse gsis ids and platform/vendor ids + name matching.

    Usage::

        ids = PlayerIdMap.load()
        ids.to_gsis(["4429795"], "espn")            # -> ['00-0039139']
        ids.from_gsis(["00-0039139"], "sleeper")    # -> ['9221']
        ids.lookup_name("Ja'Marr Chase")            # -> '00-0036900'
        ids.map_names(df, "name", "position", "team")  # -> Series of gsis ids aligned to df

    DST handling: Sleeper DEF ids are team codes (``'KC'``), ESPN DST ids are ``-16000 - proTeamId``,
    FantasyPros DST ids are the ``8xxx`` team ids and DST names are team names; all resolve to
    ``DST_<TEAM>`` and back.
    """

    CACHE_NAME = "player_ids.parquet"
    ROSTER_SEASONS = (2024, 2025, 2026)
    NAME_CUTOFF = 0.92

    def __init__(self, table: pd.DataFrame):
        self.table = table.reset_index(drop=True)
        self._forward: dict[str, dict[str, str]] = {}
        self._backward: dict[str, dict[str, str]] = {}
        self._name_index: dict[str, list[int]] | None = None
        self._short_index: dict[tuple[str, str, str | None], list[int]] | None = None
        self._rank: np.ndarray | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def cache_path(cls) -> Path:
        return PROCESSED_DIR / cls.CACHE_NAME

    @classmethod
    def load(cls, refresh: bool = False) -> "PlayerIdMap":
        """Load the cached crosswalk, building it from the raw sources when missing or ``refresh``."""
        p = cls.cache_path()
        if p.exists() and not refresh:
            try:
                return cls(pd.read_parquet(p))
            except Exception as exc:  # corrupt cache -> rebuild
                log.warning("player id cache unreadable (%s); rebuilding", exc)
        table = cls.build()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(p, index=False)
        except Exception as exc:
            log.warning("could not write %s: %s", p, exc)
        return cls(table)

    @classmethod
    def build(cls) -> pd.DataFrame:
        """Merge every id source into one row per gsis id (+32 DST rows)."""
        players = load_players()
        if players.empty:
            raise RuntimeError("players.parquet unavailable; cannot build PlayerIdMap")
        base = pd.DataFrame({
            "gsis_id": players["gsis_id"].astype(object),
            "name": players["display_name"].astype(object),
            "position": players["position"].astype(object),
            "team": players["latest_team"].astype(object),
            "birth_date": players["birth_date"].astype(object),
            "draft_year": pd.to_numeric(players["draft_year"], errors="coerce"),
            "rookie_season": pd.to_numeric(players["rookie_season"], errors="coerce"),
            "last_season": pd.to_numeric(players["last_season"], errors="coerce"),
            "status": players["status"].astype(object),
            "espn_id": _clean_series(players["espn_id"]),
            "pfr_id": _clean_series(players["pfr_id"]),
        })
        base = base[base["gsis_id"].notna()].drop_duplicates("gsis_id")
        for c in ("sleeper_id", "yahoo_id", "fantasypros_id", "mfl_id", "sportradar_id", "rotowire_id", "ktc_id"):
            base[c] = None
        base = base.set_index("gsis_id")

        def fill(col: str, mapping: dict[str, str]) -> None:
            if not mapping:
                return
            cur = base[col]
            new = pd.Series(mapping, dtype=object)
            new = new[new.index.isin(base.index)]
            base[col] = cur.where(cur.notna(), new.reindex(base.index))

        # 1) nflverse weekly rosters (most recent first)
        roster_cols = ["gsis_id", "espn_id", "sleeper_id", "yahoo_id", "pfr_id", "sportradar_id", "rotowire_id",
                       "season", "week", "team", "position", "status", "full_name", "birth_date"]
        try:
            ro = load_weekly_rosters(cls.ROSTER_SEASONS, columns=roster_cols)
        except Exception as exc:
            log.warning("weekly rosters unavailable for the id map: %s", exc)
            ro = pd.DataFrame()
        if not ro.empty:
            ro = ro[ro["gsis_id"].notna()].sort_values(["season", "week"], ascending=False)
            latest = ro.drop_duplicates("gsis_id").set_index("gsis_id")
            for c in ("espn_id", "sleeper_id", "yahoo_id", "pfr_id", "sportradar_id", "rotowire_id"):
                col = ro[["gsis_id", c]].copy()
                col[c] = _clean_series(col[c])
                col = col.dropna(subset=[c]).drop_duplicates("gsis_id")
                fill(c, dict(zip(col["gsis_id"], col[c])))
            # most recent roster team beats players.latest_team when the player is on a 2026 roster
            cur_team = latest["team"].reindex(base.index)
            base["team"] = cur_team.where(cur_team.notna(), base["team"])
            # names missing in players.parquet
            nm = latest["full_name"].reindex(base.index)
            base["name"] = base["name"].where(base["name"].notna(), nm)

        # 2) DynastyProcess db_playerids
        dp = cls._load_db_playerids()
        if not dp.empty:
            dp = dp[dp["gsis_id"].notna()].copy()
            dp["gsis_id"] = dp["gsis_id"].str.strip()
            dp = dp.drop_duplicates("gsis_id")
            for c in ("fantasypros_id", "mfl_id", "ktc_id", "sleeper_id", "espn_id", "yahoo_id", "sportradar_id",
                      "rotowire_id", "pfr_id"):
                if c in dp.columns:
                    col = dp[["gsis_id", c]].copy()
                    col[c] = _clean_series(col[c])
                    col = col.dropna(subset=[c])
                    fill(c, dict(zip(col["gsis_id"], col[c])))

        # 3) Sleeper player dump (by gsis, then by espn id)
        sp = cls._load_sleeper_players()
        if sp:
            by_gsis: dict[str, str] = {}
            by_espn: dict[str, str] = {}
            yahoo_by_sleeper: dict[str, str] = {}
            for sid, rec in sp.items():
                if not isinstance(rec, dict) or rec.get("position") == "DEF":
                    continue
                g = _clean_id(rec.get("gsis_id"))
                e = _clean_id(rec.get("espn_id"))
                y = _clean_id(rec.get("yahoo_id"))
                if g:
                    by_gsis.setdefault(g, str(sid))
                if e:
                    by_espn.setdefault(e, str(sid))
                if y:
                    yahoo_by_sleeper[str(sid)] = y
            fill("sleeper_id", by_gsis)
            espn_to_gsis = {e: g for g, e in base["espn_id"].dropna().items()}
            fill("sleeper_id", {espn_to_gsis[e]: s for e, s in by_espn.items() if e in espn_to_gsis})
            sl = base["sleeper_id"].dropna()
            fill("yahoo_id", {g: yahoo_by_sleeper[s] for g, s in sl.items() if s in yahoo_by_sleeper})

        base = base.reset_index()
        base["position"] = base["position"].map(lambda p: normalize_position(p) or (str(p).upper() if p is not None and not (isinstance(p, float) and pd.isna(p)) else None))
        base["team"] = base["team"].map(normalize_team)
        base["merge_name"] = base["name"].map(normalize_name)
        cur = current_season()
        base["active"] = (base["status"].astype(object).isin(["ACT", "RES", "PUP", "DEV", "NWT", "RSR", "RSN"]) |
                          (base["last_season"] >= cur - 1)).astype(bool)

        # 4) team defenses
        dst = pd.DataFrame({
            "gsis_id": [dst_player_id(t) for t in CURRENT_TEAMS],
            "name": [ABBREV_TO_TEAM_NAME.get(t, f"{t} DST") for t in CURRENT_TEAMS],
            "position": "DST", "team": CURRENT_TEAMS, "birth_date": None, "draft_year": np.nan,
            "rookie_season": np.nan, "last_season": float(cur), "status": "ACT",
            "espn_id": [str(espn_dst_id(t)) for t in CURRENT_TEAMS],
            "pfr_id": None, "sleeper_id": list(CURRENT_TEAMS), "yahoo_id": None,
            "fantasypros_id": [str(FANTASYPROS_DST_ID[t]) for t in CURRENT_TEAMS],
            "mfl_id": None, "sportradar_id": None, "rotowire_id": None, "ktc_id": None,
        })
        dst["merge_name"] = dst["name"].map(normalize_name)
        dst["active"] = True
        out = pd.concat([base, dst], ignore_index=True)[MAP_COLS]
        for c in ID_COLS + ["gsis_id", "name", "merge_name", "position", "team", "birth_date", "status"]:
            out[c] = out[c].astype(object).where(out[c].notna(), None)
        log.info("PlayerIdMap: %d players; coverage espn=%d sleeper=%d yahoo=%d fantasypros=%d pfr=%d",
                 len(out), out["espn_id"].notna().sum(), out["sleeper_id"].notna().sum(),
                 out["yahoo_id"].notna().sum(), out["fantasypros_id"].notna().sum(), out["pfr_id"].notna().sum())
        return out

    @staticmethod
    def _load_db_playerids() -> pd.DataFrame:
        path = raw_path("db_playerids.csv")
        if not is_offline():
            try:
                download(f"{DYNASTYPROCESS_BASE}/db_playerids.csv", path, max_age_hours=24 * 7)
            except Exception as exc:
                log.warning("db_playerids.csv fetch failed (%s); using cache if present", exc)
        if not path.exists():
            log.warning("db_playerids.csv not available")
            return pd.DataFrame()
        return pd.read_csv(path, low_memory=False, dtype={"gsis_id": str, "pfr_id": str, "sportradar_id": str})

    @staticmethod
    def _load_sleeper_players() -> dict[str, Any]:
        path = raw_path("sleeper_players.json")
        if not is_offline():
            try:
                download("https://api.sleeper.app/v1/players/nfl", path, max_age_hours=24)
            except Exception as exc:
                log.warning("sleeper players fetch failed (%s); using cache if present", exc)
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            log.warning("sleeper_players.json unreadable: %s", exc)
            return {}

    # --------------------------------------------------------------- id maps
    @staticmethod
    def _col(source: str) -> str:
        s = source.lower().replace("_id", "")
        if s == "gsis":
            return "gsis_id"
        if s not in ID_SOURCES:
            raise ValueError(f"unknown id source {source!r}; expected one of {ID_SOURCES}")
        return f"{s}_id"

    def _fwd(self, source: str) -> dict[str, str]:
        col = self._col(source)
        if col not in self._forward:
            sub = self.table[[col, "gsis_id", "active", "last_season"]].dropna(subset=[col])
            # prefer active / most recent rows when a vendor id is (wrongly) attached to two players
            sub = sub.sort_values(["active", "last_season"], ascending=[False, False])
            self._forward[col] = dict(zip(sub[col].astype(str)[::-1], sub["gsis_id"][::-1]))
        return self._forward[col]

    def _bwd(self, target: str) -> dict[str, str]:
        col = self._col(target)
        if col not in self._backward:
            sub = self.table[[col, "gsis_id"]].dropna(subset=[col])
            self._backward[col] = dict(zip(sub["gsis_id"], sub[col].astype(str)))
        return self._backward[col]

    def to_gsis(self, ids: Iterable[object], source: str) -> list[str | None]:
        """Vendor ids -> gsis ids (``None`` when unknown). Handles DST conventions per source."""
        src = source.lower().replace("_id", "")
        fwd = self._fwd(src)
        out: list[str | None] = []
        for raw in ids:
            key = _clean_id(raw)
            if key is None:
                out.append(None)
                continue
            hit = fwd.get(key)
            if hit is None:
                hit = self._dst_from_vendor(key, src)
            out.append(hit)
        return out

    def from_gsis(self, gsis_ids: Iterable[object], target: str) -> list[str | None]:
        """gsis ids -> vendor ids as strings (``None`` when unknown)."""
        bwd = self._bwd(target)
        return [bwd.get(str(g)) if g is not None else None for g in gsis_ids]

    def map_ids(self, ids: pd.Series, source: str) -> pd.Series:
        """:meth:`to_gsis` aligned to a Series index."""
        return pd.Series(self.to_gsis(ids.tolist(), source), index=ids.index, dtype=object)

    @staticmethod
    def _dst_from_vendor(key: str, source: str) -> str | None:
        if source == "sleeper":
            t = normalize_team(key) if not key.isdigit() else None
            return dst_player_id(t) if t else None
        if source == "espn":
            try:
                n = int(key)
            except ValueError:
                return None
            if n < 0:
                t = ESPN_PRO_TEAM_ID.get(-16000 - n)
                return dst_player_id(t) if t else None
            return None
        if source == "fantasypros":
            try:
                n = int(key)
            except ValueError:
                return None
            for t, fid in FANTASYPROS_DST_ID.items():
                if fid == n:
                    return dst_player_id(t)
            return None
        return None

    # -------------------------------------------------------------- names
    def _build_name_index(self) -> None:
        t = self.table
        name_idx: dict[str, list[int]] = defaultdict(list)
        short_idx: dict[tuple[str, str, str | None], list[int]] = defaultdict(list)
        for i, (mn, pos) in enumerate(zip(t["merge_name"].tolist(), t["position"].tolist())):
            if not mn:
                continue
            name_idx[mn].append(i)
            parts = mn.split()
            if len(parts) >= 2:
                short_idx[(parts[-1], parts[0][0], pos)].append(i)
                short_idx[(parts[-1], parts[0][0], None)].append(i)
        self._name_index = dict(name_idx)
        self._short_index = dict(short_idx)
        active = t["active"].fillna(False).astype(bool).to_numpy()
        last = pd.to_numeric(t["last_season"], errors="coerce").fillna(0).to_numpy()
        self._rank = active * 10_000 + last

    def _pick(self, cands: Sequence[int], position: str | None, team: str | None, season: int | None) -> int | None:
        if not cands:
            return None
        t = self.table
        scored: list[tuple[float, int]] = []
        for i in cands:
            score = float(self._rank[i])
            row_pos, row_team = t.at[i, "position"], t.at[i, "team"]
            if position is not None:
                if row_pos == position:
                    score += 50_000
                elif row_pos in ("QB", "RB", "WR", "TE", "K", "DST"):
                    score -= 50_000  # a known different fantasy position: strong penalty
            if team is not None and row_team == team:
                score += 5_000
            if season is not None:
                rk, ls = t.at[i, "rookie_season"], t.at[i, "last_season"]
                if pd.notna(rk) and pd.notna(ls) and rk <= season <= ls + 1:
                    score += 20_000
                elif pd.notna(rk) and rk > season + 1:
                    score -= 30_000
            scored.append((score, i))
        scored.sort(reverse=True)
        best_score, best = scored[0]
        if position is not None and t.at[best, "position"] != position and t.at[best, "position"] in ("QB", "RB", "WR", "TE", "K", "DST"):
            return None
        return best

    def lookup_name(self, name: object, position: str | None = None, team: str | None = None,
                    season: int | None = None, cutoff: float | None = None) -> str | None:
        """Best-effort gsis id for a free-form name.

        Order: DST names -> exact ``merge_name`` -> last name + first initial (+position) -> ``difflib``
        close match (cutoff 0.92). Ties prefer active / most recent players, matching position, team and
        (when given) players whose career spans ``season``.
        """
        if name is None or (isinstance(name, float) and pd.isna(name)):
            return None
        pos = normalize_position(position) if position is not None else None
        tm = normalize_team(team) if team is not None else None
        raw = str(name).strip()
        if pos == "DST" or re.search(r"\b(defense|dst|d/st)\b", raw, re.I):
            d = dst_id_from_name(raw)
            if d is None and tm:
                d = dst_player_id(tm)
            return d
        if self._name_index is None:
            self._build_name_index()
        mn = normalize_name(raw)
        if not mn:
            return None
        cands = self._name_index.get(mn, [])
        if not cands and mn in NAME_ALIASES:
            cands = self._name_index.get(NAME_ALIASES[mn], [])
        best = self._pick(cands, pos, tm, season)
        if best is not None:
            return self.table.at[best, "gsis_id"]
        parts = mn.split()
        if len(parts) >= 2:
            key = (parts[-1], parts[0][0], pos)
            cands = self._short_index.get(key, [])
            if not cands and pos is None:
                cands = self._short_index.get((parts[-1], parts[0][0], None), [])
            # require the first token to be a prefix/abbreviation match to avoid siblings
            cands = [i for i in cands if self.table.at[i, "merge_name"].split()[0].startswith(parts[0][:2]) or parts[0].startswith(self.table.at[i, "merge_name"].split()[0][:2])]
            best = self._pick(cands, pos, tm, season)
            if best is not None:
                return self.table.at[best, "gsis_id"]
        close = difflib.get_close_matches(mn, self._name_index.keys(), n=5, cutoff=cutoff or self.NAME_CUTOFF)
        cands = [i for c in close for i in self._name_index[c]]
        best = self._pick(cands, pos, tm, season)
        if best is not None:
            return self.table.at[best, "gsis_id"]
        return None

    def map_names(self, df: pd.DataFrame, name_col: str, position_col: str | None = None,
                  team_col: str | None = None, season: int | None = None) -> pd.Series:
        """Series of gsis ids (object; ``None`` when unmatched) aligned to ``df``. Memoised per distinct key."""
        cache: dict[tuple, str | None] = {}
        out: list[str | None] = []
        names = df[name_col].tolist()
        poss = df[position_col].tolist() if position_col else [None] * len(df)
        teams = df[team_col].tolist() if team_col else [None] * len(df)
        for n, p, t in zip(names, poss, teams):
            key = (n, p, t)
            if key not in cache:
                cache[key] = self.lookup_name(n, p, t, season=season)
            out.append(cache[key])
        return pd.Series(out, index=df.index, dtype=object)

    # ------------------------------------------------------------ helpers
    def info(self, gsis_id: str) -> dict[str, Any] | None:
        """Row dict for a gsis id (``None`` if unknown)."""
        hit = self.table[self.table["gsis_id"] == gsis_id]
        if hit.empty:
            return None
        return hit.iloc[0].to_dict()

    def name_of(self, gsis_ids: Iterable[object]) -> list[str | None]:
        m = dict(zip(self.table["gsis_id"], self.table["name"]))
        return [m.get(g) for g in gsis_ids]

    def frame(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """The crosswalk table (copy)."""
        return self.table[list(columns)].copy() if columns else self.table.copy()

    def __len__(self) -> int:
        return len(self.table)
