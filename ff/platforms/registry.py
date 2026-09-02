"""Platform dispatch, snapshot cache and the shared id-mapping helpers used by every adapter.

* :func:`load_snapshot` dispatches on ``cfg.platform.platform`` (``sleeper`` / ``espn`` /
  ``yahoo`` / ``manual``) and caches the resulting :class:`~ff.platforms.base.LeagueSnapshot`
  as a pickle under ``CACHE_DIR/snapshots/<platform>_<league_id>_w<week>.pkl``
  (:func:`save_snapshot` / :func:`load_cached_snapshot`).
* :func:`resolve_id_map` returns the project's :class:`ff.data.ids.PlayerIdMap` when it can be
  loaded, otherwise :class:`LocalIdMap`, a light crosswalk built from
  ``data/ff/raw/roster_weekly_2026.parquet`` (+ ``sleeper_players.json`` when present) so the
  adapters keep working without :mod:`ff.data.ids`. Both expose the same interface:
  ``to_gsis(ids, source) -> list[str | None]`` and ``lookup_name(name, position=None, team=None)``.
* :func:`map_platform_ids` wraps a mapper with the per-platform DST conventions so custom /
  minimal mappers still resolve ``'KC' -> 'DST_KC'`` (Sleeper) and ``-16012 -> 'DST_KC'`` (ESPN).
"""

from __future__ import annotations

import json
import pickle
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

import pandas as pd

from ff.config import LeagueConfig
from ff.paths import CACHE_DIR, RAW_DIR
from ff.platforms.base import LeagueSnapshot
from ff.schemas import dst_player_id, normalize_position
from ff.utils import get_logger, normalize_name

log = get_logger(__name__)

PLATFORMS = ("sleeper", "espn", "yahoo", "manual")
SNAPSHOT_DIR_NAME = "snapshots"

__all__ = ["PLATFORMS", "IdMapper", "LocalIdMap", "resolve_id_map", "map_platform_ids", "load_snapshot",
           "build_snapshot", "save_snapshot", "load_cached_snapshot", "snapshot_cache_path", "register_platform",
           "espn_team_from_dst_id", "sleeper_team_code", "zero_unspecified_scoring"]

# ---------------------------------------------------------------------------
# Id mapping
# ---------------------------------------------------------------------------

_ESPN_PRO_TEAM = {
    1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET", 9: "GB", 10: "TEN",
    11: "IND", 12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ",
    21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX",
    33: "BAL", 34: "HOU",
}
_TEAM_ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA", "HST": "HOU",
                 "BLT": "BAL", "CLV": "CLE", "ARZ": "ARI"}
_CURRENT_TEAMS = set(_ESPN_PRO_TEAM.values())


@runtime_checkable
class IdMapper(Protocol):
    """Minimal interface the adapters need (satisfied by :class:`ff.data.ids.PlayerIdMap`)."""

    def to_gsis(self, ids: Iterable[object], source: str) -> list[str | None]: ...

    def lookup_name(self, name: object, position: str | None = None, team: str | None = None) -> str | None: ...


def _norm_team(x: object) -> str | None:
    """Local team normaliser (falls back to :func:`ff.data.nflverse.normalize_team` when importable)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip().upper()
    if not s:
        return None
    if s in _CURRENT_TEAMS:
        return s
    if s in _TEAM_ALIASES:
        return _TEAM_ALIASES[s]
    try:
        from ff.data.nflverse import normalize_team
        return normalize_team(s)
    except Exception:
        return None


def sleeper_team_code(sleeper_id: object) -> str | None:
    """``'KC'`` (Sleeper DEF ids are team codes) -> ``'KC'``; numeric ids -> ``None``."""
    s = str(sleeper_id).strip()
    if not s or s.isdigit():
        return None
    return _norm_team(s)


def espn_team_from_dst_id(espn_id: object) -> str | None:
    """ESPN DST ids are ``-16000 - proTeamId``: ``-16012 -> 'KC'``."""
    try:
        n = int(float(str(espn_id)))
    except (TypeError, ValueError):
        return None
    if n >= 0:
        return None
    return _ESPN_PRO_TEAM.get(-16000 - n)


def _clean(v: object) -> str | None:
    if v is None:
        return None
    if isinstance(v, float):
        if pd.isna(v):
            return None
        return str(int(v)) if v.is_integer() else str(v)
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


class LocalIdMap:
    """Fallback crosswalk from nflverse weekly rosters (+ Sleeper's player dump).

    ``LocalIdMap.load()`` reads ``RAW_DIR/roster_weekly_<season>.parquet`` (columns ``gsis_id,
    espn_id, sleeper_id, yahoo_id, full_name, position, team``), adds ``sleeper_players.json``
    (``gsis_id`` per Sleeper id) when available, and the 32 ``DST_<TEAM>`` rows.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table.reset_index(drop=True)
        self._fwd: dict[str, dict[str, str]] = {}
        self._names: dict[str, list[int]] | None = None

    @classmethod
    def load(cls, seasons: Iterable[int] = (2026, 2025), raw_dir: Path | None = None) -> "LocalIdMap":
        raw = Path(raw_dir) if raw_dir is not None else RAW_DIR
        frames = []
        for season in seasons:
            p = raw / f"roster_weekly_{season}.parquet"
            if not p.exists():
                continue
            try:
                df = pd.read_parquet(p, columns=["gsis_id", "espn_id", "sleeper_id", "yahoo_id", "full_name",
                                                 "position", "team", "week"])
            except Exception as exc:  # pragma: no cover - corrupt file
                log.warning("LocalIdMap: cannot read %s (%s)", p, exc)
                continue
            df = df[df["gsis_id"].notna()].sort_values("week", ascending=False).drop_duplicates("gsis_id")
            frames.append(df.drop(columns=["week"]))
        table = pd.concat(frames, ignore_index=True).drop_duplicates("gsis_id") if frames else pd.DataFrame(
            columns=["gsis_id", "espn_id", "sleeper_id", "yahoo_id", "full_name", "position", "team"])
        sp = raw / "sleeper_players.json"
        if sp.exists():
            try:
                with open(sp) as f:
                    players = json.load(f)
                rows = []
                for sid, p in players.items():
                    if not isinstance(p, dict) or p.get("position") == "DEF":
                        continue
                    g = _clean(p.get("gsis_id"))
                    if g:
                        rows.append({"gsis_id": g, "espn_id": _clean(p.get("espn_id")), "sleeper_id": str(sid),
                                     "yahoo_id": _clean(p.get("yahoo_id")), "full_name": p.get("full_name"),
                                     "position": p.get("position"), "team": p.get("team")})
                if rows:
                    extra = pd.DataFrame(rows)
                    table = pd.concat([table, extra[~extra["gsis_id"].isin(table["gsis_id"])]], ignore_index=True)
                    # fill missing vendor ids on existing rows
                    for c in ("espn_id", "sleeper_id", "yahoo_id"):
                        m = dict(zip(extra["gsis_id"], extra[c]))
                        table[c] = table[c].where(table[c].notna(), table["gsis_id"].map(m))
            except Exception as exc:  # pragma: no cover
                log.warning("LocalIdMap: sleeper_players.json unusable (%s)", exc)
        dst = pd.DataFrame({"gsis_id": [dst_player_id(t) for t in sorted(_CURRENT_TEAMS)],
                            "espn_id": [str(-16000 - _ESPN_PRO_TEAM_INV[t]) for t in sorted(_CURRENT_TEAMS)],
                            "sleeper_id": sorted(_CURRENT_TEAMS), "yahoo_id": None,
                            "full_name": [f"{t} DST" for t in sorted(_CURRENT_TEAMS)], "position": "DST",
                            "team": sorted(_CURRENT_TEAMS)})
        table = pd.concat([table, dst], ignore_index=True)
        for c in ("espn_id", "sleeper_id", "yahoo_id"):
            table[c] = table[c].map(_clean)
        table["position"] = table["position"].map(lambda p: normalize_position(p) or p)
        table["team"] = table["team"].map(_norm_team)
        table["merge_name"] = table["full_name"].map(normalize_name)
        log.info("LocalIdMap: %d players (espn=%d sleeper=%d yahoo=%d)", len(table), table["espn_id"].notna().sum(),
                 table["sleeper_id"].notna().sum(), table["yahoo_id"].notna().sum())
        return cls(table)

    def _forward(self, source: str) -> dict[str, str]:
        col = f"{source}_id"
        if col not in self._fwd:
            if col not in self.table.columns:
                raise ValueError(f"unknown id source {source!r}")
            sub = self.table[[col, "gsis_id"]].dropna(subset=[col])
            self._fwd[col] = dict(zip(sub[col].astype(str), sub["gsis_id"]))
        return self._fwd[col]

    def to_gsis(self, ids: Iterable[object], source: str) -> list[str | None]:
        src = source.lower().replace("_id", "")
        if src == "gsis":
            return [_clean(i) for i in ids]
        fwd = self._forward(src)
        out: list[str | None] = []
        for raw in ids:
            key = _clean(raw)
            out.append(None if key is None else fwd.get(key))
        return out

    def from_gsis(self, gsis_ids: Iterable[object], target: str) -> list[str | None]:
        col = f"{target.lower().replace('_id', '')}_id"
        m = dict(zip(self.table["gsis_id"], self.table[col]))
        return [m.get(str(g)) if g is not None else None for g in gsis_ids]

    def lookup_name(self, name: object, position: str | None = None, team: str | None = None,
                    season: int | None = None) -> str | None:
        if name is None or (isinstance(name, float) and pd.isna(name)):
            return None
        pos = normalize_position(position) if position else None
        tm = _norm_team(team) if team else None
        if pos == "DST":
            t = tm or _norm_team(name)
            if t is None:
                try:
                    from ff.data.nflverse import team_from_name
                    t = team_from_name(str(name))
                except Exception:
                    t = None
            return dst_player_id(t) if t else None
        if self._names is None:
            idx: dict[str, list[int]] = {}
            for i, mn in enumerate(self.table["merge_name"].tolist()):
                if mn:
                    idx.setdefault(mn, []).append(i)
            self._names = idx
        cands = self._names.get(normalize_name(str(name)), [])
        if not cands:
            return None
        best, best_score = None, -1
        for i in cands:
            score = 0
            if pos and self.table.at[i, "position"] == pos:
                score += 2
            elif pos and self.table.at[i, "position"] in ("QB", "RB", "WR", "TE", "K", "DST"):
                score -= 3
            if tm and self.table.at[i, "team"] == tm:
                score += 1
            if score > best_score:
                best, best_score = i, score
        return None if best is None else self.table.at[best, "gsis_id"]

    def name_of(self, gsis_ids: Iterable[object]) -> list[str | None]:
        m = dict(zip(self.table["gsis_id"], self.table["full_name"]))
        return [m.get(g) for g in gsis_ids]

    def __len__(self) -> int:
        return len(self.table)


_ESPN_PRO_TEAM_INV = {v: k for k, v in _ESPN_PRO_TEAM.items()}
_ID_MAP_CACHE: dict[str, Any] = {}


def resolve_id_map(id_map: Any = None, prefer_local: bool = False) -> Any:
    """Return ``id_map`` when given, else :class:`ff.data.ids.PlayerIdMap` (cached), else :class:`LocalIdMap`."""
    if id_map is not None:
        return id_map
    if "map" in _ID_MAP_CACHE:
        return _ID_MAP_CACHE["map"]
    if not prefer_local:
        try:
            from ff.data.ids import PlayerIdMap  # lazy: heavy module, may be missing while in development
            m = PlayerIdMap.load()
            _ID_MAP_CACHE["map"] = m
            return m
        except Exception as exc:
            log.warning("PlayerIdMap unavailable (%s); using LocalIdMap from weekly rosters", exc)
    m = LocalIdMap.load()
    _ID_MAP_CACHE["map"] = m
    return m


def map_platform_ids(ids: Iterable[object], source: str, id_map: Any) -> list[str | None]:
    """``id_map.to_gsis`` plus the platform DST conventions as a safety net.

    Sleeper DEF ids are team codes (``'KC' -> 'DST_KC'``); ESPN DST ids are ``-16000 - proTeamId``.
    """
    ids = list(ids)
    if not ids:
        return []
    mapped = list(id_map.to_gsis(ids, source))
    src = source.lower().replace("_id", "")
    for i, (raw, hit) in enumerate(zip(ids, mapped)):
        if hit is not None:
            continue
        if src == "sleeper":
            t = sleeper_team_code(raw)
        elif src == "espn":
            t = espn_team_from_dst_id(raw)
        else:
            t = None
        if t:
            mapped[i] = dst_player_id(t)
    return mapped


def zero_unspecified_scoring(cfg: LeagueConfig, platform_keys: Iterable[str]) -> LeagueConfig:
    """Zero every scoring key the platform did not define.

    :meth:`LeagueConfig.from_dict` layers a league's scoring on top of the preset, so preset-only keys
    (e.g. the preset's ``pts_allow_14_20`` tier next to ESPN's ``pts_allow_14_17`` / ``pts_allow_18_21``)
    would otherwise leak into a league that never configured them. Sleeper and ESPN both publish the
    complete list of scored stats, so anything absent from that list scores 0.
    """
    keep = set(platform_keys)
    for k in list(cfg.scoring):
        if k not in keep:
            cfg.scoring[k] = 0.0
    return cfg


# ---------------------------------------------------------------------------
# Snapshot cache
# ---------------------------------------------------------------------------

def snapshot_cache_path(cfg: LeagueConfig, week: int | None, cache_dir: Path | None = None) -> Path:
    platform = (cfg.platform.platform or "manual").lower()
    league = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cfg.platform.league_id or "local"))
    d = (cache_dir or CACHE_DIR) / SNAPSHOT_DIR_NAME
    return d / f"{platform}_{league}_w{'any' if week is None else int(week)}.pkl"


def save_snapshot(snap: LeagueSnapshot, path: str | Path | None = None, cache_dir: Path | None = None) -> Path:
    """Pickle ``snap`` to ``path`` (default :func:`snapshot_cache_path` for its config/week)."""
    p = Path(path) if path is not None else snapshot_cache_path(snap.config, snap.week, cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)
    log.info("saved snapshot %s", p)
    return p


def load_cached_snapshot(cfg: LeagueConfig, week: int | None = None, max_age_hours: float | None = None,
                         cache_dir: Path | None = None) -> LeagueSnapshot | None:
    """Most recent cached snapshot for this league (and ``week`` when given); ``None`` if absent/stale."""
    if week is not None:
        cands = [snapshot_cache_path(cfg, week, cache_dir)]
    else:
        pattern = snapshot_cache_path(cfg, None, cache_dir).name.replace("_wany.pkl", "_w*.pkl")
        d = (cache_dir or CACHE_DIR) / SNAPSHOT_DIR_NAME
        cands = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []
    for p in cands:
        if not p.exists() or p.stat().st_size == 0:
            continue
        if max_age_hours is not None and time.time() - p.stat().st_mtime > max_age_hours * 3600:
            continue
        try:
            with open(p, "rb") as f:
                snap = pickle.load(f)
        except Exception as exc:
            log.warning("cached snapshot %s unreadable: %s", p, exc)
            continue
        if isinstance(snap, LeagueSnapshot):
            return snap
    return None


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

Builder = Callable[..., LeagueSnapshot]
_BUILDERS: dict[str, Builder] = {}


def register_platform(name: str, builder: Builder) -> None:
    """Register ``builder(cfg, week=None, id_map=None, **kwargs) -> LeagueSnapshot`` for a platform name."""
    _BUILDERS[name.lower()] = builder


def _sleeper_builder(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, **kw: Any) -> LeagueSnapshot:
    from ff.platforms.sleeper import snapshot_from_sleeper
    return snapshot_from_sleeper(cfg, week=week, id_map=id_map, **kw)


def _espn_builder(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, **kw: Any) -> LeagueSnapshot:
    from ff.platforms.espn import snapshot_from_espn
    return snapshot_from_espn(cfg, week=week, id_map=id_map, **kw)


def _yahoo_builder(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, **kw: Any) -> LeagueSnapshot:
    from ff.platforms.yahoo import snapshot_from_yahoo
    return snapshot_from_yahoo(cfg, week=week, id_map=id_map, **kw)


def _manual_builder(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, **kw: Any) -> LeagueSnapshot:
    from ff.platforms.manual import default_csv_paths, snapshot_from_csv
    paths = default_csv_paths()
    pc = cfg.platform
    rosters_csv = kw.pop("rosters_csv", None) or getattr(pc, "rosters_csv", None) or paths["rosters"]
    schedule_csv = (kw.pop("schedule_csv", None) or getattr(pc, "schedule_csv", None)
                    or (paths["schedule"] if paths["schedule"].exists() else None))
    standings_csv = (kw.pop("standings_csv", None) or getattr(pc, "standings_csv", None)
                     or (paths["standings"] if paths["standings"].exists() else None))
    if not Path(rosters_csv).exists():
        raise FileNotFoundError(
            f"manual platform needs a rosters CSV ({rosters_csv} not found): copy configs/rosters.example.csv to "
            "configs/rosters.csv (or set platform.rosters_csv in the league YAML / pass --rosters)")
    return snapshot_from_csv(cfg, rosters_csv, schedule_csv=schedule_csv, standings_csv=standings_csv,
                             id_map=id_map, week=week, **kw)


for _n, _b in (("sleeper", _sleeper_builder), ("espn", _espn_builder), ("yahoo", _yahoo_builder), ("manual", _manual_builder)):
    register_platform(_n, _b)


def build_snapshot(cfg: LeagueConfig, week: int | None = None, id_map: Any = None, **kwargs: Any) -> LeagueSnapshot:
    """Build a fresh snapshot for ``cfg.platform.platform`` (no cache)."""
    name = (cfg.platform.platform or "manual").lower()
    if name not in _BUILDERS:
        raise ValueError(f"unknown platform {name!r}; expected one of {sorted(_BUILDERS)}")
    snap = _BUILDERS[name](cfg, week=week, id_map=id_map, **kwargs)
    return snap.validate()


def load_snapshot(cfg: LeagueConfig, week: int | None = None, *, refresh: bool = False,
                  max_age_hours: float | None = 6.0, id_map: Any = None, cache: bool = True,
                  cache_dir: Path | None = None, **kwargs: Any) -> LeagueSnapshot:
    """Cached :class:`LeagueSnapshot` for the league in ``cfg``.

    Returns the cached pickle when it is younger than ``max_age_hours`` (``None`` = any age) and
    ``refresh`` is False; otherwise builds via the platform adapter and saves it. Extra ``kwargs``
    go to the adapter (e.g. ``username=`` for Sleeper, ``rosters_csv=`` for manual, ``client=``).
    """
    if cache and not refresh:
        snap = load_cached_snapshot(cfg, week, max_age_hours=max_age_hours, cache_dir=cache_dir)
        if snap is not None:
            log.info("using cached snapshot for %s league %s week %s", cfg.platform.platform, cfg.platform.league_id, snap.week)
            return snap
    snap = build_snapshot(cfg, week=week, id_map=id_map, **kwargs)
    if cache:
        try:
            save_snapshot(snap, cache_dir=cache_dir)
        except Exception as exc:  # caching must never break a sync
            log.warning("could not cache snapshot: %s", exc)
    return snap
