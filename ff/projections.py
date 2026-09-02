"""Projection service used by the CLI and the report: cached weekly / season / rest-of-season tables.

Every engine consumes ProjectionTables (:data:`ff.schemas.PROJ_COLS`). This module is the single
place that turns the trained models into those tables and caches them on disk under
``data/ff/cache/projections/projections_<scoring_hash>_<season>_w<week>.parquet`` (``w0`` = the
season-long draft projection).

* :func:`weekly_projection` – one NFL week. The *current* week goes through
  :func:`ff.models.weekly.project_week` (ESPN injury status overrides + market columns); future
  weeks are predicted from the same feature rows with only the long-term ESPN statuses
  (injured reserve / suspension / PUP) applied, because week-specific designations do not exist yet.
* :func:`season_projection` – :func:`ff.models.season.project_season` (draft board input).
* :func:`projections_by_week` – ``{week: table}`` for a range of weeks (what the season simulator,
  the waiver engine and the report consume).
* :func:`ros_projection` – rest-of-season rows (``week == 0``) aggregated from the weekly tables
  with :func:`ff.engine.waivers.ros_from_weekly` (bye weeks are naturally excluded because a player
  has no row in his bye week).

Cache policy: a cached table is reused unless ``refresh`` is requested, the models were retrained
after it was written, or (current week only) it is older than :data:`CURRENT_WEEK_MAX_AGE_HOURS`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from ff.config import LeagueConfig
from ff.paths import CACHE_DIR
from ff.schemas import validate_projection_table
from ff.utils import get_logger, timer

log = get_logger(__name__)

__all__ = [
    "PROJECTION_CACHE_DIR", "CURRENT_WEEK_MAX_AGE_HOURS", "LONG_TERM_STATUSES", "projection_cache_path",
    "models_available", "weekly_projection", "season_projection", "projections_by_week", "ros_projection",
    "clear_projection_cache", "remaining_weeks",
]

PROJECTION_CACHE_DIR = Path(CACHE_DIR) / "projections"
#: the current week's table is rebuilt when older than this (injury news, ESPN status changes)
CURRENT_WEEK_MAX_AGE_HOURS: float = 12.0
#: ESPN statuses that carry over to future weeks
LONG_TERM_STATUSES: frozenset[str] = frozenset({"INJURY_RESERVE", "IR", "SUSPENSION", "PUP", "NFI"})


# ---------------------------------------------------------------------------
# paths / availability
# ---------------------------------------------------------------------------

def projection_cache_path(cfg: LeagueConfig, season: int, week: int, cache_dir: Path | None = None) -> Path:
    """``<cache>/projections_<scoring_hash>_<season>_w<week>.parquet`` (``week=0`` = season-long)."""
    d = Path(cache_dir) if cache_dir is not None else PROJECTION_CACHE_DIR
    return d / f"projections_{cfg.scoring_hash()}_{int(season)}_w{int(week)}.parquet"


def models_available(cfg: LeagueConfig) -> dict[str, bool]:
    """``{'weekly': bool, 'season': bool}`` — whether trained models exist for ``cfg``'s scoring hash."""
    from ff.models.season import season_model_dir
    from ff.models.weekly import weekly_model_dir
    return {"weekly": (weekly_model_dir(cfg) / "meta.json").exists(),
            "season": (season_model_dir(cfg) / "meta.json").exists()}


def _models_mtime(cfg: LeagueConfig, kind: str) -> float:
    from ff.models.season import season_model_dir
    from ff.models.weekly import weekly_model_dir
    d = weekly_model_dir(cfg) if kind == "weekly" else season_model_dir(cfg)
    meta = d / "meta.json"
    return meta.stat().st_mtime if meta.exists() else 0.0


def _cache_ok(path: Path, cfg: LeagueConfig, kind: str, max_age_hours: float | None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    mtime = path.stat().st_mtime
    if mtime < _models_mtime(cfg, kind):
        log.info("projection cache %s predates the trained models; rebuilding", path.name)
        return False
    if max_age_hours is not None and time.time() - mtime > max_age_hours * 3600:
        log.info("projection cache %s is older than %.0fh; rebuilding", path.name, max_age_hours)
        return False
    return True


def _read(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # corrupt cache -> rebuild
        log.warning("projection cache %s unreadable (%s); rebuilding", path, exc)
        return None


def _write(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        for c in out.columns:  # parquet cannot store mixed object columns (e.g. None / str)
            if out[c].dtype == object:
                out[c] = out[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
        out.to_parquet(path, index=False)
    except Exception as exc:
        log.warning("could not cache projections at %s: %s", path, exc)


def clear_projection_cache(cfg: LeagueConfig | None = None, season: int | None = None,
                           cache_dir: Path | None = None) -> int:
    """Delete cached projection tables (all, or those of ``cfg`` / ``season``). Returns the count removed."""
    d = Path(cache_dir) if cache_dir is not None else PROJECTION_CACHE_DIR
    if not d.exists():
        return 0
    pattern = f"projections_{cfg.scoring_hash() if cfg else '*'}_{season if season else '*'}_w*.parquet"
    n = 0
    for p in d.glob(pattern):
        p.unlink()
        n += 1
    return n


def remaining_weeks(cfg: LeagueConfig, start_week: int) -> list[int]:
    """NFL weeks from ``start_week`` through the last week that counts (``cfg.max_week`` / championship)."""
    last = int(max(cfg.playoffs.end_week, cfg.regular_season_weeks))
    last = int(min(last, cfg.max_week)) if cfg.max_week else last
    return list(range(int(start_week), last + 1))


# ---------------------------------------------------------------------------
# weekly
# ---------------------------------------------------------------------------

def _long_term_overrides(season: int, ids: Any = None) -> dict[str, str]:
    """ESPN season-file statuses that still apply in future weeks (IR / suspension / PUP)."""
    try:
        from ff.models.weekly import espn_status_overrides
        st = espn_status_overrides(season, week=None, ids=ids)
    except Exception as exc:  # pragma: no cover
        log.warning("ESPN long-term statuses unavailable: %s", exc)
        return {}
    return {pid: s for pid, s in st.items() if str(s).upper() in LONG_TERM_STATUSES}


def weekly_projection(cfg: LeagueConfig, season: int, week: int, refresh: bool = False, projector: Any = None,
                      ids: Any = None, current_week: int | None = None, cache_dir: Path | None = None,
                      cache: bool = True) -> pd.DataFrame:
    """ProjectionTable for NFL ``week`` of ``season`` (cached).

    ``current_week`` (default: ``week``) decides whether the week is projected as the live week
    (:func:`ff.models.weekly.project_week`: ESPN weekly status overrides + ``adp / ecr / espn_proj``
    market columns) or as a future week (model prediction + long-term ESPN statuses only).
    ``projector`` may be a loaded :class:`ff.models.weekly.WeeklyProjector` to avoid reloading it.
    """
    from ff.models.weekly import WeeklyProjector, project_week
    season, week = int(season), int(week)
    cur = week if current_week is None else int(current_week)
    is_current = week <= cur
    path = projection_cache_path(cfg, season, week, cache_dir)
    if cache and not refresh and _cache_ok(path, cfg, "weekly", CURRENT_WEEK_MAX_AGE_HOURS if is_current else None):
        df = _read(path)
        if df is not None:
            return df
    proj = projector or WeeklyProjector.load(cfg)
    with timer(f"projection {season} week {week}", log):
        if is_current:
            table = project_week(cfg, season, week, projector=proj, ids=ids)
        else:
            from ff.features.build import build_prediction_rows
            rows = build_prediction_rows(cfg, season=season, week=week, ids=ids)
            table = proj.predict(rows, status_overrides=_long_term_overrides(season, ids=ids))
            table = table.sort_values("mean", ascending=False).reset_index(drop=True)
    table = validate_projection_table(table, strict=False)
    if cache:
        _write(table, path)
    return table


def projections_by_week(cfg: LeagueConfig, season: int, start_week: int, end_week: int | None = None,
                        refresh: bool = False, ids: Any = None, current_week: int | None = None,
                        cache_dir: Path | None = None, projector: Any = None) -> dict[int, pd.DataFrame]:
    """``{week: ProjectionTable}`` for ``start_week .. end_week`` (default: the last week that counts).

    Weeks whose prediction rows cannot be built (no schedule) are skipped with a warning.
    """
    from ff.models.weekly import WeeklyProjector
    weeks = remaining_weeks(cfg, start_week) if end_week is None else list(range(int(start_week), int(end_week) + 1))
    cur = int(start_week) if current_week is None else int(current_week)
    proj = projector
    out: dict[int, pd.DataFrame] = {}
    for w in weeks:
        path = projection_cache_path(cfg, season, w, cache_dir)
        if not refresh and _cache_ok(path, cfg, "weekly", CURRENT_WEEK_MAX_AGE_HOURS if w <= cur else None):
            df = _read(path)
            if df is not None:
                out[w] = df
                continue
        if proj is None:
            proj = WeeklyProjector.load(cfg)
        try:
            out[w] = weekly_projection(cfg, season, w, refresh=True, projector=proj, ids=ids, current_week=cur, cache_dir=cache_dir)
        except ValueError as exc:  # no games that week (e.g. beyond the schedule)
            log.warning("no projection for %d week %d: %s", season, w, exc)
    return out


def ros_projection(cfg: LeagueConfig, season: int, start_week: int, end_week: int | None = None,
                   tables: Mapping[int, pd.DataFrame] | None = None, refresh: bool = False, ids: Any = None,
                   current_week: int | None = None, cache_dir: Path | None = None) -> pd.DataFrame:
    """Rest-of-season ProjectionTable (``week == 0``) = sum of the weekly tables from ``start_week``.

    ``mean`` = expected remaining points, ``games`` = expected games (sum of ``p_play``), ``fppg`` =
    mean / games; players on bye in a week contribute nothing for that week. Pass ``tables`` (from
    :func:`projections_by_week`) to avoid recomputing them.
    """
    from ff.engine.waivers import ros_from_weekly
    if tables is None:
        tables = projections_by_week(cfg, season, start_week, end_week, refresh=refresh, ids=ids,
                                     current_week=current_week, cache_dir=cache_dir)
    if not tables:
        raise ValueError(f"no weekly projections available from {season} week {start_week}")
    ros = ros_from_weekly(tables, start_week=int(start_week), end_week=end_week)
    ros["season"] = int(season)
    return validate_projection_table(ros, strict=False)


# ---------------------------------------------------------------------------
# season-long (draft)
# ---------------------------------------------------------------------------

def season_projection(cfg: LeagueConfig, season: int, refresh: bool = False, ids: Any = None,
                      cache_dir: Path | None = None, cache: bool = True, max_age_hours: float | None = 24.0) -> pd.DataFrame:
    """Season-long draft ProjectionTable (``week == 0``) from :func:`ff.models.season.project_season` (cached)."""
    from ff.models.season import project_season
    path = projection_cache_path(cfg, season, 0, cache_dir)
    if cache and not refresh and _cache_ok(path, cfg, "season", max_age_hours):
        df = _read(path)
        if df is not None:
            return df
    with timer(f"season projection {season}", log):
        table = project_season(cfg, season=int(season), ids=ids)
    table = validate_projection_table(table, strict=False)
    if cache:
        _write(table, path)
    return table


def combined_projection_frame(tables: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate ``{week: table}`` into one multi-week frame (what several engines also accept)."""
    frames = [t for _, t in sorted(tables.items()) if t is not None and len(t)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def weeks_in(tables: Iterable[int]) -> list[int]:
    return sorted(int(w) for w in tables)


# ---------------------------------------------------------------------------
# schedule helpers (shared by the CLI and the report)
# ---------------------------------------------------------------------------

def nfl_bye_weeks(season: int) -> dict[str, int]:
    """``{team: bye week}`` from the cached nflverse schedule (regular season). Empty when unavailable."""
    try:
        from ff.data.nflverse import load_schedules
        s = load_schedules()
    except Exception as exc:  # pragma: no cover
        log.warning("schedule unavailable: %s", exc)
        return {}
    g = s[(s["season"] == int(season)) & (s["game_type"].astype(str) == "REG")]
    if g.empty:
        return {}
    teams = sorted(set(g["home_team"].dropna()) | set(g["away_team"].dropna()))
    out: dict[str, int] = {}
    for w in sorted(g["week"].unique()):
        playing = set(g.loc[g["week"] == w, "home_team"]) | set(g.loc[g["week"] == w, "away_team"])
        for t in teams:
            if t not in playing and t not in out:
                out[t] = int(w)
    return out


def current_nfl_week(season: int, today: Any = None) -> int:
    """Current NFL week of ``season``: Sleeper's state file when fresh, else the first regular-season week
    whose games have not all been played (1 before kickoff, the last week after the season)."""
    import datetime as _dt
    import json

    from ff.paths import RAW_DIR

    explicit = today is not None
    today = today or _dt.date.today()
    p = Path(RAW_DIR) / "sleeper_state.json"
    if p.exists() and not explicit:  # Sleeper's state describes *now*; an explicit date uses the schedule
        try:
            age_days = (time.time() - p.stat().st_mtime) / 86400
            with open(p) as f:
                st = json.load(f)
            if age_days < 3 and int(st.get("season", 0)) == int(season) and st.get("season_type") in ("regular", "post"):
                wk = int(st.get("week") or st.get("display_week") or 0)
                if wk >= 1:
                    return wk
        except Exception:  # pragma: no cover - unreadable state file
            pass
    try:
        from ff.data.nflverse import load_schedules
        s = load_schedules()
    except Exception:  # pragma: no cover
        return 1
    g = s[(s["season"] == int(season)) & (s["game_type"].astype(str) == "REG")].copy()
    if g.empty:
        return 1
    g["gameday"] = pd.to_datetime(g["gameday"], errors="coerce")
    last_day = g.groupby("week")["gameday"].max().sort_index()
    ts = pd.Timestamp(today)
    for w, d in last_day.items():
        if pd.isna(d) or d >= ts:
            return int(w)
    return int(last_day.index.max())
