"""Command-line entry point: ``python -m ff <command>`` (DESIGN.md §7).

Commands
--------
``update-data``    refresh every raw feed for the in-progress season (idempotent, cached 12h)
``build-features`` build + cache the weekly / season modeling matrices for the league's scoring
``train``          train the weekly + season models for the scoring config
``backtest``       walk-forward evaluation -> ``ff_outputs/backtest_*.md`` (skipped when present; ``--force``)
``project``        write ``ff_outputs/projections_<season>_w<N>.csv`` (``--season-long`` / ``--ros`` too)
``draft-board``    ``ff_outputs/draft_board_<season>.csv/.md`` (tiers, VORP, auction $, ADP, ECR)
``draft``          ``--live`` interactive assistant / ``--sim`` full-draft simulation vs an ADP drafter
``sync``           pull the league snapshot (Sleeper / ESPN / manual CSV) into ``data/ff/cache``
``lineup``         optimal lineup vs this week's opponent (win-probability mode)
``waivers``        ranked adds / drops + FAAB bids + streaming plans
``trade``          ``--give/--get/--with-team`` evaluate; ``--find`` suggest targets
``sim``            playoff / title odds for every team
``report``         the full markdown weekly report

Global options (accepted before *or* after the sub-command): ``--league``, ``--season``, ``--week``,
``--seed``, ``--n-sims``, ``--out``, ``--refresh``, ``--offline``, ``--quiet``. Every command prints
tables with pandas and writes CSV / markdown into ``ff_outputs/`` (or ``--out``).

The ``run_*`` helpers are the testable cores of the weekly commands: they take already-built
objects (config, snapshot, projection tables) and return frames / markdown, so tests exercise them
on the synthetic league without models or network.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import difflib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.paths import DEFAULT_LEAGUE_YAML, EXAMPLE_LEAGUE_YAML, OUTPUTS_DIR, RAW_DIR, ensure_dirs
from ff.utils import get_logger, normalize_name, timer

log = get_logger("ff.cli")

COMMANDS = ("update-data", "build-features", "train", "backtest", "project", "draft-board", "draft",
            "sync", "lineup", "waivers", "trade", "sim", "report")
DEFAULT_N_SIMS = 2000
_FLOAT_FMT = "{:.2f}".format


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def _add_common(p: argparse.ArgumentParser, top: bool) -> None:
    """Options shared by every command. At the top level they carry real defaults; on sub-commands
    they use ``SUPPRESS`` so a value given after the command overrides the top-level one."""
    d = (lambda v: v) if top else (lambda v: argparse.SUPPRESS)
    p.add_argument("--league", default=d(None), help="league YAML (default configs/league.yaml, else the example)")
    p.add_argument("--season", type=int, default=d(None), help="NFL season (default: league YAML / current)")
    p.add_argument("--week", type=int, default=d(None), help="NFL week (default: the current week)")
    p.add_argument("--seed", type=int, default=d(0), help="random seed for every Monte Carlo step")
    p.add_argument("--n-sims", type=int, default=d(None), help=f"Monte Carlo sample size (default {DEFAULT_N_SIMS})")
    p.add_argument("--out", default=d(None), help="output directory (default ff_outputs/)")
    p.add_argument("--refresh", action="store_true", default=d(False), help="rebuild cached projections / snapshot")
    p.add_argument("--offline", action="store_true", default=d(False), help="never touch the network (FF_OFFLINE=1)")
    p.add_argument("-q", "--quiet", action="store_true", default=d(False), help="only warnings in the log")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ff", description="Fantasy football ML system (see ff/README.md)")
    _add_common(p, top=True)
    sub = p.add_subparsers(dest="command", metavar="command")

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        _add_common(sp, top=False)
        return sp

    s = add("update-data", "refresh every raw feed (idempotent; the in-progress season is re-fetched after 12h)")
    s.add_argument("--seasons", default=None, help="e.g. 1999-2026 or 2024,2025 (default: the current season only)")
    s.add_argument("--no-ids", action="store_true", help="skip rebuilding the player-id crosswalk")
    s.add_argument("--no-market", action="store_true", help="skip ADP / ESPN / FantasyPros / Sleeper feeds")
    s = add("build-features", "build + cache the weekly and season modeling matrices")
    s.add_argument("--force", action="store_true", help="rebuild even when cached")
    s.add_argument("--weekly-only", action="store_true")
    s.add_argument("--season-only", action="store_true")
    s = add("train", "train weekly + season models for the league's scoring rules (~7 min)")
    s.add_argument("--fast", action="store_true", help="small tuning grid")
    s.add_argument("--if-missing", action="store_true", help="skip when trained models already exist")
    s = add("backtest", "walk-forward evaluation -> ff_outputs/backtest_*.md (skipped when present)")
    s.add_argument("--force", action="store_true", help="re-run even when the reports exist")
    s.add_argument("--full", action="store_true", help="full tuning grid in the weekly backtest (slow)")
    s.add_argument("--weekly-only", action="store_true")
    s.add_argument("--season-only", action="store_true")
    s = add("project", "write projections_<season>_w<N>.csv (and season / rest-of-season tables)")
    s.add_argument("--season-long", action="store_true", help="also write season_projections_<season>.csv")
    s.add_argument("--ros", action="store_true", help="also project every remaining week and write the ROS table")
    s.add_argument("--top", type=int, default=25, help="rows to print")
    s = add("draft-board", "draft_board_<season>.csv/.md with tiers, VORP, auction values, ADP and ECR")
    s.add_argument("--top", type=int, default=40, help="rows to print")
    s = add("draft", "draft assistant: --live (interactive) or --sim (simulate a full draft)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true", help="interactive draft loop (type picks as they happen)")
    g.add_argument("--sim", action="store_true", help="simulate full drafts: assistant vs ADP-following drafter")
    s.add_argument("--slot", type=int, default=None, help="my draft slot (default league draft.my_pick)")
    s.add_argument("--assistant-sims", type=int, default=100, help="opponent-pick simulations per recommendation")
    s = add("sync", "pull the league snapshot (Sleeper / ESPN / manual CSV) into data/ff/cache")
    s.add_argument("--rosters", default=None, help="manual platform: rosters CSV (see configs/rosters.example.csv)")
    s.add_argument("--schedule-csv", default=None, help="manual platform: schedule CSV")
    s.add_argument("--standings-csv", default=None, help="manual platform: standings CSV")
    s.add_argument("--username", default=None, help="Sleeper username (finds your roster)")
    s = add("lineup", "optimal lineup vs this week's opponent")
    s.add_argument("--mode", choices=("win_prob", "mean"), default="win_prob")
    s.add_argument("--team", default=None, help="team id (default: my team)")
    s = add("waivers", "ranked free agents, add/drop moves with FAAB bids, streaming plans")
    s.add_argument("--max-moves", type=int, default=5)
    s.add_argument("--top", type=int, default=20, help="free agents to print")
    s.add_argument("--no-sim", action="store_true", help="skip the title-odds simulation of each move")
    s = add("trade", "evaluate a trade (--give/--get/--with-team) or find targets (--find)")
    s.add_argument("--give", nargs="*", default=[], help="my players (ids or names)")
    s.add_argument("--get", nargs="*", default=[], help="their players (ids or names)")
    s.add_argument("--with-team", default=None, help="counterparty team id or name")
    s.add_argument("--find", action="store_true", help="search for trade targets")
    s.add_argument("--max-results", type=int, default=10)
    s.add_argument("--no-sim", action="store_true", help="skip the title-odds simulation")
    s = add("sim", "playoff / title odds for every team (rest-of-season Monte Carlo)")
    s.add_argument("--lineups", choices=("optimal", "current"), default="optimal")
    s = add("report", "full markdown weekly report -> ff_outputs/report_<season>_w<week>.md")
    s.add_argument("--no-sim", action="store_true", help="skip the season simulation sections")
    return p


# ---------------------------------------------------------------------------
# context helpers
# ---------------------------------------------------------------------------

def load_league(path: str | Path | None) -> tuple[LeagueConfig, Path]:
    """``(LeagueConfig, path used)``; falls back to ``configs/league.example.yaml`` with a warning."""
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"league YAML not found: {p}")
        return LeagueConfig.from_yaml(p), p
    if DEFAULT_LEAGUE_YAML.exists():
        return LeagueConfig.from_yaml(DEFAULT_LEAGUE_YAML), DEFAULT_LEAGUE_YAML
    log.warning("configs/league.yaml not found; using %s (copy it to configs/league.yaml and edit)", EXAMPLE_LEAGUE_YAML.name)
    return LeagueConfig.from_yaml(EXAMPLE_LEAGUE_YAML), EXAMPLE_LEAGUE_YAML


def parse_seasons(spec: str | None, default: Iterable[int]) -> list[int]:
    """``'1999-2026'`` / ``'2024,2025'`` / ``'2025'`` -> sorted list of ints."""
    if not spec:
        return sorted(set(int(s) for s in default))
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def resolve_season(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    if getattr(args, "season", None):
        return int(args.season)
    return int(cfg.season)


def resolve_week(args: argparse.Namespace, cfg: LeagueConfig, season: int, snapshot: Any = None) -> int:
    """``--week`` > platform snapshot week > current NFL week (Sleeper state / schedule)."""
    if getattr(args, "week", None):
        return int(args.week)
    if snapshot is not None and getattr(snapshot, "week", None):
        return int(snapshot.week)
    from ff.projections import current_nfl_week
    return int(current_nfl_week(season))


def out_dir(args: argparse.Namespace) -> Path:
    d = Path(getattr(args, "out", None) or OUTPUTS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def n_sims_of(args: argparse.Namespace, default: int = DEFAULT_N_SIMS) -> int:
    n = getattr(args, "n_sims", None)
    return int(n) if n else int(default)


def rng_of(args: argparse.Namespace) -> np.random.Generator:
    return np.random.default_rng(int(getattr(args, "seed", 0) or 0))


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}")
    return path


def _write_csv(df: pd.DataFrame, path: Path, decimals: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].round(decimals)
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")
    return path


def show(df: pd.DataFrame | None, title: str | None = None, cols: Sequence[str] | None = None, top: int | None = None,
         index: bool = False) -> None:
    """Print a frame with pandas ``to_string`` (2-decimal floats)."""
    if title:
        print(f"\n== {title} ==")
    if df is None or len(df) == 0:
        print("(none)")
        return
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    if top is not None:
        d = d.head(top)
    with pd.option_context("display.width", 220, "display.max_columns", 60, "display.max_colwidth", 48):
        print(d.to_string(index=index, float_format=_FLOAT_FMT))


def md_table(df: pd.DataFrame, cols: Sequence[str] | None = None, decimals: int = 2, top: int | None = None) -> str:
    """Markdown table (no external deps)."""
    if df is None or len(df) == 0:
        return "_none_"
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    if top is not None:
        d = d.head(top)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "|".join("---" for _ in d.columns) + "|"]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.{decimals}f}")
            elif isinstance(v, (list, tuple)):
                cells.append(", ".join(str(x) for x in v))
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ids():
    from ff.data.ids import PlayerIdMap
    return PlayerIdMap.load()


def training_seasons(kind: str = "weekly") -> range:
    """Seasons for the modeling matrices: through the current season when its stats exist, else the previous one."""
    from ff.data.nflverse import current_season
    cur = current_season()
    last = cur if (RAW_DIR / f"stats_player_week_{cur}.parquet").exists() else cur - 1
    return range(2012 if kind == "weekly" else 2006, last + 1)


# ---------------------------------------------------------------------------
# snapshot / projection contexts
# ---------------------------------------------------------------------------

MANUAL_HELP = """The league platform is 'manual' but no rosters CSV was found.
Create configs/rosters.csv (copy configs/rosters.example.csv: team_id,team_name,player,position,team,slot),
optionally configs/schedule.csv and configs/standings.csv, or pass --rosters PATH / set platform.rosters_csv
in the league YAML. For a live league set platform.platform to sleeper (league_id + sleeper_username)
or espn (league_id; env ESPN_S2 / ESPN_SWID for private leagues) and run `python -m ff sync`."""


def get_snapshot(cfg: LeagueConfig, args: argparse.Namespace, refresh: bool | None = None, week: int | None = None):
    """Load (or build) the LeagueSnapshot for ``cfg``; prints :data:`MANUAL_HELP` and exits on a missing CSV."""
    from ff.platforms.registry import load_snapshot
    kw: dict[str, Any] = {}
    for k in ("rosters", "schedule_csv", "standings_csv", "username"):
        v = getattr(args, k, None)
        if v:
            kw["rosters_csv" if k == "rosters" else k] = v
    refresh = bool(getattr(args, "refresh", False)) if refresh is None else refresh
    try:
        snap = load_snapshot(cfg, week=week, refresh=refresh, **kw)
    except FileNotFoundError as exc:
        if (cfg.platform.platform or "manual").lower() == "manual":
            print(MANUAL_HELP, file=sys.stderr)
            print(f"({exc})", file=sys.stderr)
            raise SystemExit(2)
        raise
    except NotImplementedError as exc:  # yahoo stub
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
    if snap.unmapped_players:
        log.warning("%d rostered players could not be mapped to nflverse ids: %s", len(snap.unmapped_players),
                    snap.unmapped_players[:8])
    return snap


class ProjectionContext:
    """Weekly tables for the current + remaining weeks, and the rest-of-season table, built lazily."""

    def __init__(self, cfg: LeagueConfig, season: int, week: int, refresh: bool = False, ids: Any = None):
        self.cfg, self.season, self.week, self.refresh = cfg, int(season), int(week), refresh
        self._ids = ids
        self._week: pd.DataFrame | None = None
        self._tables: dict[int, pd.DataFrame] | None = None
        self._ros: pd.DataFrame | None = None

    @property
    def ids(self):
        if self._ids is None:
            self._ids = _ids()
        return self._ids

    @property
    def proj_week(self) -> pd.DataFrame:
        if self._week is None:
            from ff.projections import weekly_projection
            self._week = weekly_projection(self.cfg, self.season, self.week, refresh=self.refresh, ids=self.ids,
                                           current_week=self.week)
        return self._week

    @property
    def tables(self) -> dict[int, pd.DataFrame]:
        if self._tables is None:
            from ff.projections import projections_by_week
            self._tables = projections_by_week(self.cfg, self.season, self.week, refresh=self.refresh, ids=self.ids,
                                               current_week=self.week)
            if self._week is not None:
                self._tables[self.week] = self._week
            elif self.week in self._tables:
                self._week = self._tables[self.week]
        return self._tables

    @property
    def proj_ros(self) -> pd.DataFrame:
        if self._ros is None:
            from ff.projections import ros_projection
            self._ros = ros_projection(self.cfg, self.season, self.week, tables=self.tables)
        return self._ros


def _require_models(cfg: LeagueConfig, weekly: bool = True, season: bool = False) -> None:
    from ff.projections import models_available
    have = models_available(cfg)
    missing = [k for k, need in (("weekly", weekly), ("season", season)) if need and not have[k]]
    if missing:
        raise SystemExit(f"no trained {'/'.join(missing)} models for scoring hash {cfg.scoring_hash()}: "
                         "run `python -m ff build-features` then `python -m ff train`")


def _trending() -> pd.DataFrame | None:
    try:
        from ff.data.market import load_sleeper_trending
        t = load_sleeper_trending("add")
        return t if len(t) else None
    except Exception as exc:  # pragma: no cover
        log.warning("Sleeper trending unavailable: %s", exc)
        return None


def _market_values() -> pd.DataFrame | None:
    """Market view for trades: FantasyPros redraft consensus ranks (``ecr``), falling back to DynastyProcess values."""
    try:
        from ff.data.market import load_dynastyprocess_values, load_fpecr_latest
        e = load_fpecr_latest()
        if len(e):
            e = e[(e["page_type"].astype(str) == "redraft-overall") & e["player_id"].notna()]
            e = e.sort_values("ecr").drop_duplicates("player_id")
            if len(e):
                return e[["player_id", "name", "position", "ecr"]].reset_index(drop=True)
        d = load_dynastyprocess_values()
        return d if len(d) else None
    except Exception as exc:  # pragma: no cover
        log.warning("market values unavailable: %s", exc)
        return None


# ---------------------------------------------------------------------------
# player / team resolution
# ---------------------------------------------------------------------------

def resolve_team(snapshot: Any, query: str | None) -> str | None:
    """Team id from an id, a team name or an owner (case-insensitive, fuzzy)."""
    if query is None:
        return None
    q = str(query).strip()
    ids = snapshot.team_ids()
    if q in ids:
        return q
    teams = snapshot.teams
    names = {str(n).lower(): str(t) for t, n in zip(teams["team_id"], teams["team_name"])}
    owners = {str(o).lower(): str(t) for t, o in zip(teams["team_id"], teams.get("owner", teams["team_name"]))}
    if q.lower() in names:
        return names[q.lower()]
    if q.lower() in owners:
        return owners[q.lower()]
    close = difflib.get_close_matches(q.lower(), list(names) + list(owners), n=1, cutoff=0.6)
    if close:
        return names.get(close[0]) or owners.get(close[0])
    return None


def resolve_players(queries: Sequence[str], snapshot: Any, *tables: pd.DataFrame | None,
                    team_id: str | None = None) -> list[str]:
    """Player ids from ids or (fuzzy) names, searching the roster of ``team_id`` first, then the whole
    league's rosters, then the projection tables. Raises ``ValueError`` for an unknown player."""
    cand: dict[str, str] = {}   # merge_name -> player_id (first source wins)
    known_ids: set[str] = set()
    frames = []
    ro = snapshot.rosters
    if team_id is not None:
        frames.append(ro[ro["team_id"].astype(str) == str(team_id)])
    frames.append(ro)
    frames.extend(t for t in tables if t is not None)
    for f in frames:
        if f is None or "player_id" not in f.columns:
            continue
        known_ids.update(f["player_id"].astype(str))
        if "name" in f.columns:
            for pid, name in zip(f["player_id"].astype(str), f["name"]):
                if isinstance(name, str) and name:
                    cand.setdefault(normalize_name(name), pid)
    out: list[str] = []
    for q in queries:
        q = str(q).strip()
        if q in known_ids or q.startswith("DST_") or q.startswith("00-"):
            out.append(q)
            continue
        key = normalize_name(q)
        if key in cand:
            out.append(cand[key])
            continue
        # DST by team code / nickname
        try:
            from ff.data.nflverse import normalize_team
            t = normalize_team(q)
        except Exception:
            t = None
        if t and f"DST_{t}" in known_ids:
            out.append(f"DST_{t}")
            continue
        close = difflib.get_close_matches(key, list(cand), n=3, cutoff=0.75)
        if len(close) >= 1 and (len(close) == 1 or difflib.SequenceMatcher(None, key, close[0]).ratio() > 0.9):
            out.append(cand[close[0]])
            continue
        hint = f" (did you mean: {', '.join(close)})" if close else ""
        raise ValueError(f"unknown player {q!r}{hint}")
    return out


# ---------------------------------------------------------------------------
# data / features / models
# ---------------------------------------------------------------------------

def _feed_list(seasons: list[int], market: bool, season: int, week: int) -> list[tuple[str, Callable[[], Any]]]:
    from ff.data import ffopportunity as ffo
    from ff.data import market as mk
    from ff.data import nflverse as nv
    hist = [s for s in seasons]
    feeds: list[tuple[str, Callable[[], Any]]] = [
        ("schedules (games.csv)", lambda: nv.load_schedules(refresh=True)),
        ("players", nv.load_players),
        ("weekly player stats", lambda: nv.load_weekly_stats(hist, columns=["player_id"])),
        ("weekly team stats", lambda: nv.load_team_stats(hist, columns=["team"])),
        ("play-by-play", lambda: nv.load_pbp([s for s in hist if s >= 2016] or [season], columns=["play_id"])),
        ("ffopportunity expected points", lambda: ffo.load_ep_weekly([s for s in hist if s >= 2016] or [season], columns=["total_fantasy_points_exp"])),
        ("snap counts", lambda: nv.load_snap_counts([s for s in hist if s >= 2012] or [season])),
        ("injuries", lambda: nv.load_injuries([s for s in hist if s >= 2009] or [season])),
        ("depth charts", lambda: nv.load_depth_charts([s for s in hist if s >= 2001] or [season])),
        ("weekly rosters", lambda: nv.load_weekly_rosters([s for s in hist if s >= 2002] or [season], columns=["gsis_id"])),
        ("season rosters", lambda: nv.load_rosters([season])),
        ("FTN charting", lambda: nv.load_ftn([s for s in hist if s >= 2022] or [season])),
        ("NGS receiving", lambda: nv.load_ngs("receiving")),
        ("NGS rushing", lambda: nv.load_ngs("rushing")),
        ("NGS passing", lambda: nv.load_ngs("passing")),
        ("PFR adv passing", lambda: nv.load_pfr_advstats("pass", [s for s in hist if s >= 2018] or [season])),
        ("PFR adv receiving", lambda: nv.load_pfr_advstats("rec", [s for s in hist if s >= 2018] or [season])),
        ("PFR adv rushing", lambda: nv.load_pfr_advstats("rush", [s for s in hist if s >= 2018] or [season])),
        ("PFR adv defense", lambda: nv.load_pfr_advstats("def", [s for s in hist if s >= 2018] or [season])),
        ("ESPN QBR", nv.load_qbr_weekly),
        ("draft picks", nv.load_draft_picks),
        ("combine", nv.load_combine),
    ]
    if market:
        feeds += [
            ("FFC ADP (ppr)", lambda: mk.load_ffc_adp(season, "ppr")),
            ("FFC ADP (half-ppr)", lambda: mk.load_ffc_adp(season, "half")),
            ("FFC ADP (standard)", lambda: mk.load_ffc_adp(season, "standard")),
            ("ESPN season projections", lambda: mk.load_espn_projections(season)),
            (f"ESPN week {week} projections", lambda: mk.load_espn_projections(season, week=week)),
            ("FantasyPros draft ECR (ppr)", lambda: mk.load_fantasypros_ecr("draft", "ppr")),
            ("FantasyPros draft ECR (half)", lambda: mk.load_fantasypros_ecr("draft", "half")),
            ("FantasyPros draft ECR (std)", lambda: mk.load_fantasypros_ecr("draft", "std")),
            (f"FantasyPros week {week} ECR by position", lambda: mk.load_fantasypros_positions("weekly", "ppr", week=week)),
            ("DynastyProcess values", mk.load_dynastyprocess_values),
            ("DynastyProcess fpecr_latest", mk.load_fpecr_latest),
            ("Sleeper players", mk.load_sleeper_players),
            ("Sleeper trending adds", lambda: mk.load_sleeper_trending("add")),
            ("Sleeper trending drops", lambda: mk.load_sleeper_trending("drop")),
            ("Sleeper NFL state", _refresh_sleeper_state),
        ]
    return feeds


def _refresh_sleeper_state() -> dict:
    from ff.data.cache import cached_json
    from ff.data.nflverse import is_offline
    p = RAW_DIR / "sleeper_state.json"
    if is_offline():
        return json.load(open(p)) if p.exists() else {}
    return cached_json("sleeper_state.json", "https://api.sleeper.app/v1/state/nfl", max_age_hours=1, directory=RAW_DIR)


def cmd_update_data(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.data.nflverse import current_season, is_offline
    from ff.projections import current_nfl_week
    ensure_dirs()
    season = int(current_season())
    seasons = parse_seasons(getattr(args, "seasons", None), [season])
    week = int(getattr(args, "week", None) or current_nfl_week(season))
    print(f"update-data: seasons {seasons[0]}..{seasons[-1]} ({len(seasons)}), market feeds for {season} week {week}"
          + (" [OFFLINE: cached files only]" if is_offline() else ""))
    rows = []
    t_all = time.perf_counter()
    for name, fn in _feed_list(seasons, market=not getattr(args, "no_market", False), season=season, week=week):
        t0 = time.perf_counter()
        status, n = "ok", 0
        try:
            res = fn()
            n = len(res) if hasattr(res, "__len__") else 0
            if n == 0:
                status = "empty"
        except Exception as exc:  # a broken feed never stops the refresh
            status = f"error: {str(exc)[:80]}"
            log.warning("%s failed: %s", name, exc)
        rows.append({"feed": name, "rows": n, "seconds": round(time.perf_counter() - t0, 1), "status": status})
    if not getattr(args, "no_ids", False):
        t0 = time.perf_counter()
        try:
            from ff.data.ids import PlayerIdMap
            m = PlayerIdMap.load(refresh=not is_offline())
            rows.append({"feed": "player id crosswalk", "rows": len(m), "seconds": round(time.perf_counter() - t0, 1), "status": "ok"})
        except Exception as exc:
            rows.append({"feed": "player id crosswalk", "rows": 0, "seconds": round(time.perf_counter() - t0, 1), "status": f"error: {str(exc)[:80]}"})
    df = pd.DataFrame(rows)
    show(df, "feeds")
    print(f"total {time.perf_counter() - t_all:.1f}s")
    return 0 if not df["status"].astype(str).str.startswith("error").any() else 1


def cmd_build_features(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.features.build import build_season_matrix, build_weekly_matrix, feature_columns
    force = bool(getattr(args, "force", False))
    ids = _ids()
    if not getattr(args, "season_only", False):
        with timer("weekly matrix", log):
            wm = build_weekly_matrix(cfg, seasons=training_seasons("weekly"), refresh=force, ids=ids)
        print(f"weekly matrix: {len(wm):,} rows x {len(feature_columns(wm)):,} features; seasons "
              f"{int(wm['season'].min())}-{int(wm['season'].max())}; positions {wm['position'].value_counts().to_dict()}")
        del wm
    if not getattr(args, "weekly_only", False):
        with timer("season matrix", log):
            sm = build_season_matrix(cfg, seasons=training_seasons("season"), refresh=force, ids=ids)
        print(f"season matrix: {len(sm):,} rows x {len(feature_columns(sm)):,} features; seasons "
              f"{int(sm['season'].min())}-{int(sm['season'].max())}")
    return 0


def cmd_train(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.models.backtest import train_all
    from ff.projections import clear_projection_cache, models_available
    if getattr(args, "if_missing", False) and all(models_available(cfg).values()):
        print(f"models for scoring hash {cfg.scoring_hash()} already trained; skipping (drop --if-missing to retrain)")
        return 0
    with timer("train_all", log):
        info = train_all(cfg, fast=bool(getattr(args, "fast", False)))
    print(f"season models -> {info['season_dir']} (blend weights {info['season_blend_weights']})")
    print(f"weekly models -> {info['weekly_dir']}; feature importance -> {info['feature_importance']}")
    rows = [{"position": p, **{k: round(v, 3) for k, v in m.items() if isinstance(v, (int, float))}}
            for p, m in info.get("weekly_holdout", {}).items()]
    show(pd.DataFrame(rows), "weekly holdout metrics",
         cols=["position", "holdout_mae", "holdout_rmse", "holdout_spearman", "clf_auc", "n_train", "n_features"])
    n = clear_projection_cache(cfg)
    if n:
        print(f"cleared {n} cached projection tables (models changed)")
    return 0


def cmd_backtest(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.models.backtest import run_backtests
    from ff.projections import models_available
    out = out_dir(args)
    wk_md, se_md = out / "backtest_weekly.md", out / "backtest_season.md"
    weekly = not getattr(args, "season_only", False)
    season = not getattr(args, "weekly_only", False)
    have_models = all(models_available(cfg).values())
    if not getattr(args, "force", False) and have_models and (not weekly or wk_md.exists()) and (not season or se_md.exists()):
        print(f"backtest reports exist ({wk_md.name}, {se_md.name}) and models are trained; skipping (use --force)")
        return 0
    with timer("backtests", log):
        res = run_backtests(cfg, weekly=weekly, season=season, fast=not getattr(args, "full", False))
    if "weekly" in res:
        pooled = res["weekly"].get("pooled", {})
        rows = [{"position": p, "model_mae": round(v.get("model", {}).get("mae", np.nan), 3),
                 "best_baseline_mae": round(min((v[k].get("mae", np.inf) for k in v if k not in ("model", "lgb_only", "xgb_only")), default=np.nan), 3)}
                for p, v in pooled.items()]
        show(pd.DataFrame(rows), "weekly backtest (MAE on played rows)")
    if "season" in res:
        print(f"season blend weights: {res['season'].get('blend_weights')}")
    print(f"reports: {wk_md if weekly else ''} {se_md if season else ''}")
    return 0


# ---------------------------------------------------------------------------
# projections / draft
# ---------------------------------------------------------------------------

def cmd_project(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.models.weekly import save_projection_table
    from ff.projections import projections_by_week, ros_projection, season_projection, weekly_projection
    _require_models(cfg, weekly=True, season=bool(getattr(args, "season_long", False)))
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season)
    out = out_dir(args)
    ids = _ids()
    refresh = bool(getattr(args, "refresh", False))
    wk = weekly_projection(cfg, season, week, refresh=refresh, ids=ids, current_week=week)
    save_projection_table(wk, out / f"projections_{season}_w{week}.csv")
    top = int(getattr(args, "top", 25))
    show(wk, f"week {week} projections (top {top})",
         cols=["name", "position", "team", "opponent", "p_play", "mean", "sd", "q10", "q50", "q90", "espn_proj", "ecr_pos_rank"], top=top)
    for pos in ("QB", "RB", "WR", "TE", "K", "DST"):
        show(wk[wk["position"] == pos], f"{pos} top 8", cols=["name", "team", "opponent", "p_play", "mean", "q10", "q90"], top=8)
    if getattr(args, "ros", False):
        tables = projections_by_week(cfg, season, week, refresh=refresh, ids=ids, current_week=week)
        ros = ros_projection(cfg, season, week, tables=tables)
        save_projection_table(ros, out / f"ros_projections_{season}_w{week}.csv")
        show(ros, "rest-of-season (top 25)", cols=["name", "position", "team", "mean", "games", "fppg", "sd"], top=25)
    if getattr(args, "season_long", False):
        se = season_projection(cfg, season, refresh=refresh, ids=ids)
        save_projection_table(se, out / f"season_projections_{season}.csv")
        show(se, "season-long (top 25)", cols=["name", "position", "team", "mean", "games", "fppg", "adp", "ecr", "espn_proj", "source"], top=25)
    return 0


def build_draft_board(cfg: LeagueConfig, proj_season: pd.DataFrame, season: int, ids: Any = None) -> Any:
    """:class:`ff.engine.draft.DraftBoard` from the season projection + cached market feeds + bye weeks."""
    from ff.engine.draft import DraftBoard
    from ff.features.market_features import ffc_format_for, fp_scoring_for
    from ff.projections import nfl_bye_weeks
    adp = ecr = espn = None
    try:
        from ff.data.market import load_espn_projections, load_fantasypros_ecr, load_ffc_adp
        adp = load_ffc_adp(season, fmt=ffc_format_for(cfg), ids=ids)
        adp = adp[adp["player_id"].notna()] if len(adp) else None
        ecr = load_fantasypros_ecr("draft", fp_scoring_for(cfg), season=season, ids=ids)
        ecr = ecr[ecr["player_id"].notna()] if len(ecr) else None
        espn = load_espn_projections(season, ids=ids)
        espn = espn[espn["player_id"].notna()] if len(espn) else None
    except Exception as exc:  # pragma: no cover - feeds are optional
        log.warning("market feeds unavailable for the draft board: %s", exc)
    proj = proj_season.copy()
    if "note" in proj.columns:  # unsigned free agents are capped at 4 games; keep them but flag in the name
        fa = proj["note"].astype(str).eq("unsigned")
        proj.loc[fa, "name"] = proj.loc[fa, "name"].astype(str) + " (FA)"
    return DraftBoard.build(proj, cfg, adp=adp, ecr=ecr, espn=espn, bye_weeks=nfl_bye_weeks(season))


def cmd_draft_board(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.engine.values import positional_scarcity
    from ff.projections import season_projection
    _require_models(cfg, weekly=False, season=True)
    season = resolve_season(args, cfg)
    out = out_dir(args)
    ids = _ids()
    proj = season_projection(cfg, season, refresh=bool(getattr(args, "refresh", False)), ids=ids)
    board = build_draft_board(cfg, proj, season, ids=ids)
    board.to_csv(out / f"draft_board_{season}.csv")
    print(f"wrote {out / f'draft_board_{season}.csv'} ({len(board)} rows)")
    md = board.to_markdown(200)
    scarcity = positional_scarcity(board.table, cfg)
    md += "\n\n## Positional scarcity\n\n" + md_table(scarcity, decimals=1) + "\n"
    _write_text(out / f"draft_board_{season}.md", md)
    top = int(getattr(args, "top", 40))
    show(board.to_frame(top), f"draft board (top {top})",
         cols=["overall_rank", "name", "position", "team", "bye", "tier", "pos_rank", "mean", "fppg", "games", "vorp",
               "auction_value", "adp", "ecr", "espn_proj", "value_vs_adp"])
    show(scarcity, "positional scarcity")
    return 0


def run_draft_sim(board: Any, cfg: LeagueConfig, slot: int, n_sims: int = 1, assistant_sims: int = 100,
                  rng: np.random.Generator | None = None, strategies: Sequence[str] = ("assistant", "adp")) -> tuple[pd.DataFrame, str]:
    """Simulate full drafts for each strategy (opponents follow ADP + noise). Returns ``(results, markdown)``."""
    from ff.engine.draft import AssistantSettings, simulate_draft
    rng = rng or np.random.default_rng(0)
    settings = AssistantSettings(n_sims=assistant_sims)
    frames = []
    for strat in strategies:
        with timer(f"draft simulation ({strat})", log):
            df = simulate_draft(board, cfg, strat, my_slot=slot, n_sims=n_sims, assistant_sims=assistant_sims,
                                rng=np.random.default_rng(int(rng.integers(1 << 30))), settings=settings)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    summary = res.groupby("strategy")[["lineup_points", "roster_value"]].agg(["mean", "std"]).round(1)
    lines = [f"# Draft simulation — {cfg.name} ({cfg.teams} teams, {cfg.draft.type}, slot {slot}, {n_sims} draft(s) per strategy)", "",
             "Opponents follow ADP with log-normal noise and need-aware positional penalties. `lineup_points` = projected",
             "season points of the best starting lineup; `roster_value` adds a discounted bench value.", "",
             "| strategy | lineup points (mean) | sd | roster value (mean) | sd |", "|---|---|---|---|---|"]
    for strat, r in summary.iterrows():
        lines.append(f"| {strat} | {r[('lineup_points', 'mean')]:.1f} | {0.0 if np.isnan(r[('lineup_points', 'std')]) else r[('lineup_points', 'std')]:.1f} | "
                     f"{r[('roster_value', 'mean')]:.1f} | {0.0 if np.isnan(r[('roster_value', 'std')]) else r[('roster_value', 'std')]:.1f} |")
    tbl = board.table.set_index("player_id")
    for strat in strategies:
        row = res[res["strategy"] == strat].iloc[0]
        lines += ["", f"## {strat}: roster from draft 1 (lineup {row['lineup_points']:.1f} pts)", ""]
        recs = []
        for i, pid in enumerate(row["player_ids"], 1):
            r = tbl.loc[pid]
            recs.append({"round": i, "name": r["name"], "position": r["position"], "team": r["team"], "bye": int(r["bye"]),
                         "proj": float(r["mean"]), "vorp": float(r["vorp"]), "adp": r["adp"], "starter": r["name"] in set(row["starters"])})
        lines.append(md_table(pd.DataFrame(recs), decimals=1))
    return res, "\n".join(lines) + "\n"


def cmd_draft(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.engine.draft import DraftState, interactive_draft
    from ff.projections import season_projection
    _require_models(cfg, weekly=False, season=True)
    season = resolve_season(args, cfg)
    out = out_dir(args)
    ids = _ids()
    proj = season_projection(cfg, season, refresh=bool(getattr(args, "refresh", False)), ids=ids)
    board = build_draft_board(cfg, proj, season, ids=ids)
    slot = int(getattr(args, "slot", None) or cfg.draft.my_pick)
    if getattr(args, "sim", False):
        n = int(getattr(args, "n_sims", None) or 1)
        res, md = run_draft_sim(board, cfg, slot, n_sims=n, assistant_sims=int(getattr(args, "assistant_sims", 100)), rng=rng_of(args))
        print(md)
        _write_text(out / f"draft_sim_{season}.md", md)
        return 0
    # live (default when neither flag is given)
    state = DraftState.from_config(cfg, my_slot=slot)
    if cfg.draft.keepers:
        state.keepers[slot] = list(cfg.draft.keepers)
    print(f"Live draft: {cfg.teams} teams, {cfg.draft.rounds} rounds, my slot {slot}. Board: {len(board)} players.")
    state = interactive_draft(board, cfg, state)
    mine = state.roster()
    if mine:
        tbl = board.table.set_index("player_id")
        rows = tbl.loc[[p for p in mine if p in tbl.index], ["name", "position", "team", "bye", "mean", "vorp", "adp"]]
        show(rows.reset_index(drop=True), "my roster")
        _write_csv(rows.reset_index(), out / f"draft_result_{season}.csv")
    return 0


# ---------------------------------------------------------------------------
# league commands (snapshot + projections)
# ---------------------------------------------------------------------------

def snapshot_summary(snapshot: Any) -> str:
    """Markdown summary of a LeagueSnapshot (standings + rosters)."""
    cfg = snapshot.config
    lines = [f"# League snapshot — {cfg.name} ({cfg.platform.platform}, {cfg.teams} teams) — week {snapshot.week}", "",
             f"Fetched: {snapshot.fetched_at or 'n/a'}; my team: {snapshot.my_team_id}", "", "## Standings", "",
             md_table(snapshot.teams.sort_values(["wins", "points_for"], ascending=False),
                      ["team_id", "team_name", "owner", "wins", "losses", "ties", "points_for", "points_against", "faab_left", "waiver_priority"], 1)]
    ro = snapshot.rosters.copy()
    cols = [c for c in ("slot", "player_id", "name", "position", "nfl_team") if c in ro.columns]
    for tid, g in ro.groupby("team_id", sort=False):
        name = snapshot.teams.loc[snapshot.teams["team_id"].astype(str) == str(tid), "team_name"]
        lines += ["", f"## {name.iloc[0] if len(name) else tid} (team {tid})", "", md_table(g, cols)]
    if snapshot.unmapped_players:
        lines += ["", "## Unmapped players", "", ", ".join(snapshot.unmapped_players)]
    return "\n".join(lines) + "\n"


def cmd_sync(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    season = resolve_season(args, cfg)
    snap = get_snapshot(cfg, args, refresh=True, week=getattr(args, "week", None))
    out = out_dir(args)
    print(f"{cfg.platform.platform} league {cfg.platform.league_id or '(local)'}: {len(snap.teams)} teams, "
          f"{len(snap.rosters)} rostered players, week {snap.week}, my team {snap.my_team_id}, "
          f"{len(snap.free_agents)} free agents listed, {len(snap.unmapped_players)} unmapped")
    show(snap.teams, "standings", cols=["team_id", "team_name", "owner", "wins", "losses", "points_for", "faab_left"])
    mine = snap.rosters[snap.rosters["team_id"].astype(str) == str(snap.my_team_id)]
    show(mine, "my roster", cols=["slot", "player_id", "name", "position", "nfl_team"])
    _write_text(out / f"league_{season}_w{snap.week}.md", snapshot_summary(snap))
    return 0


def _roster_rows(snapshot: Any, proj_week: pd.DataFrame, team_id: str) -> pd.DataFrame:
    """Projection rows of a team's roster (IR / taxi players excluded)."""
    ro = snapshot.rosters
    ro = ro[(ro["team_id"].astype(str) == str(team_id)) & ~ro["slot"].astype(str).isin(["IR", "TAXI"])]
    ids = ro["player_id"].astype(str).tolist()
    pw = proj_week.copy()
    pw["player_id"] = pw["player_id"].astype(str)
    return pw[pw["player_id"].isin(ids)].drop_duplicates("player_id").reset_index(drop=True)


def run_lineup(cfg: LeagueConfig, snapshot: Any, proj_week: pd.DataFrame, team_id: str | None = None,
               mode: str = "win_prob", n_sims: int = 5000, rng: np.random.Generator | None = None) -> dict[str, Any]:
    """Optimal lineup for ``team_id`` (default mine) vs this week's opponent.

    Returns ``{'result': LineupResult, 'delta': DataFrame, 'opponent': team id | None, 'opp_result': LineupResult | None,
    'missing': DataFrame of rostered players without a projection}``.
    """
    from ff.engine.lineup import lineup_delta_report, optimize_lineup
    rng = rng or np.random.default_rng(0)
    tid = str(team_id or snapshot.my_team_id)
    mine = _roster_rows(snapshot, proj_week, tid)
    opp_id = snapshot.opponent_of(tid)
    opp_rows = _roster_rows(snapshot, proj_week, opp_id) if opp_id else None
    opp_res = optimize_lineup(opp_rows, cfg, mode="mean") if opp_rows is not None and len(opp_rows) else None
    res = optimize_lineup(mine, cfg, opp_rows=opp_rows if mode == "win_prob" else None, mode=mode if opp_rows is not None else "mean",
                          n=n_sims, rng=rng)
    ro = snapshot.rosters[snapshot.rosters["team_id"].astype(str) == tid]
    delta = lineup_delta_report(ro[["slot", "player_id"]], res)
    have = set(mine["player_id"])
    missing = ro[~ro["player_id"].astype(str).isin(have)]
    return {"result": res, "delta": delta, "opponent": opp_id, "opp_result": opp_res, "missing": missing, "team_id": tid}


def lineup_markdown(cfg: LeagueConfig, snapshot: Any, week: int, out: Mapping[str, Any]) -> str:
    res = out["result"]
    names = dict(zip(snapshot.teams["team_id"].astype(str), snapshot.teams["team_name"].astype(str)))
    opp = out["opponent"]
    lines = [f"# Lineup — {names.get(out['team_id'], out['team_id'])} — week {week}", "",
             f"Mode: {res.mode}; expected points {res.expected_points:.1f}"
             + (f"; P(win) {res.win_prob:.1%}" if res.win_prob is not None else "")
             + (f" vs {names.get(opp, opp)} ({out['opp_result'].expected_points:.1f} expected)" if opp and out["opp_result"] is not None else ""), "",
             "## Starters", "", md_table(res.slots, ["slot", "name", "position", "team", "opponent", "mean", "p_play", "sd", "q10", "q90"]),
             "", "## Bench", "", md_table(res.bench, ["name", "position", "team", "opponent", "mean", "p_play", "sd"])]
    if len(out["delta"]):
        lines += ["", "## Changes vs the current lineup", "", md_table(out["delta"], ["action", "name", "position", "from_slot", "to_slot", "mean"])]
    else:
        lines += ["", "_The current lineup is already optimal._"]
    if len(out["missing"]):
        cols = [c for c in ("slot", "player_id", "name", "position") if c in out["missing"].columns]
        lines += ["", "## Rostered players without a projection this week (bye / inactive / IR)", "", md_table(out["missing"], cols)]
    if res.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in res.notes]
    return "\n".join(lines) + "\n"


def cmd_lineup(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    _require_models(cfg)
    snap = get_snapshot(cfg, args)
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season, snap)
    ctx = ProjectionContext(cfg, season, week, refresh=bool(getattr(args, "refresh", False)))
    tid = resolve_team(snap, getattr(args, "team", None)) or snap.my_team_id
    res = run_lineup(cfg, snap, ctx.proj_week, team_id=tid, mode=getattr(args, "mode", "win_prob"),
                     n_sims=n_sims_of(args, 5000), rng=rng_of(args))
    print(res["result"].summary())
    show(res["result"].slots, "starters", cols=["slot", "name", "position", "team", "opponent", "mean", "p_play", "sd", "q10", "q90"])
    show(res["result"].bench, "bench", cols=["name", "position", "team", "opponent", "mean", "p_play"])
    show(res["delta"], "changes vs current lineup", cols=["action", "name", "position", "from_slot", "to_slot", "mean"])
    if len(res["missing"]):
        show(res["missing"], "rostered players without a projection (bye / inactive)", cols=["slot", "player_id", "name", "position"])
    _write_text(out_dir(args) / f"lineup_{season}_w{week}.md", lineup_markdown(cfg, snap, week, res))
    return 0


def run_waivers(cfg: LeagueConfig, snapshot: Any, proj_week: pd.DataFrame, proj_ros: pd.DataFrame,
                tables: Mapping[int, pd.DataFrame] | None = None, trending: pd.DataFrame | None = None,
                max_moves: int = 5, n_sims: int = 600, rng: np.random.Generator | None = None, simulate: bool = True,
                stream_positions: Sequence[str] = ("DST", "K"), weeks_ahead: int = 3, top: int = 15) -> dict[str, Any]:
    """Ranked free agents, recommended moves (FAAB bids, title-odds deltas) and streaming plans + markdown."""
    from ff.engine.waivers import rank_free_agents, recommend_moves, streaming_targets, waiver_report
    rng = rng or np.random.default_rng(0)
    ranked = rank_free_agents(snapshot, proj_week, proj_ros, cfg, trending=trending)
    moves = recommend_moves(snapshot, proj_week, proj_ros, cfg, projections_by_week=tables if simulate else None,
                            max_moves=max_moves, n_sims=n_sims, rng=rng, trending=trending, ranked=ranked)
    streams: dict[str, pd.DataFrame] = {}
    if tables:
        for p in stream_positions:
            try:
                streams[p] = streaming_targets(snapshot, tables, cfg, position=p, weeks_ahead=weeks_ahead)
            except Exception as exc:  # a position without projections must not break the report
                log.warning("streaming %s failed: %s", p, exc)
    md = waiver_report(snapshot, cfg, ranked=ranked, moves=moves, streams=streams or None, top=top)
    return {"ranked": ranked, "moves": moves, "streams": streams, "markdown": md}


def cmd_waivers(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    _require_models(cfg)
    snap = get_snapshot(cfg, args)
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season, snap)
    ctx = ProjectionContext(cfg, season, week, refresh=bool(getattr(args, "refresh", False)))
    simulate = not getattr(args, "no_sim", False)
    res = run_waivers(cfg, snap, ctx.proj_week, ctx.proj_ros, tables=ctx.tables, trending=_trending(),
                      max_moves=int(getattr(args, "max_moves", 5)), n_sims=n_sims_of(args, 600), rng=rng_of(args),
                      simulate=simulate, top=int(getattr(args, "top", 20)))
    show(res["moves"], "recommended moves", cols=["priority", "add_name", "add_pos", "drop_name", "drop_pos", "delta_ros_value",
                                                  "delta_week_points", "delta_title_odds", "faab_bid", "faab_low", "faab_high"])
    for r in res["moves"].itertuples(index=False):
        print(f"  {r.priority}. {r.rationale}")
    show(res["ranked"], f"top free agents (top {int(getattr(args, 'top', 20))})",
         cols=["tier", "name", "position", "team", "week_mean", "ros_mean", "ros_fppg", "vorp", "value_over_mine", "week_gain", "market_heat", "score"],
         top=int(getattr(args, "top", 20)))
    for p, s in res["streams"].items():
        show(s, f"streaming {p} (plan: {s.attrs.get('plan', '')})", cols=["name", "team", "owned", "this_week", "next_avg", "horizon_total", "score", "plan"], top=8)
    out = out_dir(args)
    _write_text(out / f"waivers_{season}_w{week}.md", res["markdown"])
    _write_csv(res["ranked"], out / f"waivers_{season}_w{week}.csv")
    return 0


def run_trade_eval(cfg: LeagueConfig, snapshot: Any, proj_ros: pd.DataFrame, other_team_id: str, give: Sequence[str],
                   get: Sequence[str], tables: Mapping[int, pd.DataFrame] | None = None, market_values: Any = None,
                   n_sims: int = 800, rng: np.random.Generator | None = None) -> Any:
    from ff.engine.trades import evaluate_trade
    return evaluate_trade(snapshot, proj_ros, cfg, str(snapshot.my_team_id), str(other_team_id), list(give), list(get),
                          projections_by_week=tables, n_sims=n_sims, rng=rng or np.random.default_rng(0), market_values=market_values)


def run_trade_find(cfg: LeagueConfig, snapshot: Any, proj_ros: pd.DataFrame, tables: Mapping[int, pd.DataFrame] | None = None,
                   market_values: Any = None, max_results: int = 10, n_sims: int = 500,
                   rng: np.random.Generator | None = None) -> pd.DataFrame:
    from ff.engine.trades import find_trade_targets
    return find_trade_targets(snapshot, proj_ros, cfg, str(snapshot.my_team_id), market_values=market_values,
                              max_results=max_results, projections_by_week=tables, n_sims=n_sims, rng=rng or np.random.default_rng(0))


def cmd_trade(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.engine.trades import trade_report
    _require_models(cfg)
    snap = get_snapshot(cfg, args)
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season, snap)
    ctx = ProjectionContext(cfg, season, week, refresh=bool(getattr(args, "refresh", False)))
    tables = None if getattr(args, "no_sim", False) else ctx.tables
    market = _market_values()
    out = out_dir(args)
    give, get = list(getattr(args, "give", []) or []), list(getattr(args, "get", []) or [])
    if getattr(args, "find", False) or not (give or get):
        if not getattr(args, "find", False):
            print("no --give/--get given; searching for trade targets (--find)")
        props = run_trade_find(cfg, snap, ctx.proj_ros, tables=tables, market_values=market,
                               max_results=int(getattr(args, "max_results", 10)), n_sims=n_sims_of(args, 500), rng=rng_of(args))
        show(props, "trade targets", cols=["other_team_name", "package", "give_names", "get_names", "my_delta", "their_delta",
                                           "their_market_delta", "fairness", "fills_need", "my_lineup_delta", "my_delta_title"])
        for r in props.itertuples(index=False):
            print(f"  - {r.give_names} -> {r.get_names} ({r.other_team_name}): {r.rationale}")
        _write_text(out / f"trade_targets_{season}_w{week}.md", trade_report(proposals=props, snapshot=snap))
        return 0
    other = resolve_team(snap, getattr(args, "with_team", None))
    try:
        give_ids = resolve_players(give, snap, ctx.proj_ros, team_id=snap.my_team_id)
        if other is None:  # infer the counterparty from the players I get
            get_ids = resolve_players(get, snap, ctx.proj_ros)
            owners = snap.rosters[snap.rosters["player_id"].astype(str).isin(get_ids)]["team_id"].astype(str).unique().tolist()
            if len(owners) != 1:
                raise SystemExit(f"cannot infer the counterparty from {get} (owners: {owners}); pass --with-team")
            other = owners[0]
        else:
            get_ids = resolve_players(get, snap, ctx.proj_ros, team_id=other)
    except ValueError as exc:
        raise SystemExit(str(exc))
    ev = run_trade_eval(cfg, snap, ctx.proj_ros, other, give_ids, get_ids, tables=tables, market_values=market,
                        n_sims=n_sims_of(args, 800), rng=rng_of(args))
    print(ev.summary())
    show(ev.players, "players", cols=["side", "name", "position", "team", "ros_mean", "fppg", "vorp", "market_value"])
    if ev.counter:
        print(f"counter suggestion: ask for {', '.join(ev.counter)}")
    _write_text(out / f"trade_{season}_w{week}.md", trade_report(evaluation=ev, snapshot=snap))
    return 0


def run_sim(cfg: LeagueConfig, snapshot: Any, tables: Mapping[int, pd.DataFrame], n: int = DEFAULT_N_SIMS,
            rng: np.random.Generator | None = None, lineups: str = "optimal") -> Any:
    """Rest-of-season Monte Carlo (:class:`ff.engine.simulate.SeasonSimulator`). Returns ``SeasonSimResult``."""
    from ff.engine.simulate import SeasonSimulator
    return SeasonSimulator(snapshot, tables, cfg, rng=rng or np.random.default_rng(0), lineups=lineups).run(n)


def sim_markdown(cfg: LeagueConfig, snapshot: Any, res: Any) -> str:
    pt = res.per_team.copy()
    for c in ("playoff_odds", "bye_odds", "title_odds", "finals_odds"):
        pt[c] = pt[c] * 100
    pt = pt.rename(columns={"playoff_odds": "playoff %", "bye_odds": "bye %", "title_odds": "title %", "finals_odds": "final %"})
    m = res.meta
    lines = [f"# Season simulation — {cfg.name} — from week {snapshot.week}", "",
             f"{m.get('n')} simulations; {m.get('games_recorded')} games recorded, {m.get('games_simulated')} simulated; "
             f"{m.get('playoff_teams')} playoff teams, {m.get('byes')} byes, bracket {m.get('bracket_size')}, "
             f"reseed {m.get('reseed')}; {m.get('elapsed_s', 0):.1f}s", "",
             md_table(pt, ["team_id", "team_name", "exp_wins", "exp_losses", "exp_points", "avg_seed", "playoff %", "bye %", "final %", "title %"], 1)]
    if m.get("fallbacks"):
        lines += ["", f"Projection fallbacks: {m['fallbacks']}"]
    return "\n".join(lines) + "\n"


def cmd_sim(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    _require_models(cfg)
    snap = get_snapshot(cfg, args)
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season, snap)
    ctx = ProjectionContext(cfg, season, week, refresh=bool(getattr(args, "refresh", False)))
    res = run_sim(cfg, snap, ctx.tables, n=n_sims_of(args), rng=rng_of(args), lineups=getattr(args, "lineups", "optimal"))
    pt = res.per_team.copy()
    show(pt, "playoff / title odds", cols=["team_id", "team_name", "exp_wins", "exp_losses", "exp_points", "avg_seed", "playoff_odds", "bye_odds", "finals_odds", "title_odds"])
    print(f"sum title odds {pt['title_odds'].sum():.3f}; sum playoff odds {pt['playoff_odds'].sum():.2f} "
          f"(playoff teams {res.meta.get('playoff_teams')}); {res.meta.get('elapsed_s', 0):.1f}s")
    out = out_dir(args)
    _write_text(out / f"sim_{season}_w{week}.md", sim_markdown(cfg, snap, res))
    _write_csv(pt, out / f"sim_{season}_w{week}.csv", 4)
    return 0


def cmd_report(args: argparse.Namespace, cfg: LeagueConfig) -> int:
    from ff.report import weekly_report
    _require_models(cfg)
    snap = get_snapshot(cfg, args)
    season = resolve_season(args, cfg)
    week = resolve_week(args, cfg, season, snap)
    ctx = ProjectionContext(cfg, season, week, refresh=bool(getattr(args, "refresh", False)))
    out = out_dir(args)
    md = weekly_report(cfg, snap, ctx.tables, proj_ros=ctx.proj_ros, week=week, n_sims=n_sims_of(args), rng=rng_of(args),
                       trending=_trending(), market_values=_market_values(), simulate=not getattr(args, "no_sim", False),
                       out_path=out / f"report_{season}_w{week}.md")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

_COMMANDS: dict[str, Callable[[argparse.Namespace, LeagueConfig], int]] = {
    "update-data": cmd_update_data, "build-features": cmd_build_features, "train": cmd_train, "backtest": cmd_backtest,
    "project": cmd_project, "draft-board": cmd_draft_board, "draft": cmd_draft, "sync": cmd_sync, "lineup": cmd_lineup,
    "waivers": cmd_waivers, "trade": cmd_trade, "sim": cmd_sim, "report": cmd_report,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if getattr(args, "offline", False):
        os.environ["FF_OFFLINE"] = "1"
    logging.getLogger().setLevel(logging.WARNING if getattr(args, "quiet", False) else logging.INFO)
    if getattr(args, "quiet", False):
        logging.getLogger("ff").setLevel(logging.WARNING)
    try:
        cfg, used = load_league(getattr(args, "league", None))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    log.info("league config: %s (%s, %d teams, scoring %s / hash %s, platform %s)", used, cfg.name, cfg.teams,
             cfg.scoring_preset, cfg.scoring_hash(), cfg.platform.platform)
    t0 = time.perf_counter()
    try:
        rc = _COMMANDS[args.command](args, cfg)
    except SystemExit as exc:
        if exc.code not in (None, 0) and not isinstance(exc.code, int):
            print(str(exc.code), file=sys.stderr)
            return 2
        return int(exc.code or 0)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    log.info("%s finished in %.1fs", args.command, time.perf_counter() - t0)
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
