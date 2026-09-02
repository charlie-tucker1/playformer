"""Manual adapter: build a :class:`~ff.platforms.base.LeagueSnapshot` from CSV files (no API link).

Files (see ``configs/rosters.example.csv``):

``rosters.csv`` (required) — one row per rostered player::

    team_id,team_name,player,position,team,slot
    1,Gridiron Gang,Josh Allen,QB,BUF,QB
    1,Gridiron Gang,Kansas City Chiefs,DEF,KC,DEF
    1,Gridiron Gang,Rashee Rice,WR,KC,BN

``slot`` is optional (``QB RB WR TE FLEX SUPER_FLEX K DEF BN IR``; Yahoo/ESPN labels such as
``W/R/T``, ``D/ST``, ``BENCH`` are accepted). When a team has no slots, starters are assigned
from ``cfg.roster`` in row order (``auto_slots``).

``schedule.csv`` (optional): ``week,home_team_id,away_team_id[,home_score,away_score,playoff]``.
Without it a round-robin schedule over ``cfg.regular_season_weeks`` is generated.

``standings.csv`` (optional): ``team_id[,wins,losses,ties,points_for,points_against,faab_left,waiver_priority]``.
Without it standings are derived from any scores in the schedule.

Player names are resolved to gsis ids with ``id_map.lookup_name(name, position, team)``;
defenses (``position`` DEF/DST or a team name) become ``DST_<TEAM>``. Unresolved players keep a
``manual_<name>`` placeholder and are listed in ``snapshot.unmapped_players``.
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ff.config import NON_LINEUP_SLOTS, LeagueConfig
from ff.paths import CONFIGS_DIR
from ff.platforms.base import ROSTER_COLS, SCHEDULE_COLS, TEAM_COLS, LeagueSnapshot
from ff.platforms.registry import _norm_team, resolve_id_map
from ff.schemas import dst_player_id, normalize_position
from ff.utils import get_logger, normalize_name

log = get_logger(__name__)

__all__ = ["snapshot_from_csv", "read_rosters_csv", "map_roster_players", "assign_default_slots",
           "round_robin_schedule", "standings_from_schedule", "default_csv_paths", "normalize_slot",
           "MANUAL_ROSTER_COLS", "SLOT_ALIASES"]

MANUAL_ROSTER_COLS = ["team_id", "team_name", "player", "position", "team", "slot"]
SLOT_ALIASES: dict[str, str] = {
    "QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "K": "K", "PK": "K", "DEF": "DEF", "DST": "DEF", "D/ST": "DEF", "D": "DEF",
    "FLEX": "FLEX", "FLX": "FLEX", "W/R/T": "FLEX", "WRT": "FLEX", "RB/WR/TE": "FLEX", "R/W/T": "FLEX",
    "SUPER_FLEX": "SUPER_FLEX", "SUPERFLEX": "SUPER_FLEX", "SF": "SUPER_FLEX", "SFLX": "SUPER_FLEX", "OP": "SUPER_FLEX",
    "Q/W/R/T": "SUPER_FLEX", "QB/RB/WR/TE": "SUPER_FLEX",
    "WRRB_FLEX": "WRRB_FLEX", "W/R": "WRRB_FLEX", "RB/WR": "WRRB_FLEX", "REC_FLEX": "REC_FLEX", "W/T": "REC_FLEX", "WR/TE": "REC_FLEX",
    "BN": "BN", "BENCH": "BN", "BE": "BN", "IR": "IR", "RES": "IR", "RESERVE": "IR", "IL": "IR", "TAXI": "TAXI", "TX": "TAXI",
}
_DEF_WORDS = re.compile(r"\b(defense|defence|dst|d/st|def)\b", re.I)


def default_csv_paths(configs_dir: Path | None = None) -> dict[str, Path]:
    d = configs_dir or CONFIGS_DIR
    return {"rosters": d / "rosters.csv", "schedule": d / "schedule.csv", "standings": d / "standings.csv"}


def normalize_slot(slot: object) -> str | None:
    if slot is None or (isinstance(slot, float) and pd.isna(slot)):
        return None
    s = str(slot).strip().upper().replace(" ", "")
    if not s:
        return None
    return SLOT_ALIASES.get(s, s)


def _is_dst_row(position: object, name: object) -> bool:
    if normalize_position(position) == "DST":
        return True
    return bool(_DEF_WORDS.search(str(name or "")))


def read_rosters_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate a rosters CSV (columns lower-cased/stripped; ``slot``/``team`` optional)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename = {"name": "player", "player_name": "player", "pos": "position", "nfl_team": "team", "team_abbr": "team",
              "fantasy_team": "team_id", "roster_slot": "slot"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns and v not in df.columns})
    missing = [c for c in ("team_id", "player") if c not in df.columns]
    if missing:
        raise ValueError(f"rosters CSV {path} missing required columns {missing}; expected {MANUAL_ROSTER_COLS}")
    for c in MANUAL_ROSTER_COLS:
        if c not in df.columns:
            df[c] = ""
    for c in MANUAL_ROSTER_COLS:
        df[c] = df[c].astype(str).str.strip().astype(object)  # object dtype keeps None as None (pandas 3 str -> NaN)
    df = df[df["player"] != ""].copy()
    df["team_id"] = df["team_id"].astype(str).astype(object)
    df.loc[df["team_name"] == "", "team_name"] = df["team_id"].map(lambda t: f"Team {t}")
    df["position"] = df["position"].astype(object).map(lambda p: normalize_position(p) or (p.upper() if p else None)).astype(object)
    df["team"] = df["team"].astype(object).map(lambda t: _norm_team(t) if _text(t) else None).astype(object)
    df["slot"] = df["slot"].astype(object).map(normalize_slot).astype(object)
    return df[MANUAL_ROSTER_COLS].reset_index(drop=True)


def _text(v: object) -> str | None:
    """Stripped string or ``None`` for None / NaN / empty."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s if s and s.lower() not in {"nan", "none", "<na>"} else None


def map_roster_players(df: pd.DataFrame, id_map: Any, season: int | None = None) -> tuple[list[str], list[str]]:
    """``(player_ids, unmapped_names)`` aligned to ``df`` rows (placeholders ``manual_<name>`` for misses)."""
    ids: list[str] = []
    unmapped: list[str] = []
    cache: dict[tuple[str, str | None, str | None], str | None] = {}
    for r in df.itertuples():
        name, pos, team = str(r.player), _text(r.position), _text(r.team)
        if _is_dst_row(pos, name):
            t = team or _norm_team(name)
            if t is None:
                try:
                    from ff.data.nflverse import team_from_name
                    t = team_from_name(name)
                except Exception:
                    t = None
            gsis = dst_player_id(t) if t else None
        else:
            key = (name, pos, team)
            if key not in cache:
                try:
                    cache[key] = id_map.lookup_name(name, pos, team, season=season) if season is not None else id_map.lookup_name(name, pos, team)
                except TypeError:
                    cache[key] = id_map.lookup_name(name, pos, team)
            gsis = cache[key]
        if gsis is None:
            unmapped.append(name)
            gsis = "manual_" + re.sub(r"\s+", "_", normalize_name(name) or name.lower())
        ids.append(gsis)
    return ids, sorted(set(unmapped))


def assign_default_slots(df: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """Starter slots for teams whose ``slot`` is empty: dedicated slots first, then flex, in row order."""
    out = df["slot"].copy().astype(object)
    for tid, grp in df.groupby("team_id", sort=False):
        if grp["slot"].notna().any():
            continue
        assigned: dict[int, str] = {}
        taken: set[int] = set()
        # dedicated slots
        for slot in cfg.roster.starter_slots():
            if slot in cfg.roster.flex_eligibility:
                continue
            want = cfg.roster.eligible_positions(slot)
            for i, pos in zip(grp.index, grp["position"]):
                if i not in taken and pos in want:
                    assigned[i] = slot
                    taken.add(i)
                    break
        for slot in cfg.roster.starter_slots():
            if slot not in cfg.roster.flex_eligibility:
                continue
            want = cfg.roster.eligible_positions(slot)
            for i, pos in zip(grp.index, grp["position"]):
                if i not in taken and pos in want:
                    assigned[i] = slot
                    taken.add(i)
                    break
        for i in grp.index:
            out.at[i] = assigned.get(i, "BN")
    return out.fillna("BN")


def round_robin_schedule(team_ids: Iterable[str], weeks: int, seed: int | None = 0,
                         playoff_start: int | None = None) -> pd.DataFrame:
    """Circle-method round robin (every team plays once per week; odd counts get a bye). Weeks beyond
    one full cycle repeat with home/away swapped. ``seed`` shuffles the initial order (``None`` = keep)."""
    ids = [str(t) for t in team_ids]
    if seed is not None:
        rng = np.random.default_rng(seed)
        ids = [ids[i] for i in rng.permutation(len(ids))]
    if len(ids) % 2:
        ids.append("__bye__")
    n = len(ids)
    rows = []
    rounds = n - 1
    for w in range(1, int(weeks) + 1):
        r = (w - 1) % rounds
        cycle = (w - 1) // rounds
        order = [ids[0]] + ids[1:][-r:] + ids[1:][:-r] if r else list(ids)
        for i in range(n // 2):
            a, b = order[i], order[n - 1 - i]
            if "__bye__" in (a, b):
                continue
            home, away = (a, b) if (i + cycle) % 2 == 0 else (b, a)
            rows.append({"week": w, "home_team_id": home, "away_team_id": away, "home_score": np.nan, "away_score": np.nan,
                         "playoff": bool(playoff_start is not None and w >= playoff_start)})
    return pd.DataFrame(rows, columns=SCHEDULE_COLS)


def standings_from_schedule(schedule: pd.DataFrame, team_ids: Iterable[str]) -> pd.DataFrame:
    """``team_id, wins, losses, ties, points_for, points_against`` from played (scored) games."""
    recs = {str(t): {"team_id": str(t), "wins": 0, "losses": 0, "ties": 0, "points_for": 0.0, "points_against": 0.0} for t in team_ids}
    played = schedule[schedule["home_score"].notna() & schedule["away_score"].notna()]
    for g in played.itertuples():
        h, a = str(g.home_team_id), str(g.away_team_id)
        hs, as_ = float(g.home_score), float(g.away_score)
        for tid, pf, pa in ((h, hs, as_), (a, as_, hs)):
            if tid not in recs:
                continue
            recs[tid]["points_for"] += pf
            recs[tid]["points_against"] += pa
            recs[tid]["wins" if pf > pa else ("losses" if pf < pa else "ties")] += 1
    return pd.DataFrame(list(recs.values()))


def _read_schedule_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename = {"home": "home_team_id", "away": "away_team_id", "home_id": "home_team_id", "away_id": "away_team_id",
              "home_points": "home_score", "away_points": "away_score", "playoffs": "playoff"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns and v not in df.columns})
    missing = [c for c in ("week", "home_team_id", "away_team_id") if c not in df.columns]
    if missing:
        raise ValueError(f"schedule CSV {path} missing columns {missing}")
    df["week"] = df["week"].astype(int)
    for c in ("home_team_id", "away_team_id"):
        df[c] = df[c].astype(str).str.strip()
    for c in ("home_score", "away_score"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    if "playoff" in df.columns:
        df["playoff"] = df["playoff"].map(lambda v: str(v).strip().lower() in {"1", "true", "yes", "y", "t"})
    else:
        df["playoff"] = False
    return df[SCHEDULE_COLS + [c for c in df.columns if c not in SCHEDULE_COLS]]


def _read_standings_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "team_id" not in df.columns:
        raise ValueError(f"standings CSV {path} needs a team_id column")
    df["team_id"] = df["team_id"].astype(str).str.strip()
    return df


def snapshot_from_csv(cfg: LeagueConfig, rosters_csv: str | Path, schedule_csv: str | Path | None = None,
                      standings_csv: str | Path | None = None, id_map: Any = None, week: int | None = None,
                      my_team_id: str | None = None, season: int | None = None, auto_slots: bool = True,
                      schedule_seed: int | None = 0) -> LeagueSnapshot:
    """:class:`LeagueSnapshot` from CSV files (see module docstring).

    ``week`` defaults to one past the last week with scores in the schedule (1 when none). My team:
    ``my_team_id`` > ``cfg.platform.my_team_id`` > ``cfg.platform.my_team_name`` > the first team.
    """
    idm = resolve_id_map(id_map)
    ro = read_rosters_csv(rosters_csv)
    if ro.empty:
        raise ValueError(f"{rosters_csv} has no roster rows")
    season_i = int(season or cfg.season)
    ids, unmapped = map_roster_players(ro, idm, season=season_i)
    ro["player_id"] = ids
    if auto_slots:
        ro["slot"] = assign_default_slots(ro, cfg)
    else:
        ro["slot"] = ro["slot"].fillna("BN")
    ro["slot"] = ro["slot"].map(lambda s: s if s in set(cfg.roster.slots) | set(NON_LINEUP_SLOTS) or s in cfg.roster.flex_eligibility else "BN")
    rosters = pd.DataFrame({"team_id": ro["team_id"], "player_id": ro["player_id"], "slot": ro["slot"], "acquired": "manual",
                            "name": ro["player"], "position": ro["position"], "nfl_team": ro["team"]})
    if unmapped:
        log.warning("manual rosters: %d players could not be mapped (e.g. %s)", len(unmapped), unmapped[:5])

    team_ids = list(dict.fromkeys(ro["team_id"].tolist()))
    names = ro.drop_duplicates("team_id").set_index("team_id")["team_name"].to_dict()

    if schedule_csv is not None:
        schedule = _read_schedule_csv(schedule_csv)
    else:
        schedule = round_robin_schedule(team_ids, cfg.regular_season_weeks, seed=schedule_seed)
    played = schedule[schedule["home_score"].notna()]
    week_i = int(week) if week is not None else (int(played["week"].max()) + 1 if not played.empty else 1)

    derived = standings_from_schedule(schedule, team_ids).set_index("team_id")
    teams = pd.DataFrame({"team_id": team_ids})
    teams["team_name"] = teams["team_id"].map(names)
    teams["owner"] = teams["team_name"]
    for c in ("wins", "losses", "ties", "points_for", "points_against"):
        teams[c] = teams["team_id"].map(derived[c])
    teams["faab_left"] = int(cfg.faab_budget)
    teams["waiver_priority"] = range(1, len(teams) + 1)
    if standings_csv is not None:
        st = _read_standings_csv(standings_csv).set_index("team_id")
        for c in ("wins", "losses", "ties", "points_for", "points_against", "faab_left", "waiver_priority", "team_name", "owner"):
            if c in st.columns:
                vals = teams["team_id"].map(st[c])
                teams[c] = vals.where(vals.notna(), teams[c])
    for c in ("wins", "losses", "ties", "waiver_priority", "faab_left"):
        teams[c] = pd.to_numeric(teams[c], errors="coerce").fillna(0).astype(int)
    for c in ("points_for", "points_against"):
        teams[c] = pd.to_numeric(teams[c], errors="coerce").fillna(0.0).astype(float)
    teams = teams[TEAM_COLS]

    my = my_team_id or cfg.platform.my_team_id
    if my is not None and str(my) not in team_ids:
        log.warning("my_team_id %s not in rosters CSV", my)
        my = None
    if my is None and cfg.platform.my_team_name:
        want = str(cfg.platform.my_team_name).strip().lower()
        hits = [t for t, n in names.items() if str(n).lower() == want]
        my = hits[0] if hits else None
    if my is None:
        my = team_ids[0]
        log.info("my_team_id not set; defaulting to the first team (%s)", my)
    cfg.platform.platform = cfg.platform.platform or "manual"
    cfg.platform.my_team_id = str(my)

    snap = LeagueSnapshot(config=cfg, season=season_i, week=week_i, teams=teams, rosters=rosters[ROSTER_COLS + ["name", "position", "nfl_team"]],
                          schedule=schedule, free_agents=pd.DataFrame({"player_id": pd.Series(dtype="object")}),
                          my_team_id=str(my), unmapped_players=unmapped,
                          fetched_at=_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"))
    return snap.validate()
