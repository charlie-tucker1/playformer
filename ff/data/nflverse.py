"""nflverse loaders (DESIGN.md §1).

Every loader reads per-season parquet files cached under ``ff.paths.RAW_DIR``
through :mod:`ff.data.cache`. Historical seasons are cached forever; the
in-progress season (see :func:`current_season`) is re-fetched when the cached
file is older than ``MUTABLE_MAX_AGE_HOURS``. Set the environment variable
``FF_OFFLINE=1`` to forbid any network access (cached files are then used
regardless of age; missing files are skipped with a warning) — tests rely on it.

Team codes are normalised to the current nflverse abbreviations (``LA``,
``LAC``, ``LV``, ``WAS`` ...) by :func:`normalize_team`; positions are handled
by :func:`normalize_position` / :func:`filter_fantasy_positions`; team
defenses become synthetic ``DST_<TEAM>`` rows via :func:`dst_weekly_rows`.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import pyarrow.parquet as pq

from ff.data.cache import NFLVERSE_BASE, MissingResource, download, raw_path
from ff.paths import RAW_DIR
from ff.schemas import POSITIONS, POSITION_ALIASES, dst_player_id
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = [
    "CURRENT_TEAMS", "TEAM_ALIASES", "TEAM_FULL_NAMES", "TEAM_NICKNAMES", "TEAM_CITIES",
    "normalize_team", "normalize_team_series", "team_from_name",
    "normalize_position", "filter_fantasy_positions", "dst_weekly_rows",
    "current_season", "is_offline", "DEFAULT_PBP_COLUMNS",
    "load_weekly_stats", "load_team_stats", "load_pbp", "load_snap_counts", "load_injuries",
    "load_depth_charts", "load_weekly_rosters", "load_rosters", "load_schedules", "load_players",
    "load_ftn", "load_ngs", "load_pfr_advstats", "load_draft_picks", "load_combine", "load_qbr_weekly",
    "SCHEDULES_URL", "MUTABLE_MAX_AGE_HOURS",
]

MUTABLE_MAX_AGE_HOURS = 12.0
SCHEDULES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# ---------------------------------------------------------------------------
# Teams
# ---------------------------------------------------------------------------

CURRENT_TEAMS: list[str] = [
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND",
    "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF",
    "TB", "TEN", "WAS",
]

#: Vendor / historical abbreviation -> current nflverse code.
TEAM_ALIASES: dict[str, str] = {
    # relocations / renames
    "STL": "LA", "SL": "LA", "RAM": "LA", "LAR": "LA", "LOS": "LA",
    "SD": "LAC", "SDG": "LAC", "SDC": "LAC",
    "OAK": "LV", "RAI": "LV", "LVR": "LV",
    "WSH": "WAS", "WFT": "WAS",
    "HST": "HOU", "HTX": "HOU",
    "BLT": "BAL", "CLV": "CLE", "ARZ": "ARI", "PHO": "ARI", "CRD": "ARI",
    "JAC": "JAX",
    # PFR / MFL / draft-pick style three-letter codes
    "GNB": "GB", "KAN": "KC", "KCC": "KC", "NOR": "NO", "NOS": "NO", "SFO": "SF", "NWE": "NE", "NEP": "NE",
    "TAM": "TB", "TBB": "TB", "GBP": "GB", "RAV": "BAL", "OTI": "TEN", "HOU": "HOU", "CLT": "IND",
    "NYA": "NYJ", "NYN": "NYG", "PHL": "PHI", "PIT": "PIT", "MIA": "MIA", "SEA": "SEA",
    # free agents / unknown
    "FA": None, "FA*": None, "": None, "NA": None, "NONE": None, "UNK": None,
}

TEAM_FULL_NAMES: dict[str, str] = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC", "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "Seattle Seahawks": "SEA",
    "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
    # historical names
    "St. Louis Rams": "LA", "San Diego Chargers": "LAC", "Oakland Raiders": "LV", "Washington Redskins": "WAS",
    "Washington Football Team": "WAS", "Washington": "WAS",
}

TEAM_NICKNAMES: dict[str, str] = {
    "cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR", "bears": "CHI",
    "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB",
    "texans": "HOU", "colts": "IND", "jaguars": "JAX", "chiefs": "KC", "rams": "LA", "chargers": "LAC",
    "raiders": "LV", "dolphins": "MIA", "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG",
    "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "seahawks": "SEA", "49ers": "SF", "niners": "SF",
    "buccaneers": "TB", "bucs": "TB", "titans": "TEN", "commanders": "WAS", "redskins": "WAS",
    "football team": "WAS",
}

TEAM_CITIES: dict[str, str] = {
    "arizona": "ARI", "atlanta": "ATL", "baltimore": "BAL", "buffalo": "BUF", "carolina": "CAR", "chicago": "CHI",
    "cincinnati": "CIN", "cleveland": "CLE", "dallas": "DAL", "denver": "DEN", "detroit": "DET", "green bay": "GB",
    "houston": "HOU", "indianapolis": "IND", "jacksonville": "JAX", "kansas city": "KC", "la rams": "LA",
    "los angeles rams": "LA", "la chargers": "LAC", "los angeles chargers": "LAC", "las vegas": "LV",
    "miami": "MIA", "minnesota": "MIN", "new england": "NE", "new orleans": "NO", "ny giants": "NYG",
    "new york giants": "NYG", "ny jets": "NYJ", "new york jets": "NYJ", "philadelphia": "PHI",
    "pittsburgh": "PIT", "seattle": "SEA", "san francisco": "SF", "tampa bay": "TB", "tampa": "TB",
    "tennessee": "TEN", "washington": "WAS", "st louis": "LA", "st. louis": "LA", "san diego": "LAC",
    "oakland": "LV",
}

_CURRENT_SET = set(CURRENT_TEAMS)
_DEF_WORDS = re.compile(r"\b(defense|defence|dst|d/st|def|d st|special teams|st)\b", re.I)


def team_from_name(name: str | None) -> str | None:
    """Resolve a free-form team string to a current code.

    Handles abbreviations (``'LAR'``), full names (``'Kansas City Chiefs'``),
    nicknames (``'Chiefs'``), city names (``'Kansas City'``) and defense labels
    (``'Ravens Defense'``, ``'Texans D/ST'``, ``'KC DST'``, ``'LA Rams Defense'``).
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None
    s = str(name).strip()
    if not s:
        return None
    up = s.upper()
    if up in _CURRENT_SET:
        return up
    if up in TEAM_ALIASES:
        return TEAM_ALIASES[up]
    if s in TEAM_FULL_NAMES:
        return TEAM_FULL_NAMES[s]
    low = re.sub(r"[.,()]", "", s).lower()
    low = _DEF_WORDS.sub(" ", low)
    low = re.sub(r"\s+", " ", low).strip()
    if not low:
        return None
    if low.upper() in _CURRENT_SET:
        return low.upper()
    if low.upper() in TEAM_ALIASES:
        return TEAM_ALIASES[low.upper()]
    for full, code in TEAM_FULL_NAMES.items():
        if low == full.lower():
            return code
    if low in TEAM_CITIES:
        return TEAM_CITIES[low]
    if low in TEAM_NICKNAMES:
        return TEAM_NICKNAMES[low]
    # last token nickname ('la rams' -> rams; 'new york giants' -> giants)
    tokens = low.split()
    if tokens and tokens[-1] in TEAM_NICKNAMES:
        return TEAM_NICKNAMES[tokens[-1]]
    for city, code in TEAM_CITIES.items():
        if low.startswith(city + " ") or low == city:
            return code
    return None


def normalize_team(x: object) -> str | None:
    """Map any vendor team variant to the current nflverse code (``None`` for NaN/FA/unknown).

    ``STL/LAR/'LA Rams' -> LA``, ``SD -> LAC``, ``OAK -> LV``, ``JAC -> JAX``, ``WSH -> WAS``,
    ``HST -> HOU``, ``BLT -> BAL``, ``CLV -> CLE``, ``ARZ -> ARI``, lower-case input accepted.
    """
    if x is None:
        return None
    if isinstance(x, float) and pd.isna(x):
        return None
    try:
        if pd.isna(x):  # pd.NA / NaT
            return None
    except (TypeError, ValueError):
        pass
    s = str(x).strip().upper()
    if not s:
        return None
    if s in _CURRENT_SET:
        return s
    if s in TEAM_ALIASES:
        return TEAM_ALIASES[s]
    return team_from_name(s)


def normalize_team_series(s: pd.Series) -> pd.Series:
    """Vectorised :func:`normalize_team` (object dtype, ``None`` for unknown)."""
    uniques = pd.unique(s.dropna().astype(str))
    mapping = {u: normalize_team(u) for u in uniques}
    vals = [None if (v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA) else mapping.get(str(v))
            for v in s.tolist()]
    return pd.Series(vals, index=s.index, dtype=object)


def _normalize_team_cols(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = normalize_team_series(df[c])
    return df


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

FANTASY_POSITIONS = tuple(POSITIONS)


def normalize_position(pos: object) -> str | None:
    """``QB/RB/WR/TE/K/DST`` or ``None``. ``FB/HB -> RB``, ``PK -> K``, ``DEF/D/ST -> DST``."""
    if pos is None or (isinstance(pos, float) and pd.isna(pos)):
        return None
    p = str(pos).upper().strip().replace("D/ST", "DST")
    p = POSITION_ALIASES.get(p, p)
    return p if p in FANTASY_POSITIONS else None


def filter_fantasy_positions(df: pd.DataFrame, col: str = "position") -> pd.DataFrame:
    """Keep QB/RB/WR/TE/K/DST rows; ``FB`` becomes ``RB``. Returns a copy with ``col`` normalised."""
    out = df.copy()
    norm = out[col].map(normalize_position)
    out[col] = norm
    return out[norm.notna()].reset_index(drop=True)


def dst_weekly_rows(team_week: pd.DataFrame) -> pd.DataFrame:
    """Synthetic DST player rows from ``stats_team_week`` rows.

    Output has ``player_id = DST_<TEAM>``, ``player_name``/``player_display_name`` (``'<TEAM> DST'``),
    ``position = 'DST'``, ``position_group = 'DST'`` and every team-stat column, plus ``points_allowed``
    / ``yards_allowed`` (opponent's score/yards; see :func:`ff.scoring.attach_allowed`).
    """
    from ff.scoring import attach_allowed  # local import: scoring depends on config only

    tw = team_week.copy()
    tw = _normalize_team_cols(tw, ["team", "opponent_team"])
    if "points_allowed" not in tw.columns or "yards_allowed" not in tw.columns:
        tw = attach_allowed(tw)
    tw.insert(0, "player_id", tw["team"].map(lambda t: dst_player_id(t) if t else None))
    tw.insert(1, "player_name", tw["team"].map(lambda t: f"{t} DST" if t else None))
    tw.insert(2, "player_display_name", tw["player_name"])
    tw.insert(3, "position", "DST")
    tw.insert(4, "position_group", "DST")
    return tw[tw["player_id"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Season / cache helpers
# ---------------------------------------------------------------------------

def current_season(today: _dt.date | None = None) -> int:
    """NFL season in progress: the calendar year, or the previous one before March."""
    d = today or _dt.date.today()
    return d.year if d.month >= 3 else d.year - 1


def is_offline() -> bool:
    return os.environ.get("FF_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def _max_age(season: int | None) -> float | None:
    """Cache policy: mutable (current) season -> 12h; historical -> forever."""
    if season is None:
        return MUTABLE_MAX_AGE_HOURS
    return MUTABLE_MAX_AGE_HOURS if season >= current_season() else None


def _cached_file(name: str, url: str, max_age_hours: float | None) -> Path | None:
    """Return the cached path for ``name``, downloading when allowed/needed. ``None`` if unavailable."""
    path = raw_path(name)
    if is_offline():
        if path.exists() and path.stat().st_size > 0:
            return path
        log.warning("offline and %s is not cached", name)
        return None
    try:
        return download(url, path, max_age_hours=max_age_hours)
    except MissingResource:
        if path.exists() and path.stat().st_size > 0:
            return path
        log.warning("no remote file for %s", name)
        return None
    except Exception as exc:  # network trouble -> fall back to stale cache
        if path.exists() and path.stat().st_size > 0:
            log.warning("fetch of %s failed (%s); using cached copy", name, exc)
            return path
        log.warning("fetch of %s failed (%s) and nothing is cached", name, exc)
        return None


def _read_parquet_subset(path: Path, columns: Iterable[str] | None) -> pd.DataFrame:
    """Read a parquet file keeping only the requested columns that actually exist."""
    if columns is None:
        return pd.read_parquet(path)
    schema_cols = set(pq.read_schema(path).names)
    keep = [c for c in columns if c in schema_cols]
    missing = [c for c in columns if c not in schema_cols]
    if missing:
        log.debug("%s lacks columns %s", path.name, missing)
    return pd.read_parquet(path, columns=keep)


def _load_by_season(name_tpl: str, url_tpl: str, seasons: Iterable[int], *, columns: Iterable[str] | None = None,
                    min_season: int | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    cols = list(columns) if columns is not None else None
    for season in sorted({int(s) for s in seasons}):
        if min_season is not None and season < min_season:
            log.warning("%s: season %d predates the feed (>= %d); skipped", name_tpl, season, min_season)
            continue
        path = _cached_file(name_tpl.format(season=season), url_tpl.format(season=season), _max_age(season))
        if path is None:
            continue
        df = _read_parquet_subset(path, cols)
        if "season" not in df.columns:
            df["season"] = season
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _seasons(seasons: Iterable[int] | int | None, default_start: int) -> list[int]:
    if seasons is None:
        return list(range(default_start, current_season() + 1))
    if isinstance(seasons, int):
        return [seasons]
    return [int(s) for s in seasons]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_weekly_stats(seasons: Iterable[int] | int | None = None, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """``stats_player_week`` rows (1999+): one row per (player_id, season, week, team).

    Columns are nflverse's (``player_id, player_name, player_display_name, position, position_group,
    season, week, season_type (REG/POST), game_id, team, opponent_team, completions ... fantasy_points_ppr``).
    ``team``/``opponent_team`` are normalised to current codes. ``position`` is left raw (use
    :func:`filter_fantasy_positions`).
    """
    cols = None if columns is None else list(dict.fromkeys(list(columns) + ["season", "week", "player_id"]))
    df = _load_by_season("stats_player_week_{season}.parquet", f"{NFLVERSE_BASE}/stats_player/stats_player_week_{{season}}.parquet",
                         _seasons(seasons, 1999), columns=cols, min_season=1999)
    if df.empty:
        return df
    df = _normalize_team_cols(df, ["team", "opponent_team"])
    return df


def load_team_stats(seasons: Iterable[int] | int | None = None, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """``stats_team_week`` rows (1999+): one row per (team, season, week). Team codes normalised."""
    cols = None if columns is None else list(dict.fromkeys(list(columns) + ["season", "week", "team"]))
    df = _load_by_season("stats_team_week_{season}.parquet", f"{NFLVERSE_BASE}/stats_team/stats_team_week_{{season}}.parquet",
                         _seasons(seasons, 1999), columns=cols, min_season=1999)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team", "opponent_team"])


#: Curated play-by-play columns (intersected with each file's schema, so missing ones never crash).
DEFAULT_PBP_COLUMNS: list[str] = [
    # ids / context
    "play_id", "game_id", "old_game_id", "season", "week", "season_type", "game_date",
    "home_team", "away_team", "posteam", "posteam_type", "defteam",
    "play_type", "play_type_nfl", "desc", "special_teams_play",
    # situation
    "qtr", "down", "ydstogo", "yardline_100", "goal_to_go", "side_of_field", "drive", "series",
    "time", "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining", "game_half",
    "posteam_score", "defteam_score", "score_differential", "total_home_score", "total_away_score",
    "home_score", "away_score", "result", "total", "spread_line", "total_line",
    # play flags
    "pass", "rush", "pass_attempt", "rush_attempt", "complete_pass", "incomplete_pass",
    "qb_dropback", "qb_scramble", "qb_kneel", "qb_spike", "sack", "interception", "fumble", "fumble_lost",
    "touchdown", "pass_touchdown", "rush_touchdown", "return_touchdown",
    "two_point_attempt", "two_point_conv_result", "extra_point_attempt", "extra_point_result",
    "field_goal_attempt", "field_goal_result", "kick_distance", "punt_attempt", "kickoff_attempt",
    "penalty", "penalty_team", "penalty_yards", "aborted_play", "play_deleted",
    "shotgun", "no_huddle", "first_down", "first_down_rush", "first_down_pass",
    "third_down_converted", "third_down_failed", "fourth_down_converted", "fourth_down_failed",
    "success",
    # yardage / passing detail
    "yards_gained", "air_yards", "yards_after_catch", "pass_length", "pass_location", "run_location", "run_gap",
    "passing_yards", "receiving_yards", "rushing_yards",
    # models
    "ep", "epa", "qb_epa", "air_epa", "yac_epa", "wp", "wpa", "vegas_wp", "vegas_home_wp", "cp", "cpoe",
    "xpass", "pass_oe", "xyac_epa", "xyac_mean_yardage", "xyac_success", "xyac_fd",
    # players
    "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
    "rusher_player_id", "rusher_player_name", "fantasy_player_id", "fantasy_player_name",
    "passer_id", "rusher_id", "receiver_id", "fantasy_id",
    "kicker_player_id", "kicker_player_name", "td_player_id", "td_team",
    "interception_player_id", "sack_player_id", "fumbled_1_player_id", "fumble_recovery_1_team",
    # environment
    "roof", "surface", "temp", "wind", "stadium", "location", "div_game",
    # drive
    "fixed_drive", "fixed_drive_result", "drive_play_count", "drive_inside20", "drive_ended_with_score",
]


def load_pbp(seasons: Iterable[int] | int | None = None, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Column-pruned play-by-play (1999+; cached files cover 2016+ by default).

    ``columns`` defaults to :data:`DEFAULT_PBP_COLUMNS`; the request is intersected with the
    file's real schema. Red-zone plays are ``yardline_100 <= 20`` (goal line ``<= 5``).
    Team columns (``posteam, defteam, home_team, away_team, penalty_team, td_team``) are normalised.
    """
    cols = list(DEFAULT_PBP_COLUMNS if columns is None else columns)
    for must in ("season", "week", "game_id", "play_id"):
        if must not in cols:
            cols.append(must)
    df = _load_by_season("play_by_play_{season}.parquet", f"{NFLVERSE_BASE}/pbp/play_by_play_{{season}}.parquet",
                         _seasons(seasons, 2016), columns=cols, min_season=1999)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["posteam", "defteam", "home_team", "away_team", "penalty_team", "td_team",
                                     "fumble_recovery_1_team"])


def load_snap_counts(seasons: Iterable[int] | int | None = None) -> pd.DataFrame:
    """PFR snap counts (2012+): ``game_id, pfr_game_id, season, game_type, week, player, pfr_player_id,
    position, team, opponent, offense_snaps, offense_pct, defense_snaps, defense_pct, st_snaps, st_pct``."""
    df = _load_by_season("snap_counts_{season}.parquet", f"{NFLVERSE_BASE}/snap_counts/snap_counts_{{season}}.parquet",
                         _seasons(seasons, 2012), min_season=2012)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team", "opponent"])


def load_injuries(seasons: Iterable[int] | int | None = None) -> pd.DataFrame:
    """Official injury reports (2009+): ``season, season_type, game_type, team, week, gsis_id, position,
    full_name, first_name, last_name, report_primary_injury, report_secondary_injury, report_status
    (Out/Doubtful/Questionable/NaN), practice_primary_injury, practice_secondary_injury, practice_status``."""
    df = _load_by_season("injuries_{season}.parquet", f"{NFLVERSE_BASE}/injuries/injuries_{{season}}.parquet",
                         _seasons(seasons, 2009), min_season=2009)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team"])


DEPTH_CHART_COLS = ["season", "team", "gsis_id", "player_name", "position", "player_position", "depth_position",
                    "slot", "depth_rank", "formation", "as_of", "week", "game_type", "source_format"]

_DEPTH_SLOT_TO_POS = {"QB": "QB", "RB": "RB", "HB": "RB", "FB": "FB", "WR": "WR", "TE": "TE", "K": "K", "PK": "K",
                      "P": "P", "H": "H", "KR": "KR", "PR": "PR", "LS": "LS"}


def _depth_position_from_slot(slot: object, player_pos: object) -> str | None:
    s = None if slot is None or (isinstance(slot, float) and pd.isna(slot)) else str(slot).strip().upper()
    if s in _DEPTH_SLOT_TO_POS:
        return _DEPTH_SLOT_TO_POS[s]
    p = None if player_pos is None or (isinstance(player_pos, float) and pd.isna(player_pos)) else str(player_pos).strip().upper()
    if p in _DEPTH_SLOT_TO_POS:
        return _DEPTH_SLOT_TO_POS[p]
    return s or p


def _week_start_dates(schedules: pd.DataFrame | None = None) -> pd.Series:
    """(season, week) -> first gameday of that week (Timestamp)."""
    g = schedules if schedules is not None else load_schedules()
    if g.empty:
        return pd.Series(dtype="datetime64[ns]")
    gd = pd.to_datetime(g["gameday"], errors="coerce")
    return gd.groupby([g["season"].astype(int), g["week"].astype(int)]).min()


def load_depth_charts(seasons: Iterable[int] | int | None = None, schedules: pd.DataFrame | None = None) -> pd.DataFrame:
    """Depth charts normalised across the old (2001-2024) and new (2025+) nflverse formats.

    Columns: ``season, team, gsis_id, player_name, position, player_position, depth_position, slot,
    depth_rank, formation, as_of, week, game_type, source_format``.

    * ``position`` is the *slot* position normalised to QB/RB/WR/TE/K (``HB -> RB``); fullback slots are
      kept as ``FB`` and specialists as ``P/H/KR/PR/LS``; other slots (OL/defense) keep their raw label.
    * ``player_position`` is the roster position of the player (old format) / same as slot (new format).
    * ``depth_rank`` is 1 for starters (``depth_team`` old / ``pos_rank`` new); ``slot`` distinguishes
      multiple starters of one position (new format ``pos_slot``; NaN in the old format).
    * ``as_of`` is a UTC timestamp: the snapshot time (``dt``) for the new format, or the first gameday of
      the (season, week) minus one day for the old weekly format, so that ``as_of < gameday`` always
      selects the chart published for that week without leaking the game itself.
    * ``week`` is NaN for new-format snapshots (assign by comparing ``as_of`` with the schedule).
    """
    frames: list[pd.DataFrame] = []
    wk_start: pd.Series | None = None
    for season in sorted({int(s) for s in _seasons(seasons, 2001)}):
        if season < 2001:
            log.warning("depth charts start in 2001; %d skipped", season)
            continue
        path = _cached_file(f"depth_charts_{season}.parquet", f"{NFLVERSE_BASE}/depth_charts/depth_charts_{season}.parquet",
                            _max_age(season))
        if path is None:
            continue
        raw = pd.read_parquet(path)
        if "dt" in raw.columns:  # new format
            out = pd.DataFrame({
                "season": season,
                "team": normalize_team_series(raw["team"]),
                "gsis_id": raw["gsis_id"].astype(object).where(raw["gsis_id"].notna(), None),
                "player_name": raw["player_name"].astype(object),
                "position": [_depth_position_from_slot(a, a) for a in raw["pos_abb"].astype(object)],
                "player_position": raw["pos_abb"].astype(object),
                "depth_position": raw["pos_abb"].astype(object),
                "slot": pd.to_numeric(raw["pos_slot"], errors="coerce"),
                "depth_rank": pd.to_numeric(raw["pos_rank"], errors="coerce"),
                "formation": raw["pos_grp"].astype(object),
                "as_of": pd.to_datetime(raw["dt"], utc=True, errors="coerce"),
                "week": pd.Series([pd.NA] * len(raw), dtype="Int64"),
                "game_type": pd.Series([None] * len(raw), dtype=object),
                "source_format": "new",
            })
        else:  # old format
            if wk_start is None:
                wk_start = _week_start_dates(schedules)
            week = pd.to_numeric(raw["week"], errors="coerce")
            keys = list(zip([season] * len(raw), week.fillna(1).astype(int)))
            starts = pd.Series([wk_start.get(k, pd.NaT) for k in keys], index=raw.index)
            as_of = pd.to_datetime(starts, errors="coerce") - pd.Timedelta(days=1)
            as_of = as_of.dt.tz_localize("UTC") if as_of.dt.tz is None else as_of
            out = pd.DataFrame({
                "season": season,
                "team": normalize_team_series(raw["club_code"]),
                "gsis_id": raw["gsis_id"].astype(object).where(raw["gsis_id"].notna(), None),
                "player_name": raw["full_name"].astype(object),
                "position": [_depth_position_from_slot(s, p) for s, p in zip(raw["depth_position"].astype(object), raw["position"].astype(object))],
                "player_position": raw["position"].astype(object),
                "depth_position": raw["depth_position"].astype(object).map(lambda v: v.strip() if isinstance(v, str) else v),
                "slot": pd.Series([pd.NA] * len(raw), dtype="Float64").astype(float),
                "depth_rank": pd.to_numeric(raw["depth_team"], errors="coerce"),
                "formation": raw["formation"].astype(object),
                "as_of": as_of,
                "week": week.astype("Int64"),
                "game_type": raw["game_type"].astype(object),
                "source_format": "old",
            })
        frames.append(out[DEPTH_CHART_COLS])
    if not frames:
        return pd.DataFrame(columns=DEPTH_CHART_COLS)
    return pd.concat(frames, ignore_index=True)


def load_weekly_rosters(seasons: Iterable[int] | int | None = None, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Weekly rosters (2002+): ``season, team, position, depth_chart_position, jersey_number, status,
    full_name, first_name, last_name, birth_date, height, weight, college, gsis_id, espn_id, sportradar_id,
    yahoo_id, rotowire_id, pff_id, pfr_id, fantasy_data_id, sleeper_id, years_exp, headshot_url, ngs_position,
    week, game_type, status_description_abbr, football_name, esb_id, gsis_it_id, smart_id, entry_year,
    rookie_year, draft_club, draft_number``. Ids are strings."""
    cols = None if columns is None else list(dict.fromkeys(list(columns) + ["season", "week", "gsis_id"]))
    df = _load_by_season("roster_weekly_{season}.parquet", f"{NFLVERSE_BASE}/weekly_rosters/roster_weekly_{{season}}.parquet",
                         _seasons(seasons, 2002), columns=cols, min_season=2002)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team"])


def load_rosters(seasons: Iterable[int] | int | None = None) -> pd.DataFrame:
    """Season rosters (``roster_{season}.parquet``; same columns as :func:`load_weekly_rosters`)."""
    df = _load_by_season("roster_{season}.parquet", f"{NFLVERSE_BASE}/rosters/roster_{{season}}.parquet",
                         _seasons(seasons, current_season()), min_season=1999)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team"])


SCHEDULE_COLS_ADDED = ["home_implied", "away_implied", "home_favored", "favorite", "kickoff"]


def load_schedules(refresh: bool = False) -> pd.DataFrame:
    """nflverse ``games.csv`` (1999+; refreshed every 12h) with Vegas lines and implied totals.

    Columns: nflverse's (``game_id, season, game_type, week, gameday, weekday, gametime, away_team, away_score,
    home_team, home_score, location, result, total, overtime, ..., away_rest, home_rest, away_moneyline,
    home_moneyline, spread_line, away_spread_odds, home_spread_odds, total_line, under_odds, over_odds, div_game,
    roof, surface, temp, wind, away_qb_id, home_qb_id, away_qb_name, home_qb_name, away_coach, home_coach,
    referee, stadium_id, stadium``) plus ``home_implied = total_line/2 + spread_line/2``,
    ``away_implied = total_line/2 - spread_line/2``, ``home_favored`` (bool), ``favorite`` (team code) and
    ``kickoff`` (naive local ``gameday + gametime`` timestamp).

    Sign convention (verified on 2020-2025 results): ``spread_line > 0`` means the *home* team is
    favoured by that many points; ``result = home_score - away_score`` correlates +0.45 with it.
    """
    path = raw_path("games.csv")
    if refresh and not is_offline():
        try:
            download(SCHEDULES_URL, path, force=True)
        except Exception as exc:
            log.warning("schedule refresh failed: %s", exc)
    p = _cached_file("games.csv", SCHEDULES_URL, MUTABLE_MAX_AGE_HOURS)
    if p is None:
        return pd.DataFrame()
    g = pd.read_csv(p, low_memory=False)
    g = _normalize_team_cols(g, ["home_team", "away_team"])
    tl = pd.to_numeric(g["total_line"], errors="coerce")
    sl = pd.to_numeric(g["spread_line"], errors="coerce")
    g["home_implied"] = tl / 2 + sl / 2
    g["away_implied"] = tl / 2 - sl / 2
    g["home_favored"] = sl > 0
    g["favorite"] = g["home_team"].where(sl > 0, g["away_team"]).where(sl.notna() & (sl != 0), None)
    g["kickoff"] = pd.to_datetime(g["gameday"].astype(str) + " " + g["gametime"].fillna("13:00").astype(str), errors="coerce")
    return g


def load_players() -> pd.DataFrame:
    """nflverse ``players.parquet`` (refreshed daily): ``gsis_id, display_name, first_name, last_name,
    football_name, suffix, esb_id, nfl_id, pfr_id, pff_id, otc_id, espn_id, smart_id, birth_date,
    position_group, position, height, weight, college_name, rookie_season, last_season, latest_team, status,
    years_of_experience, draft_year, draft_round, draft_pick, draft_team`` ... ``latest_team`` normalised."""
    p = _cached_file("players.parquet", f"{NFLVERSE_BASE}/players/players.parquet", 24.0)
    if p is None:
        return pd.DataFrame()
    df = pd.read_parquet(p)
    return _normalize_team_cols(df, ["latest_team", "draft_team"])


def load_ftn(seasons: Iterable[int] | int | None = None) -> pd.DataFrame:
    """FTN charting (2022+), one row per play: ``ftn_game_id, nflverse_game_id, season, week, ftn_play_id,
    nflverse_play_id, starting_hash, qb_location, n_offense_backfield, n_defense_box, is_no_huddle, is_motion,
    is_play_action, is_screen_pass, is_rpo, is_trick_play, is_qb_out_of_pocket, is_interception_worthy,
    is_throw_away, read_thrown, is_catchable_ball, is_contested_ball, is_created_reception, is_drop,
    is_qb_sneak, n_blitzers, n_pass_rushers, is_qb_fault_sack``. Join to pbp on
    ``(nflverse_game_id == game_id, nflverse_play_id == play_id)``."""
    return _load_by_season("ftn_charting_{season}.parquet", f"{NFLVERSE_BASE}/ftn_charting/ftn_charting_{{season}}.parquet",
                           _seasons(seasons, 2022), min_season=2022)


def load_ngs(kind: str = "receiving") -> pd.DataFrame:
    """Next Gen Stats (2016+), ``kind`` in {'receiving','rushing','passing'}; ``week == 0`` rows are season
    aggregates. Columns include ``season, season_type, week, player_display_name, player_position, team_abbr,
    player_gsis_id`` plus kind-specific metrics (receiving: ``avg_cushion, avg_separation,
    avg_intended_air_yards, percent_share_of_intended_air_yards, catch_percentage, avg_yac,
    avg_expected_yac, avg_yac_above_expectation``; rushing: ``efficiency, percent_attempts_gte_eight_defenders,
    avg_time_to_los, expected_rush_yards, rush_yards_over_expected, rush_pct_over_expected``; passing:
    ``avg_time_to_throw, avg_completed_air_yards, avg_intended_air_yards, aggressiveness,
    completion_percentage_above_expectation``). ``team_abbr`` normalised (LAR -> LA)."""
    if kind not in {"receiving", "rushing", "passing"}:
        raise ValueError("kind must be receiving|rushing|passing")
    p = _cached_file(f"ngs_{kind}.parquet", f"{NFLVERSE_BASE}/nextgen_stats/ngs_{kind}.parquet", MUTABLE_MAX_AGE_HOURS)
    if p is None:
        return pd.DataFrame()
    df = pd.read_parquet(p)
    return _normalize_team_cols(df, ["team_abbr"])


def load_pfr_advstats(kind: str = "rec", seasons: Iterable[int] | int | None = None) -> pd.DataFrame:
    """PFR advanced weekly stats (2018+), ``kind`` in {'pass','rec','rush','def'}. Common columns:
    ``game_id, pfr_game_id, season, week, game_type, team, opponent, pfr_player_name, pfr_player_id`` plus
    kind-specific metrics (pass: ``passing_drops, passing_bad_throws, times_pressured, times_blitzed ...``;
    rec: ``receiving_broken_tackles, receiving_drop, receiving_int, receiving_rat``; rush:
    ``rushing_yards_before_contact, rushing_yards_after_contact, rushing_broken_tackles``; def: coverage
    and pressure stats). Join to players via ``pfr_player_id == pfr_id``."""
    if kind not in {"pass", "rec", "rush", "def"}:
        raise ValueError("kind must be pass|rec|rush|def")
    df = _load_by_season(f"advstats_week_{kind}_{{season}}.parquet",
                         f"{NFLVERSE_BASE}/pfr_advstats/advstats_week_{kind}_{{season}}.parquet",
                         _seasons(seasons, 2018), min_season=2018)
    if df.empty:
        return df
    return _normalize_team_cols(df, ["team", "opponent"])


def load_draft_picks() -> pd.DataFrame:
    """NFL draft picks 1980+: ``season, round, pick, team, gsis_id, pfr_player_id, cfb_player_id,
    pfr_player_name, position, category, side, college, age, ...``; ``team`` normalised (GNB -> GB ...)."""
    p = _cached_file("draft_picks.parquet", f"{NFLVERSE_BASE}/draft_picks/draft_picks.parquet", 24.0 * 7)
    if p is None:
        return pd.DataFrame()
    return _normalize_team_cols(pd.read_parquet(p), ["team"])


def load_combine() -> pd.DataFrame:
    """Combine results 2000+: ``season, draft_year, draft_team, draft_round, draft_ovr, pfr_id, cfb_id,
    player_name, pos, school, ht, wt, forty, bench, vertical, broad_jump, cone, shuttle``."""
    p = _cached_file("combine.parquet", f"{NFLVERSE_BASE}/combine/combine.parquet", 24.0 * 7)
    if p is None:
        return pd.DataFrame()
    return _normalize_team_cols(pd.read_parquet(p), ["draft_team"])


def load_qbr_weekly() -> pd.DataFrame:
    """ESPN weekly QBR (2006+): ``season, season_type, game_id, game_week, team_abb, player_id (ESPN id),
    name_display, qbr_total, pts_added, qb_plays, epa_total, ...``; ``team_abb``/``opp_abb`` normalised."""
    p = _cached_file("qbr_week_level.parquet", f"{NFLVERSE_BASE}/espn_data/qbr_week_level.parquet", MUTABLE_MAX_AGE_HOURS)
    if p is None:
        return pd.DataFrame()
    return _normalize_team_cols(pd.read_parquet(p), ["team_abb", "opp_abb"])


def raw_dir() -> Path:
    """Directory holding the cached raw feeds (``ff.paths.RAW_DIR``)."""
    return RAW_DIR
