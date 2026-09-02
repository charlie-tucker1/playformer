"""Waiver wire: free-agent ranking, add/drop recommendations, FAAB bids and streaming.

Pure functions of ProjectionTables (``ff.schemas.PROJ_COLS``), a
:class:`ff.config.LeagueConfig` and a :class:`ff.platforms.base.LeagueSnapshot`.
No data files, no network.

Value model
-----------
* ``proj_ros`` is a ProjectionTable of *rest-of-season* rows (``week == 0``;
  ``mean`` = expected remaining points, ``fppg`` = points per game played,
  ``games`` = expected games left).  :func:`ros_from_weekly` builds one from
  weekly tables when the season model is not available.
* League-wide replacement levels come from :mod:`ff.engine.values`
  (``replacement_levels``); a private fallback (starters × teams + flex
  allocation + a bench factor) is used when that module cannot be imported.
  ``vorp = ros_mean - replacement[position]``.
* A roster is valued in VORP units (:meth:`ValueContext.roster_value`):
  ``Σ starter VORP`` of the best lineup (exact assignment, see
  ``ff.engine.lineup.assign_slots``) plus ``bench_weight × Σ positive bench
  VORP`` (capped at the bench size).  Empty starting slots are worth a
  replacement-level player (0 VORP), so a freed roster spot is correctly worth
  the best free agent's VORP.
* "What does adding player X do to *my* lineup?" is computed exactly: the gain
  from adding one player to a maximum-weight assignment is ``max(0, v - c_pos)``
  where ``c_pos`` (the value displaced from the lineup) does not depend on
  ``v``; :func:`displaced_values` measures it with one high-value probe per
  position.  ``my_replacement`` in :func:`rank_free_agents` is that ``c_pos``.

Scores (:func:`rank_free_agents`)
---------------------------------
``score = max(value_over_mine, bench_weight × vorp⁺) + week_weight × week_gain``
scaled by ``(1 + need_weight × need_score) × (1 + heat_weight × market_heat)``.
All weights live in :class:`WaiverSettings`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.engine.lineup import assign_slots, eligibility_matrix
from ff.platforms.base import LeagueSnapshot
from ff.schemas import POSITIONS, normalize_position
from ff.utils import get_logger

try:  # ff.engine.values is written by another track; fall back when absent
    from ff.engine.values import ValueSettings as _ValueSettings
    from ff.engine.values import jenks_tiers as _jenks_tiers
    from ff.engine.values import replacement_levels as _replacement_levels
    _HAVE_VALUES = True
except Exception:  # pragma: no cover - exercised only when values.py is missing
    _HAVE_VALUES = False
    _ValueSettings = None  # type: ignore[assignment]
    _jenks_tiers = None  # type: ignore[assignment]
    _replacement_levels = None  # type: ignore[assignment]

log = get_logger(__name__)

UNPLAYABLE_SLOTS = ("IR", "TAXI")
PROBE_VALUE = 1e4          # value of the probe player used to measure displaced lineup value
_BENCH_SHARE_1QB = {"QB": 0.10, "RB": 0.40, "WR": 0.38, "TE": 0.10, "K": 0.01, "DST": 0.01}
_BENCH_SHARE_SF = {"QB": 0.25, "RB": 0.33, "WR": 0.30, "TE": 0.10, "K": 0.01, "DST": 0.01}

FA_COLS = ["player_id", "name", "position", "team", "week_mean", "week_p_play", "ros_mean", "ros_fppg",
           "my_replacement", "value_over_mine", "week_gain", "need_score", "trending_adds", "market_heat",
           "score", "tier", "vorp", "pos_rank", "starts_for_me"]
MOVE_COLS = ["add_id", "add_name", "add_pos", "drop_id", "drop_name", "drop_pos", "delta_ros_value",
             "delta_week_points", "delta_title_odds", "faab_bid", "priority", "rationale",
             "faab_low", "faab_high", "market_heat", "delta_playoff_odds", "sequence"]


@dataclass
class WaiverSettings:
    """Weights and knobs for the waiver engine (documented in the module docstring)."""

    bench_weight: float = 0.35       # value of a non-starter = bench_weight × positive VORP
    week_weight: float = 2.0         # this week's lineup gain counts this many ROS points per point
    need_weight: float = 0.25        # score × (1 + need_weight × need_score)
    heat_weight: float = 0.15        # score × (1 + heat_weight × market_heat)
    min_switch_gain: float = 1.0     # streaming: switch players only for at least this many points
    top_tiers: int = 40              # rows tiered with Jenks breaks (rest get tier max+1)
    max_tiers: int = 6
    starter_ref_ppg: float = 3.5     # weekly VORP of a typical starter in standard scoring...
    starter_ref_per_rec: float = 0.8 # ...plus this much per point of reception scoring


DEFAULT_SETTINGS = WaiverSettings()


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------

def _week_rows(table: pd.DataFrame, week: int | None) -> pd.DataFrame:
    """Rows of one week (the table may hold several weeks); duplicates keep the first."""
    df = table
    if week is not None and "week" in df.columns and df["week"].nunique() > 1:
        sel = df[df["week"].astype(int) == int(week)]
        if len(sel):
            df = sel
    df = df.copy()
    df["player_id"] = df["player_id"].astype(str)
    return df.drop_duplicates("player_id", keep="first").reset_index(drop=True)


def _index_projections(proj: Mapping[int, pd.DataFrame] | pd.DataFrame | None) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    if proj is None:
        return out
    if isinstance(proj, pd.DataFrame):
        if "week" not in proj.columns:
            raise ValueError("a single projection table needs a 'week' column")
        for w, g in proj.groupby(proj["week"].astype(int)):
            out[int(w)] = g
        return out
    for w, df in proj.items():
        if df is not None and len(df):
            out[int(w)] = df
    return out


def ros_rows(proj_ros: pd.DataFrame, start_week: int | None = None) -> pd.DataFrame:
    """Rest-of-season rows: ``week == 0`` rows if present, else weekly rows aggregated from ``start_week``."""
    df = proj_ros
    if "week" in df.columns:
        wk = pd.to_numeric(df["week"], errors="coerce").fillna(0).astype(int)
        if (wk == 0).any():
            df = df[wk == 0]
        elif wk.nunique() > 1:
            return ros_from_weekly(df, start_week=start_week or int(wk.min()))
    df = df.copy()
    df["player_id"] = df["player_id"].astype(str)
    return df.drop_duplicates("player_id", keep="first").reset_index(drop=True)


def ros_from_weekly(projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame, start_week: int = 1,
                    end_week: int | None = None) -> pd.DataFrame:
    """Aggregate weekly ProjectionTables into rest-of-season rows (``week == 0``).

    ``mean`` = Σ weekly means, ``games`` = Σ ``p_play``, ``fppg`` = mean / games,
    ``sd`` = sqrt(Σ sd²) (weeks treated as independent), ``p_play`` = games / weeks.
    Quantiles are a normal approximation around the total. ``source='ros_from_weekly'``.
    """
    tables = _index_projections(projections_by_week)
    weeks = sorted(w for w in tables if w >= int(start_week) and (end_week is None or w <= int(end_week)))
    if not weeks:
        raise ValueError("no weekly tables at or after start_week")
    frames = []
    for w in weeks:
        t = _week_rows(tables[w], w)
        frames.append(t)
    allw = pd.concat(frames, ignore_index=True)
    for c in ("p_play", "mean", "sd", "mean_if_play"):
        if c not in allw.columns:
            allw[c] = np.nan
        allw[c] = pd.to_numeric(allw[c], errors="coerce")
    allw["p_play"] = allw["p_play"].fillna(1.0)
    allw["mean"] = allw["mean"].fillna(0.0)
    allw["sd"] = allw["sd"].fillna(0.45 * allw["mean"].abs() + 1.0)
    allw["_var"] = allw["sd"] ** 2
    g = allw.groupby("player_id", sort=False)
    first = g[[c for c in ("name", "position", "team", "season") if c in allw.columns]].first()
    agg = pd.DataFrame({
        "mean": g["mean"].sum(),
        "games": g["p_play"].sum(),
        "_var": g["_var"].sum(),
    })
    out = first.join(agg).reset_index()
    out["week"] = 0
    out["opponent"] = None
    if "season" not in out.columns:
        out["season"] = 0
    n_weeks = float(len(weeks))
    out["p_play"] = (out["games"] / n_weeks).clip(0.0, 1.0)
    out["fppg"] = np.where(out["games"] > 1e-9, out["mean"] / out["games"].clip(lower=1e-9), 0.0)
    out["mean_if_play"] = out["mean"]
    out["sd"] = np.sqrt(out["_var"])
    z = {"q10": -1.2816, "q25": -0.6745, "q50": 0.0, "q75": 0.6745, "q90": 1.2816}
    for q, zz in z.items():
        out[q] = out["mean"] + zz * out["sd"]
    out["source"] = "ros_from_weekly"
    cols = ["player_id", "season", "week", "name", "position", "team", "opponent", "p_play", "mean", "mean_if_play",
            "sd", "q10", "q25", "q50", "q75", "q90", "games", "fppg", "source"]
    for c in cols:
        if c not in out.columns:
            out[c] = None
    return out[cols].reset_index(drop=True)


def weeks_left(snapshot: LeagueSnapshot, cfg: LeagueConfig | None = None) -> int:
    """Fantasy weeks remaining including the current one (through the championship week)."""
    cfg = cfg or snapshot.config
    last = int(max(cfg.playoffs.end_week, cfg.regular_season_weeks))
    last = int(min(last, cfg.max_week)) if cfg.max_week else last
    return int(max(1, last - int(snapshot.week) + 1))


def starter_reference_value(cfg: LeagueConfig, weeks: int, settings: WaiverSettings | None = None) -> float:
    """ROS points of VORP a typical weekly starter (RB2/WR2-level) is worth over ``weeks`` weeks."""
    s = settings or DEFAULT_SETTINGS
    ppg = s.starter_ref_ppg + s.starter_ref_per_rec * max(cfg.points("rec"), 0.0)
    return float(ppg * max(int(weeks), 1))


def active_roster(snapshot: LeagueSnapshot, team_id: str | None = None) -> tuple[list[str], list[str]]:
    """``(active_ids, ir_ids)`` of a team: IR/TAXI-slotted players do not occupy active spots."""
    tid = str(snapshot.my_team_id if team_id is None else team_id)
    r = snapshot.rosters
    r = r[r["team_id"].astype(str) == tid]
    slot = r["slot"].astype(object) if "slot" in r.columns else pd.Series(["BN"] * len(r), index=r.index)
    ir = slot.isin(UNPLAYABLE_SLOTS)
    return [str(p) for p in r.loc[~ir, "player_id"]], [str(p) for p in r.loc[ir, "player_id"]]


def free_agent_ids(snapshot: LeagueSnapshot, *tables: pd.DataFrame | None) -> list[str]:
    """Free-agent universe: ``snapshot.free_agents`` when non-empty, else every projected player
    rostered nowhere. Rostered players are always excluded."""
    rostered = snapshot.rostered_ids()
    fa = snapshot.free_agents
    ids: list[str] = []
    if fa is not None and len(fa) and "player_id" in fa.columns:
        ids = [str(p) for p in fa["player_id"].dropna()]
    else:
        seen: set[str] = set()
        for t in tables:
            if t is None or "player_id" not in t.columns:
                continue
            for p in t["player_id"].astype(str):
                if p not in seen:
                    seen.add(p)
                    ids.append(p)
    return [p for p in dict.fromkeys(ids) if p not in rostered]


# ---------------------------------------------------------------------------
# Replacement levels (values.py with a private fallback)
# ---------------------------------------------------------------------------

def _fallback_replacement_levels(proj: pd.DataFrame, cfg: LeagueConfig, value_col: str = "mean",
                                 bench_weight: float = 0.5) -> dict[str, float]:
    """Starters × teams + greedy flex allocation + a bench factor (used when ff.engine.values is absent)."""
    roster = cfg.roster
    teams = int(cfg.teams)
    vals: dict[str, np.ndarray] = {}
    for p in POSITIONS:
        v = pd.to_numeric(proj.loc[proj["position"] == p, value_col], errors="coerce").dropna().to_numpy(dtype=float)
        vals[p] = np.sort(v)[::-1]
    demand = {p: roster.dedicated_starters().get(p, 0) * teams for p in POSITIONS}
    ptr = dict(demand)
    for slot, n in roster.flex_slots().items():
        elig = [p for p in roster.eligible_positions(slot) if p in vals]
        for _ in range(n * teams):
            best, best_v = None, -np.inf
            for p in elig:
                i = ptr[p]
                v = vals[p][i] if i < len(vals[p]) else -np.inf
                if v > best_v:
                    best, best_v = p, v
            if best is None:
                break
            ptr[best] += 1
            demand[best] += 1
    bench_total = roster.bench_size() * teams * bench_weight
    share = _BENCH_SHARE_SF if cfg.is_superflex() else _BENCH_SHARE_1QB
    out: dict[str, float] = {}
    for p in POSITIONS:
        rank = int(round(demand[p] + bench_total * share.get(p, 0.0))) + 1
        v = vals[p]
        out[p] = float(v[min(rank, len(v)) - 1]) if len(v) else 0.0
    return out


def replacement_levels(proj_ros: pd.DataFrame, cfg: LeagueConfig, value_col: str = "mean") -> dict[str, float]:
    """Replacement-level ROS value per position (``ff.engine.values`` when available)."""
    if _HAVE_VALUES:
        return {p: float(v) for p, v in _replacement_levels(proj_ros, cfg, _ValueSettings(value_col=value_col)).items()}
    return _fallback_replacement_levels(proj_ros, cfg, value_col)


def _tiers(scores: np.ndarray, top: int, max_tiers: int) -> np.ndarray:
    n = len(scores)
    tiers = np.ones(n, dtype=int)
    if n == 0:
        return tiers
    head = min(top, n)
    if _HAVE_VALUES:
        labels = _jenks_tiers(np.asarray(scores[:head], dtype=float), max_tiers=max_tiers)
    else:  # equal-width fallback
        s = np.asarray(scores[:head], dtype=float)
        rng_ = max(float(s.max() - s.min()), 1e-9)
        labels = 1 + np.floor((s.max() - s) / rng_ * (max_tiers - 1e-9)).astype(int)
    tiers[:head] = labels
    if n > head:
        tiers[head:] = int(labels.max()) + 1 if len(labels) else 1
    return tiers


# ---------------------------------------------------------------------------
# Value context: ROS values, VORP, lineups, roster value
# ---------------------------------------------------------------------------

@dataclass
class ValueContext:
    """ROS player values + league replacement levels + exact lineup/roster valuation.

    Build with :meth:`ValueContext.build`. Player ids absent from the ROS table
    have value 0 and, when their position is unknown, cannot start
    (``has_projection`` False).
    """

    cfg: LeagueConfig
    values: dict[str, float]
    vorp: dict[str, float]
    positions: dict[str, str]
    names: dict[str, str]
    teams: dict[str, str]
    fppg: dict[str, float]
    replacement: dict[str, float]
    weeks: int
    slots: list[str] = field(default_factory=list)
    top_avg: dict[str, float] = field(default_factory=dict)
    value_col: str = "mean"

    @classmethod
    def build(cls, proj_ros: pd.DataFrame, cfg: LeagueConfig, weeks: int = 17, value_col: str = "mean",
              position_sources: Iterable[pd.DataFrame | None] = (), replacement: Mapping[str, float] | None = None,
              start_week: int | None = None) -> "ValueContext":
        tbl = ros_rows(proj_ros, start_week=start_week)
        tbl = tbl.copy()
        tbl["position"] = [normalize_position(p) or str(p).upper() for p in tbl["position"]]
        tbl = tbl[tbl["position"].isin(POSITIONS)].copy()
        tbl[value_col] = pd.to_numeric(tbl[value_col], errors="coerce").fillna(0.0)
        repl = {p: float(v) for p, v in (replacement or replacement_levels(tbl, cfg, value_col)).items()}
        for p in POSITIONS:
            repl.setdefault(p, 0.0)
        ids = tbl["player_id"].tolist()
        values = dict(zip(ids, tbl[value_col].astype(float)))
        positions = dict(zip(ids, tbl["position"]))
        names = dict(zip(ids, tbl["name"].astype(object))) if "name" in tbl.columns else {}
        teams = dict(zip(ids, tbl["team"].astype(object))) if "team" in tbl.columns else {}
        games = pd.to_numeric(tbl["games"], errors="coerce") if "games" in tbl.columns else pd.Series(np.nan, index=tbl.index)
        fp = pd.to_numeric(tbl["fppg"], errors="coerce") if "fppg" in tbl.columns else pd.Series(np.nan, index=tbl.index)
        fp = fp.fillna(tbl[value_col] / games.clip(lower=1e-9)).where(games.notna() | fp.notna(),
                                                                     tbl[value_col] / max(int(weeks), 1))
        fppg = dict(zip(ids, fp.fillna(0.0).astype(float)))
        for src in position_sources:
            if src is None or "player_id" not in src.columns:
                continue
            for pid, pos, nm, tm in zip(src["player_id"].astype(str), src["position"],
                                        src["name"] if "name" in src.columns else [None] * len(src),
                                        src["team"] if "team" in src.columns else [None] * len(src)):
                positions.setdefault(pid, normalize_position(pos) or str(pos).upper())
                if nm is not None and not (isinstance(nm, float) and np.isnan(nm)):
                    names.setdefault(pid, nm)
                if tm is not None and not (isinstance(tm, float) and np.isnan(tm)):
                    teams.setdefault(pid, tm)
        vorp = {pid: v - repl.get(positions.get(pid, ""), 0.0) for pid, v in values.items()}
        top_avg: dict[str, float] = {}
        for p in POSITIONS:
            v = np.sort(tbl.loc[tbl["position"] == p, value_col].to_numpy(dtype=float))[::-1]
            top_avg[p] = float(v[: int(cfg.teams)].mean()) if len(v) else 0.0
        return cls(cfg=cfg, values=values, vorp=vorp, positions=positions, names=names, teams=teams, fppg=fppg,
                   replacement=repl, weeks=int(weeks), slots=list(cfg.roster.starter_slots()), top_avg=top_avg,
                   value_col=value_col)

    # ------------------------------------------------------------ lookups
    def value(self, pid: str) -> float:
        return float(self.values.get(str(pid), 0.0))

    def vorp_of(self, pid: str) -> float:
        pid = str(pid)
        if pid in self.vorp:
            return float(self.vorp[pid])
        pos = self.positions.get(pid)
        return -float(self.replacement.get(pos, 0.0)) if pos else 0.0

    def position(self, pid: str) -> str:
        return str(self.positions.get(str(pid), "UNK"))

    def name(self, pid: str) -> str:
        n = self.names.get(str(pid))
        return str(pid) if n is None else str(n)

    def has_projection(self, pid: str) -> bool:
        return str(pid) in self.values

    def starter_reference(self, settings: WaiverSettings | None = None) -> float:
        return starter_reference_value(self.cfg, self.weeks, settings)

    # ------------------------------------------------------------ lineups
    def lineup(self, ids: Sequence[str], value_map: Mapping[str, float] | None = None) -> tuple[list[str], float]:
        """Best starting lineup (exact assignment) from ``ids``: ``(starter_ids, total_value)``."""
        ids = [str(p) for p in dict.fromkeys(ids)]
        if not ids or not self.slots:
            return [], 0.0
        vm = self.values if value_map is None else value_map
        vals = np.array([float(vm.get(p, 0.0)) for p in ids], dtype=float)
        pos = [self.positions.get(p, "UNK") for p in ids]
        assign, total = assign_slots(vals, pos, self.slots, self.cfg)
        return [ids[i] for i in np.flatnonzero(assign >= 0)], float(total)

    def displaced_values(self, ids: Sequence[str], value_map: Mapping[str, float] | None = None) -> dict[str, float]:
        """Per position: value displaced from the best lineup of ``ids`` when a player of that position is
        added (``NaN`` when no starting slot accepts the position). Adding a player of value ``v``
        improves the lineup by exactly ``max(0, v - displaced[pos])``."""
        ids = [str(p) for p in dict.fromkeys(ids)]
        vm = self.values if value_map is None else value_map
        vals = np.array([float(vm.get(p, 0.0)) for p in ids], dtype=float)
        pos = [self.positions.get(p, "UNK") for p in ids]
        slots = self.slots
        out: dict[str, float] = {}
        if not slots:
            return {p: np.nan for p in POSITIONS}
        _, base = assign_slots(vals, pos, slots, self.cfg) if ids else (None, 0.0)
        for p in POSITIONS:
            if not eligibility_matrix([p], slots, self.cfg).any():
                out[p] = np.nan
                continue
            _, tot = assign_slots(np.append(vals, PROBE_VALUE), pos + [p], slots, self.cfg)
            out[p] = float(PROBE_VALUE - (tot - base))
        return out

    def roster_value(self, ids: Sequence[str], bench_weight: float = DEFAULT_SETTINGS.bench_weight,
                     fa_pool: Sequence[str] = (), value_map: Mapping[str, float] | None = None,
                     vorp_map: Mapping[str, float] | None = None, fill: bool = True) -> float:
        """Roster value in VORP units: Σ starter VORP + ``bench_weight`` × Σ positive bench VORP (top ``BN`` slots).

        When ``fill`` and the roster has fewer than ``roster_size`` players, open spots are filled with the
        best players of ``fa_pool`` (by VORP, each used once) before valuation.
        """
        ids = [str(p) for p in dict.fromkeys(ids)]
        vm = self.values if value_map is None else value_map
        vp = (lambda p: float(vorp_map.get(p, 0.0))) if vorp_map is not None else self.vorp_of
        size = int(self.cfg.roster.roster_size())
        if fill and len(ids) < size and fa_pool:
            pool = [p for p in fa_pool if p not in ids]
            pool.sort(key=lambda p: -vp(p))
            ids = ids + pool[: size - len(ids)]
        starters, _ = self.lineup(ids, vm)
        val = sum(float(vm.get(p, 0.0)) - self.replacement.get(self.positions.get(p, ""), 0.0) for p in starters)
        sset = set(starters)
        bench = sorted((max(vp(p), 0.0) for p in ids if p not in sset), reverse=True)
        val += bench_weight * float(sum(bench[: int(self.cfg.roster.bench_size())]))
        return float(val)

    # ------------------------------------------------------------ needs
    def positional_needs(self, ids: Sequence[str]) -> dict[str, float]:
        """Need score in [0, 1] per position for a roster: 1 when the roster's ``d``-th best player at the
        position (``d`` = dedicated starters + 1 if flex-eligible) is at/below replacement level, 0 when he is
        a top-``teams`` player. Positions with no starting slot get 0."""
        ids = [str(p) for p in ids]
        roster = self.cfg.roster
        dedicated = roster.dedicated_starters()
        flex_pos = {p for s in roster.flex_slots() for p in roster.eligible_positions(s)}
        out: dict[str, float] = {}
        for p in POSITIONS:
            d = int(dedicated.get(p, 0)) + (1 if p in flex_pos else 0)
            if d <= 0:
                out[p] = 0.0
                continue
            vals = sorted((self.value(i) for i in ids if self.positions.get(i) == p), reverse=True)
            kth = vals[d - 1] if len(vals) >= d else 0.0
            repl = self.replacement.get(p, 0.0)
            spread = max(self.top_avg.get(p, repl) - repl, 1e-6)
            out[p] = float(np.clip(1.0 - (kth - repl) / spread, 0.0, 1.0))
        return out


# ---------------------------------------------------------------------------
# Trending / market heat
# ---------------------------------------------------------------------------

def market_heat_map(trending: pd.DataFrame | Mapping[str, float] | None) -> tuple[dict[str, float], dict[str, float]]:
    """``(adds, heat)`` keyed by player id. ``heat = log1p(count) / log1p(max count)`` in [0, 1].

    ``trending`` is a Sleeper trending-adds frame (``player_id, count``; see
    ``ff.data.market.load_sleeper_trending``) or a mapping ``player_id -> count``.
    """
    if trending is None:
        return {}, {}
    if isinstance(trending, pd.DataFrame):
        if trending.empty or "player_id" not in trending.columns:
            return {}, {}
        cnt_col = "count" if "count" in trending.columns else next((c for c in trending.columns if c != "player_id"), None)
        if cnt_col is None:
            return {}, {}
        df = trending[["player_id", cnt_col]].dropna(subset=["player_id"])
        counts = {str(p): float(c) for p, c in zip(df["player_id"], pd.to_numeric(df[cnt_col], errors="coerce").fillna(0.0))}
    else:
        counts = {str(p): float(c) for p, c in dict(trending).items()}
    counts = {p: c for p, c in counts.items() if c > 0}
    if not counts:
        return {}, {}
    mx = math.log1p(max(counts.values()))
    heat = {p: (math.log1p(c) / mx if mx > 0 else 1.0) for p, c in counts.items()}
    return counts, heat


# ---------------------------------------------------------------------------
# Free-agent ranking
# ---------------------------------------------------------------------------

def _week_context(proj_week: pd.DataFrame | None, week: int | None) -> tuple[dict[str, float], dict[str, float], pd.DataFrame | None]:
    """``(mean, p_play, rows)`` for one week."""
    if proj_week is None or len(proj_week) == 0:
        return {}, {}, None
    rows = _week_rows(proj_week, week)
    mean = dict(zip(rows["player_id"], pd.to_numeric(rows["mean"], errors="coerce").fillna(0.0).astype(float)))
    pp = pd.to_numeric(rows["p_play"], errors="coerce").fillna(1.0).astype(float) if "p_play" in rows.columns else \
        pd.Series(1.0, index=rows.index)
    return mean, dict(zip(rows["player_id"], pp)), rows


def rank_free_agents(snapshot: LeagueSnapshot, proj_week: pd.DataFrame | None, proj_ros: pd.DataFrame,
                     cfg: LeagueConfig | None = None, trending: pd.DataFrame | Mapping[str, float] | None = None,
                     team_id: str | None = None, settings: WaiverSettings | None = None,
                     ctx: ValueContext | None = None) -> pd.DataFrame:
    """Rank every free agent for ``team_id`` (default my team).

    Columns (:data:`FA_COLS`): ``player_id, name, position, team, week_mean, week_p_play, ros_mean, ros_fppg,
    my_replacement`` (ROS value displaced from my best lineup if he is added — my weakest startable player at
    a slot he can fill, 0 for an empty slot), ``value_over_mine`` (= ros_mean − my_replacement, positive when
    he would start for me), ``week_gain`` (exact improvement of this week's optimal lineup if added),
    ``need_score`` (my positional need, 0–1), ``trending_adds, market_heat`` (0–1 from trending adds),
    ``score`` (composite, ROS-point units; see module docstring), ``tier`` (1 = best), plus ``vorp, pos_rank,
    starts_for_me``. Sorted by ``score`` descending.

    ``proj_ros`` holds ``week == 0`` rest-of-season rows (``mean`` = remaining points); ``proj_week`` the current
    week's rows (``None`` -> weekly columns are 0). ``trending`` is a Sleeper trending-adds frame or
    ``{player_id: count}``.
    """
    cfg = cfg or snapshot.config
    s = settings or DEFAULT_SETTINGS
    tid = str(snapshot.my_team_id if team_id is None else team_id)
    wl = weeks_left(snapshot, cfg)
    ctx = ctx or ValueContext.build(proj_ros, cfg, weeks=wl, position_sources=[proj_week], start_week=snapshot.week)
    week_mean, week_pp, week_rows = _week_context(proj_week, snapshot.week)
    my_active, _ = active_roster(snapshot, tid)
    fa_ids = free_agent_ids(snapshot, proj_ros, proj_week)
    fa_ids = [p for p in fa_ids if ctx.positions.get(p, "UNK") in POSITIONS]
    adds, heat = market_heat_map(trending)

    # my lineup context (ROS and this week)
    disp_ros = ctx.displaced_values(my_active)
    disp_week = ctx.displaced_values(my_active, week_mean) if week_rows is not None else {p: np.nan for p in POSITIONS}
    needs = ctx.positional_needs(my_active)
    # immediate needs: empty / doubtful starting slot this week
    if week_rows is not None:
        for p in POSITIONS:
            d = disp_week.get(p, np.nan)
            if np.isnan(d):
                continue
            if d <= 1e-9:
                needs[p] = max(needs[p], 1.0)
            else:
                starters, _ = ctx.lineup(my_active, week_mean)
                doubtful = [q for q in starters if ctx.positions.get(q) == p and week_pp.get(q, 1.0) < 0.5]
                if doubtful:
                    needs[p] = max(needs[p], 0.8)

    pos_rank: dict[str, int] = {}
    for p in POSITIONS:
        ids_p = sorted((i for i in ctx.values if ctx.positions.get(i) == p), key=lambda i: -ctx.values[i])
        pos_rank.update({i: r + 1 for r, i in enumerate(ids_p)})

    recs: list[dict[str, Any]] = []
    for pid in fa_ids:
        pos = ctx.position(pid)
        ros = ctx.value(pid)
        vorp = ctx.vorp_of(pid)
        my_rep = disp_ros.get(pos, np.nan)
        vom = ros - my_rep if not np.isnan(my_rep) else np.nan
        wm = float(week_mean.get(pid, 0.0))
        dw = disp_week.get(pos, np.nan)
        wgain = max(0.0, wm - dw) if not np.isnan(dw) else 0.0
        need = float(needs.get(pos, 0.0))
        h = float(heat.get(pid, 0.0))
        base = max(vom if not np.isnan(vom) else 0.0, s.bench_weight * max(vorp, 0.0), 0.0)
        score = (base + s.week_weight * wgain) * (1.0 + s.need_weight * need) * (1.0 + s.heat_weight * h)
        recs.append({
            "player_id": pid, "name": ctx.name(pid), "position": pos, "team": ctx.teams.get(pid),
            "week_mean": wm, "week_p_play": float(week_pp.get(pid, 0.0 if week_rows is not None else np.nan)),
            "ros_mean": ros, "ros_fppg": float(ctx.fppg.get(pid, 0.0)), "my_replacement": my_rep,
            "value_over_mine": vom, "week_gain": wgain, "need_score": need,
            "trending_adds": float(adds.get(pid, 0.0)), "market_heat": h, "score": float(score), "tier": 0,
            "vorp": vorp, "pos_rank": int(pos_rank.get(pid, 0)), "starts_for_me": bool((not np.isnan(vom)) and vom > 0),
        })
    out = pd.DataFrame(recs, columns=FA_COLS)
    if out.empty:
        return out
    out = out.sort_values(["score", "vorp", "ros_mean"], ascending=False, kind="stable").reset_index(drop=True)
    out["tier"] = _tiers(out["score"].to_numpy(dtype=float), s.top_tiers, s.max_tiers)
    return out


# ---------------------------------------------------------------------------
# FAAB bidding
# ---------------------------------------------------------------------------

def faab_bid(value_gain: float, market_heat: float, budget_left: float, weeks_left: int, cfg: LeagueConfig,
             competition: Mapping[str, Any] | None = None, ref_value: float | None = None,
             settings: WaiverSettings | None = None) -> int:
    """FAAB bid (whole dollars) for a pickup worth ``value_gain`` ROS points of roster value.

    Heuristic (all factors documented, monotone in ``value_gain`` and ``market_heat``)::

        rel   = value_gain / ref_value            # ref = VORP of a typical weekly starter over weeks_left
        frac  = 0.55 * (1 - exp(-1.2 * rel))      # share of the remaining budget from value alone
        heat  = 0.75 + 0.65 * market_heat         # hot players need overbids, cold ones can be shaded
        time  = 1 + 0.5 * (1 - weeks_left / season_weeks)   # money is worthless after the season
        comp  = bidders/alternatives adjustments from ``competition``
        bid   = round(budget_left * frac * heat * time * comp), clamped to [1, budget_left]

    ``competition`` may hold ``n_bidders`` (expected rival bidders; 2 is neutral, ±8 % each),
    ``alternatives`` (comparable free agents at the position; −10 % each, floor 0.6) and
    ``rival_budget`` (largest rival FAAB balance; the bid is capped at ``rival_budget + 1``).
    Returns 0 when nothing is left to bid; otherwise at least 1.
    """
    s = settings or WaiverSettings()
    budget = float(max(budget_left, 0.0))
    if budget < 1.0:
        return 0
    wl = max(int(weeks_left), 1)
    ref = float(ref_value) if ref_value else starter_reference_value(cfg, wl, s)
    ref = max(ref, 1e-6)
    rel = max(float(value_gain), 0.0) / ref
    frac = 0.55 * (1.0 - math.exp(-1.2 * rel))
    heat = 0.75 + 0.65 * float(np.clip(market_heat, 0.0, 1.0))
    season_weeks = max(int(min(max(cfg.playoffs.end_week, cfg.regular_season_weeks), cfg.max_week or 17)), wl)
    time_mult = 1.0 + 0.5 * (1.0 - wl / season_weeks)
    comp = 1.0
    cap = budget
    if competition:
        nb = competition.get("n_bidders")
        if nb is not None:
            comp *= float(np.clip(1.0 + 0.08 * (float(nb) - 2.0), 0.7, 1.6))
        alt = competition.get("alternatives")
        if alt is not None:
            comp *= float(max(1.0 - 0.10 * float(alt), 0.6))
        rb = competition.get("rival_budget")
        if rb is not None:
            cap = min(cap, float(rb) + 1.0)
    bid = budget * frac * heat * time_mult * comp
    bid = int(round(min(bid, cap)))
    return int(max(1, min(bid, int(budget))))


def faab_bid_range(value_gain: float, market_heat: float, budget_left: float, weeks_left: int, cfg: LeagueConfig,
                   competition: Mapping[str, Any] | None = None, ref_value: float | None = None,
                   settings: WaiverSettings | None = None, spread: float = 0.35) -> tuple[int, int]:
    """``(low, high)`` bid range around :func:`faab_bid`: the same heuristic evaluated at
    ``market_heat ∓ spread`` (low = uncontested price, high = the most you should pay)."""
    lo = faab_bid(value_gain, max(0.0, float(market_heat) - spread), budget_left, weeks_left, cfg, competition,
                  ref_value, settings)
    hi = faab_bid(value_gain, min(1.0, float(market_heat) + spread), budget_left, weeks_left, cfg, competition,
                  ref_value, settings)
    mid = faab_bid(value_gain, market_heat, budget_left, weeks_left, cfg, competition, ref_value, settings)
    return int(min(lo, mid)), int(max(hi, mid))


# ---------------------------------------------------------------------------
# Add / drop recommendations
# ---------------------------------------------------------------------------

def _team_budget(snapshot: LeagueSnapshot, cfg: LeagueConfig, tid: str) -> tuple[float, float | None]:
    """``(my faab_left, max rival faab_left)``."""
    teams = snapshot.teams
    mine, rival = float(cfg.faab_budget), None
    if teams is not None and len(teams) and "faab_left" in teams.columns:
        t = teams.copy()
        t["team_id"] = t["team_id"].astype(str)
        fl = pd.to_numeric(t["faab_left"], errors="coerce")
        me = fl[t["team_id"] == tid]
        if len(me) and not np.isnan(me.iloc[0]):
            mine = float(me.iloc[0])
        others = fl[t["team_id"] != tid].dropna()
        if len(others):
            rival = float(others.max())
    return mine, rival


def _roster_label(snapshot: LeagueSnapshot, pid: str, current: str, col: str) -> str:
    """``name`` / ``position`` of a rostered player from the snapshot when the projection tables lack him."""
    if current and current != str(pid) and current != "UNK":
        return current
    ro = snapshot.rosters
    if col in ro.columns:
        hit = ro.loc[ro["player_id"].astype(str) == str(pid), col]
        vals = [v for v in hit.tolist() if isinstance(v, str) and v]
        if vals:
            return vals[0]
    return current


def recommend_moves(snapshot: LeagueSnapshot, proj_week: pd.DataFrame | None, proj_ros: pd.DataFrame,
                    cfg: LeagueConfig | None = None, projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame | None = None,
                    max_moves: int = 5, n_sims: int = 600, rng: np.random.Generator | None = None,
                    trending: pd.DataFrame | Mapping[str, float] | None = None, team_id: str | None = None,
                    settings: WaiverSettings | None = None, ranked: pd.DataFrame | None = None,
                    n_candidates: int | None = None, corr: Any = None) -> pd.DataFrame:
    """Recommended add/drop pairs for my team, best first.

    Columns (:data:`MOVE_COLS`): ``add_id, add_name, add_pos, drop_id, drop_name, drop_pos`` (``drop_id`` None
    when a roster spot is open), ``delta_ros_value`` (roster value change in VORP units, see
    :meth:`ValueContext.roster_value`), ``delta_week_points`` (this week's optimal lineup change),
    ``delta_title_odds`` (from ``ff.engine.simulate.evaluate_roster_change`` under common random numbers when
    ``projections_by_week`` is given, else NaN), ``faab_bid`` (+ ``faab_low/faab_high``; 0 for non-FAAB
    leagues), ``priority`` (1 = best), ``rationale`` and ``market_heat, delta_playoff_odds``.

    Drop candidates are my active-roster players ordered by lowest ROS VORP (unprojected players first);
    a player in my best ROS lineup is only dropped when the add is strictly more valuable and can fill his
    slot. Moves are generated greedily in free-agent score order and every accepted move updates the roster
    state, so each row's deltas are *marginal given the rows generated before it* (execute them together);
    ``sequence`` is that generation order; ``priority`` orders the rows by ``delta_title_odds`` when
    ``projections_by_week`` is given (title odds are simulated for every move with common random numbers),
    else by ``delta_ros_value``. When ``proj_week`` is ``None`` the current week's table is taken from
    ``projections_by_week`` if present. Players out this week (``p_play == 0``) that could go on IR are
    flagged in the rationale.
    """
    cfg = cfg or snapshot.config
    s = settings or DEFAULT_SETTINGS
    tid = str(snapshot.my_team_id if team_id is None else team_id)
    rng = np.random.default_rng(20260901) if rng is None else rng
    wl = weeks_left(snapshot, cfg)
    weekly = _index_projections(projections_by_week)
    if proj_week is None and int(snapshot.week) in weekly:
        proj_week = weekly[int(snapshot.week)]
    ctx = ValueContext.build(proj_ros, cfg, weeks=wl, position_sources=[proj_week, *weekly.values()],
                             start_week=snapshot.week)
    if ranked is None:
        ranked = rank_free_agents(snapshot, proj_week, proj_ros, cfg, trending=trending, team_id=tid, settings=s, ctx=ctx)
    if ranked.empty:
        return pd.DataFrame(columns=MOVE_COLS)
    week_mean, week_pp, week_rows = _week_context(proj_week, snapshot.week)
    my_active, my_ir = active_roster(snapshot, tid)
    roster_size = int(cfg.roster.roster_size())
    ir_slots = int(cfg.roster.slots.get("IR", 0))
    ir_free = max(ir_slots - len(my_ir), 0)
    ir_candidates = [p for p in my_active if week_rows is not None and p in week_pp and week_pp.get(p, 1.0) <= 0.0]
    budget, rival = _team_budget(snapshot, cfg, tid)
    is_faab = str(cfg.waiver_type).lower() == "faab"

    n_cand = int(n_candidates or max(3 * max_moves + 5, 8))
    heat_of = dict(zip(ranked["player_id"], ranked["market_heat"]))
    sim_available: set[str] = set()
    if weekly:
        from ff.engine.simulate import evaluate_roster_change
        for t in weekly.values():
            sim_available.update(t["player_id"].astype(str))
    seed = int(rng.integers(0, 2**31 - 1))

    # Greedy sequential search: every accepted move updates the roster state, so the next move's
    # deltas (roster value, this week's points, title odds) are marginal given the earlier moves.
    roster = list(my_active)
    state_snap = snapshot
    moves: list[dict[str, Any]] = []
    n_target = int(max_moves)
    for cand in ranked.head(n_cand).itertuples(index=False):
        if len(moves) >= n_target:
            break
        pid = str(cand.player_id)
        if pid in roster or (not ctx.has_projection(pid) and float(cand.week_mean) <= 0):
            continue
        v0 = ctx.roster_value(roster, s.bench_weight, fill=False)
        w0 = ctx.lineup(roster, week_mean)[1] if week_rows is not None else 0.0
        starter_set = set(ctx.lineup(roster)[0])
        drop: str | None = None
        best_v, best_w = -np.inf, -np.inf
        if len(roster) < roster_size:
            new_ids = roster + [pid]
            best_v = ctx.roster_value(new_ids, s.bench_weight, fill=False) - v0
            best_w = (ctx.lineup(new_ids, week_mean)[1] - w0) if week_rows is not None else 0.0
        else:
            add_val = ctx.value(pid)
            add_pos = ctx.position(pid)
            best_key: tuple | None = None
            for d in roster:
                if d in starter_set:
                    d_pos = ctx.position(d)
                    same_slot = d_pos == add_pos or any(
                        set(cfg.roster.eligible_positions(sl)) >= {d_pos, add_pos} for sl in cfg.roster.flex_slots())
                    if not (add_val > ctx.value(d) and same_slot):
                        continue
                new_ids = [p for p in roster if p != d] + [pid]
                dv = ctx.roster_value(new_ids, s.bench_weight, fill=False) - v0
                dw = (ctx.lineup(new_ids, week_mean)[1] - w0) if week_rows is not None else 0.0
                key = (round(dv, 6), round(dw, 6), not ctx.has_projection(d), -ctx.vorp_of(d))
                if best_key is None or key > best_key:
                    drop, best_v, best_w, best_key = d, dv, dw, key
            if drop is None:
                continue
        if best_v <= 1e-9 and best_w <= 1e-9:
            continue
        gain = max(best_v, 0.0) + max(best_w, 0.0) * 0.5   # ROS VORP plus half of this week's point gain
        heat = float(heat_of.get(pid, 0.0))
        comp = {"rival_budget": rival} if rival is not None else None
        bid = faab_bid(gain, heat, budget, wl, cfg, comp, settings=s) if is_faab else 0
        lo, hi = faab_bid_range(gain, heat, budget, wl, cfg, comp, settings=s) if is_faab else (0, 0)
        d_title, d_playoff = np.nan, np.nan
        if weekly and pid in sim_available:
            try:
                res = evaluate_roster_change(state_snap, weekly, cfg, tid, add=[pid], drop=[drop] if drop else [],
                                             n=n_sims, rng=np.random.default_rng(seed), corr=corr)
                d_title = float(res["delta"]["title_odds"])
                d_playoff = float(res["delta"]["playoff_odds"])
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("evaluate_roster_change failed for %s: %s", pid, exc)
        new_roster = [p for p in roster if p != drop] + [pid]
        lineup_gain = ctx.lineup(new_roster)[1] - ctx.lineup(roster)[1]
        moves.append({
            "add_id": pid, "add_name": ctx.name(pid), "add_pos": ctx.position(pid),
            "drop_id": drop, "drop_name": _roster_label(snapshot, drop, ctx.name(drop), "name") if drop else None,
            "drop_pos": _roster_label(snapshot, drop, ctx.position(drop), "position") if drop else None,
            "delta_ros_value": float(best_v), "delta_week_points": float(best_w), "delta_title_odds": d_title,
            "faab_bid": int(bid), "priority": 0, "rationale": "", "faab_low": int(lo), "faab_high": int(hi),
            "market_heat": heat, "delta_playoff_odds": d_playoff, "sequence": len(moves) + 1,
            "aux_vom": float(lineup_gain),
            "aux_vorp": float(cand.vorp), "aux_need": float(cand.need_score), "aux_drop_vorp": ctx.vorp_of(drop) if drop else np.nan,
        })
        roster = new_roster
        if weekly:
            from ff.engine.simulate import apply_roster_change
            state_snap = apply_roster_change(state_snap, tid, add=[pid], drop=[drop] if drop else [])

    if not moves:
        return pd.DataFrame(columns=MOVE_COLS)

    df = pd.DataFrame(moves)
    df["aux_title_key"] = df["delta_title_odds"].fillna(-np.inf)
    df = df.sort_values(["aux_title_key", "delta_ros_value", "delta_week_points"], ascending=False, kind="stable")
    df = df.reset_index(drop=True)
    df["priority"] = np.arange(1, len(df) + 1)
    for c in ("drop_id", "drop_name", "drop_pos"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)

    rationale = []
    for r in df.itertuples(index=False):
        bits = [f"Add {r.add_name} ({r.add_pos}, ROS {ctx.value(r.add_id):.0f} pts, VORP {r.aux_vorp:+.0f})"]
        if r.aux_vom > 1e-9:
            bits.append(f"starts for me (+{r.aux_vom:.0f} ROS lineup points)")
        else:
            bits.append("bench depth")
        if r.delta_week_points > 0:
            bits.append(f"+{r.delta_week_points:.1f} pts this week")
        if isinstance(r.drop_id, str):
            tag = "no ROS projection" if not ctx.has_projection(r.drop_id) else f"VORP {r.aux_drop_vorp:+.0f}"
            bits.append(f"drop {r.drop_name} ({r.drop_pos}, {tag})")
        else:
            bits.append("open roster spot")
        bits.append(f"roster value {r.delta_ros_value:+.1f}")
        if not np.isnan(r.delta_title_odds):
            bits.append(f"title odds {100 * r.delta_title_odds:+.1f} pp")
        if r.aux_need >= 0.5:
            bits.append(f"fills a {r.add_pos} need")
        if r.market_heat >= 0.5:
            bits.append("hot on the wire")
        if is_faab:
            bits.append(f"bid ${r.faab_bid} (range {r.faab_low}-{r.faab_high} of ${budget:.0f})")
        else:
            bits.append(f"waiver claim ({cfg.waiver_type})")
        if ir_candidates and ir_free > 0:
            outs = ", ".join(ctx.name(p) for p in ir_candidates[:3])
            bits.append(f"IR: {outs} out this week (p_play 0) — stash on IR to open a spot if designated")
        rationale.append("; ".join(bits))
    df["rationale"] = rationale
    return df[MOVE_COLS]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def _fmt_opp(row_opp: Any, home: Any = None) -> str:
    if row_opp is None or (isinstance(row_opp, float) and np.isnan(row_opp)):
        return "BYE"
    if home is not None and not (isinstance(home, float) and np.isnan(home)):
        return ("vs " if bool(home) else "@ ") + str(row_opp)
    return "vs " + str(row_opp)


def streaming_targets(snapshot: LeagueSnapshot, projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame,
                      cfg: LeagueConfig | None = None, position: str = "DST", weeks_ahead: int = 3,
                      team_id: str | None = None, include_mine: bool = True, min_switch_gain: float | None = None,
                      settings: WaiverSettings | None = None) -> pd.DataFrame:
    """Rank streamable free agents at ``position`` over this week and the next ``weeks_ahead - 1`` weeks.

    Columns: ``player_id, name, position, team, owned`` (on my roster), ``this_week`` (mean, current week),
    ``next_avg`` (mean of the later horizon weeks), ``horizon_total, best_week, gain_this_week`` (over my best
    rostered option this week), one ``wk<N>_mean`` / ``wk<N>_opp`` pair per horizon week, ``score``
    (``this_week + 0.5 × next_avg``) and ``plan`` — the week-by-week streaming path starting with this player
    (switch to a better option only when it gains ≥ ``min_switch_gain`` points), e.g.
    ``"DST_NYG wk3 vs CHI, wk4 vs DAL; then DST_ARI wk5 vs SEA"``. ``df.attrs['weeks']`` lists the horizon
    weeks and ``df.attrs['plan']`` the best plan overall. Sorted by ``score``.
    """
    cfg = cfg or snapshot.config
    s = settings or DEFAULT_SETTINGS
    msg = s.min_switch_gain if min_switch_gain is None else float(min_switch_gain)
    pos = normalize_position(position) or str(position).upper()
    tid = str(snapshot.my_team_id if team_id is None else team_id)
    tables = _index_projections(projections_by_week)
    w0 = int(snapshot.week)
    last = int(cfg.max_week or 17)
    weeks = [w for w in range(w0, w0 + int(weeks_ahead)) if w in tables and w <= last]
    cols = ["player_id", "name", "position", "team", "owned", "this_week", "next_avg", "horizon_total", "best_week",
            "gain_this_week", "score", "plan"]
    if not weeks:
        out = pd.DataFrame(columns=cols)
        out.attrs.update({"weeks": [], "plan": "", "position": pos})
        return out
    rows_by_week = {w: _week_rows(tables[w], w) for w in weeks}
    my_active, _ = active_roster(snapshot, tid)
    my_set = set(my_active)
    fa = set(free_agent_ids(snapshot, *rows_by_week.values()))
    info: dict[str, dict[str, Any]] = {}
    per_week: dict[str, dict[int, tuple[float, str]]] = {}
    for w, t in rows_by_week.items():
        t = t.copy()
        t["position"] = [normalize_position(p) or str(p).upper() for p in t["position"]]
        t = t[t["position"] == pos]
        home = t["home"] if "home" in t.columns else pd.Series([None] * len(t), index=t.index)
        opp = t["opponent"] if "opponent" in t.columns else pd.Series([None] * len(t), index=t.index)
        for pid, nm, tm, mean, o, h in zip(t["player_id"], t["name"] if "name" in t.columns else t["player_id"],
                                          t["team"] if "team" in t.columns else [None] * len(t),
                                          pd.to_numeric(t["mean"], errors="coerce").fillna(0.0), opp, home):
            if pid not in fa and not (include_mine and pid in my_set):
                continue
            info.setdefault(pid, {"name": nm, "team": tm, "owned": pid in my_set})
            per_week.setdefault(pid, {})[w] = (float(mean), _fmt_opp(o, h))
    if not info:
        out = pd.DataFrame(columns=cols)
        out.attrs.update({"weeks": weeks, "plan": "", "position": pos})
        return out

    def mean_of(pid: str, w: int) -> float:
        return per_week.get(pid, {}).get(w, (0.0, "BYE"))[0]

    def opp_of(pid: str, w: int) -> str:
        return per_week.get(pid, {}).get(w, (0.0, "BYE"))[1]

    def label(pid: str) -> str:
        nm = info[pid]["name"]
        return str(pid) if nm is None or (isinstance(nm, float) and np.isnan(nm)) else str(nm)

    def plan_from(start: str) -> str:
        held = start
        segs: list[tuple[str, list[str]]] = [(held, [f"wk{weeks[0]} {opp_of(held, weeks[0])}"])]
        for w in weeks[1:]:
            best = max(info, key=lambda p: (mean_of(p, w), p == held))
            if best != held and mean_of(best, w) - mean_of(held, w) >= msg:
                held = best
                segs.append((held, []))
            segs[-1][1].append(f"wk{w} {opp_of(held, w)}")
        return "; then ".join(f"{label(p)} {', '.join(parts)}" for p, parts in segs)

    my_best = max((mean_of(p, weeks[0]) for p in my_set if p in info), default=0.0)
    recs = []
    for pid, meta in info.items():
        tw = mean_of(pid, weeks[0])
        later = [mean_of(pid, w) for w in weeks[1:]]
        nxt = float(np.mean(later)) if later else 0.0
        rec = {"player_id": pid, "name": meta["name"], "position": pos, "team": meta["team"], "owned": bool(meta["owned"]),
               "this_week": tw, "next_avg": nxt, "horizon_total": tw + float(sum(later)),
               "best_week": int(weeks[int(np.argmax([mean_of(pid, w) for w in weeks]))]),
               "gain_this_week": 0.0 if meta["owned"] else tw - my_best, "score": tw + 0.5 * nxt, "plan": plan_from(pid)}
        for w in weeks:
            rec[f"wk{w}_mean"] = mean_of(pid, w)
            rec[f"wk{w}_opp"] = opp_of(pid, w)
        recs.append(rec)
    out = pd.DataFrame(recs)
    out = out.sort_values(["score", "this_week"], ascending=False, kind="stable").reset_index(drop=True)
    extra = [c for c in out.columns if c not in cols]
    out = out[cols + extra]
    out.attrs.update({"weeks": weeks, "plan": str(out["plan"].iloc[0]) if len(out) else "", "position": pos})
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _md_table(df: pd.DataFrame, cols: list[str], fmt: Mapping[str, str] | None = None) -> str:
    fmt = fmt or {}
    if df is None or df.empty:
        return "_none_"
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            elif c in fmt:
                cells.append(format(v, fmt[c]))
            elif isinstance(v, float):
                cells.append(f"{v:.1f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def waiver_report(snapshot: LeagueSnapshot, cfg: LeagueConfig | None = None, *, ranked: pd.DataFrame | None = None,
                  moves: pd.DataFrame | None = None, streams: Mapping[str, pd.DataFrame] | None = None,
                  proj_week: pd.DataFrame | None = None, proj_ros: pd.DataFrame | None = None,
                  projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame | None = None,
                  trending: pd.DataFrame | Mapping[str, float] | None = None, top: int = 15, max_moves: int = 5,
                  stream_positions: Sequence[str] = ("DST", "K"), weeks_ahead: int = 3, n_sims: int = 600,
                  rng: np.random.Generator | None = None, settings: WaiverSettings | None = None) -> str:
    """Markdown waiver report: top free agents, recommended moves with FAAB bids, streaming plans.

    Pass precomputed ``ranked`` / ``moves`` / ``streams`` (``{position: streaming_targets(...)}``) or the
    projection tables and they are computed here.
    """
    cfg = cfg or snapshot.config
    if ranked is None and proj_ros is not None:
        ranked = rank_free_agents(snapshot, proj_week, proj_ros, cfg, trending=trending, settings=settings)
    if moves is None and proj_ros is not None and ranked is not None:
        moves = recommend_moves(snapshot, proj_week, proj_ros, cfg, projections_by_week=projections_by_week,
                                max_moves=max_moves, n_sims=n_sims, rng=rng, trending=trending, settings=settings,
                                ranked=ranked)
    if streams is None and projections_by_week is not None:
        streams = {p: streaming_targets(snapshot, projections_by_week, cfg, position=p, weeks_ahead=weeks_ahead,
                                        settings=settings) for p in stream_positions}
    budget, _ = _team_budget(snapshot, cfg, str(snapshot.my_team_id))
    lines = [f"# Waiver report — week {snapshot.week}", "",
             f"League: {cfg.name} ({cfg.teams} teams, {cfg.scoring_preset}); waivers: {cfg.waiver_type}"
             + (f", FAAB left ${budget:.0f}" if str(cfg.waiver_type).lower() == "faab" else ""), ""]
    lines += ["## Recommended moves", ""]
    if moves is not None and len(moves):
        lines.append(_md_table(moves, ["priority", "add_name", "add_pos", "drop_name", "drop_pos", "delta_ros_value",
                                        "delta_week_points", "delta_title_odds", "faab_bid", "faab_low", "faab_high"],
                               {"delta_title_odds": "+.3f"}))
        lines.append("")
        for r in moves.itertuples(index=False):
            lines.append(f"{r.priority}. {r.rationale}")
    else:
        lines.append("_No move improves the roster._")
    lines += ["", f"## Top free agents (by score, top {top})", ""]
    if ranked is not None and len(ranked):
        lines.append(_md_table(ranked.head(top), ["tier", "name", "position", "team", "week_mean", "ros_mean", "ros_fppg",
                                                  "vorp", "value_over_mine", "week_gain", "need_score", "market_heat",
                                                  "score"], {"need_score": ".2f", "market_heat": ".2f"}))
    else:
        lines.append("_no free agents_")
    if streams:
        for p, df in streams.items():
            lines += ["", f"## Streaming: {p} (weeks {', '.join(str(w) for w in df.attrs.get('weeks', []))})", ""]
            if df is None or df.empty:
                lines.append("_no candidates_")
                continue
            wk_cols = [c for c in df.columns if c.startswith("wk") and c.endswith("_mean")]
            lines.append(_md_table(df.head(8), ["name", "team", "owned", "this_week", "next_avg", "gain_this_week", *wk_cols, "score"]))
            lines += ["", f"Plan: {df.attrs.get('plan', '')}"]
    return "\n".join(lines) + "\n"


__all__ = [
    "WaiverSettings", "DEFAULT_SETTINGS", "FA_COLS", "MOVE_COLS", "ValueContext", "ros_rows", "ros_from_weekly",
    "weeks_left", "starter_reference_value", "active_roster", "free_agent_ids", "replacement_levels",
    "market_heat_map", "rank_free_agents", "faab_bid", "faab_bid_range", "recommend_moves", "streaming_targets",
    "waiver_report",
]
