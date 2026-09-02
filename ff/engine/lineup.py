"""Lineup optimisation: exact expected-points assignment + win-probability local search.

Pure functions of ProjectionTable rows (one week) and a :class:`ff.config.LeagueConfig`.

* ``mode="mean"`` — exact: the expanded starter slot list
  (``cfg.roster.starter_slots()``) is matched to players with
  :func:`scipy.optimize.linear_sum_assignment` on a ``-mean`` cost matrix
  (ineligible pairs cost ``BIG``). Because the value of a lineup depends only on
  *which* players start (not on which slot they fill), the max-weight matching
  is also max-cardinality, so the solver never leaves a fillable slot empty.
* ``mode="win_prob"`` — seeds from the mean-optimal lineup, then greedily
  applies single-player swaps (bench <-> starter, with automatic re-slotting of
  the other starters when needed) that raise ``P(win)`` against the opponent's
  fixed mean-optimal lineup by more than ``min_gain``. All candidates are
  evaluated on one common set of correlated random numbers (Gaussian copula,
  see ``ff.engine.simulate``), so comparisons are low-noise and the search
  terminates at a local optimum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ff.config import NON_LINEUP_SLOTS, LeagueConfig
from ff.schemas import normalize_position
from ff.utils import get_logger

log = get_logger(__name__)

BIG: float = 1e6
SLOT_COLS = ["slot", "player_id", "name", "position", "team", "opponent", "mean", "p_play", "sd", "q10", "q90"]
_ROW_DEFAULTS: dict[str, Any] = {"name": None, "team": None, "opponent": None, "p_play": 1.0, "sd": np.nan,
                                 "q10": np.nan, "q90": np.nan}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class LineupResult:
    """Output of :func:`optimize_lineup`.

    ``slots`` has one row per starting slot (``SLOT_COLS``; ``player_id`` is
    ``None`` for an unfillable slot), ``bench`` the remaining players with the
    same columns plus ``slot='BN'``. ``win_prob`` is ``None`` in mean mode.
    """

    slots: pd.DataFrame
    bench: pd.DataFrame
    expected_points: float
    win_prob: float | None
    notes: list[str] = field(default_factory=list)
    mode: str = "mean"
    opp_expected_points: float | None = None
    mean_lineup_win_prob: float | None = None
    mean_lineup_expected_points: float | None = None

    def starters(self) -> list[str]:
        """Player ids in the starting lineup (empty slots skipped)."""
        return [str(p) for p in self.slots["player_id"].tolist() if p is not None and not (isinstance(p, float) and np.isnan(p))]

    def slot_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for slot, pid in zip(self.slots["slot"], self.slots["player_id"]):
            if pid is not None:
                out.setdefault(str(slot), []).append(str(pid))
        return out

    def summary(self) -> str:
        lines = [f"{r.slot:<11} {str(r.name or r.player_id):<24} {str(r.position):<4} {r.mean:6.1f}"
                 for r in self.slots.itertuples()]
        head = f"expected points {self.expected_points:.1f}"
        if self.win_prob is not None:
            head += f", P(win) {self.win_prob:.3f}"
        return "\n".join([head, *lines, *[f"note: {n}" for n in self.notes]])


# ---------------------------------------------------------------------------
# Core assignment
# ---------------------------------------------------------------------------

def eligibility_matrix(positions: Sequence[str], slots: Sequence[str], cfg: LeagueConfig) -> np.ndarray:
    """Boolean ``(n_players, n_slots)`` matrix: player ``i`` may fill slot ``j``."""
    elig_by_slot = {s: set(cfg.roster.eligible_positions(s)) for s in set(slots)}
    pos = [normalize_position(p) or str(p).upper() for p in positions]
    return np.array([[p in elig_by_slot[s] for s in slots] for p in pos], dtype=bool).reshape(len(pos), len(slots))


def assign_slots(values: np.ndarray, positions: Sequence[str], slots: Sequence[str], cfg: LeagueConfig,
                 elig: np.ndarray | None = None, locked: Iterable[tuple[int, str]] = (),
                 allowed: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Exact max-value assignment of players to starter slots.

    Returns ``(slot_index_per_player, total_value)`` where the slot index is
    ``-1`` for players left on the bench. ``locked`` is an iterable of
    ``(player_index, slot_name)`` pairs fixed before optimisation (raises
    ``ValueError`` if ineligible or the slot is unavailable); ``allowed`` is an
    optional boolean mask of players that may start.
    """
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    k, m = len(values), len(slots)
    assign = np.full(k, -1, dtype=int)
    if k == 0 or m == 0:
        return assign, 0.0
    if elig is None:
        elig = eligibility_matrix(positions, slots, cfg)
    elig = elig.copy()
    if allowed is not None:
        elig[~np.asarray(allowed, dtype=bool), :] = False
    free_players = np.ones(k, dtype=bool)
    free_slots = np.ones(m, dtype=bool)
    for pi, slot_name in locked:
        pi = int(pi)
        cands = [j for j in range(m) if free_slots[j] and slots[j] == slot_name]
        if not cands:
            raise ValueError(f"locked slot {slot_name!r} is not available")
        if not elig[pi, cands[0]]:
            raise ValueError(f"player index {pi} ({positions[pi]}) is not eligible for locked slot {slot_name!r}")
        if not free_players[pi]:
            raise ValueError(f"player index {pi} locked twice")
        assign[pi] = cands[0]
        free_players[pi] = False
        free_slots[cands[0]] = False
    fp = np.flatnonzero(free_players)
    fs = np.flatnonzero(free_slots)
    if len(fp) and len(fs):
        sub = elig[np.ix_(fp, fs)]
        cost = np.where(sub, -values[fp][:, None], BIG)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] < BIG / 2:
                assign[fp[r]] = fs[c]
    total = float(values[assign >= 0].sum())
    return assign, total


def _prep_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Normalise a set of ProjectionTable rows for one team-week."""
    df = rows.copy()
    for c in ("player_id", "position", "mean"):
        if c not in df.columns:
            raise ValueError(f"lineup rows need column {c!r}")
    for c, v in _ROW_DEFAULTS.items():
        if c not in df.columns:
            df[c] = v
    df["player_id"] = df["player_id"].astype(str)
    df["position"] = [normalize_position(p) or str(p).upper() for p in df["position"]]
    df["mean"] = pd.to_numeric(df["mean"], errors="coerce").fillna(0.0)
    df["p_play"] = pd.to_numeric(df["p_play"], errors="coerce").fillna(1.0)
    df = df.drop_duplicates("player_id", keep="first").reset_index(drop=True)
    return df


def _parse_locked(locked: Mapping[str, Any] | None, ids: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    if not locked:
        return out
    index = {pid: i for i, pid in enumerate(ids)}
    for slot, val in locked.items():
        pids = [val] if isinstance(val, str) else list(val)
        for pid in pids:
            if str(pid) not in index:
                raise ValueError(f"locked player {pid!r} is not on the roster rows")
            out.append((index[str(pid)], str(slot)))
    return out


def _build_frames(df: pd.DataFrame, assign: np.ndarray, slots: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    recs: list[dict[str, Any]] = []
    for j, slot in enumerate(slots):
        idx = np.flatnonzero(assign == j)
        if len(idx):
            r = df.iloc[int(idx[0])]
            recs.append({"slot": slot, **{c: r.get(c) for c in SLOT_COLS if c != "slot"}})
        else:
            recs.append({"slot": slot, **{c: None for c in SLOT_COLS if c != "slot"}, "mean": 0.0, "p_play": 0.0})
    slots_df = pd.DataFrame(recs, columns=SLOT_COLS)
    bench = df.loc[assign < 0, [c for c in SLOT_COLS if c != "slot"]].copy()
    bench.insert(0, "slot", "BN")
    bench = bench.sort_values("mean", ascending=False).reset_index(drop=True)
    return slots_df, bench


# ---------------------------------------------------------------------------
# Public optimiser
# ---------------------------------------------------------------------------

def optimize_lineup(roster_rows: pd.DataFrame, cfg: LeagueConfig, opp_rows: pd.DataFrame | None = None,
                    mode: str = "mean", n: int = 5000, rng: np.random.Generator | None = None,
                    corr: Any = None, locked: Mapping[str, Any] | None = None,
                    exclude: Iterable[str] = (), min_gain: float = 0.002, max_iter: int = 50) -> LineupResult:
    """Choose the best starting lineup from one team's ProjectionTable rows for a week.

    Parameters
    ----------
    roster_rows : rows (one per player) of the week's ProjectionTable for my roster.
        Players not present (bye / injured / no projection) simply cannot start.
    cfg : league config (slots + eligibility).
    opp_rows : opponent's roster rows (or starters) — required for ``mode="win_prob"``;
        the opponent is assumed to start its mean-optimal lineup.
    mode : ``"mean"`` (exact expected points) or ``"win_prob"`` (local search on P(win)).
    n : Monte Carlo sample size for win-prob mode.
    rng : numpy Generator (win-prob mode; ``None`` -> seeded default).
    corr : correlation spec passed to ``ff.engine.simulate.sample_scores``
        (``None`` -> literature defaults, ``{}`` -> independent, or a matrix).
    locked : ``{slot_name: player_id | [player_ids]}`` forced starters.
    exclude : player ids that must not start.
    min_gain : minimum P(win) improvement to accept a swap (win-prob mode).
    """
    df = _prep_rows(roster_rows)
    excl = {str(x) for x in exclude}
    slots = list(cfg.roster.starter_slots())
    ids = df["player_id"].tolist()
    positions = df["position"].tolist()
    values = df["mean"].to_numpy(dtype=float)
    allowed = ~df["player_id"].isin(excl).to_numpy()
    locked_pairs = _parse_locked(locked, ids)
    for pi, _ in locked_pairs:
        allowed[pi] = True
    elig = eligibility_matrix(positions, slots, cfg)
    notes: list[str] = []
    assign, total = assign_slots(values, positions, slots, cfg, elig=elig, locked=locked_pairs, allowed=allowed)
    for j, slot in enumerate(slots):
        if not (assign == j).any():
            notes.append(f"no eligible player for slot {slot}")
    if mode == "mean" or opp_rows is None:
        if mode != "mean":
            notes.append("win_prob mode needs opp_rows; returned the mean-optimal lineup")
        slots_df, bench = _build_frames(df, assign, slots)
        return LineupResult(slots_df, bench, total, None, notes, mode="mean", mean_lineup_expected_points=total)
    if mode != "win_prob":
        raise ValueError(f"unknown mode {mode!r}")
    return _optimize_win_prob(df, cfg, opp_rows, assign, total, slots, elig, allowed, locked_pairs, notes,
                              n=n, rng=rng, corr=corr, min_gain=min_gain, max_iter=max_iter)


def _optimize_win_prob(df: pd.DataFrame, cfg: LeagueConfig, opp_rows: pd.DataFrame, assign: np.ndarray, total: float,
                       slots: list[str], elig: np.ndarray, allowed: np.ndarray, locked_pairs: list[tuple[int, str]],
                       notes: list[str], *, n: int, rng: np.random.Generator | None, corr: Any,
                       min_gain: float, max_iter: int) -> LineupResult:
    from ff.engine.simulate import sample_scores  # local import: simulate imports this module

    rng = np.random.default_rng(20260901) if rng is None else rng
    opp = _prep_rows(opp_rows)
    opp_res = optimize_lineup(opp, cfg, mode="mean")
    opp_start = opp[opp["player_id"].isin(opp_res.starters())]
    opp_start = opp_start[~opp_start["player_id"].isin(df["player_id"])]
    k = len(df)
    joint = pd.concat([df, opp_start], ignore_index=True)
    scores = sample_scores(joint, n, rng, corr=corr)
    col = scores[:, :k]
    opp_total = scores[:, k:].sum(axis=1) if scores.shape[1] > k else np.zeros(n)
    positions = df["position"].tolist()
    values = df["mean"].to_numpy(dtype=float)
    locked_idx = {pi for pi, _ in locked_pairs}

    def pwin(my_total: np.ndarray) -> float:
        return float(np.mean(my_total > opp_total) + 0.5 * np.mean(my_total == opp_total))

    starters = set(int(i) for i in np.flatnonzero(assign >= 0))
    my_total = col[:, sorted(starters)].sum(axis=1) if starters else np.zeros(n)
    p_cur = pwin(my_total)
    p_mean_lineup = p_cur
    mean_lineup_points = total
    my_exp = float(values[sorted(starters)].sum()) if starters else 0.0
    opp_exp = float(opp_res.expected_points)
    edge = my_exp - opp_exp
    if edge < -1.0:
        notes.append(f"underdog (E[me]={my_exp:.1f} vs E[opp]={opp_exp:.1f}): prefer high-variance starters "
                     "(boom/bust WR3, game-stack with my QB, avoid players correlated with the opponent's lineup)")
    elif edge > 1.0:
        notes.append(f"favourite (E[me]={my_exp:.1f} vs E[opp]={opp_exp:.1f}): prefer consistent floor plays "
                     "and players positively correlated with the opponent's starters")
    else:
        notes.append(f"toss-up (E[me]={my_exp:.1f} vs E[opp]={opp_exp:.1f}): expected points dominate; "
                     "correlation with the opponent's lineup breaks ties")
    n_swaps = 0
    for _ in range(max_iter):
        best_gain, best_move = 0.0, None
        bench_idx = [b for b in range(k) if b not in starters and allowed[b]]
        for s in sorted(starters):
            if s in locked_idx:
                continue
            for b in bench_idx:
                cand_total = my_total - col[:, s] + col[:, b]
                p = pwin(cand_total)
                gain = p - p_cur
                if gain <= max(best_gain, min_gain):
                    continue
                new_set = (starters - {s}) | {b}
                if not _feasible(new_set, positions, slots, cfg, elig, locked_pairs):
                    continue
                best_gain, best_move = gain, (s, b, p, cand_total)
        if best_move is None:
            break
        s, b, p, cand_total = best_move
        notes.append(f"swap {df.at[s, 'name'] or df.at[s, 'player_id']} -> {df.at[b, 'name'] or df.at[b, 'player_id']}: "
                     f"P(win) {p_cur:.3f} -> {p:.3f} (E[pts] {values[s]:.1f} -> {values[b]:.1f})")
        starters = (starters - {s}) | {b}
        my_total, p_cur = cand_total, p
        n_swaps += 1
    if n_swaps == 0:
        notes.append("mean-optimal lineup is already win-probability optimal (no single swap gains > "
                     f"{min_gain:.3f})")
    mask = np.zeros(k, dtype=bool)
    mask[sorted(starters)] = True
    final_assign, exp_pts = assign_slots(values, positions, slots, cfg, elig=elig, locked=locked_pairs, allowed=mask)
    slots_df, bench = _build_frames(df, final_assign, slots)
    return LineupResult(slots_df, bench, exp_pts, p_cur, notes, mode="win_prob", opp_expected_points=opp_exp,
                        mean_lineup_win_prob=p_mean_lineup, mean_lineup_expected_points=mean_lineup_points)


def _feasible(player_set: set[int], positions: Sequence[str], slots: Sequence[str], cfg: LeagueConfig,
              elig: np.ndarray, locked_pairs: list[tuple[int, str]]) -> bool:
    """Can every player in ``player_set`` be assigned to a distinct eligible slot?"""
    mask = np.zeros(len(positions), dtype=bool)
    mask[list(player_set)] = True
    ones = np.ones(len(positions))
    try:
        assign, total = assign_slots(ones, positions, slots, cfg, elig=elig, locked=locked_pairs, allowed=mask)
    except ValueError:
        return False
    return int(round(total)) == len(player_set)


# ---------------------------------------------------------------------------
# Delta report
# ---------------------------------------------------------------------------

def lineup_delta_report(current_slots: pd.DataFrame | Mapping[str, Any] | Sequence[str],
                        optimal: LineupResult | pd.DataFrame) -> pd.DataFrame:
    """Changes needed to move from the current lineup to ``optimal``.

    ``current_slots`` may be a DataFrame with ``slot, player_id`` (e.g. a team's
    ``LeagueSnapshot.rosters`` rows; bench/IR rows are ignored), a
    ``{slot: player_id | [ids]}`` mapping, or a plain sequence of starter ids
    (then only start/bench actions are reported). Returns a DataFrame
    ``[action, player_id, name, position, from_slot, to_slot, mean]`` with
    ``action`` in ``{'start', 'bench', 'move'}``; empty when nothing changes.
    """
    opt = optimal.slots if isinstance(optimal, LineupResult) else optimal
    opt = opt[opt["player_id"].notna()]
    opt_slot = {str(p): str(s) for p, s in zip(opt["player_id"], opt["slot"])}
    info = {str(r["player_id"]): r for _, r in opt.iterrows()}
    cur_slot: dict[str, str | None] = {}
    if isinstance(current_slots, LineupResult):
        current_slots = current_slots.slots[current_slots.slots["player_id"].notna()]
    if isinstance(current_slots, pd.DataFrame):
        for _, r in current_slots.iterrows():
            slot = r.get("slot")
            if slot is None or (isinstance(slot, float) and np.isnan(slot)) or str(slot) in NON_LINEUP_SLOTS:
                continue
            cur_slot[str(r["player_id"])] = str(slot)
    elif isinstance(current_slots, Mapping):
        for slot, val in current_slots.items():
            for pid in ([val] if isinstance(val, str) else list(val)):
                cur_slot[str(pid)] = str(slot)
    else:
        for pid in current_slots:
            cur_slot[str(pid)] = None
    bench_info = None
    if isinstance(optimal, LineupResult):
        bench_info = {str(r["player_id"]): r for _, r in optimal.bench.iterrows()}
    recs: list[dict[str, Any]] = []
    for pid, slot in opt_slot.items():
        if pid not in cur_slot:
            r = info[pid]
            recs.append({"action": "start", "player_id": pid, "name": r.get("name"), "position": r.get("position"),
                         "from_slot": "BN", "to_slot": slot, "mean": float(r.get("mean", 0.0) or 0.0)})
        elif cur_slot[pid] is not None and cur_slot[pid] != slot:
            r = info[pid]
            recs.append({"action": "move", "player_id": pid, "name": r.get("name"), "position": r.get("position"),
                         "from_slot": cur_slot[pid], "to_slot": slot, "mean": float(r.get("mean", 0.0) or 0.0)})
    for pid, slot in cur_slot.items():
        if pid not in opt_slot:
            r = bench_info.get(pid) if bench_info is not None else None
            recs.append({"action": "bench", "player_id": pid, "name": None if r is None else r.get("name"),
                         "position": None if r is None else r.get("position"), "from_slot": slot or "?",
                         "to_slot": "BN", "mean": 0.0 if r is None else float(r.get("mean", 0.0) or 0.0)})
    cols = ["action", "player_id", "name", "position", "from_slot", "to_slot", "mean"]
    out = pd.DataFrame(recs, columns=cols)
    order = {"start": 0, "move": 1, "bench": 2}
    if len(out):
        out = out.assign(_o=out["action"].map(order)).sort_values(["_o", "mean"], ascending=[True, False]).drop(columns="_o")
    return out.reset_index(drop=True)


__all__ = ["BIG", "SLOT_COLS", "LineupResult", "eligibility_matrix", "assign_slots", "optimize_lineup",
           "lineup_delta_report"]
