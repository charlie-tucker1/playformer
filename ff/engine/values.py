"""Player valuation: replacement levels, VORP / VOLS, tiers and auction dollars.

Everything is a pure function of a season-long ProjectionTable (``week == 0``
rows, ``mean`` = expected season points, ``fppg`` = points per game played)
and a :class:`ff.config.LeagueConfig`.

Terminology
-----------
* **VOLS** – value over the *last starter*: points above the weakest player who
  would still start in a league where every team fields its best lineup.
* **VORP** – value over the *replacement player*: points above the best player
  who is realistically available on waivers, i.e. starters plus a share of the
  bench (``bench_weight``). VORP is what the draft engine maximises.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.schemas import POSITIONS, SKILL_POSITIONS

# Bench demand share by position for one-QB leagues (share of bench slots that
# typically go to each position); superflex leagues shift toward QB.
_BENCH_SHARE_1QB = {"QB": 0.10, "RB": 0.40, "WR": 0.38, "TE": 0.10, "K": 0.01, "DST": 0.01}
_BENCH_SHARE_SF = {"QB": 0.25, "RB": 0.33, "WR": 0.30, "TE": 0.10, "K": 0.01, "DST": 0.01}


@dataclass
class ValueSettings:
    bench_weight: float = 0.5        # fraction of bench slots counted toward replacement depth
    value_col: str = "mean"          # column used as "value" (season total points)
    min_auction: float = 1.0
    max_tiers: int = 10


# ---------------------------------------------------------------------------
# Starter demand
# ---------------------------------------------------------------------------

def _sorted_values(proj: pd.DataFrame, pos: str, value_col: str) -> np.ndarray:
    v = proj.loc[proj["position"] == pos, value_col].to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    return np.sort(v)[::-1]


def starter_demand(proj: pd.DataFrame, cfg: LeagueConfig, value_col: str = "mean") -> dict[str, int]:
    """Number of league-wide starters per position, allocating flex slots greedily
    to the position whose next-best player is most valuable (marginal fill)."""
    roster = cfg.roster
    teams = cfg.teams
    demand = {p: roster.dedicated_starters().get(p, 0) * teams for p in POSITIONS}
    values = {p: _sorted_values(proj, p, value_col) for p in POSITIONS}
    pointers = dict(demand)  # index of next-best player per position
    for slot, n in roster.flex_slots().items():
        eligible = [p for p in roster.eligible_positions(slot) if p in values]
        for _ in range(n * teams):
            best_pos, best_val = None, -np.inf
            for p in eligible:
                idx = pointers[p]
                val = values[p][idx] if idx < len(values[p]) else -np.inf
                if val > best_val:
                    best_pos, best_val = p, val
            if best_pos is None:
                break
            pointers[best_pos] += 1
            demand[best_pos] += 1
    return demand


def replacement_ranks(proj: pd.DataFrame, cfg: LeagueConfig, settings: ValueSettings | None = None) -> dict[str, int]:
    """Positional rank (1-indexed) of the replacement-level player."""
    settings = settings or ValueSettings()
    demand = starter_demand(proj, cfg, settings.value_col)
    bench_total = cfg.roster.bench_size() * cfg.teams * settings.bench_weight
    share = _BENCH_SHARE_SF if cfg.is_superflex() else _BENCH_SHARE_1QB
    ranks = {}
    for p in POSITIONS:
        extra = bench_total * share.get(p, 0.0)
        ranks[p] = int(round(demand.get(p, 0) + extra)) + 1
    return ranks


def replacement_levels(proj: pd.DataFrame, cfg: LeagueConfig, settings: ValueSettings | None = None) -> dict[str, float]:
    """Replacement-level value (in ``value_col`` units) per position."""
    settings = settings or ValueSettings()
    ranks = replacement_ranks(proj, cfg, settings)
    out = {}
    for p in POSITIONS:
        vals = _sorted_values(proj, p, settings.value_col)
        if len(vals) == 0:
            out[p] = 0.0
            continue
        idx = min(ranks[p], len(vals)) - 1
        out[p] = float(vals[idx])
    return out


def last_starter_levels(proj: pd.DataFrame, cfg: LeagueConfig, value_col: str = "mean") -> dict[str, float]:
    demand = starter_demand(proj, cfg, value_col)
    out = {}
    for p in POSITIONS:
        vals = _sorted_values(proj, p, value_col)
        if len(vals) == 0:
            out[p] = 0.0
            continue
        idx = min(max(demand.get(p, 0), 1), len(vals)) - 1
        out[p] = float(vals[idx])
    return out


# ---------------------------------------------------------------------------
# Tiers (Jenks natural breaks on a 1-D sorted array)
# ---------------------------------------------------------------------------

def jenks_tiers(values: np.ndarray, max_tiers: int = 10, min_per_tier: int = 2, gvf_target: float = 0.985) -> np.ndarray:
    """Assign tier labels (1 = best) to a descending-sorted 1-D array using
    natural breaks; the number of tiers is chosen by a goodness-of-fit elbow."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n <= min_per_tier:
        return np.ones(n, dtype=int)
    kmax = int(max(1, min(max_tiers, n // min_per_tier)))
    x = -v  # ascending
    # prefix sums for O(1) segment SSE
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def sse(i: int, j: int) -> float:  # segment [i, j)
        m = j - i
        s = cs[j] - cs[i]
        return float(cs2[j] - cs2[i] - s * s / m)

    INF = float("inf")
    dp = np.full((kmax + 1, n + 1), INF)
    back = np.zeros((kmax + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, kmax + 1):
        for j in range(k * min_per_tier, n + 1):
            best, arg = INF, 0
            for i in range((k - 1) * min_per_tier, j - min_per_tier + 1):
                if dp[k - 1, i] == INF:
                    continue
                c = dp[k - 1, i] + sse(i, j)
                if c < best:
                    best, arg = c, i
            dp[k, j] = best
            back[k, j] = arg
    total = sse(0, n) if n > 1 else 0.0
    # choose k: smallest k whose goodness-of-variance-fit >= target, else kmax
    best_k = 1
    for k in range(1, kmax + 1):
        if dp[k, n] == INF:
            break
        gvf = 1.0 - dp[k, n] / total if total > 0 else 1.0
        best_k = k
        if gvf >= gvf_target:
            break
    labels = np.zeros(n, dtype=int)
    j = n
    for k in range(best_k, 0, -1):
        i = back[k, j]
        labels[i:j] = k
        j = i
    return labels


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def add_value_columns(proj: pd.DataFrame, cfg: LeagueConfig, settings: ValueSettings | None = None) -> pd.DataFrame:
    """Return ``proj`` with ``pos_rank, vols, vorp, overall_rank, tier, auction_value``.

    ``auction_value`` distributes the league's total budget: every roster spot is
    worth at least ``min_auction`` and the remaining dollars are split in
    proportion to positive VORP among the top ``roster_size * teams`` players.
    """
    settings = settings or ValueSettings()
    vc = settings.value_col
    out = proj.copy()
    out = out[out["position"].isin(POSITIONS)].copy()
    out[vc] = pd.to_numeric(out[vc], errors="coerce").fillna(0.0)
    repl = replacement_levels(out, cfg, settings)
    last = last_starter_levels(out, cfg, vc)
    out["pos_rank"] = out.groupby("position")[vc].rank(ascending=False, method="first").astype(int)
    out["replacement_value"] = out["position"].map(repl).astype(float)
    out["vorp"] = out[vc] - out["replacement_value"]
    out["vols"] = out[vc] - out["position"].map(last).astype(float)
    out = out.sort_values(["vorp", vc], ascending=False).reset_index(drop=True)
    out["overall_rank"] = np.arange(1, len(out) + 1)
    # tiers per position on the value column (top 60 skill / top 24 K-DST)
    out["tier"] = 0
    for p, g in out.groupby("position"):
        limit = 72 if p in SKILL_POSITIONS else 24
        g = g.sort_values(vc, ascending=False)
        head = g.head(limit)
        labels = jenks_tiers(head[vc].to_numpy(), max_tiers=settings.max_tiers)
        out.loc[head.index, "tier"] = labels
        if len(g) > limit:
            out.loc[g.index[limit:], "tier"] = int(labels.max()) + 1 if len(labels) else 1
    # auction values
    roster_spots = cfg.roster.roster_size() * cfg.teams
    total_budget = float(cfg.draft.budget) * cfg.teams
    surplus = max(total_budget - settings.min_auction * roster_spots, 0.0)
    pos_vorp = out["vorp"].clip(lower=0.0)
    top = out.head(roster_spots)
    denom = float(pos_vorp.loc[top.index].sum())
    out["auction_value"] = settings.min_auction + (surplus * pos_vorp / denom if denom > 0 else 0.0)
    out.loc[~out.index.isin(top.index), "auction_value"] = settings.min_auction
    out["auction_value"] = out["auction_value"].round(0).clip(lower=settings.min_auction)
    return out


def positional_scarcity(proj: pd.DataFrame, cfg: LeagueConfig, settings: ValueSettings | None = None) -> pd.DataFrame:
    """Summary table: starters, replacement rank/value and the drop-off curve per position."""
    settings = settings or ValueSettings()
    demand = starter_demand(proj, cfg, settings.value_col)
    ranks = replacement_ranks(proj, cfg, settings)
    levels = replacement_levels(proj, cfg, settings)
    rows = []
    for p in POSITIONS:
        vals = _sorted_values(proj, p, settings.value_col)
        rows.append({
            "position": p, "starters": demand.get(p, 0), "replacement_rank": ranks[p],
            "replacement_value": round(levels[p], 1),
            "top1": round(float(vals[0]), 1) if len(vals) else np.nan,
            "top12_avg": round(float(vals[:12].mean()), 1) if len(vals) else np.nan,
            "drop_top1_to_12": round(float(vals[0] - vals[min(11, len(vals) - 1)]), 1) if len(vals) else np.nan,
        })
    return pd.DataFrame(rows)


__all__ = [
    "ValueSettings", "starter_demand", "replacement_ranks", "replacement_levels", "last_starter_levels",
    "jenks_tiers", "add_value_columns", "positional_scarcity",
]
