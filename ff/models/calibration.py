"""Samplable per-player distributions from projection rows + residual correlations.

A ProjectionTable row (``ff.schemas.PROJ_COLS``) carries ``p_play`` and the
quantiles ``q10..q90`` *of fantasy points given the player plays*, plus an
unconditional ``mean`` / ``sd``.  This module turns such a row into a
:class:`Distribution`:

* with probability ``1 - p_play`` the score is exactly 0 (inactive / DNP);
* otherwise the score follows a continuous distribution whose quantile
  function is a **monotone PCHIP** interpolant through
  ``(0.10, q10) … (0.90, q90)`` and whose tails (``u < 0.10`` / ``u > 0.90``)
  are **linear in the normal-quantile domain**: ``Q(u) = q10 + s_lo * (z(u) - z(0.10))``
  where the slope ``s`` blends the row's (conditional) standard deviation with
  the local slope of the quantiles, so a thin/heavy upper tail is respected.
* scores are clipped at a position floor (0 for RB/WR/TE; QB, K and DST may go
  negative down to :data:`POSITION_FLOORS`).

Everything is vectorised: :func:`build_quantile_params` pre-computes the
interpolants for a whole table and :func:`ppf_matrix` maps a ``(n_sims, n_players)``
uniform matrix to scores with pure numpy (used by the Gaussian-copula
simulator in ``ff.engine.simulate``).

The second half of the module deals with **residual correlations** between
players in the same NFL game (same team / opposing team) which drive the
copula: :data:`DEFAULT_CORRELATIONS` (literature values),
:func:`estimate_residual_correlations` (from standardized model residuals),
:func:`shrink_correlations` and :func:`build_correlation_matrix` (PSD fix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, NamedTuple

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ff.utils import get_logger

log = get_logger(__name__)

QUANTILE_COLS: list[str] = ["q10", "q25", "q50", "q75", "q90"]
QUANTILE_LEVELS: np.ndarray = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
Z_LEVELS: np.ndarray = ndtri(QUANTILE_LEVELS)

#: Lowest attainable score by position (points). Skill positions cannot go
#: below 0 in practice (a lost fumble costs -2 but almost always comes with
#: positive yardage); QBs, kickers and defenses can post negative weeks.
POSITION_FLOORS: dict[str, float] = {"QB": -10.0, "K": -6.0, "DST": -12.0}
DEFAULT_FLOOR: float = 0.0

#: Weight of the row's conditional sd (vs the local quantile slope) in the tail slopes.
TAIL_SD_WEIGHT: float = 0.5
_EPS_U = 1e-12


# ---------------------------------------------------------------------------
# Quantile hygiene
# ---------------------------------------------------------------------------

def _floors_for(positions: pd.Series | np.ndarray | None, n: int, floor: float | None,
                position_floors: Mapping[str, float]) -> np.ndarray:
    """Per-row floor: explicit ``floor`` if given, else position-specific, else 0."""
    if floor is not None:
        return np.full(n, float(floor))
    if positions is None:
        return np.full(n, DEFAULT_FLOOR)
    pos = pd.Series(np.asarray(positions, dtype=object)).astype(str).str.upper()
    return pos.map(lambda p: float(position_floors.get(p, DEFAULT_FLOOR))).to_numpy(dtype=float)


def fix_quantiles(df: pd.DataFrame, floor: float | None = None,
                  position_floors: Mapping[str, float] = POSITION_FLOORS) -> pd.DataFrame:
    """Return a copy with valid quantile columns.

    * missing quantiles are filled from ``mean_if_play`` (or ``mean / p_play``)
      and ``sd`` with a normal approximation;
    * crossing quantiles are repaired by sorting each row (``q10<=q25<=…<=q90``);
    * every quantile is clipped at the row's floor: ``floor`` if given, else the
      position floor (:data:`POSITION_FLOORS`; 0 for RB/WR/TE, so ``q10 >= 0``
      for skill players), else 0;
    * ``sd`` is made strictly positive.
    """
    out = df.copy()
    n = len(out)
    for c in QUANTILE_COLS + ["p_play", "mean", "mean_if_play", "sd"]:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    p = out["p_play"].fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=float)
    out["p_play"] = p
    mean = out["mean"].to_numpy(dtype=float)
    mip = out["mean_if_play"].to_numpy(dtype=float)
    mip = np.where(np.isnan(mip), mean / np.maximum(p, 1e-6), mip)
    mip = np.where(np.isnan(mip), 0.0, mip)
    out["mean_if_play"] = mip
    out["mean"] = np.where(np.isnan(mean), p * mip, mean)
    sd = out["sd"].to_numpy(dtype=float)
    sd = np.where(np.isnan(sd) | (sd <= 0), 0.45 * np.abs(mip) + 1.0, sd)
    out["sd"] = np.maximum(sd, 1e-6)
    q = out[QUANTILE_COLS].to_numpy(dtype=float)
    if np.isnan(q).any():
        sd_play = _conditional_sd(p, mip, out["sd"].to_numpy(dtype=float), q)
        approx = mip[:, None] + sd_play[:, None] * Z_LEVELS[None, :]
        q = np.where(np.isnan(q), approx, q)
    q = np.sort(q, axis=1)
    floors = _floors_for(out["position"] if "position" in out.columns else None, n, floor, position_floors)
    q = np.maximum(q, floors[:, None])
    out[QUANTILE_COLS] = q
    return out


def _conditional_sd(p: np.ndarray, mean_if_play: np.ndarray, sd: np.ndarray, q: np.ndarray | None) -> np.ndarray:
    """Standard deviation of fp *given the player plays*.

    Unconditional ``X = B·Y`` with ``B~Bern(p)`` gives
    ``Var(X) = p·Var(Y) + p(1-p)·E[Y]^2`` so ``Var(Y) = (Var(X) - p(1-p)E[Y]^2)/p``.
    When that is not positive (inconsistent inputs) fall back to the
    quantile-implied sd ``(q90-q10) / 2.563``.
    """
    p = np.clip(p, 1e-6, 1.0)
    var_y = (sd ** 2 - p * (1 - p) * mean_if_play ** 2) / p
    out = np.sqrt(np.maximum(var_y, 0.0))
    if q is not None:
        qsd = (q[:, -1] - q[:, 0]) / (Z_LEVELS[-1] - Z_LEVELS[0])
        qsd = np.where(np.isnan(qsd), np.nan, qsd)
        bad = ~(var_y > 1e-8) | np.isnan(var_y)
        out = np.where(bad & ~np.isnan(qsd), qsd, out)
    out = np.where(np.isnan(out) | (out <= 0), 0.45 * np.abs(mean_if_play) + 1.0, out)
    return out


# ---------------------------------------------------------------------------
# Vectorised monotone quantile functions
# ---------------------------------------------------------------------------

def _pchip_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch–Carlson shape-preserving derivatives (matches scipy's PchipInterpolator).

    ``x`` has shape ``(m,)`` (increasing knots), ``y`` shape ``(k, m)``; returns ``(k, m)``.
    """
    hk = np.diff(x)                                   # (m-1,)
    mk = np.diff(y, axis=1) / hk[None, :]             # (k, m-1)
    k, m = y.shape
    d = np.zeros((k, m))
    smk = np.sign(mk)
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = 2 * hk[1:] + hk[:-1]
        w2 = hk[1:] + 2 * hk[:-1]
        whmean = (w1[None, :] / mk[:, :-1] + w2[None, :] / mk[:, 1:]) / (w1 + w2)[None, :]
        interior = 1.0 / whmean
    cond = (smk[:, 1:] != smk[:, :-1]) | (mk[:, 1:] == 0) | (mk[:, :-1] == 0)
    d[:, 1:-1] = np.where(cond, 0.0, interior)
    d[:, 0] = _pchip_edge(hk[0], hk[1], mk[:, 0], mk[:, 1])
    d[:, -1] = _pchip_edge(hk[-1], hk[-2], mk[:, -1], mk[:, -2])
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def _pchip_edge(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    mask = np.sign(d) != np.sign(m0)
    mask2 = (np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3.0 * np.abs(m0))
    d = np.where(mask, 0.0, d)
    d = np.where(~mask & mask2, 3.0 * m0, d)
    return d


@dataclass
class QuantileParams:
    """Vectorised description of ``k`` player distributions (see :func:`build_quantile_params`)."""

    y: np.ndarray            # (k, 5) quantile values at QUANTILE_LEVELS (fp | plays)
    d: np.ndarray            # (k, 5) PCHIP derivatives dQ/du at the knots
    slope_lo: np.ndarray     # (k,) tail slope below q10 in the z-domain
    slope_hi: np.ndarray     # (k,) tail slope above q90 in the z-domain
    p_play: np.ndarray       # (k,)
    floor: np.ndarray        # (k,) lowest attainable score
    player_ids: np.ndarray | None = None

    @property
    def k(self) -> int:
        return int(self.y.shape[0])

    def subset(self, idx: np.ndarray | list[int]) -> "QuantileParams":
        idx = np.asarray(idx)
        return QuantileParams(self.y[idx], self.d[idx], self.slope_lo[idx], self.slope_hi[idx],
                              self.p_play[idx], self.floor[idx],
                              None if self.player_ids is None else self.player_ids[idx])


def build_quantile_params(rows: pd.DataFrame, floor: float | None = None,
                          position_floors: Mapping[str, float] = POSITION_FLOORS,
                          tail_sd_weight: float = TAIL_SD_WEIGHT) -> QuantileParams:
    """Pre-compute PCHIP interpolants + tail slopes for every row of a ProjectionTable."""
    fixed = fix_quantiles(rows, floor=floor, position_floors=position_floors)
    y = fixed[QUANTILE_COLS].to_numpy(dtype=float)
    p = fixed["p_play"].to_numpy(dtype=float)
    mip = fixed["mean_if_play"].to_numpy(dtype=float)
    sd = fixed["sd"].to_numpy(dtype=float)
    k = len(fixed)
    if k == 0:
        z = np.zeros((0, 5))
        return QuantileParams(z, z, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.array([], dtype=object))
    d = _pchip_derivatives(QUANTILE_LEVELS, y)
    sd_play = _conditional_sd(p, mip, sd, y)
    local_lo = (y[:, 1] - y[:, 0]) / (Z_LEVELS[1] - Z_LEVELS[0])
    local_hi = (y[:, 4] - y[:, 3]) / (Z_LEVELS[4] - Z_LEVELS[3])
    spread = y[:, 4] - y[:, 0]
    w = float(tail_sd_weight)
    slope_lo = np.maximum(w * sd_play + (1 - w) * local_lo, 0.05 * spread)
    slope_hi = np.maximum(w * sd_play + (1 - w) * local_hi, 0.05 * spread)
    degenerate = spread < 1e-9
    slope_lo = np.where(degenerate, 0.0, slope_lo)
    slope_hi = np.where(degenerate, 0.0, slope_hi)
    floors = _floors_for(fixed["position"] if "position" in fixed.columns else None, k, floor, position_floors)
    ids = fixed["player_id"].to_numpy(dtype=object) if "player_id" in fixed.columns else None
    return QuantileParams(y, d, slope_lo, slope_hi, p, floors, ids)


def ppf_continuous(params: QuantileParams, V: np.ndarray) -> np.ndarray:
    """Quantile function of fp *given the player plays* for a ``(n, k)`` matrix of uniforms."""
    V = np.asarray(V, dtype=float)
    squeeze = V.ndim == 1
    if squeeze:
        V = V[None, :]
    n, k = V.shape
    if k != params.k:
        raise ValueError(f"V has {k} columns but params describe {params.k} players")
    V = np.clip(V, _EPS_U, 1 - _EPS_U)
    x = QUANTILE_LEVELS
    cols = np.arange(k)[None, :]
    seg = np.clip(np.searchsorted(x, V, side="right") - 1, 0, len(x) - 2)
    h = (x[1:] - x[:-1])[seg]
    t = (V - x[seg]) / h
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    y0 = params.y[cols, seg]
    y1 = params.y[cols, seg + 1]
    d0 = params.d[cols, seg]
    d1 = params.d[cols, seg + 1]
    Q = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
    lo = V < x[0]
    hi = V > x[-1]
    if lo.any() or hi.any():
        z = ndtri(V)
        Q = np.where(lo, params.y[:, 0][None, :] + params.slope_lo[None, :] * (z - Z_LEVELS[0]), Q)
        Q = np.where(hi, params.y[:, -1][None, :] + params.slope_hi[None, :] * (z - Z_LEVELS[-1]), Q)
    Q = np.maximum(Q, params.floor[None, :])
    return Q[0] if squeeze else Q


def ppf_mixture(params: QuantileParams, U: np.ndarray) -> np.ndarray:
    """Mixture quantile transform: ``U < 1 - p_play`` -> 0, else continuous ppf of the rescaled uniform.

    The transform is monotone in ``U`` (so it composes with a Gaussian copula)
    and its image has exactly the mixture distribution.
    """
    U = np.asarray(U, dtype=float)
    squeeze = U.ndim == 1
    if squeeze:
        U = U[None, :]
    p = params.p_play[None, :]
    inactive = U < (1.0 - p)
    V = (U - (1.0 - p)) / np.maximum(p, 1e-12)
    V = np.where(inactive, 0.5, V)
    scores = ppf_continuous(params, V)
    scores = np.where(inactive, 0.0, scores)
    return scores[0] if squeeze else scores


def ppf_matrix(proj_rows: pd.DataFrame, U: np.ndarray, params: QuantileParams | None = None) -> np.ndarray:
    """Map an ``(n_sims, n_players)`` uniform matrix to fantasy points (numpy only).

    Column ``j`` of ``U`` corresponds to row ``j`` of ``proj_rows``. Pass
    ``params`` (from :func:`build_quantile_params`) to skip re-building the
    interpolants when sampling the same rows repeatedly.
    """
    if params is None:
        params = build_quantile_params(proj_rows)
    return ppf_mixture(params, U)


def moments(params: QuantileParams, n_grid: int = 2001, z_max: float = 6.0) -> pd.DataFrame:
    """Numerically integrate each distribution: columns ``mean_if_play, sd_if_play, mean, sd``.

    Integration is done in the normal-quantile domain (``E[Y] = ∫ Q(Φ(z)) φ(z) dz``)
    with the trapezoid rule, which handles the linear-in-z tails accurately.
    """
    z = np.linspace(-z_max, z_max, n_grid)
    v = ndtr(z)
    w = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    V = np.repeat(v[:, None], params.k, axis=1)
    Q = ppf_continuous(params, V)                       # (n_grid, k)
    dz = z[1] - z[0]
    wq = w[:, None] * Q
    m = np.trapezoid(wq, dx=dz, axis=0)
    m2 = np.trapezoid(w[:, None] * Q * Q, dx=dz, axis=0)
    var_y = np.maximum(m2 - m * m, 0.0)
    p = params.p_play
    mean = p * m
    var = p * var_y + p * (1 - p) * m * m
    return pd.DataFrame({"mean_if_play": m, "sd_if_play": np.sqrt(var_y), "mean": mean, "sd": np.sqrt(var)})


# ---------------------------------------------------------------------------
# Single-row convenience wrapper
# ---------------------------------------------------------------------------

class Distribution:
    """Samplable distribution of one player's weekly fantasy points.

    ``Distribution.from_row(row)`` where ``row`` is a ProjectionTable row
    (``pd.Series`` or dict). ``ppf(u)`` is the mixture quantile transform
    (``u < 1 - p_play`` -> 0), ``sample(n, rng)`` draws iid scores, ``mean()``
    and ``sd()`` are the unconditional moments, ``cdf(x)`` is ``P(X <= x)``.
    """

    def __init__(self, params: QuantileParams, position: str | None = None, player_id: str | None = None):
        if params.k != 1:
            raise ValueError("Distribution wraps exactly one row; use QuantileParams for batches")
        self.params = params
        self.position = position
        self.player_id = player_id
        self._moments: pd.Series | None = None

    @classmethod
    def from_row(cls, row: pd.Series | Mapping[str, Any], floor: float | None = None,
                 position_floors: Mapping[str, float] = POSITION_FLOORS) -> "Distribution":
        d = dict(row) if not isinstance(row, pd.Series) else row.to_dict()
        df = pd.DataFrame([d])
        params = build_quantile_params(df, floor=floor, position_floors=position_floors)
        return cls(params, position=d.get("position"), player_id=d.get("player_id"))

    # ---------------------------------------------------------------- props
    @property
    def p_play(self) -> float:
        return float(self.params.p_play[0])

    @property
    def floor(self) -> float:
        return float(self.params.floor[0])

    @property
    def quantiles(self) -> dict[str, float]:
        return {c: float(v) for c, v in zip(QUANTILE_COLS, self.params.y[0])}

    # -------------------------------------------------------------- methods
    def ppf(self, u: float | np.ndarray) -> float | np.ndarray:
        """Mixture quantile transform (monotone in ``u``)."""
        arr = np.atleast_1d(np.asarray(u, dtype=float))
        out = ppf_mixture(self.params, arr[:, None])[:, 0]
        return float(out[0]) if np.isscalar(u) or np.ndim(u) == 0 else out

    def ppf_if_play(self, u: float | np.ndarray) -> float | np.ndarray:
        """Quantile function of fp given the player is active."""
        arr = np.atleast_1d(np.asarray(u, dtype=float))
        out = ppf_continuous(self.params, arr[:, None])[:, 0]
        return float(out[0]) if np.isscalar(u) or np.ndim(u) == 0 else out

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.ppf(rng.random(int(n)))

    def _mom(self) -> pd.Series:
        if self._moments is None:
            self._moments = moments(self.params).iloc[0]
        return self._moments

    def mean(self) -> float:
        return float(self._mom()["mean"])

    def sd(self) -> float:
        return float(self._mom()["sd"])

    def mean_if_play(self) -> float:
        return float(self._mom()["mean_if_play"])

    def sd_if_play(self) -> float:
        return float(self._mom()["sd_if_play"])

    def cdf(self, x: float | np.ndarray, n_grid: int = 4001) -> float | np.ndarray:
        """``P(X <= x)`` by inverting the (monotone) mixture quantile transform on a grid."""
        u = np.linspace(_EPS_U, 1 - _EPS_U, n_grid)
        q = self.ppf(u)
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.searchsorted(q, xs, side="right") / n_grid
        out = np.clip(out, 0.0, 1.0)
        return float(out[0]) if np.ndim(x) == 0 else out

    def __repr__(self) -> str:
        return (f"Distribution(player_id={self.player_id!r}, position={self.position!r}, p_play={self.p_play:.2f}, "
                f"q={[round(float(v), 1) for v in self.params.y[0]]})")


# ---------------------------------------------------------------------------
# Residual correlations
# ---------------------------------------------------------------------------

RELATIONS = ("same_team", "opponent")
CorrKey = tuple[str, str, str]


class CorrEstimate(NamedTuple):
    corr: float
    n: int


#: Default within-game correlations of standardized weekly fantasy residuals.
#: Keys are ``(pos_a, pos_b, relation)`` with positions in sorted order
#: (``lookup_correlation`` handles either order). Values are consensus numbers
#: from the DFS / fantasy literature (Hermsmeyer / FantasyLabs / RotoGrinders
#: correlation studies and our own residual estimates): passing games tie the
#: QB to his receivers, backfields compete for touches, an offense's success
#: is the opposing DST's failure, and high-scoring games lift both QBs.
DEFAULT_CORRELATIONS: dict[CorrKey, float] = {
    # same team
    ("QB", "WR", "same_team"): 0.35,
    ("QB", "TE", "same_team"): 0.30,
    ("QB", "RB", "same_team"): 0.05,
    ("K", "QB", "same_team"): 0.10,
    ("DST", "QB", "same_team"): 0.05,
    ("RB", "RB", "same_team"): -0.15,
    ("WR", "WR", "same_team"): 0.00,
    ("RB", "WR", "same_team"): -0.05,
    ("TE", "WR", "same_team"): -0.05,
    ("RB", "TE", "same_team"): -0.05,
    ("TE", "TE", "same_team"): -0.10,
    ("K", "RB", "same_team"): 0.05,
    ("K", "WR", "same_team"): 0.05,
    ("K", "TE", "same_team"): 0.05,
    ("DST", "RB", "same_team"): 0.10,
    ("DST", "WR", "same_team"): 0.00,
    ("DST", "TE", "same_team"): 0.00,
    ("DST", "K", "same_team"): 0.10,
    ("QB", "QB", "same_team"): -0.50,   # only one plays meaningfully
    ("K", "K", "same_team"): -0.50,
    # opponents
    ("DST", "QB", "opponent"): -0.35,
    ("DST", "RB", "opponent"): -0.25,
    ("DST", "WR", "opponent"): -0.20,
    ("DST", "TE", "opponent"): -0.15,
    ("DST", "K", "opponent"): -0.10,
    ("DST", "DST", "opponent"): 0.05,
    ("QB", "QB", "opponent"): 0.20,
    ("QB", "WR", "opponent"): 0.10,
    ("QB", "TE", "opponent"): 0.08,
    ("QB", "RB", "opponent"): -0.05,
    ("WR", "WR", "opponent"): 0.05,
    ("TE", "WR", "opponent"): 0.03,
    ("RB", "WR", "opponent"): 0.00,
    ("RB", "TE", "opponent"): 0.00,
    ("RB", "RB", "opponent"): -0.05,
    ("TE", "TE", "opponent"): 0.03,
    ("K", "K", "opponent"): 0.00,
    ("K", "QB", "opponent"): 0.05,
    ("K", "RB", "opponent"): 0.00,
    ("K", "WR", "opponent"): 0.00,
    ("K", "TE", "opponent"): 0.00,
}


def _canonical_key(pos_a: str, pos_b: str, relation: str) -> CorrKey:
    a, b = sorted((str(pos_a).upper(), str(pos_b).upper()))
    return (a, b, relation)


def _corr_value(v: Any) -> float:
    if isinstance(v, CorrEstimate):
        return float(v.corr)
    if isinstance(v, Mapping):
        return float(v.get("corr", 0.0))
    if hasattr(v, "corr"):
        return float(v.corr)
    return float(v)


def lookup_correlation(corr: Mapping[CorrKey, Any] | None, pos_a: str, pos_b: str, relation: str,
                       default: float = 0.0) -> float:
    """Correlation for a position pair + relation, order-insensitive (``None`` -> defaults)."""
    table = DEFAULT_CORRELATIONS if corr is None else corr
    key = _canonical_key(pos_a, pos_b, relation)
    if key in table:
        return _corr_value(table[key])
    alt = (key[1], key[0], key[2])
    if alt in table:
        return _corr_value(table[alt])
    return default


def estimate_residual_correlations(residuals: pd.DataFrame, min_pairs: int = 30,
                                   max_abs: float = 0.8) -> dict[CorrKey, CorrEstimate]:
    """Estimate within-game residual correlations from standardized residuals.

    ``residuals`` needs columns ``season, week, game_id, team, opponent, position,
    player_id, z`` (``z`` = (actual - projected) / sd, one row per player-game).
    Players in the same game are paired; pairs on the same team get relation
    ``'same_team'``, pairs on opposite sides ``'opponent'``. Returns
    ``{(pos_a, pos_b, relation): CorrEstimate(corr, n)}`` with positions sorted
    and ``n`` the number of unordered player pairs. Pairs with fewer than
    ``min_pairs`` observations are dropped; estimates are clipped to ``±max_abs``.
    """
    req = ["season", "week", "game_id", "team", "opponent", "position", "player_id", "z"]
    missing = [c for c in req if c not in residuals.columns]
    if missing:
        raise ValueError(f"residuals missing columns {missing}")
    r = residuals[req].dropna(subset=["z", "game_id", "team", "position"]).copy()
    r["position"] = r["position"].astype(str).str.upper()
    r["z"] = r["z"].astype(float)
    keys = ["season", "week", "game_id"]
    pairs = r.merge(r, on=keys, suffixes=("_a", "_b"))
    pairs = pairs[pairs["player_id_a"] != pairs["player_id_b"]]
    same = pairs["team_a"] == pairs["team_b"]
    opp = (~same) & ((pairs["team_a"] == pairs["opponent_b"]) | (pairs["team_b"] == pairs["opponent_a"]))
    pairs = pairs[same | opp].copy()
    pairs["relation"] = np.where(pairs["team_a"] == pairs["team_b"], "same_team", "opponent")
    # canonical orientation: pos_a <= pos_b; same-position pairs appear in both orders (symmetric)
    keep = pairs["position_a"] <= pairs["position_b"]
    pairs = pairs[keep]
    out: dict[CorrKey, CorrEstimate] = {}
    for (pa, pb, rel), g in pairs.groupby(["position_a", "position_b", "relation"], sort=True):
        n_pairs = len(g) // 2 if pa == pb else len(g)
        if n_pairs < min_pairs or len(g) < 3:
            continue
        za, zb = g["z_a"].to_numpy(), g["z_b"].to_numpy()
        if za.std() < 1e-12 or zb.std() < 1e-12:
            continue
        rho = float(np.corrcoef(za, zb)[0, 1])
        rho = float(np.clip(rho, -max_abs, max_abs))
        out[(str(pa), str(pb), str(rel))] = CorrEstimate(rho, int(n_pairs))
    return out


def shrink_correlations(estimates: Mapping[CorrKey, CorrEstimate | float], prior: Mapping[CorrKey, float] | None = None,
                        k: float = 200.0) -> dict[CorrKey, float]:
    """Shrink estimated correlations toward ``prior`` (defaults) with weight ``n/(n+k)``.

    Keys present only in the prior are kept; estimates without a count are
    treated as ``n = k`` (50/50 blend).
    """
    prior = DEFAULT_CORRELATIONS if prior is None else prior
    out: dict[CorrKey, float] = {key: float(v) for key, v in prior.items()}
    for key, est in estimates.items():
        ckey = _canonical_key(*key)
        n = float(est.n) if isinstance(est, CorrEstimate) else float(k)
        rho = _corr_value(est)
        p0 = out.get(ckey, 0.0)
        w = n / (n + k)
        out[ckey] = w * rho + (1 - w) * p0
    return out


def nearest_psd(M: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Nearest correlation-like PSD matrix via eigenvalue clipping + unit-diagonal rescale."""
    M = np.asarray(M, dtype=float)
    M = 0.5 * (M + M.T)
    if M.shape[0] == 0:
        return M
    w, V = np.linalg.eigh(M)
    if w.min() >= min_eig:
        return M
    w = np.maximum(w, min_eig)
    M2 = (V * w) @ V.T
    d = np.sqrt(np.clip(np.diag(M2), 1e-12, None))
    M2 = M2 / d[:, None] / d[None, :]
    np.fill_diagonal(M2, 1.0)
    return 0.5 * (M2 + M2.T)


def build_correlation_matrix(players_df: pd.DataFrame, corr: Mapping[CorrKey, Any] | None = None,
                             min_eig: float = 1e-6) -> np.ndarray:
    """Correlation matrix (PSD, unit diagonal) for rows of ``players_df``.

    Needs columns ``player_id, position, team, opponent``. Two rows are
    correlated only when they are in the same NFL game: same team -> the
    ``'same_team'`` entry, ``team_i == opponent_j`` -> ``'opponent'``. Rows with
    a missing team/opponent only get same-team correlations if the team is known.
    ``corr=None`` uses :data:`DEFAULT_CORRELATIONS`; ``corr={}`` yields the identity.
    """
    n = len(players_df)
    C = np.eye(n)
    if n <= 1:
        return C
    table = DEFAULT_CORRELATIONS if corr is None else corr
    pos = players_df["position"].astype(str).str.upper().to_numpy(dtype=object)
    team = players_df["team"].astype(object).where(players_df["team"].notna(), None).to_numpy(dtype=object)
    opp_col = players_df["opponent"] if "opponent" in players_df.columns else pd.Series([None] * n, index=players_df.index)
    opp = opp_col.astype(object).where(opp_col.notna(), None).to_numpy(dtype=object)
    positions = sorted(set(pos))
    pidx = {p: i for i, p in enumerate(positions)}
    P = len(positions)
    same_tab = np.zeros((P, P))
    opp_tab = np.zeros((P, P))
    for a in positions:
        for b in positions:
            same_tab[pidx[a], pidx[b]] = lookup_correlation(table, a, b, "same_team")
            opp_tab[pidx[a], pidx[b]] = lookup_correlation(table, a, b, "opponent")
    pi = np.array([pidx[p] for p in pos])
    team_s = np.array([str(t) if t is not None else "" for t in team], dtype=object)
    opp_s = np.array([str(o) if o is not None else "" for o in opp], dtype=object)
    same = (team_s[:, None] == team_s[None, :]) & (team_s[:, None] != "")
    against = ((team_s[:, None] == opp_s[None, :]) | (opp_s[:, None] == team_s[None, :])) & (team_s[:, None] != "") & ~same
    C = np.where(same, same_tab[pi[:, None], pi[None, :]], 0.0)
    C = np.where(against, opp_tab[pi[:, None], pi[None, :]], C)
    np.fill_diagonal(C, 1.0)
    return nearest_psd(C, min_eig=min_eig)


def correlation_factor(C: np.ndarray, jitter: float = 1e-9) -> np.ndarray:
    """Matrix ``A`` with ``A @ A.T == C`` (Cholesky; eigen-factor fallback for singular inputs)."""
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    if n == 0:
        return C.copy()
    try:
        return np.linalg.cholesky(C + jitter * np.eye(n))
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        return V * np.sqrt(np.maximum(w, 0.0))


__all__ = [
    "QUANTILE_COLS", "QUANTILE_LEVELS", "POSITION_FLOORS", "DEFAULT_CORRELATIONS", "RELATIONS",
    "fix_quantiles", "QuantileParams", "build_quantile_params", "ppf_continuous", "ppf_mixture",
    "ppf_matrix", "moments", "Distribution", "CorrEstimate", "lookup_correlation",
    "estimate_residual_correlations", "shrink_correlations", "nearest_psd", "build_correlation_matrix",
    "correlation_factor",
]
