"""Leak-free rolling / EWM / expanding features (strictly prior games).

All helpers here follow one rule: a feature on row *i* of a group is a function of the rows
of that group that sort **strictly before** *i* (``shift(1)`` semantics). Rows are ordered
inside each group by ``order`` (default ``(season, week)``); windows are counted in *games*
(rows), so byes and missed weeks never enter a window.

Main entry points

* :func:`add_rolling_features` – trailing means ``_l{w}``, exponentially weighted means
  ``_ewm{h}`` (with an extra decay across season boundaries), career-to-date ``_car`` and
  season-to-date ``_ytd`` means, trailing standard deviations ``_sd{w}`` and a prior-game count.
* :func:`add_rolling_share_features` – ratios of trailing sums (``Σ player / Σ team`` over the
  same prior games), e.g. target share, air-yards share, red-zone share.
* :func:`add_prior_season_features` – previous-season / two-seasons-ago / last-played-season
  aggregates (per-game means, games, totals) joined on ``(group, season)``.
* :func:`add_lag_features` – the value of the previous row (``_l1`` is the same as a 1-game mean).

The implementation sorts once, works on numpy arrays (cumulative sums with group-aware window
starts; a position-synchronous online loop for the EWMs) and writes columns back in the original
row order. It is O(n) per feature and handles ~1M rows × 60 columns in seconds.
"""

from __future__ import annotations

import warnings
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ff.utils import get_logger

log = get_logger(__name__)

__all__ = [
    "RollingEngine", "add_rolling_features", "add_rolling_share_features", "add_prior_season_features",
    "add_lag_features", "season_aggregates",
]


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------

class RollingEngine:
    """Sorted view of ``df`` grouped by ``group`` and ordered by ``order`` with O(n) trailing ops.

    Every public method returns an array aligned to the *original* row order of ``df`` whose
    value at row *i* only depends on rows of the same group ordered strictly before *i*.
    """

    def __init__(self, df: pd.DataFrame, group: str | Sequence[str] = "player_id",
                 order: Sequence[str] = ("season", "week"), season_col: str = "season"):
        self.n = len(df)
        gcols = [group] if isinstance(group, str) else list(group)
        keys = [df[c] for c in gcols] + [pd.to_numeric(df[c], errors="coerce") for c in order]
        codes = [pd.factorize(k, sort=True)[0] if k.dtype == object or str(k.dtype).startswith("str") else k.to_numpy() for k in keys]
        # lexsort: last key is primary
        self.perm = np.lexsort(tuple(reversed([np.asarray(c) for c in codes])))
        self.inv = np.empty(self.n, dtype=np.int64)
        self.inv[self.perm] = np.arange(self.n)
        gkey = pd.MultiIndex.from_arrays([df[c].to_numpy()[self.perm] for c in gcols]) if len(gcols) > 1 else pd.Index(df[gcols[0]].to_numpy()[self.perm])
        self.gcode = pd.factorize(gkey)[0]
        self.n_groups = int(self.gcode.max()) + 1 if self.n else 0
        self.group_start = np.ones(self.n, dtype=bool)
        if self.n > 1:
            self.group_start[1:] = self.gcode[1:] != self.gcode[:-1]
        self.start_idx = self._propagate_start(self.group_start)
        self.pos = np.arange(self.n) - self.start_idx
        season = pd.to_numeric(df[season_col], errors="coerce").to_numpy()[self.perm] if season_col in df.columns else np.zeros(self.n)
        self.season = season
        season_change = np.zeros(self.n, dtype=bool)
        if self.n > 1:
            season_change[1:] = season[1:] != season[:-1]
        self.season_start = self.group_start | season_change
        self.season_start_idx = self._propagate_start(self.season_start)
        self._df = df

    @staticmethod
    def _propagate_start(flags: np.ndarray) -> np.ndarray:
        idx = np.where(flags, np.arange(len(flags)), 0)
        return np.maximum.accumulate(idx)

    # ------------------------------------------------------------- basics
    def sorted_values(self, col: str) -> np.ndarray:
        return pd.to_numeric(self._df[col], errors="coerce").to_numpy(dtype=float)[self.perm]

    def shifted(self, values_sorted: np.ndarray) -> np.ndarray:
        """Previous row's value within the group (NaN on the first row)."""
        out = np.full(self.n, np.nan)
        if self.n > 1:
            out[1:] = values_sorted[:-1]
        out[self.group_start] = np.nan
        return out

    def unsort(self, arr: np.ndarray) -> np.ndarray:
        return arr[self.inv]

    # ---------------------------------------------------------- trailing
    def _window_lo(self, window: int | None, within_season: bool = False) -> np.ndarray:
        """First index of the trailing window over *shifted* values.

        ``shifted[j]`` holds row ``j-1``; within a season the prior rows ``s0..i-1`` live in
        ``shifted[s0+1..i]``, hence the ``+1`` on the season start.
        """
        base = (self.season_start_idx + 1) if within_season else self.start_idx
        if window is None:
            return base
        return np.maximum(np.arange(self.n) - window + 1, base)

    def trailing_sums(self, values_sorted: np.ndarray, window: int | None, within_season: bool = False,
                      already_shifted: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(sum, count) of the *prior* rows in the trailing window (sorted order)."""
        v = values_sorted if already_shifted else self.shifted(values_sorted)
        ok = ~np.isnan(v)
        cs = np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
        cc = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
        lo = self._window_lo(window, within_season)
        hi = np.arange(self.n) + 1
        return cs[hi] - cs[lo], cc[hi] - cc[lo]

    def trailing_mean(self, values_sorted: np.ndarray, window: int | None, within_season: bool = False) -> np.ndarray:
        s, c = self.trailing_sums(values_sorted, window, within_season)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, s / c, np.nan)

    def trailing_std(self, values_sorted: np.ndarray, window: int) -> np.ndarray:
        """Sample standard deviation of the previous ``window`` rows (NaN with fewer than 2 values).

        Computed from explicit lags (exact; no cumulative-sum cancellation), so ``window`` must be finite.
        """
        v = self.shifted(values_sorted)
        lags = [v]
        for k in range(1, int(window)):
            lag = np.full(self.n, np.nan)
            if self.n > k:
                lag[k:] = v[:-k]
            # rows whose lag reaches before the group start are masked
            lag[np.arange(self.n) - k < self.start_idx] = np.nan
            lags.append(lag)
        m = np.column_stack(lags)
        cnt = (~np.isnan(m)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sd = np.nanstd(m, axis=1, ddof=1)
        return np.where(cnt >= 2, sd, np.nan)

    def trailing_count(self, window: int | None, within_season: bool = False) -> np.ndarray:
        """Number of prior rows (career or season-to-date), capped at ``window``."""
        start = self.season_start_idx if within_season else self.start_idx
        cnt = (np.arange(self.n) - start).astype(float)
        return cnt if window is None else np.minimum(cnt, float(window))

    # --------------------------------------------------------------- ewm
    def ewm(self, matrix_sorted: np.ndarray, halflife: float, season_gap_games: float = 4.0) -> np.ndarray:
        """Exponentially weighted mean of prior rows for every column of ``matrix_sorted`` (n × C).

        Weights halve every ``halflife`` games; crossing a season boundary applies an extra decay
        equivalent to ``season_gap_games`` games. NaNs are ignored (weight 0).
        """
        if matrix_sorted.ndim == 1:
            matrix_sorted = matrix_sorted[:, None]
        n, c = matrix_sorted.shape
        out = np.full((n, c), np.nan)
        if n == 0:
            return out
        d = 0.5 ** (1.0 / float(halflife))
        decay = np.where(self.season_start & ~self.group_start, d ** (1.0 + season_gap_games), d)
        ok = ~np.isnan(matrix_sorted)
        vals = np.where(ok, matrix_sorted, 0.0)
        wts = ok.astype(float)
        num = np.zeros((self.n_groups, c))
        den = np.zeros((self.n_groups, c))
        order_k = np.argsort(self.pos, kind="stable")
        counts = np.bincount(self.pos)
        off = 0
        for k in range(len(counts)):
            rows = order_k[off:off + counts[k]]
            off += counts[k]
            g = self.gcode[rows]
            dn = den[g]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[rows] = np.where(dn > 0, num[g] / dn, np.nan)
            dec = decay[rows][:, None]
            num[g] = num[g] * dec + vals[rows]
            den[g] = dn * dec + wts[rows]
        return out


# ---------------------------------------------------------------------------
# public helpers
# ---------------------------------------------------------------------------

def _cols_present(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    out = []
    for c in cols:
        if c in df.columns:
            out.append(c)
        else:
            log.debug("rolling: column %s missing; skipped", c)
    return out


def _concat_new(df: pd.DataFrame, new: dict[str, np.ndarray], dtype: type | None) -> pd.DataFrame:
    """Append the arrays in ``new`` as columns (one copy, optional dtype cast)."""
    if not new:
        return df.copy()
    block = pd.DataFrame(new, index=df.index, copy=False)
    if dtype is not None:
        block = block.astype(dtype)
    return pd.concat([df, block], axis=1)


def add_rolling_features(df: pd.DataFrame, cols: Iterable[str], windows: Sequence[int] = (1, 3, 5, 10),
                         ewm_halflives: Sequence[float] = (2, 5), group: str | Sequence[str] = "player_id",
                         order: Sequence[str] = ("season", "week"), prefix: str = "r_",
                         expanding: bool = True, ytd: bool = True, sd_windows: Sequence[int] = (10,),
                         sd_cols: Iterable[str] | None = None, season_gap_games: float = 4.0,
                         count_col: str | None = "games", engine: RollingEngine | None = None,
                         dtype: type | None = np.float32) -> pd.DataFrame:
    """Add strictly-prior trailing features for ``cols`` grouped by ``group``.

    For every column ``c`` the following are added (missing when disabled):
    ``{prefix}{c}_l{w}`` trailing mean over the previous ``w`` games; ``{prefix}{c}_ewm{h}``
    exponentially weighted mean (half-life ``h`` games, extra season-boundary decay);
    ``{prefix}{c}_car`` career-to-date mean; ``{prefix}{c}_ytd`` season-to-date mean;
    ``{prefix}{c}_sd{w}`` trailing standard deviation (``sd_cols`` defaults to ``cols``).
    ``{prefix}{count_col}_car`` / ``_ytd`` count prior games (career / this season).

    The feature of row *i* never uses row *i* itself or any later row of the group. Returns a
    copy of ``df`` with the new columns (original row order preserved) stored as ``dtype``
    (float32 by default to halve the memory of wide matrices; pass ``None`` for float64).
    """
    cols = _cols_present(df, cols)
    eng = engine or RollingEngine(df, group=group, order=order)
    new: dict[str, np.ndarray] = {}
    if count_col:
        new[f"{prefix}{count_col}_car"] = eng.unsort(eng.trailing_count(None))
        if ytd:
            new[f"{prefix}{count_col}_ytd"] = eng.unsort(eng.trailing_count(None, within_season=True))
    sd_set = set(cols if sd_cols is None else _cols_present(df, sd_cols))
    sorted_vals = {c: eng.sorted_values(c) for c in cols}
    for c in cols:
        v = sorted_vals[c]
        for w in windows:
            new[f"{prefix}{c}_l{w}"] = eng.unsort(eng.trailing_mean(v, int(w)))
        if expanding:
            new[f"{prefix}{c}_car"] = eng.unsort(eng.trailing_mean(v, None))
        if ytd:
            new[f"{prefix}{c}_ytd"] = eng.unsort(eng.trailing_mean(v, None, within_season=True))
        if c in sd_set:
            for w in sd_windows:
                new[f"{prefix}{c}_sd{w}"] = eng.unsort(eng.trailing_std(v, int(w)))
    if ewm_halflives and cols:
        mat = np.column_stack([sorted_vals[c] for c in cols])
        for h in ewm_halflives:
            e = eng.ewm(mat, float(h), season_gap_games=season_gap_games)
            hname = f"{h:g}".replace(".", "p")
            for j, c in enumerate(cols):
                new[f"{prefix}{c}_ewm{hname}"] = eng.unsort(e[:, j])
    return _concat_new(df, new, dtype)


def add_rolling_share_features(df: pd.DataFrame, pairs: Iterable[tuple[str, str, str]],
                               windows: Sequence[int] = (3, 5, 10), group: str | Sequence[str] = "player_id",
                               order: Sequence[str] = ("season", "week"), prefix: str = "r_",
                               ytd: bool = True, expanding: bool = False,
                               engine: RollingEngine | None = None, dtype: type | None = np.float32) -> pd.DataFrame:
    """Ratios of trailing sums over the *same* prior games: ``Σ num / Σ den``.

    ``pairs`` are ``(numerator_col, denominator_col, name)`` triples producing
    ``{prefix}{name}_l{w}`` (and ``_ytd`` / ``_car``). Rows where the denominator is missing on a
    prior game contribute nothing to either sum (both are masked), so shares stay well defined.
    """
    eng = engine or RollingEngine(df, group=group, order=order)
    new: dict[str, np.ndarray] = {}
    for num_col, den_col, name in pairs:
        if num_col not in df.columns or den_col not in df.columns:
            log.debug("share %s skipped (missing %s or %s)", name, num_col, den_col)
            continue
        num = eng.sorted_values(num_col)
        den = eng.sorted_values(den_col)
        mask = np.isnan(num) | np.isnan(den)
        num = np.where(mask, np.nan, num)
        den = np.where(mask, np.nan, den)
        specs: list[tuple[str, int | None, bool]] = [(f"_l{w}", int(w), False) for w in windows]
        if ytd:
            specs.append(("_ytd", None, True))
        if expanding:
            specs.append(("_car", None, False))
        for suffix, w, within in specs:
            ns, _ = eng.trailing_sums(num, w, within_season=within)
            ds, _ = eng.trailing_sums(den, w, within_season=within)
            with np.errstate(invalid="ignore", divide="ignore"):
                new[f"{prefix}{name}{suffix}"] = eng.unsort(np.where(ds > 0, ns / ds, np.nan))
    return _concat_new(df, new, dtype)


def add_lag_features(df: pd.DataFrame, cols: Iterable[str], group: str | Sequence[str] = "player_id",
                     order: Sequence[str] = ("season", "week"), prefix: str = "r_", suffix: str = "_prev",
                     engine: RollingEngine | None = None, dtype: type | None = np.float32) -> pd.DataFrame:
    """Value of the previous row within the group (``{prefix}{col}{suffix}``)."""
    cols = _cols_present(df, cols)
    eng = engine or RollingEngine(df, group=group, order=order)
    new = {f"{prefix}{c}{suffix}": eng.unsort(eng.shifted(eng.sorted_values(c))) for c in cols}
    return _concat_new(df, new, dtype)


# ---------------------------------------------------------------------------
# prior-season aggregates
# ---------------------------------------------------------------------------

def season_aggregates(df: pd.DataFrame, agg: Mapping[str, str], group: str = "player_id", season_col: str = "season",
                      played_col: str | None = "y_played", season_type_col: str | None = "season_type",
                      reg_only: bool = True, games_col: str = "games") -> pd.DataFrame:
    """One row per (group, season) with ``games`` (rows with ``played_col == 1``) and aggregated ``agg``.

    ``agg`` maps column -> ``'mean'`` (per played game), ``'sum'`` (season total) or ``'max'``.
    Only regular-season rows (``season_type == 'REG'``) are used when ``reg_only``. Means are taken
    over played games only, so a roster-only week (0 snaps) does not dilute per-game rates.
    """
    d = df
    if reg_only and season_type_col and season_type_col in d.columns:
        d = d[d[season_type_col].astype(str).eq("REG")]
    played = d[played_col].fillna(0).astype(float).eq(1.0) if played_col and played_col in d.columns else pd.Series(True, index=d.index)
    games = played.groupby([d[group], d[season_col]]).sum().rename(games_col).astype(float)
    dp = d[played]
    frames = [games]
    cols = [c for c in agg if c in d.columns]
    if cols and len(dp):
        for c in cols:
            how = agg[c]
            s = pd.to_numeric(dp[c], errors="coerce")
            if how == "mean":
                frames.append(s.groupby([dp[group], dp[season_col]]).mean().rename(c))
            elif how == "sum":
                frames.append(s.groupby([dp[group], dp[season_col]]).sum(min_count=1).rename(c))
            elif how == "max":
                frames.append(s.groupby([dp[group], dp[season_col]]).max().rename(c))
            else:
                raise ValueError(f"unknown aggregation {how!r} for {c}")
    out = pd.concat(frames, axis=1).reset_index()
    out[games_col] = out[games_col].fillna(0.0)
    return out


def add_prior_season_features(df: pd.DataFrame, agg: Mapping[str, str], group: str = "player_id",
                              season_col: str = "season", prefix: str = "r_", played_col: str | None = "y_played",
                              season_type_col: str | None = "season_type", reg_only: bool = True,
                              lags: Sequence[int] = (1, 2), last_played: bool = True,
                              season_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join previous-season aggregates onto every row.

    For a row in season ``S`` adds ``{prefix}prev{k}_{col}`` (aggregate of season ``S-k`` for each
    ``k`` in ``lags``; ``prev1`` is also exposed as ``prev``), ``{prefix}prev{k}_games`` and, when
    ``last_played``, ``{prefix}last_{col}`` / ``{prefix}last_games`` from the most recent season
    ``< S`` with at least one played game plus ``{prefix}last_gap`` (seasons since it). Everything
    comes from complete prior seasons, so it is leak-free for any week of ``S``.
    ``season_table`` (from :func:`season_aggregates`) can be passed to reuse a precomputed table.
    """
    st = season_table if season_table is not None else season_aggregates(
        df, agg, group=group, season_col=season_col, played_col=played_col, season_type_col=season_type_col, reg_only=reg_only)
    value_cols = [c for c in st.columns if c not in (group, season_col)]
    keys = df[[group, season_col]].copy()
    keys[group] = keys[group].astype(object)
    st = st.copy()
    st[group] = st[group].astype(object)
    out = keys
    for k in lags:
        tmp = st.copy()
        tmp[season_col] = tmp[season_col] + k
        name = "prev" if k == 1 else f"prev{k}"
        tmp = tmp.rename(columns={c: f"{prefix}{name}_{c}" for c in value_cols})
        out = out.merge(tmp, on=[group, season_col], how="left")
    if last_played:
        played_seasons = st[st["games"] > 0].sort_values([group, season_col]).copy()
        # for every (group, season) in df find the latest played season strictly before it
        want = df[[group, season_col]].drop_duplicates().sort_values(season_col)
        played_seasons = played_seasons.rename(columns={season_col: "_last_season"})
        played_seasons = played_seasons.rename(columns={c: f"{prefix}last_{c}" for c in value_cols})
        want = want.copy()
        want[group] = want[group].astype(object)
        played_seasons[group] = played_seasons[group].astype(object)
        want["_target"] = want[season_col] - 1  # strictly before S  <=>  <= S-1
        want["_target"] = want["_target"].astype(float)
        played_seasons["_last_season"] = played_seasons["_last_season"].astype(float)
        merged = pd.merge_asof(want.sort_values("_target"), played_seasons.sort_values("_last_season"),
                               left_on="_target", right_on="_last_season", by=group, direction="backward")
        merged[f"{prefix}last_gap"] = merged[season_col] - merged["_last_season"]
        merged = merged.drop(columns=["_target", "_last_season"])
        out = out.merge(merged, on=[group, season_col], how="left")
    out.index = df.index
    return pd.concat([df, out.drop(columns=[group, season_col])], axis=1)
