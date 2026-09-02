"""Walk-forward backtests vs baselines + report writer (DESIGN.md §4), and the train / project entry points.

Weekly (``run_weekly_backtest``): for every test season S in 2021-2025 the :class:`WeeklyProjector` is
fitted on regular-season rows of seasons < S (S-1 held out for tuning / early stopping, then refit on
all seasons < S) and predicts every regular-season week of S. Per position and pooled over seasons:
MAE / RMSE / Spearman (mean over weeks and pooled) of ``mean_if_play`` on played rows, pinball loss of
each quantile, coverage of [q10, q90] and [q25, q75], top-12 / top-24 precision by week (share of the
actual top-N scorers among players with ``p_play > 0.5`` that the model ranked top-N by ``mean``), the
unconditional MAE of ``mean`` on all rows and the play-probability AUC / log loss / Brier score.

Baselines (same rows, NaN filled with the position mean of the training seasons):
``last4`` (mean of the previous 4 played games), ``ytd`` (season-to-date mean), ``prev_season`` (previous
season FP per game), ``xfp_l4`` (ffopportunity expected fantasy points, previous 4 games, PPR-scaled) and
``market_prior`` (season-start ADP -> FP/G isotonic curve fitted on the training seasons).

Season (``run_season_backtest``): test S in 2019-2025, :class:`SeasonProjector` fitted on season-matrix
rows of seasons < S; Spearman / MAE of FP per game and season total vs the ADP-implied baseline (isotonic
curve on the training seasons) on all rows, on ADP-listed rows and among the top-150 ADP; the market blend
weights are fitted by :func:`fit_blend` on the pooled out-of-fold predictions and the blend's metrics are
reported (in-sample for the two weights).

Reports: ``ff_outputs/backtest_weekly.md`` / ``.json`` and ``backtest_season.md`` / ``.json``; the
out-of-fold predictions are cached under ``data/ff/processed/backtest_{weekly,season}_oof_<hash>.parquet``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.paths import OUTPUTS_DIR, PROCESSED_DIR
from ff.utils import get_logger
from ff.models.season import MarketCurve, SeasonProjector, market_signals, project_season
from ff.models.weekly import (POSITIONS, QUANTILE_COLS, QUANTILE_LEVELS, WeeklyProjector, _json_default, _spearman,
                              project_week, save_projection_table)

log = get_logger(__name__)

__all__ = [
    "fit_blend", "pinball_loss", "top_n_precision", "weekly_metrics", "compute_weekly_baselines",
    "run_weekly_backtest", "run_season_backtest", "run_backtests", "train_all", "write_projection_outputs",
    "WEEKLY_TEST_SEASONS", "SEASON_TEST_SEASONS", "WEEKLY_BASELINES", "project_week", "project_season",
    "save_projection_table",
]

WEEKLY_TEST_SEASONS: tuple[int, ...] = tuple(range(2021, 2026))
SEASON_TEST_SEASONS: tuple[int, ...] = tuple(range(2019, 2026))
WEEKLY_BASELINES: dict[str, str] = {
    "last4": "mean fantasy points of the previous 4 played games",
    "ytd": "season-to-date mean (previous games of the season)",
    "prev_season": "previous season fantasy points per played game",
    "xfp_l4": "ffopportunity expected fantasy points (PPR), previous 4 games",
    "market_prior": "season-start ADP -> FP/G isotonic curve fitted on the training seasons",
}
_QCOLS = [QUANTILE_COLS[a] for a in QUANTILE_LEVELS]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def fit_blend(oof_preds: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
    """Non-negative, sum-to-one least-squares blend weights of the columns of ``oof_preds`` for ``y``.

    Rows with any NaN are dropped. Solved with SLSQP (bounds [0, 1], equality constraint sum = 1).
    """
    from scipy.optimize import minimize
    X = oof_preds.to_numpy(dtype=float)
    yv = np.asarray(y, dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(yv)
    X, yv = X[ok], yv[ok]
    k = X.shape[1]
    if k == 0 or len(yv) < 5:
        return {c: 1.0 / max(k, 1) for c in oof_preds.columns}
    if k == 1:
        return {oof_preds.columns[0]: 1.0}

    def loss(w: np.ndarray) -> float:
        return float(np.mean((X @ w - yv) ** 2))

    w0 = np.full(k, 1.0 / k)
    res = minimize(loss, w0, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}])
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w = w / max(w.sum(), 1e-12)
    return {c: float(v) for c, v in zip(oof_preds.columns, w)}


def top_n_precision(df: pd.DataFrame, score_col: str, n: int, y_col: str = "y_fp", eligible_col: str = "eligible",
                    group: Sequence[str] = ("season", "week")) -> float:
    """Mean over groups of |actual top-n ∩ predicted top-n| / n among eligible rows (groups with >= n eligible)."""
    vals = []
    sub = df[df[eligible_col].astype(bool)]
    for _, g in sub.groupby(list(group)):
        if len(g) < n:
            continue
        s = g[score_col].to_numpy(dtype=float)
        y = g[y_col].to_numpy(dtype=float)
        if not np.isfinite(s).any():
            continue
        s = np.where(np.isfinite(s), s, -np.inf)
        pred_top = set(np.argsort(-s, kind="stable")[:n])
        act_top = set(np.argsort(-y, kind="stable")[:n])
        vals.append(len(pred_top & act_top) / n)
    return float(np.mean(vals)) if vals else float("nan")


def weekly_metrics(df: pd.DataFrame, pred_col: str, y_col: str = "y_fp", played_col: str = "y_played",
                   quantile_cols: Sequence[str] | None = None, uncond_col: str | None = None,
                   p_col: str | None = None) -> dict[str, float]:
    """Regression / ranking metrics of ``pred_col`` on played rows (+ quantile / p_play metrics when given).

    ``df`` needs ``season, week, eligible`` (bool: model ``p_play > 0.5``) besides the named columns.
    """
    out: dict[str, float] = {}
    played = df[df[played_col].fillna(0).eq(1)]
    p = played[pred_col].to_numpy(dtype=float)
    y = played[y_col].to_numpy(dtype=float)
    ok = np.isfinite(p)
    out["n"] = int(ok.sum())
    out["coverage"] = float(ok.mean()) if len(ok) else float("nan")
    if ok.sum() == 0:
        return out
    out["mae"] = float(np.mean(np.abs(p[ok] - y[ok])))
    out["rmse"] = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))
    out["bias"] = float(np.mean(p[ok] - y[ok]))
    out["spearman_pooled"] = _spearman(p[ok], y[ok])
    wk = []
    for _, g in played[ok].groupby(["season", "week"]):
        if len(g) >= 5:
            wk.append(_spearman(g[pred_col].to_numpy(dtype=float), g[y_col].to_numpy(dtype=float)))
    wk = [v for v in wk if np.isfinite(v)]
    out["spearman_weekly"] = float(np.mean(wk)) if wk else float("nan")
    if "eligible" in df.columns:
        score = uncond_col or pred_col
        out["top12"] = top_n_precision(df, score, 12, y_col=y_col)
        out["top24"] = top_n_precision(df, score, 24, y_col=y_col)
    if quantile_cols:
        for a, c in zip(QUANTILE_LEVELS, quantile_cols):
            q = played[c].to_numpy(dtype=float)
            out[f"pinball_{c}"] = pinball_loss(y[ok], q[ok], a)
        q10, q25, q75, q90 = (played[c].to_numpy(dtype=float)[ok] for c in (quantile_cols[0], quantile_cols[1], quantile_cols[3], quantile_cols[4]))
        out["cov_10_90"] = float(np.mean((y[ok] >= q10) & (y[ok] <= q90)))
        out["cov_25_75"] = float(np.mean((y[ok] >= q25) & (y[ok] <= q75)))
        out["mean_q_width_10_90"] = float(np.mean(q90 - q10))
    if uncond_col:
        u = df[uncond_col].to_numpy(dtype=float)
        yy = df[y_col].to_numpy(dtype=float)
        okk = np.isfinite(u)
        out["mae_unconditional"] = float(np.mean(np.abs(u[okk] - yy[okk])))
    if p_col:
        pp = np.clip(df[p_col].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        yy = df[played_col].fillna(0).to_numpy(dtype=float)
        out["p_play_logloss"] = float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
        out["p_play_brier"] = float(np.mean((pp - yy) ** 2))
        out["p_play_auc"] = _auc(yy, pp)
        out["p_play_base_rate"] = float(yy.mean())
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


# ---------------------------------------------------------------------------
# weekly baselines
# ---------------------------------------------------------------------------

def _trailing_mean_prior(df: pd.DataFrame, value_col: str, window: int) -> np.ndarray:
    """Mean of the previous ``window`` non-NaN values of ``value_col`` per player, strictly before the row.

    Rows are ordered by (season, week) within player; non-played rows (NaN value) carry the latest
    trailing value forward. Aligned to ``df.index``.
    """
    d = df[["player_id", "season", "week", value_col]].copy()
    d["_ord"] = np.arange(len(d))
    d = d.sort_values(["player_id", "season", "week"], kind="stable")
    v = d[value_col].to_numpy(dtype=float)
    pid = d["player_id"].to_numpy()
    out = np.full(len(d), np.nan)
    start = 0
    n = len(d)
    while start < n:
        end = start
        while end < n and pid[end] == pid[start]:
            end += 1
        hist: list[float] = []
        last = np.nan
        for i in range(start, end):
            out[i] = last
            if np.isfinite(v[i]):
                hist.append(v[i])
                if len(hist) > window:
                    hist.pop(0)
                last = float(np.mean(hist))
        start = end
    res = np.full(len(df), np.nan)
    res[d["_ord"].to_numpy()] = out
    return res


def compute_weekly_baselines(matrix: pd.DataFrame, train_mask: pd.Series | np.ndarray, ep: pd.DataFrame | None = None,
                             curve: MarketCurve | None = None) -> pd.DataFrame:
    """Baseline predictions (one column per :data:`WEEKLY_BASELINES` key) aligned to ``matrix.index``.

    ``train_mask`` selects the rows used for the market curve and the position-mean fallbacks. ``ep``
    is the ffopportunity ``ep_weekly`` frame (player_id, season, week, total_fantasy_points_exp); when
    None the ``xfp_l4`` baseline uses the matrix' ``x_total_fantasy_points_exp_l5`` column when present.
    """
    out = pd.DataFrame(index=matrix.index)
    fp_played = matrix["y_fp"].where(matrix["y_played"].fillna(0).eq(1))
    tmp = matrix[["player_id", "season", "week"]].copy()
    tmp["_v"] = fp_played
    out["last4"] = _trailing_mean_prior(tmp, "_v", 4)
    out["ytd"] = pd.to_numeric(matrix.get("r_fp_ytd"), errors="coerce").to_numpy() if "r_fp_ytd" in matrix.columns else np.nan
    out["prev_season"] = pd.to_numeric(matrix.get("r_prev_fp"), errors="coerce").to_numpy() if "r_prev_fp" in matrix.columns else np.nan
    if ep is not None and len(ep):
        e = ep[["player_id", "season", "week", "total_fantasy_points_exp"]].copy()
        e["season"] = pd.to_numeric(e["season"], errors="coerce").astype("Int64")
        e["week"] = pd.to_numeric(e["week"], errors="coerce").astype("Int64")
        e = e.dropna(subset=["season", "week"]).astype({"season": int, "week": int})
        e = e.drop_duplicates(["player_id", "season", "week"])
        keys = matrix[["player_id", "season", "week"]].merge(e, on=["player_id", "season", "week"], how="left")
        tmp["_v"] = keys["total_fantasy_points_exp"].to_numpy()
        tmp.loc[~matrix["y_played"].fillna(0).eq(1).to_numpy(), "_v"] = np.nan
        out["xfp_l4"] = _trailing_mean_prior(tmp, "_v", 4)
    elif "x_total_fantasy_points_exp_l5" in matrix.columns:
        out["xfp_l4"] = pd.to_numeric(matrix["x_total_fantasy_points_exp_l5"], errors="coerce").to_numpy()
    else:
        out["xfp_l4"] = np.nan
    train_mask = np.asarray(train_mask, dtype=bool)
    tr = matrix[train_mask & matrix["y_played"].fillna(0).eq(1).to_numpy()]
    if curve is None:
        curve = MarketCurve().fit(tr, rank_col="m_adp", y_col="y_fp") if "m_adp" in matrix.columns else MarketCurve()
    out["market_prior"] = curve.predict(matrix["position"], matrix["m_adp"]) if curve and "m_adp" in matrix.columns else np.nan
    # fallbacks: position mean of the training seasons
    pos_mean = tr.groupby("position")["y_fp"].mean()
    fill = matrix["position"].map(pos_mean).astype(float).fillna(float(tr["y_fp"].mean()) if len(tr) else 0.0)
    out.attrs["native_coverage"] = {c: float(out[c].notna().mean()) for c in out.columns}
    for c in out.columns:
        out[f"{c}_native"] = out[c].notna()
        out[c] = out[c].fillna(fill)
    return out


# ---------------------------------------------------------------------------
# weekly backtest
# ---------------------------------------------------------------------------

def _load_ep(seasons: Iterable[int]) -> pd.DataFrame | None:
    try:
        from ff.data.ffopportunity import load_ep_weekly
        ss = [s for s in seasons if s >= 2016]
        if not ss:
            return None
        return load_ep_weekly(ss, columns=["player_id", "season", "week", "total_fantasy_points_exp"])
    except Exception as exc:  # pragma: no cover
        log.warning("ep_weekly unavailable for the xfp baseline: %s", exc)
        return None


def run_weekly_backtest(cfg: LeagueConfig, matrix: pd.DataFrame | None = None,
                        test_seasons: Iterable[int] = WEEKLY_TEST_SEASONS, min_season: int = 2012, fast: bool = True,
                        positions: Sequence[str] | None = None, write: bool = True, ep: pd.DataFrame | None = None,
                        n_features: Mapping[str, int] | int | None = None) -> dict[str, Any]:
    """Walk-forward weekly backtest (module docstring). Returns the results dict (also written to disk)."""
    t_start = time.perf_counter()
    if matrix is None:
        from ff.features.build import build_weekly_matrix
        matrix = build_weekly_matrix(cfg)
    if "season_type" in matrix.columns:
        matrix = matrix[matrix["season_type"].astype(str).eq("REG")]
    matrix = matrix[matrix["season"] >= int(min_season)].reset_index(drop=True)
    positions = list(positions or POSITIONS)
    test_seasons = sorted(int(s) for s in test_seasons)
    if ep is None:
        ep = _load_ep(range(2016, max(test_seasons) + 1))
    oof_parts: list[pd.DataFrame] = []
    timings: dict[str, float] = {}
    holdout_info: dict[str, Any] = {}
    for S in test_seasons:
        t0 = time.perf_counter()
        train_mask = (matrix["season"] < S).to_numpy()
        test = matrix[matrix["season"] == S]
        if test.empty:
            log.warning("weekly backtest: no rows for %d", S)
            continue
        proj = WeeklyProjector(cfg, n_features=n_features)
        proj.fit(matrix[train_mask], min_season=min_season, holdout_season=S - 1, positions=positions, fast=fast)
        holdout_info[str(S)] = {p: {k: v for k, v in pm.metrics.items() if k != "trials"} | {"blend_w": pm.blend_w, "n_rounds": pm.n_rounds, "n_features": len(pm.features)}
                                for p, pm in proj.models.items()}
        pred = proj.predict(test, apply_overrides=True)
        pred = pred[["player_id", "season", "week", "p_play", "p_play_raw", "mean", "mean_if_play", "mean_lgb", "mean_xgb", "sd"] + _QCOLS]
        base = compute_weekly_baselines(matrix, train_mask, ep=ep)
        base = base.loc[test.index]
        rows = test[["player_id", "season", "week", "name", "position", "team", "opponent", "y_fp", "y_played"]].copy()
        rows = pd.concat([rows, base], axis=1)
        rows = rows.merge(pred, on=["player_id", "season", "week"], how="left")
        rows["eligible"] = rows["p_play"].fillna(0) > 0.5
        oof_parts.append(rows)
        timings[str(S)] = time.perf_counter() - t0
        log.info("weekly backtest %d: %d rows in %.0fs", S, len(rows), timings[str(S)])
        del proj
    if not oof_parts:
        raise ValueError("weekly backtest produced no predictions")
    oof = pd.concat(oof_parts, ignore_index=True)
    res = _summarise_weekly(oof, test_seasons, positions)
    res["settings"] = {"scoring_hash": cfg.scoring_hash(), "scoring_preset": cfg.scoring_preset, "test_seasons": test_seasons,
                       "min_season": int(min_season), "fast": bool(fast), "n_features": n_features or "default",
                       "baselines": WEEKLY_BASELINES, "timings_s": timings, "total_s": time.perf_counter() - t_start,
                       "holdout": holdout_info}
    if write:
        Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
        oof.to_parquet(Path(PROCESSED_DIR) / f"backtest_weekly_oof_{cfg.scoring_hash()}.parquet", index=False)
        _write_json(res, Path(OUTPUTS_DIR) / "backtest_weekly.json")
        (Path(OUTPUTS_DIR) / "backtest_weekly.md").write_text(render_weekly_report(res))
        log.info("wrote %s", Path(OUTPUTS_DIR) / "backtest_weekly.md")
    return res


def _summarise_weekly(oof: pd.DataFrame, test_seasons: Sequence[int], positions: Sequence[str]) -> dict[str, Any]:
    cands = {"model": ("mean_if_play", "mean"), "lgb_only": ("mean_lgb", None), "xgb_only": ("mean_xgb", None),
             **{b: (b, None) for b in WEEKLY_BASELINES}}
    res: dict[str, Any] = {"pooled": {}, "by_season": {}, "native_coverage": {}}
    for pos in positions:
        sub = oof[oof["position"] == pos]
        if sub.empty:
            continue
        pooled: dict[str, Any] = {}
        for name, (col, ucol) in cands.items():
            if col not in sub.columns:
                continue
            if name == "model":
                pooled[name] = weekly_metrics(sub, col, quantile_cols=_QCOLS, uncond_col=ucol, p_col="p_play")
            else:
                sc = sub.copy()
                sc["_u"] = np.where(sc["p_play"].fillna(0) > 0.5, sc[col], sc["p_play"].fillna(0) * sc[col]) if name in ("lgb_only", "xgb_only") else sc[col]
                pooled[name] = weekly_metrics(sc, col, uncond_col="_u")
        res["pooled"][pos] = pooled
        res["native_coverage"][pos] = {b: float(sub[f"{b}_native"].mean()) for b in WEEKLY_BASELINES if f"{b}_native" in sub.columns}
        for S in test_seasons:
            ss = sub[sub["season"] == S]
            if ss.empty:
                continue
            d: dict[str, Any] = {}
            for name, (col, ucol) in cands.items():
                if col not in ss.columns:
                    continue
                d[name] = weekly_metrics(ss, col, quantile_cols=_QCOLS if name == "model" else None, uncond_col=ucol, p_col="p_play" if name == "model" else None)
            res["by_season"].setdefault(str(S), {})[pos] = d
    # all positions pooled (model only)
    res["pooled"]["ALL"] = {"model": weekly_metrics(oof.assign(eligible=False), "mean_if_play", quantile_cols=_QCOLS, uncond_col="mean", p_col="p_play")}
    return res


# ---------------------------------------------------------------------------
# season backtest
# ---------------------------------------------------------------------------

def _season_metrics(df: pd.DataFrame, pred_col: str, y_col: str) -> dict[str, float]:
    p = df[pred_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() < 3:
        return {"n": int(ok.sum())}
    return {"n": int(ok.sum()), "mae": float(np.mean(np.abs(p[ok] - y[ok]))),
            "rmse": float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))), "spearman": _spearman(p[ok], y[ok]),
            "bias": float(np.mean(p[ok] - y[ok]))}


def run_season_backtest(cfg: LeagueConfig, sm: pd.DataFrame | None = None, test_seasons: Iterable[int] = SEASON_TEST_SEASONS,
                        min_season: int = 2006, write: bool = True, fast: bool = False) -> dict[str, Any]:
    """Walk-forward season backtest (module docstring). Returns the results dict incl. fitted blend weights."""
    t_start = time.perf_counter()
    if sm is None:
        from ff.features.build import build_season_matrix
        sm = build_season_matrix(cfg)
    sm = sm[sm["y_games"].notna() & (sm["season"] >= int(min_season))].reset_index(drop=True)
    test_seasons = sorted(int(s) for s in test_seasons)
    parts = []
    timings: dict[str, float] = {}
    for S in test_seasons:
        t0 = time.perf_counter()
        train = sm[sm["season"] < S]
        test = sm[sm["season"] == S]
        if test.empty or train.empty:
            continue
        proj = SeasonProjector(cfg).fit(train, min_season=min_season, holdout_season=S - 1, fast=fast)
        pred = proj.predict(test)[["player_id", "season", "mean", "games", "fppg", "sd"] + _QCOLS]
        rows = test[["player_id", "season", "name", "position", "team", "y_games", "y_fppg", "y_total", "m_adp"]].copy()
        rows["adp_implied_total"] = proj.curve_total.predict(rows["position"], rows["m_adp"])
        rows["adp_implied_fppg"] = proj.curve_fppg.predict(rows["position"], rows["m_adp"])
        rows = rows.merge(pred.rename(columns={"mean": "model_total", "games": "model_games", "fppg": "model_fppg"}),
                          on=["player_id", "season"], how="left")
        parts.append(rows)
        timings[str(S)] = time.perf_counter() - t0
        log.info("season backtest %d: %d rows in %.0fs", S, len(rows), timings[str(S)])
    if not parts:
        raise ValueError("season backtest produced no predictions")
    oof = pd.concat(parts, ignore_index=True)
    # blend weights on ADP rows (pooled OOF)
    adp_rows = oof[oof["m_adp"].notna() & oof["adp_implied_total"].notna()]
    weights = fit_blend(adp_rows[["model_total", "adp_implied_total"]].rename(columns={"model_total": "model", "adp_implied_total": "market"}),
                        adp_rows["y_total"])
    oof["blend_total"] = np.where(oof["adp_implied_total"].notna(),
                                  weights["model"] * oof["model_total"] + weights["market"] * oof["adp_implied_total"].fillna(0.0),
                                  oof["model_total"])
    res: dict[str, Any] = {"pooled": {}, "by_season": {}, "blend_weights": weights}
    for pos in list(POSITIONS) + ["ALL"]:
        sub = oof if pos == "ALL" else oof[oof["position"] == pos]
        if sub.empty:
            continue
        res["pooled"][pos] = _season_block(sub)
        for S in test_seasons:
            ss = sub[sub["season"] == S]
            if len(ss):
                res["by_season"].setdefault(str(S), {})[pos] = _season_block(ss)
    res["settings"] = {"scoring_hash": cfg.scoring_hash(), "scoring_preset": cfg.scoring_preset, "test_seasons": test_seasons,
                       "min_season": int(min_season), "timings_s": timings, "total_s": time.perf_counter() - t_start,
                       "blend_note": "weights fitted on the pooled out-of-fold ADP rows (model vs ADP-implied total); "
                                     "blend metrics are therefore in-sample for the 2 weights"}
    if write:
        Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
        oof.to_parquet(Path(PROCESSED_DIR) / f"backtest_season_oof_{cfg.scoring_hash()}.parquet", index=False)
        _write_json(res, Path(OUTPUTS_DIR) / "backtest_season.json")
        (Path(OUTPUTS_DIR) / "backtest_season.md").write_text(render_season_report(res))
        log.info("wrote %s", Path(OUTPUTS_DIR) / "backtest_season.md")
    return res


def _season_block(sub: pd.DataFrame) -> dict[str, Any]:
    played = sub[sub["y_games"] >= 1]
    adp = sub[sub["m_adp"].notna()]
    adp_played = adp[adp["y_games"] >= 1]
    top150 = adp[adp["m_adp"] <= 150]
    return {
        "total_all": {"model": _season_metrics(sub, "model_total", "y_total")},
        "fppg_played": {"model": _season_metrics(played, "model_fppg", "y_fppg")},
        "games_all": {"model": _season_metrics(sub, "model_games", "y_games")},
        "total_adp_rows": {"model": _season_metrics(adp, "model_total", "y_total"), "adp": _season_metrics(adp, "adp_implied_total", "y_total"),
                           "blend": _season_metrics(adp, "blend_total", "y_total")},
        "fppg_adp_rows": {"model": _season_metrics(adp_played, "model_fppg", "y_fppg"), "adp": _season_metrics(adp_played, "adp_implied_fppg", "y_fppg")},
        "total_top150_adp": {"model": _season_metrics(top150, "model_total", "y_total"), "adp": _season_metrics(top150, "adp_implied_total", "y_total"),
                             "blend": _season_metrics(top150, "blend_total", "y_total")},
        "n_rows": int(len(sub)), "n_adp_rows": int(len(adp)),
    }


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def _f(v: Any, nd: int = 3) -> str:
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def render_weekly_report(res: Mapping[str, Any]) -> str:
    st = res.get("settings", {})
    L = [f"# Weekly projection backtest ({st.get('scoring_preset', '?')}, scoring hash {st.get('scoring_hash', '?')})", "",
         f"Walk-forward: test seasons {st.get('test_seasons')}; each model fitted on regular-season rows {st.get('min_season')}..S-1 "
         f"(S-1 held out for tuning / early stopping, then refit on all), predicting every regular-season week of S.",
         f"Total compute {st.get('total_s', 0) / 60:.1f} min (per season: "
         + ", ".join(f"{k}: {v / 60:.1f} min" for k, v in (st.get("timings_s") or {}).items()) + ").", ""]
    if st.get("fast"):
        L += ["Compute budget: `fast=True` — tuning grid reduced to 2 LightGBM configurations (num_leaves 15/31, lr 0.04, "
              "objective l2), feature selection to the top-gain features per position, XGBoost on the selected features.", ""]
    L += ["Metrics on played rows (`y_played == 1`): MAE / RMSE / Spearman of `mean_if_play`; `Sp(wk)` = mean weekly Spearman, "
          "`Sp(pool)` = pooled. `top12` / `top24` = share of the actual top-N scorers of the week (among players with model "
          "`p_play > 0.5`) that the candidate ranked top-N. Baselines: " + "; ".join(f"**{k}** = {v}" for k, v in WEEKLY_BASELINES.items())
          + ". Baseline NaNs are filled with the position mean of the training seasons (`native` = share of rows with a real value).", ""]
    order = ["model", "lgb_only", "xgb_only", "last4", "ytd", "prev_season", "xfp_l4", "market_prior"]
    for pos, block in res.get("pooled", {}).items():
        if pos == "ALL":
            continue
        L += [f"## {pos} — pooled over test seasons", "", "| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        cov = res.get("native_coverage", {}).get(pos, {})
        for name in order:
            m = block.get(name)
            if not m:
                continue
            L.append(f"| {name} | {m.get('n', 0)} | {_f(m.get('mae'))} | {_f(m.get('rmse'))} | {_f(m.get('bias'))} | {_f(m.get('spearman_weekly'))} | "
                     f"{_f(m.get('spearman_pooled'))} | {_f(m.get('top12'))} | {_f(m.get('top24'))} | {_f(cov.get(name, 1.0), 2)} |")
        m = block.get("model", {})
        L += ["", "| quantile metrics (model) | value |", "|---|---:|"]
        for c in _QCOLS:
            L.append(f"| pinball {c} | {_f(m.get(f'pinball_{c}'))} |")
        L += [f"| coverage [q10,q90] | {_f(m.get('cov_10_90'))} |", f"| coverage [q25,q75] | {_f(m.get('cov_25_75'))} |",
              f"| mean width q90-q10 | {_f(m.get('mean_q_width_10_90'), 2)} |",
              f"| MAE of `mean` on all rows (unconditional) | {_f(m.get('mae_unconditional'))} |",
              f"| p_play AUC / logloss / Brier | {_f(m.get('p_play_auc'))} / {_f(m.get('p_play_logloss'))} / {_f(m.get('p_play_brier'))} |",
              f"| played base rate | {_f(m.get('p_play_base_rate'))} |", ""]
    L += ["## By test season (model MAE / Sp(wk) / top12 on played rows; best baseline MAE in brackets)", "",
          "| season | " + " | ".join(p for p in res.get("pooled", {}) if p != "ALL") + " |",
          "|---|" + "---|" * len([p for p in res.get("pooled", {}) if p != "ALL"])]
    for S, blocks in res.get("by_season", {}).items():
        cells = []
        for pos in [p for p in res.get("pooled", {}) if p != "ALL"]:
            b = blocks.get(pos, {})
            m = b.get("model", {})
            best = min((v.get("mae", np.inf) for k, v in b.items() if k in WEEKLY_BASELINES), default=np.nan)
            cells.append(f"{_f(m.get('mae'), 2)} / {_f(m.get('spearman_weekly'), 2)} / {_f(m.get('top12'), 2)} [{_f(best, 2)}]")
        L.append(f"| {S} | " + " | ".join(cells) + " |")
    L += ["", "## Tuning summary (holdout = S-1 inside each fit)", "", "| test season | position | features | rounds | blend_w(lgb) | holdout MAE | holdout Sp | clf AUC |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for S, blocks in (st.get("holdout") or {}).items():
        for pos, h in blocks.items():
            L.append(f"| {S} | {pos} | {h.get('n_features')} | {h.get('n_rounds')} | {_f(h.get('blend_w'), 2)} | {_f(h.get('holdout_mae'))} | "
                     f"{_f(h.get('holdout_spearman'))} | {_f(h.get('clf_auc'))} |")
    L.append("")
    return "\n".join(L)


def render_season_report(res: Mapping[str, Any]) -> str:
    st = res.get("settings", {})
    w = res.get("blend_weights", {})
    L = [f"# Season projection backtest ({st.get('scoring_preset', '?')}, scoring hash {st.get('scoring_hash', '?')})", "",
         f"Walk-forward: test seasons {st.get('test_seasons')}; each SeasonProjector fitted on season-matrix rows {st.get('min_season')}..S-1 "
         f"(S-1 held out for early stopping / tuning, then refit). Total compute {st.get('total_s', 0) / 60:.1f} min.", "",
         "`model` = fppg x games from the LightGBM models; `adp` = isotonic ADP -> points curve fitted on the training seasons "
         "(FFC ADP, 2015+); `blend` = w_model x model + w_market x adp on rows with an ADP.",
         f"Fitted blend weights (non-negative least squares on the pooled out-of-fold ADP rows): **w_model = {_f(w.get('model'))}, "
         f"w_market = {_f(w.get('market'))}** ({st.get('blend_note', '')}).", ""]
    for pos, b in res.get("pooled", {}).items():
        L += [f"## {pos} — pooled ({b.get('n_rows')} rows, {b.get('n_adp_rows')} with ADP)", "",
              "| target / rows | candidate | n | MAE | RMSE | Spearman | bias |", "|---|---|---:|---:|---:|---:|---:|"]
        for key, label in (("total_all", "season total, all rows"), ("fppg_played", "FP/G, rows with >= 1 game"),
                           ("games_all", "games played, all rows"), ("total_adp_rows", "season total, ADP rows"),
                           ("fppg_adp_rows", "FP/G, ADP rows with >= 1 game"), ("total_top150_adp", "season total, top-150 ADP")):
            for cand, m in b.get(key, {}).items():
                L.append(f"| {label} | {cand} | {m.get('n', 0)} | {_f(m.get('mae'), 1)} | {_f(m.get('rmse'), 1)} | {_f(m.get('spearman'))} | {_f(m.get('bias'), 1)} |")
        L.append("")
    L += ["## By test season — Spearman of the season total on ADP rows (model / adp / blend)", "",
          "| season | " + " | ".join(res.get("pooled", {}).keys()) + " |", "|---|" + "---|" * len(res.get("pooled", {}))]
    for S, blocks in res.get("by_season", {}).items():
        cells = []
        for pos in res.get("pooled", {}):
            b = blocks.get(pos, {}).get("total_adp_rows", {})
            cells.append(f"{_f(b.get('model', {}).get('spearman'), 2)} / {_f(b.get('adp', {}).get('spearman'), 2)} / {_f(b.get('blend', {}).get('spearman'), 2)}")
        L.append(f"| {S} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def _write_json(res: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=_json_default)


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------

def run_backtests(cfg: LeagueConfig, weekly: bool = True, season: bool = True, fast: bool = True,
                  weekly_seasons: Iterable[int] = WEEKLY_TEST_SEASONS, season_seasons: Iterable[int] = SEASON_TEST_SEASONS) -> dict[str, Any]:
    """Run the weekly + season walk-forward backtests and write ``ff_outputs/backtest_*.{md,json}``."""
    out: dict[str, Any] = {}
    if season:
        out["season"] = run_season_backtest(cfg, test_seasons=season_seasons)
    if weekly:
        out["weekly"] = run_weekly_backtest(cfg, test_seasons=weekly_seasons, fast=fast)
    return out


def train_all(cfg: LeagueConfig, refresh: bool = False, fast: bool = False, blend_weights: Mapping[str, float] | None = None,
              season_matrix: pd.DataFrame | None = None, weekly_matrix: pd.DataFrame | None = None) -> dict[str, Any]:
    """Train + save the weekly and season models for ``cfg`` (models keyed by ``cfg.scoring_hash()``).

    The weekly projector is fitted on the full weekly matrix (latest season held out for tuning, then
    refit) and its feature importance written to ``ff_outputs/feature_importance_weekly.md``. The
    season projector's market-blend weights come from ``blend_weights``, else from
    ``ff_outputs/backtest_season.json`` when it matches the scoring hash, else from a fresh season
    walk-forward (:func:`run_season_backtest`, ~1 min).
    """
    from ff.features.build import build_season_matrix, build_weekly_matrix
    info: dict[str, Any] = {}
    sm = season_matrix if season_matrix is not None else build_season_matrix(cfg, refresh=refresh)
    sp = SeasonProjector(cfg).fit(sm)
    if blend_weights is None:
        bj = Path(OUTPUTS_DIR) / "backtest_season.json"
        if bj.exists():
            try:
                with open(bj) as f:
                    prev = json.load(f)
                if prev.get("settings", {}).get("scoring_hash") == cfg.scoring_hash():
                    blend_weights = prev.get("blend_weights")
            except Exception:
                blend_weights = None
        if blend_weights is None:
            blend_weights = run_season_backtest(cfg, sm=sm, write=False)["blend_weights"]
    sp.set_blend_weights(blend_weights)
    info["season_dir"] = str(sp.save())
    info["season_blend_weights"] = sp.blend_weights
    info["season_holdout"] = {p: pm.metrics for p, pm in sp.models.items()}
    del sp
    wm = weekly_matrix if weekly_matrix is not None else build_weekly_matrix(cfg, refresh=refresh)
    wp = WeeklyProjector(cfg).fit(wm, fast=fast)
    info["weekly_dir"] = str(wp.save())
    info["feature_importance"] = str(wp.write_feature_importance())
    info["weekly_holdout"] = {p: {k: v for k, v in pm.metrics.items() if k != "trials"} for p, pm in wp.models.items()}
    return info


def write_projection_outputs(cfg: LeagueConfig, season: int = 2026, week: int = 1, ids: Any = None) -> dict[str, Path]:
    """Write ``ff_outputs/projections_<season>_w<week>.csv`` and ``season_projections_<season>.csv``."""
    out: dict[str, Path] = {}
    wk = project_week(cfg, season, week, ids=ids)
    out["weekly"] = save_projection_table(wk, Path(OUTPUTS_DIR) / f"projections_{season}_w{week}.csv")
    se = project_season(cfg, season, ids=ids)
    out["season"] = save_projection_table(se, Path(OUTPUTS_DIR) / f"season_projections_{season}.csv")
    return out
