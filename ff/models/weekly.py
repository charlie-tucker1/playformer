"""Per-position weekly projectors (DESIGN.md §4): mean + quantiles + play probability.

For every position (QB, RB, WR, TE, K, DST) :class:`WeeklyProjector` trains, on the
weekly modeling matrix of :mod:`ff.features.build`:

* a LightGBM mean regressor on ``y_fp`` (played rows only), tuned on a holdout
  season (num_leaves / learning_rate / min_data_in_leaf / objective grid + early
  stopping) and refit on every training season with the tuned round count;
* LightGBM quantile regressors at 0.10 / 0.25 / 0.50 / 0.75 / 0.90 (same features);
* an XGBoost mean regressor blended with the LightGBM mean (weight tuned on the
  holdout season, 50/50 when no holdout is available);
* a LightGBM binary classifier for ``y_played`` trained on **all** rows using the
  availability / roster / depth-chart features plus rolling usage.

Feature selection: one full-width LightGBM fit ranks the 1,497 features by gain
and only the top ``n_features`` (per position) feed every other model, which
keeps training fast without losing accuracy (measured: identical holdout MAE).
Sample weights decay with a half-life of :data:`HALF_LIFE_SEASONS` seasons.
Rows from 2016+ carry the ffopportunity ``x_`` features; earlier rows have NaN
there (LightGBM / XGBoost route missing values natively).

:meth:`WeeklyProjector.predict` returns a ProjectionTable
(:func:`ff.schemas.validate_projection_table`): ``p_play`` from the classifier
with hard overrides (Out / inactive-suspended-cut roster status -> 0, Doubtful capped at
:data:`DOUBTFUL_CAP`, Questionable capped at :data:`QUESTIONABLE_CAP`, an explicit ESPN 0-point weekly
projection capped at :data:`NOT_PROJECTED_CAP` in the live season),
``mean_if_play`` from the blended regressors, ``mean = p_play * mean_if_play``,
sorted quantiles (floored per position by ``ff.models.calibration.fix_quantiles``:
0 for RB/WR/TE) and ``sd`` = mixture sd from a conditional sd that blends the
quantile spread ``(q90 - q10) / 2.563`` with the empirical holdout residual sd of
the position / predicted-mean decile bucket.

Models are saved under ``data/ff/models/weekly/<scoring_hash>/`` as LightGBM
text files (``<pos>_mean.txt``, ``<pos>_q10.txt`` ..., ``<pos>_clf.txt``), an
XGBoost JSON (``<pos>_xgb.json``) and ``meta.json`` (features, params, blend
weights, residual buckets, holdout metrics).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ff.config import LeagueConfig
from ff.paths import MODELS_DIR, OUTPUTS_DIR
from ff.schemas import PROJ_COLS, validate_projection_table
from ff.utils import get_logger

try:  # owned by another track; fall back to a private helper when absent
    from ff.models.calibration import fix_quantiles as _fix_quantiles_ext
except Exception:  # pragma: no cover - only when calibration.py is missing
    _fix_quantiles_ext = None

log = get_logger(__name__)

__all__ = [
    "WeeklyProjector", "PositionModel", "POSITIONS", "QUANTILE_LEVELS", "QUANTILE_COLS", "HALF_LIFE_SEASONS",
    "QUESTIONABLE_CAP", "DOUBTFUL_CAP", "NOT_PROJECTED_CAP", "time_decay_weights", "classifier_features", "weekly_model_dir",
    "project_week", "save_projection_table", "attach_week_market", "espn_status_overrides",
]

POSITIONS: tuple[str, ...] = ("QB", "RB", "WR", "TE", "K", "DST")
QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_COLS: dict[float, str] = {0.10: "q10", 0.25: "q25", 0.50: "q50", 0.75: "q75", 0.90: "q90"}
#: sample-weight half-life (seasons) for the time decay
HALF_LIFE_SEASONS: float = 4.0
#: p_play caps for the game-week injury report designations
QUESTIONABLE_CAP: float = 0.97
DOUBTFUL_CAP: float = 0.15
#: p_play cap when ESPN explicitly projects 0 points for the week (status ``NOT_PROJECTED``)
NOT_PROJECTED_CAP: float = 0.35
#: (q90 - q10) of a normal in sd units
_Q_SPREAD_Z: float = 2.5631
#: features kept after the gain ranking, per position (K / DST are simpler models)
DEFAULT_N_FEATURES: dict[str, int] = {"QB": 300, "RB": 350, "WR": 350, "TE": 300, "K": 120, "DST": 150}
#: minimum played rows to train a position model
MIN_TRAIN_ROWS: int = 200

_BASE_PARAMS: dict[str, Any] = {
    "objective": "regression", "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 1.0, "max_bin": 63, "verbose": -1, "min_data_in_leaf": 100, "num_leaves": 31, "learning_rate": 0.03,
}
#: tuning grid on the holdout season (skill positions); K / DST use the smaller grid
_GRID_SKILL: list[dict[str, Any]] = [
    {"num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 100},
    {"num_leaves": 31, "learning_rate": 0.03, "min_data_in_leaf": 100},
    {"num_leaves": 63, "learning_rate": 0.02, "min_data_in_leaf": 200},
    {"num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 50},
]
_GRID_SIMPLE: list[dict[str, Any]] = [
    {"num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 100},
    {"num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 100},
]
_GRID_FAST: list[dict[str, Any]] = [
    {"num_leaves": 15, "learning_rate": 0.04, "min_data_in_leaf": 100},
    {"num_leaves": 31, "learning_rate": 0.04, "min_data_in_leaf": 100},
]
_XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror", "eta": 0.03, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.7,
    "min_child_weight": 50, "lambda": 1.0, "tree_method": "hist", "max_bin": 63,
}
_CLF_PARAMS: dict[str, Any] = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 63, "verbose": -1,
}
#: rolling-usage columns allowed into the play-probability classifier (besides every ``a_`` feature)
_CLF_EXTRA: tuple[str, ...] = (
    "r_games_car", "r_games_ytd", "r_offense_pct_l1", "r_offense_pct_l3", "r_offense_pct_ewm2", "r_offense_pct_ewm5",
    "r_offense_pct_ytd", "r_offense_snaps_ewm5", "r_offense_snaps_l1", "r_st_snaps_ewm5", "r_st_snaps_l3",
    "r_fp_ewm5", "r_fp_ewm2", "r_fp_ytd", "r_fp_car", "r_fp_l1", "r_touches_ewm5", "r_opportunities_ewm5",
    "r_attempts_ewm5", "r_attempts_l1", "r_dropbacks_ewm5", "r_fg_att_ewm5", "r_pat_att_ewm5", "r_prev_fp",
    "r_prev_games", "r_prev_offense_pct", "r_prev2_games", "r_last_gap", "r_fp_ewm5_pos_rank", "r_fp_ytd_pos_rank",
    "m_adp_filled", "m_has_adp", "m_adp_pos_rank", "m_log_adp", "d_years_exp", "d_rookie", "d_draft_round",
    "d_draft_pick", "d_age", "d_new_team", "t_home", "t_games_ytd", "t_spread", "t_implied_total",
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def weekly_model_dir(cfg: LeagueConfig) -> Path:
    return Path(MODELS_DIR) / "weekly" / cfg.scoring_hash()


def time_decay_weights(season: np.ndarray | pd.Series, ref_season: int | None = None,
                       half_life: float = HALF_LIFE_SEASONS) -> np.ndarray:
    """``0.5 ** ((ref_season - season) / half_life)``; ``ref_season`` defaults to the latest season."""
    s = np.asarray(season, dtype=float)
    ref = float(np.nanmax(s)) if ref_season is None else float(ref_season)
    return np.power(0.5, np.clip(ref - s, 0.0, None) / float(half_life))


def classifier_features(columns: Iterable[str]) -> list[str]:
    """Availability / roster / depth-chart features + a small set of rolling usage columns."""
    cols = list(columns)
    have = set(cols)
    out = [c for c in cols if c.startswith("a_")]
    out += [c for c in _CLF_EXTRA if c in have and c not in out]
    return out


def _fix_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    """Sort crossing quantiles and floor them per position (delegates to calibration.fix_quantiles)."""
    if _fix_quantiles_ext is not None:
        return _fix_quantiles_ext(df)
    out = df.copy()
    qcols = list(QUANTILE_COLS.values())
    q = np.sort(out[qcols].to_numpy(dtype=float), axis=1)
    floors = np.where(out["position"].astype(str).isin(["QB", "K", "DST"]), -12.0, 0.0)
    out[qcols] = np.maximum(q, floors[:, None])
    return out


def _frame(rows: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Feature frame in model order (missing columns -> NaN), float32."""
    X = rows.reindex(columns=list(features))
    return X.astype("float32")


def _pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _lgb_train(params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None,
               Xv: pd.DataFrame | None = None, yv: np.ndarray | None = None, wv: np.ndarray | None = None,
               n_rounds: int = 3000, early_stopping: int = 100) -> tuple[lgb.Booster, int]:
    """Train a booster; with a validation set use early stopping and return the best iteration."""
    dtrain = lgb.Dataset(X, label=y, weight=w, free_raw_data=False)
    if Xv is not None and len(Xv):
        dvalid = lgb.Dataset(Xv, label=yv, weight=wv, reference=dtrain, free_raw_data=False)
        booster = lgb.train(params, dtrain, num_boost_round=n_rounds, valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
        best = int(booster.best_iteration or booster.current_iteration())
        return booster, max(best, 1)
    booster = lgb.train(params, dtrain, num_boost_round=n_rounds)
    return booster, n_rounds


@dataclass
class ResidualBuckets:
    """Empirical residual sd by predicted-mean decile (fitted on holdout predictions)."""
    edges: list[float] = field(default_factory=list)
    sds: list[float] = field(default_factory=list)
    global_sd: float = 6.0

    @classmethod
    def fit(cls, pred: np.ndarray, y: np.ndarray, n_buckets: int = 10, min_rows: int = 30) -> "ResidualBuckets":
        pred = np.asarray(pred, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(pred) & np.isfinite(y)
        pred, y = pred[ok], y[ok]
        if len(pred) < min_rows:
            return cls(global_sd=float(np.std(y - pred)) if len(pred) > 1 else 6.0)
        resid = y - pred
        g = float(np.std(resid))
        edges = np.unique(np.quantile(pred, np.linspace(0, 1, n_buckets + 1)[1:-1])).tolist()
        idx = np.searchsorted(np.array(edges), pred, side="right")
        sds = []
        for b in range(len(edges) + 1):
            r = resid[idx == b]
            sds.append(float(np.std(r)) if len(r) >= min_rows else g)
        return cls(edges=edges, sds=sds, global_sd=g)

    def lookup(self, pred: np.ndarray) -> np.ndarray:
        if not self.edges:
            return np.full(len(pred), self.global_sd)
        idx = np.searchsorted(np.array(self.edges), np.asarray(pred, dtype=float), side="right")
        return np.array(self.sds, dtype=float)[idx]

    def to_dict(self) -> dict[str, Any]:
        return {"edges": self.edges, "sds": self.sds, "global_sd": self.global_sd}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ResidualBuckets":
        return cls(edges=list(d.get("edges", [])), sds=list(d.get("sds", [])), global_sd=float(d.get("global_sd", 6.0)))


@dataclass
class PositionModel:
    """Trained boosters + metadata for one position."""
    position: str
    features: list[str]
    clf_features: list[str]
    lgb_mean: lgb.Booster
    quantiles: dict[float, lgb.Booster]
    xgb_mean: xgb.Booster | None = None
    clf: lgb.Booster | None = None
    blend_w: float = 0.5                      # weight of the LightGBM mean in the blend
    params: dict[str, Any] = field(default_factory=dict)
    n_rounds: int = 0
    resid: ResidualBuckets = field(default_factory=ResidualBuckets)
    metrics: dict[str, Any] = field(default_factory=dict)
    xgb_rounds: int = 0

    def importance(self, top: int | None = None) -> pd.DataFrame:
        gain = self.lgb_mean.feature_importance("gain")
        split = self.lgb_mean.feature_importance("split")
        df = pd.DataFrame({"feature": self.features, "gain": gain, "split": split})
        df["gain_share"] = df["gain"] / max(df["gain"].sum(), 1e-9)
        df = df.sort_values("gain", ascending=False).reset_index(drop=True)
        return df.head(top) if top else df


# ---------------------------------------------------------------------------
# projector
# ---------------------------------------------------------------------------

class WeeklyProjector:
    """Per-position weekly projection models (see module docstring).

    Parameters
    ----------
    cfg : LeagueConfig
        Scoring config (models are keyed by ``cfg.scoring_hash()``).
    n_features : dict | int | None
        Features kept per position after the gain ranking (default :data:`DEFAULT_N_FEATURES`).
    num_threads, seed
        LightGBM / XGBoost threads and seeds.
    """

    def __init__(self, cfg: LeagueConfig, n_features: Mapping[str, int] | int | None = None,
                 num_threads: int = 4, seed: int = 0, model_dir: str | Path | None = None):
        self.cfg = cfg
        if isinstance(n_features, int):
            self.n_features = {p: n_features for p in POSITIONS}
        else:
            self.n_features = {**DEFAULT_N_FEATURES, **dict(n_features or {})}
        self.num_threads = int(num_threads)
        self.seed = int(seed)
        self.model_dir = Path(model_dir) if model_dir else weekly_model_dir(cfg)
        self.models: dict[str, PositionModel] = {}
        self.fit_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ fit
    def _params(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        p = {**_BASE_PARAMS, "num_threads": self.num_threads, "seed": self.seed, "bagging_seed": self.seed,
             "feature_fraction_seed": self.seed}
        if extra:
            p.update(extra)
        return p

    def fit(self, matrix: pd.DataFrame, min_season: int = 2012, holdout_season: int | None = None,
            positions: Sequence[str] | None = None, fast: bool = False, tune: bool = True) -> "WeeklyProjector":
        """Train every position model on ``matrix`` (weekly matrix rows).

        Only regular-season rows with ``season >= min_season`` are used. ``holdout_season`` (default:
        the latest season in the data) is held out for tuning / early stopping / the blend weight /
        residual buckets; the final models are refit on all seasons (holdout included) with the tuned
        round counts. ``fast=True`` shrinks the tuning grid (used by the walk-forward backtest).
        """
        df = matrix
        if "season_type" in df.columns:
            df = df[df["season_type"].astype(str).eq("REG")]
        df = df[df["season"] >= int(min_season)]
        if df.empty:
            raise ValueError("no training rows")
        feats_all = [c for c in df.columns if c.startswith(("r_", "x_", "t_", "o_", "a_", "m_", "d_"))]
        if holdout_season is None:
            holdout_season = int(df["season"].max())
        self.fit_info = {"min_season": int(min_season), "holdout_season": int(holdout_season), "fast": bool(fast),
                         "seasons": sorted(int(s) for s in df["season"].unique()), "n_rows": int(len(df))}
        for pos in (positions or POSITIONS):
            sub = df[df["position"].astype(str).eq(pos)]
            if sub.empty:
                log.warning("weekly fit: no rows for %s", pos)
                continue
            t0 = time.perf_counter()
            pm = self._fit_position(pos, sub, feats_all, int(holdout_season), fast=fast, tune=tune)
            if pm is not None:
                self.models[pos] = pm
                log.info("weekly fit %s: %d feats, rounds %d, blend_w %.2f, holdout MAE %.3f (%.1fs)", pos,
                         len(pm.features), pm.n_rounds, pm.blend_w, pm.metrics.get("holdout_mae", float("nan")),
                         time.perf_counter() - t0)
        return self

    def _fit_position(self, pos: str, sub: pd.DataFrame, feats_all: list[str], holdout: int, fast: bool,
                      tune: bool) -> PositionModel | None:
        played = sub["y_played"].fillna(0).eq(1)
        reg = sub[played]
        if len(reg) < MIN_TRAIN_ROWS:
            log.warning("weekly fit: only %d played rows for %s; skipped", len(reg), pos)
            return None
        # drop features that are entirely missing for this position
        nonnull = reg[feats_all].notna().mean()
        feats = [c for c in feats_all if nonnull[c] > 0.0]
        tr = reg[reg["season"] < holdout]
        va = reg[reg["season"] == holdout]
        have_holdout = len(va) >= 50 and len(tr) >= MIN_TRAIN_ROWS
        if not have_holdout:
            tr, va = reg, reg.iloc[0:0]
        ref = int(reg["season"].max())
        w_tr = time_decay_weights(tr["season"].to_numpy(), ref_season=ref)
        y_tr = tr["y_fp"].to_numpy(dtype=float)
        y_va = va["y_fp"].to_numpy(dtype=float)
        w_va = np.ones(len(va))
        X_tr_full = _frame(tr, feats)
        X_va_full = _frame(va, feats) if have_holdout else None

        # -- 1) full-width fit -> feature ranking
        params = self._params()
        b0, r0 = _lgb_train(params, X_tr_full, y_tr, w_tr, X_va_full, y_va, w_va, n_rounds=1500 if have_holdout else 300)
        gain = pd.Series(b0.feature_importance("gain"), index=feats)
        n_keep = int(self.n_features.get(pos, 300))
        keep = gain[gain > 0].sort_values(ascending=False).index[:n_keep].tolist()
        if len(keep) < 10:
            keep = gain.sort_values(ascending=False).index[:max(10, min(n_keep, len(feats)))].tolist()
        X_tr = X_tr_full[keep]
        X_va = X_va_full[keep] if have_holdout else None
        del X_tr_full, X_va_full

        # -- 2) tuning grid on the selected features
        grid = _GRID_FAST if fast else (_GRID_SKILL if pos in ("QB", "RB", "WR", "TE") else _GRID_SIMPLE)
        if not tune or not have_holdout:
            grid = grid[:1]
        best: tuple[float, dict[str, Any], int] | None = None
        trials: list[dict[str, Any]] = []
        for g in grid:
            for objective in (("regression", "huber") if (have_holdout and not fast) else ("regression",)):
                p = self._params({**g, "objective": objective})
                if objective == "huber":
                    p["alpha"] = float(np.quantile(np.abs(y_tr - np.median(y_tr)), 0.9))
                    p["metric"] = "l2"
                b, r = _lgb_train(p, X_tr, y_tr, w_tr, X_va, y_va, w_va, n_rounds=3000 if have_holdout else r0)
                if have_holdout:
                    pred = b.predict(X_va, num_iteration=r)
                    score = float(np.sqrt(np.mean((pred - y_va) ** 2)))
                else:
                    score = 0.0
                trials.append({**g, "objective": objective, "rounds": r, "holdout_rmse": score})
                if best is None or score < best[0]:
                    best = (score, p, r)
        assert best is not None
        _, best_params, best_rounds = best
        # -- 3) holdout predictions of the tuned LightGBM mean
        if have_holdout:
            b_mean_h, _ = _lgb_train(best_params, X_tr, y_tr, w_tr, n_rounds=best_rounds)
            pred_l = b_mean_h.predict(X_va)
        else:
            pred_l = np.zeros(0)
        # -- 4) XGBoost mean + blend weight
        xparams = {**_XGB_PARAMS, "nthread": self.num_threads, "seed": self.seed}
        dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, missing=np.nan)
        if have_holdout:
            dva = xgb.DMatrix(X_va, label=y_va, missing=np.nan)
            bx = xgb.train(xparams, dtr, num_boost_round=3000, evals=[(dva, "v")], early_stopping_rounds=100,
                           verbose_eval=False)
            x_rounds = max(int(bx.best_iteration) + 1, 1)
            pred_x = bx.predict(dva, iteration_range=(0, x_rounds))
            ws = np.linspace(0, 1, 11)
            rmse = [float(np.sqrt(np.mean((w * pred_l + (1 - w) * pred_x - y_va) ** 2))) for w in ws]
            blend_w = float(ws[int(np.argmin(rmse))])
            pred_blend = blend_w * pred_l + (1 - blend_w) * pred_x
        else:
            x_rounds = max(int(best_rounds * 1.5), 50)
            blend_w = 0.5
            pred_x = np.zeros(0)
            pred_blend = np.zeros(0)
        # -- 5) quantile round counts (early stopping on the holdout pinball loss)
        q_rounds: dict[float, int] = {}
        q_pred: dict[float, np.ndarray] = {}
        for a in QUANTILE_LEVELS:
            qp = {**best_params, "objective": "quantile", "alpha": float(a), "metric": "quantile"}
            qp.pop("alpha_huber", None)
            bq, rq = _lgb_train(qp, X_tr, y_tr, w_tr, X_va, y_va, w_va, n_rounds=3000 if have_holdout else best_rounds)
            q_rounds[a] = rq
            if have_holdout:
                q_pred[a] = bq.predict(X_va, num_iteration=rq)
        # -- 6) classifier (all rows) on availability features
        clf_feats = [c for c in classifier_features(sub.columns) if c in feats_all]
        clf_feats = [c for c in clf_feats if sub[c].notna().any()]
        clf_tr = sub[sub["season"] < holdout] if have_holdout else sub
        clf_va = sub[sub["season"] == holdout] if have_holdout else sub.iloc[0:0]
        yc_tr = clf_tr["y_played"].fillna(0).to_numpy(dtype=float)
        clf: lgb.Booster | None = None
        clf_rounds = 0
        clf_metrics: dict[str, float] = {}
        if 0 < yc_tr.mean() < 1 and len(clf_feats):
            cparams = {**_CLF_PARAMS, "num_threads": self.num_threads, "seed": self.seed}
            wc_tr = time_decay_weights(clf_tr["season"].to_numpy(), ref_season=ref)
            Xc_tr = _frame(clf_tr, clf_feats)
            if len(clf_va):
                Xc_va = _frame(clf_va, clf_feats)
                yc_va = clf_va["y_played"].fillna(0).to_numpy(dtype=float)
                bc, clf_rounds = _lgb_train(cparams, Xc_tr, yc_tr, wc_tr, Xc_va, yc_va, np.ones(len(clf_va)), n_rounds=2000)
                pc = np.clip(bc.predict(Xc_va, num_iteration=clf_rounds), 1e-6, 1 - 1e-6)
                clf_metrics = {"clf_logloss": float(-np.mean(yc_va * np.log(pc) + (1 - yc_va) * np.log(1 - pc))),
                               "clf_brier": float(np.mean((pc - yc_va) ** 2)), "clf_auc": _auc(yc_va, pc),
                               "clf_base_rate": float(yc_va.mean())}
            else:
                clf_rounds = 300
            # refit on all rows
            Xc_all = _frame(sub, clf_feats)
            yc_all = sub["y_played"].fillna(0).to_numpy(dtype=float)
            wc_all = time_decay_weights(sub["season"].to_numpy(), ref_season=ref)
            clf, _ = _lgb_train(cparams, Xc_all, yc_all, wc_all, n_rounds=max(clf_rounds, 20))
        # -- 7) holdout metrics + residual buckets
        metrics: dict[str, Any] = {"n_train": int(len(tr)), "n_holdout": int(len(va)), "n_features_full": len(feats),
                                   "trials": trials, "holdout_season": holdout if have_holdout else None, **clf_metrics}
        if have_holdout:
            metrics.update({
                "holdout_mae": float(np.mean(np.abs(pred_blend - y_va))),
                "holdout_rmse": float(np.sqrt(np.mean((pred_blend - y_va) ** 2))),
                "holdout_mae_lgb": float(np.mean(np.abs(pred_l - y_va))),
                "holdout_mae_xgb": float(np.mean(np.abs(pred_x - y_va))),
                "holdout_spearman": _spearman(pred_blend, y_va),
                "holdout_pinball": {QUANTILE_COLS[a]: _pinball(y_va, q_pred[a], a) for a in QUANTILE_LEVELS},
                "holdout_cov_10_90": float(np.mean((y_va >= q_pred[0.10]) & (y_va <= q_pred[0.90]))),
            })
            resid = ResidualBuckets.fit(pred_blend, y_va)
        else:
            resid = ResidualBuckets(global_sd=float(np.std(y_tr)))
        # -- 8) refit everything on all played rows with the tuned round counts
        scale = 1.0 + (len(va) / max(len(tr), 1)) if have_holdout else 1.0
        X_all = _frame(reg, keep)
        y_all = reg["y_fp"].to_numpy(dtype=float)
        w_all = time_decay_weights(reg["season"].to_numpy(), ref_season=ref)
        n_final = max(int(round(best_rounds * scale)), 20)
        b_mean, _ = _lgb_train(best_params, X_all, y_all, w_all, n_rounds=n_final)
        quantiles: dict[float, lgb.Booster] = {}
        for a in QUANTILE_LEVELS:
            qp = {**best_params, "objective": "quantile", "alpha": float(a), "metric": "quantile"}
            bq, _ = _lgb_train(qp, X_all, y_all, w_all, n_rounds=max(int(round(q_rounds[a] * scale)), 20))
            quantiles[a] = bq
        d_all = xgb.DMatrix(X_all, label=y_all, weight=w_all, missing=np.nan)
        x_final = max(int(round(x_rounds * scale)), 20)
        bx_final = xgb.train(xparams, d_all, num_boost_round=x_final)
        return PositionModel(position=pos, features=keep, clf_features=clf_feats, lgb_mean=b_mean, quantiles=quantiles,
                             xgb_mean=bx_final, clf=clf, blend_w=blend_w, params={k: v for k, v in best_params.items()},
                             n_rounds=n_final, resid=resid, metrics=metrics, xgb_rounds=x_final)

    # -------------------------------------------------------------- predict
    def predict(self, rows: pd.DataFrame, status_overrides: Mapping[str, str] | None = None,
                apply_overrides: bool = True) -> pd.DataFrame:
        """ProjectionTable for feature rows (weekly-matrix columns; ``y_`` columns not needed).

        ``status_overrides`` maps ``player_id`` to an external status (``OUT``, ``INJURY_RESERVE``/``IR``,
        ``SUSPENSION``, ``DOUBTFUL``, ``QUESTIONABLE``) used on top of the matrix' injury-report / roster
        features (e.g. the ESPN status for the current week when nflverse has no report yet).
        Extra columns ``mean_lgb``, ``mean_xgb``, ``p_play_raw``, ``sd_if_play`` are appended after
        :data:`ff.schemas.PROJ_COLS`.
        """
        if not self.models:
            raise RuntimeError("WeeklyProjector has no trained models (call fit() or load())")
        parts: list[pd.DataFrame] = []
        for pos, pm in self.models.items():
            sub = rows[rows["position"].astype(str).eq(pos)]
            if sub.empty:
                continue
            X = _frame(sub, pm.features)
            m_l = pm.lgb_mean.predict(X)
            if pm.xgb_mean is not None:
                m_x = pm.xgb_mean.predict(xgb.DMatrix(X, missing=np.nan))
            else:
                m_x = m_l
            mip = pm.blend_w * m_l + (1.0 - pm.blend_w) * m_x
            q = {QUANTILE_COLS[a]: pm.quantiles[a].predict(X) for a in QUANTILE_LEVELS}
            if pm.clf is not None:
                Xc = _frame(sub, pm.clf_features)
                p_raw = np.clip(pm.clf.predict(Xc), 0.0, 1.0)
            else:
                p_raw = np.ones(len(sub))
            if pos == "DST":
                p_raw = np.ones(len(sub))
            out = pd.DataFrame({
                "player_id": sub["player_id"].to_numpy(), "season": sub["season"].to_numpy(),
                "week": sub["week"].to_numpy(), "name": sub.get("name", pd.Series(index=sub.index)).to_numpy(),
                "position": pos, "team": sub.get("team", pd.Series(index=sub.index)).to_numpy(),
                "opponent": sub.get("opponent", pd.Series(index=sub.index)).to_numpy(),
                "p_play_raw": p_raw, "mean_if_play": mip, "mean_lgb": m_l, "mean_xgb": m_x, **q,
            }, index=sub.index)
            out["sd_bucket"] = pm.resid.lookup(mip)
            parts.append(out)
        if not parts:
            raise ValueError("no rows for any trained position")
        out = pd.concat(parts).sort_index()
        out["p_play"] = out["p_play_raw"].to_numpy()
        if apply_overrides:
            out["p_play"] = self._override_p_play(out, rows.loc[out.index], status_overrides)
        out = _fix_quantiles(out)
        spread_sd = (out["q90"] - out["q10"]).to_numpy(dtype=float) / _Q_SPREAD_Z
        sd_play = np.maximum(0.5 * spread_sd + 0.5 * out["sd_bucket"].to_numpy(dtype=float), 0.25)
        p = out["p_play"].to_numpy(dtype=float)
        mip = out["mean_if_play"].to_numpy(dtype=float)
        var = p * (sd_play ** 2 + mip ** 2) - (p * mip) ** 2
        out["sd_if_play"] = sd_play
        out["sd"] = np.sqrt(np.maximum(var, 1e-6))
        out["mean"] = p * mip
        out["games"] = np.nan
        out["fppg"] = np.nan
        out["source"] = "model"
        out = out.drop(columns=["sd_bucket"])
        extra = ["mean_lgb", "mean_xgb", "p_play_raw", "sd_if_play"]
        out = out[PROJ_COLS + extra]
        return validate_projection_table(out.reset_index(drop=True))

    @staticmethod
    def _override_p_play(out: pd.DataFrame, rows: pd.DataFrame, status_overrides: Mapping[str, str] | None) -> np.ndarray:
        p = out["p_play"].to_numpy(dtype=float).copy()
        pos = out["position"].astype(str).to_numpy()
        is_dst = pos == "DST"
        if "a_report_status" in rows.columns:
            rs = pd.to_numeric(rows["a_report_status"], errors="coerce").to_numpy()
            p = np.where((rs == 3) & ~is_dst, 0.0, p)
            p = np.where((rs == 2) & ~is_dst, np.minimum(p, DOUBTFUL_CAP), p)
            p = np.where((rs == 1) & ~is_dst, np.minimum(p, QUESTIONABLE_CAP), p)
        if "a_roster_status" in rows.columns:
            # INA (1), SUS/EXE (3), CUT/RET (5) -> cannot play. RES/PUP (2) and DEV (4) rows are left to the
            # classifier: in the historical matrix such rows only exist when the player did play (stale
            # roster status), prediction rows exclude reserve players upstream and the ESPN status
            # override (INJURY_RESERVE / OUT / SUSPENSION) covers the live season.
            ro = pd.to_numeric(rows["a_roster_status"], errors="coerce").to_numpy()
            p = np.where(np.isin(ro, [1.0, 3.0, 5.0]) & ~is_dst, 0.0, p)
        if status_overrides:
            st = out["player_id"].astype(str).map(lambda k: str(status_overrides.get(k, "") or "").upper()).to_numpy()
            zero = np.isin(st, ["OUT", "INJURY_RESERVE", "IR", "SUSPENSION", "SUSPENDED", "PUP", "NFI"])
            p = np.where(zero & ~is_dst, 0.0, p)
            p = np.where((st == "DOUBTFUL") & ~is_dst, np.minimum(p, DOUBTFUL_CAP), p)
            p = np.where((st == "NOT_PROJECTED") & ~is_dst, np.minimum(p, NOT_PROJECTED_CAP), p)
            p = np.where(np.isin(st, ["QUESTIONABLE", "DAY_TO_DAY"]) & ~is_dst, np.minimum(p, QUESTIONABLE_CAP), p)
        p[is_dst] = 1.0
        return np.clip(p, 0.0, 1.0)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path | None = None) -> Path:
        d = Path(path) if path else self.model_dir
        d.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {"scoring_hash": self.cfg.scoring_hash(), "positions": {}, "fit_info": self.fit_info,
                                "n_features": self.n_features, "seed": self.seed}
        for pos, pm in self.models.items():
            pm.lgb_mean.save_model(str(d / f"{pos}_mean.txt"))
            for a, b in pm.quantiles.items():
                b.save_model(str(d / f"{pos}_{QUANTILE_COLS[a]}.txt"))
            if pm.clf is not None:
                pm.clf.save_model(str(d / f"{pos}_clf.txt"))
            if pm.xgb_mean is not None:
                pm.xgb_mean.save_model(str(d / f"{pos}_xgb.json"))
            meta["positions"][pos] = {
                "features": pm.features, "clf_features": pm.clf_features, "blend_w": pm.blend_w, "params": pm.params,
                "n_rounds": pm.n_rounds, "xgb_rounds": pm.xgb_rounds, "resid": pm.resid.to_dict(), "metrics": pm.metrics,
                "has_clf": pm.clf is not None, "has_xgb": pm.xgb_mean is not None,
            }
        with open(d / "meta.json", "w") as f:
            json.dump(meta, f, indent=1, default=_json_default)
        log.info("saved weekly models to %s", d)
        return d

    @classmethod
    def load(cls, cfg: LeagueConfig, path: str | Path | None = None) -> "WeeklyProjector":
        d = Path(path) if path else weekly_model_dir(cfg)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no trained weekly models at {d} (run ff.models.backtest.train_all)")
        with open(meta_path) as f:
            meta = json.load(f)
        self = cls(cfg, n_features=meta.get("n_features"), seed=int(meta.get("seed", 0)), model_dir=d)
        self.fit_info = meta.get("fit_info", {})
        for pos, m in meta["positions"].items():
            quantiles = {a: lgb.Booster(model_file=str(d / f"{pos}_{QUANTILE_COLS[a]}.txt")) for a in QUANTILE_LEVELS}
            clf = lgb.Booster(model_file=str(d / f"{pos}_clf.txt")) if m.get("has_clf") else None
            bx = None
            if m.get("has_xgb"):
                bx = xgb.Booster()
                bx.load_model(str(d / f"{pos}_xgb.json"))
            self.models[pos] = PositionModel(
                position=pos, features=list(m["features"]), clf_features=list(m["clf_features"]),
                lgb_mean=lgb.Booster(model_file=str(d / f"{pos}_mean.txt")), quantiles=quantiles, xgb_mean=bx, clf=clf,
                blend_w=float(m["blend_w"]), params=dict(m.get("params", {})), n_rounds=int(m.get("n_rounds", 0)),
                resid=ResidualBuckets.from_dict(m.get("resid", {})), metrics=dict(m.get("metrics", {})),
                xgb_rounds=int(m.get("xgb_rounds", 0)))
        return self

    # ------------------------------------------------------------ reporting
    def feature_importance(self, top: int = 30) -> pd.DataFrame:
        """Top ``top`` features per position by LightGBM gain (columns: position, rank, feature, gain, gain_share, split)."""
        frames = []
        for pos, pm in self.models.items():
            imp = pm.importance(top)
            imp.insert(0, "rank", np.arange(1, len(imp) + 1))
            imp.insert(0, "position", pos)
            frames.append(imp)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["position", "rank", "feature", "gain", "split", "gain_share"])

    def write_feature_importance(self, path: str | Path | None = None, top: int = 30) -> Path:
        path = Path(path) if path else Path(OUTPUTS_DIR) / "feature_importance_weekly.md"
        imp = self.feature_importance(top)
        lines = [f"# Weekly model feature importance (scoring {self.cfg.scoring_hash()})", "",
                 "LightGBM gain of the refit mean regressor per position; `gain_share` is the share of the total gain "
                 "of the selected feature set.", ""]
        for pos in self.models:
            pm = self.models[pos]
            lines += [f"## {pos}  ({len(pm.features)} selected features, {pm.n_rounds} rounds, blend_w(lgb)={pm.blend_w:.2f})", "",
                      "| rank | feature | gain share | splits |", "|---:|---|---:|---:|"]
            for _, r in imp[imp["position"] == pos].iterrows():
                lines.append(f"| {int(r['rank'])} | `{r['feature']}` | {100 * r['gain_share']:.2f}% | {int(r['split'])} |")
            lines.append("")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines))
        return path


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


# ---------------------------------------------------------------------------
# CLI-facing helpers
# ---------------------------------------------------------------------------

def espn_status_overrides(season: int, week: int | None = None, ids: Any = None) -> dict[str, str]:
    """``player_id -> status`` from the cached ESPN projections (empty when unavailable).

    The status is ESPN's ``injury_status`` (``OUT``, ``INJURY_RESERVE``, ``SUSPENSION``, ``DOUBTFUL``,
    ``QUESTIONABLE`` ...); for a weekly file, an active player whom ESPN explicitly projects at 0 points
    gets ``NOT_PROJECTED`` (ESPN zeroes players it does not expect to play / be used), which caps
    ``p_play`` at :data:`NOT_PROJECTED_CAP` in :meth:`WeeklyProjector.predict`.
    """
    try:
        from ff.data.market import load_espn_projections
        e = load_espn_projections(season, week=week, ids=ids)
    except Exception as exc:  # pragma: no cover - network / cache problems
        log.warning("ESPN status overrides unavailable: %s", exc)
        return {}
    if e is None or e.empty or "injury_status" not in e.columns:
        return {}
    e = e[e["player_id"].notna()]
    out: dict[str, str] = {}
    zeroing = {"OUT", "INJURY_RESERVE", "SUSPENSION", "DOUBTFUL"}
    for pid, st, pts, pos in zip(e["player_id"], e["injury_status"], e.get("proj_pts", pd.Series(np.nan, index=e.index)), e["position"]):
        st = str(st).upper() if isinstance(st, str) else ""
        if week is not None and pos != "DST" and pd.notna(pts) and float(pts) == 0.0 and st not in zeroing:
            out[str(pid)] = "NOT_PROJECTED"
        elif st:
            out[str(pid)] = st
    return out


def attach_week_market(table: pd.DataFrame, cfg: LeagueConfig, season: int, week: int, ids: Any = None) -> pd.DataFrame:
    """Append ``adp`` (FFC), ``ecr`` / ``ecr_pos_rank`` (FantasyPros weekly), ``espn_proj`` (ESPN week projection
    re-scored under ``cfg``) and ``espn_status`` columns when the cached feeds are available."""
    out = table.copy()
    try:
        from ff.data.market import load_espn_projections, load_fantasypros_positions, load_ffc_adp
        from ff.features.market_features import ffc_format_for, fp_scoring_for
        from ff.models.season import espn_points_under_scoring
    except Exception as exc:  # pragma: no cover
        log.warning("market columns unavailable: %s", exc)
        return out
    pid = out["player_id"].astype(str)
    try:
        adp = load_ffc_adp(season, fmt=ffc_format_for(cfg), ids=ids)
        if len(adp):
            m = adp[adp["player_id"].notna()].drop_duplicates("player_id").set_index(adp[adp["player_id"].notna()].drop_duplicates("player_id")["player_id"].astype(str))["adp"]
            out["adp"] = pid.map(m).astype(float)
    except Exception as exc:
        log.warning("FFC ADP unavailable: %s", exc)
    try:
        fp = load_fantasypros_positions("weekly", fp_scoring_for(cfg), week=week, season=season, ids=ids)
        if len(fp):
            fp = fp[fp["player_id"].notna()].drop_duplicates("player_id")
            fp = fp.set_index(fp["player_id"].astype(str))
            out["ecr_pos_rank"] = pid.map(fp["rank_ecr"]).astype(float)
            out["ecr_ave"] = pid.map(fp["rank_ave"]).astype(float)
    except Exception as exc:
        log.warning("FantasyPros weekly ECR unavailable: %s", exc)
    try:
        e = load_espn_projections(season, week=week, ids=ids)
        if len(e):
            e = e[e["player_id"].notna()].drop_duplicates("player_id").copy()
            e["espn_scaled"] = espn_points_under_scoring(e, cfg)
            e = e.set_index(e["player_id"].astype(str))
            out["espn_proj"] = pid.map(e["espn_scaled"]).astype(float)
            out["espn_proj_ppr"] = pid.map(e["proj_pts"]).astype(float)
            out["espn_status"] = pid.map(e["injury_status"]).astype(object)
    except Exception as exc:
        log.warning("ESPN weekly projections unavailable: %s", exc)
    return out


def project_week(cfg: LeagueConfig, season: int, week: int, projector: WeeklyProjector | None = None,
                 ids: Any = None, use_espn_status: bool = True, market: bool = True) -> pd.DataFrame:
    """ProjectionTable for NFL ``week`` of ``season`` from the saved weekly models.

    Builds the prediction rows (:func:`ff.features.build.build_prediction_rows`), applies the ESPN
    injury status of the current season as extra ``p_play`` overrides (nflverse publishes the injury
    report only during the week) and appends market columns (``adp``, ``ecr_pos_rank``, ``espn_proj``).
    """
    from ff.features.build import build_prediction_rows
    proj = projector or WeeklyProjector.load(cfg)
    rows = build_prediction_rows(cfg, season=season, week=week, ids=ids)
    overrides = espn_status_overrides(season, week=week, ids=ids) if use_espn_status else {}
    table = proj.predict(rows, status_overrides=overrides)
    if market:
        table = attach_week_market(table, cfg, season, week, ids=ids)
    return table.sort_values("mean", ascending=False).reset_index(drop=True)


def save_projection_table(df: pd.DataFrame, path: str | Path, decimals: int = 2) -> Path:
    """Write a ProjectionTable as CSV with a leading ``rank`` (by ``mean``) and ``pos_rank`` column."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out = out.sort_values("mean", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.insert(1, "pos_rank", out.groupby("position")["mean"].rank(ascending=False, method="first").astype(int))
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].round(decimals)
    out.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(out))
    return path
