"""Season-long (draft) projector (DESIGN.md §4): FP per game x games played + market blend.

:class:`SeasonProjector` trains, per position, on the season matrix of
:func:`ff.features.build.build_season_matrix`:

* a LightGBM regressor for ``y_fppg`` (regular-season fantasy points per played game; rows with
  >= 1 game, weighted by ``sqrt(games / 17)`` x time decay);
* a LightGBM regressor for ``y_games`` (regular-season games played, predictions clipped to 0-17);
* LightGBM quantile regressors (0.10 ... 0.90) for ``y_total`` (the season total, all rows, so the
  quantiles include the injury / benching risk).

``mean = fppg x games``; ``sd`` blends the quantile spread ``(q90 - q10) / 2.563`` with the holdout
residual sd of the total by predicted-mean decile. Market priors (``m_adp``, ``m_ecr``, ``m_espn_proj``)
are ordinary features (2015+ for ADP), so the model learns how much to trust the market.

**Market blend (draft projection).** The final projection is

    final = w_model * model_total + w_market * market_total

where ``market_total`` is the mean of the market signals available for the player among

* ``adp_implied``  = :class:`MarketCurve` (isotonic fit of actual season total vs FFC ADP, per position,
  on the training seasons) evaluated at the player's ADP,
* ``ecr_implied``  = the same curve evaluated at the FantasyPros draft ECR rank (an ECR rank is
  treated like an ADP pick; ranks beyond the ADP range decay to the position's undrafted mean),
* ``espn_scaled``  = ESPN's season projection re-scored under the league's scoring rules from its
  projected stat line (:func:`espn_points_under_scoring`, offense via :func:`ff.scoring.player_points`,
  K / DST via the kicking / DST rules with ESPN's points-allowed tiers redistributed onto the league's
  tiers), multiplied by the position's historical availability factor ``mean(games / season games)``
  of ADP-listed players (``SeasonProjector.espn_games_factor``, e.g. RB ~0.8): ESPN projects a full
  season for healthy players whereas the model / ADP curve target the expected total including the
  injury and benching risk. The unscaled league-scored number is kept as ``espn_full``.

``w_model`` / ``w_market`` are fitted with :func:`ff.models.backtest.fit_blend` (non-negative, sum to 1)
on the walk-forward out-of-fold season predictions of 2019-2025, where ADP is the only market signal
available historically; the market weight is split equally across the signals available for a
player in 2026 (``w_adp = w_ecr = w_espn = w_market / n_available``). Players without any market
signal keep the pure model projection. The blended mean shifts the model's quantiles by the same
amount (spread unchanged) and ``fppg = mean / games``.

Models are saved under ``data/ff/models/season/<scoring_hash>/``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.paths import MODELS_DIR
from ff.schemas import PROJ_COLS, validate_projection_table
from ff.scoring import player_points
from ff.utils import get_logger
from ff.models.weekly import (POSITIONS, QUANTILE_COLS, QUANTILE_LEVELS, ResidualBuckets, _fix_quantiles, _frame,
                              _json_default, _lgb_train, _spearman, save_projection_table, time_decay_weights)

log = get_logger(__name__)

__all__ = [
    "SeasonProjector", "SeasonPositionModel", "MarketCurve", "espn_points_under_scoring", "market_signals",
    "project_season", "apply_free_agent_cap", "season_model_dir", "MAX_GAMES", "FREE_AGENT_GAMES_CAP",
    "DEFAULT_BLEND_WEIGHTS", "save_projection_table",
]

MAX_GAMES: float = 17.0
#: expected-games cap for players without a team on the roster snapshot (unsigned free agents)
FREE_AGENT_GAMES_CAP: float = 4.0
DEFAULT_BLEND_WEIGHTS: dict[str, float] = {"model": 0.5, "market": 0.5}
_Q_SPREAD_Z: float = 2.5631
_BASE_PARAMS: dict[str, Any] = {
    "objective": "regression", "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 2.0, "max_bin": 63, "verbose": -1, "min_data_in_leaf": 40, "num_leaves": 15, "learning_rate": 0.03,
}
_GRID_SKILL: list[dict[str, Any]] = [
    {"num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 30},
    {"num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 50},
    {"num_leaves": 31, "learning_rate": 0.03, "min_data_in_leaf": 50},
]
_GRID_SIMPLE: list[dict[str, Any]] = [
    {"num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 30},
]
#: ESPN points-allowed tier columns -> (lo, hi) points
_ESPN_PA_TIERS: list[tuple[str, int, int]] = [
    ("pa_0", 0, 0), ("pa_1_6", 1, 6), ("pa_7_13", 7, 13), ("pa_14_17", 14, 17), ("pa_18_21", 18, 21),
    ("pa_22_27", 22, 27), ("pa_28_34", 28, 34), ("pa_35_45", 35, 45), ("pa_46p", 46, 60),
]


def season_model_dir(cfg: LeagueConfig) -> Path:
    return Path(MODELS_DIR) / "season" / cfg.scoring_hash()


# ---------------------------------------------------------------------------
# market curve (ADP / ECR rank -> expected points)
# ---------------------------------------------------------------------------

class MarketCurve:
    """Monotone (isotonic, decreasing) map from an overall ADP / ECR rank to expected points, per position.

    Fitted on rows that have a market rank. Ranks beyond the fitted range (FFC ADP lists ~200 players,
    FantasyPros ECR ranks run to 500+) decay linearly from the curve's last value to the position's
    *undrafted mean* (mean target of the training rows without a rank) over ``tail_span`` ranks, instead
    of being clipped to the last value. ``predict`` returns NaN where the rank is missing or the position
    has no curve. Stored as breakpoints so it serialises to JSON.
    """

    def __init__(self, min_rows: int = 25, tail_span: float = 150.0):
        self.min_rows = int(min_rows)
        self.tail_span = float(tail_span)
        self.breakpoints: dict[str, tuple[list[float], list[float]]] = {}
        self.tail_value: dict[str, float] = {}

    def fit(self, df: pd.DataFrame, rank_col: str = "m_adp", y_col: str = "y_total",
            position_col: str = "position") -> "MarketCurve":
        from sklearn.isotonic import IsotonicRegression
        self.breakpoints = {}
        self.tail_value = {}
        for pos, g in df.groupby(position_col):
            g = g[[rank_col, y_col]].apply(pd.to_numeric, errors="coerce")
            ranked = g.dropna()
            if len(ranked) < self.min_rows:
                continue
            iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
            iso.fit(ranked[rank_col].to_numpy(dtype=float), ranked[y_col].to_numpy(dtype=float))
            self.breakpoints[str(pos)] = (iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist())
            unranked = g[g[rank_col].isna() & g[y_col].notna()]
            last = float(iso.y_thresholds_[-1])
            self.tail_value[str(pos)] = float(min(unranked[y_col].mean(), last)) if len(unranked) >= self.min_rows else last
        return self

    def predict(self, position: pd.Series | np.ndarray | Sequence[str], rank: pd.Series | np.ndarray) -> np.ndarray:
        pos = np.asarray(pd.Series(position).astype(str))
        r = pd.to_numeric(pd.Series(rank), errors="coerce").to_numpy(dtype=float)
        out = np.full(len(r), np.nan)
        for p, (xs, ys) in self.breakpoints.items():
            m = (pos == p) & np.isfinite(r)
            if not m.any():
                continue
            xs_a, ys_a = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
            v = np.interp(r[m], xs_a, ys_a)
            x_max, y_end = float(xs_a[-1]), float(ys_a[-1])
            tail = float(self.tail_value.get(p, y_end))
            frac = np.clip((r[m] - x_max) / max(self.tail_span, 1e-9), 0.0, 1.0)
            out[m] = v + (tail - y_end) * frac
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"min_rows": self.min_rows, "tail_span": self.tail_span, "tail_value": self.tail_value,
                "breakpoints": {p: {"x": x, "y": y} for p, (x, y) in self.breakpoints.items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MarketCurve":
        c = cls(min_rows=int(d.get("min_rows", 25)), tail_span=float(d.get("tail_span", 150.0)))
        c.breakpoints = {p: (list(v["x"]), list(v["y"])) for p, v in (d.get("breakpoints") or {}).items()}
        c.tail_value = {p: float(v) for p, v in (d.get("tail_value") or {}).items()}
        return c

    def __bool__(self) -> bool:
        return bool(self.breakpoints)


# ---------------------------------------------------------------------------
# ESPN projected stat line -> league points
# ---------------------------------------------------------------------------

def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
    return pd.Series(0.0, index=df.index, dtype=float)


def _tier_value(points: int, tiers: list[tuple[int, int, float]]) -> float:
    for lo, hi, v in tiers:
        if lo <= points <= hi:
            return float(v)
    return 0.0


def espn_points_under_scoring(espn: pd.DataFrame, cfg: LeagueConfig) -> pd.Series:
    """Re-score ESPN projected stat lines (:data:`ff.data.market.ESPN_COLS`) under ``cfg``.

    Offense (QB/RB/WR/TE): :func:`ff.scoring.player_points` on the projected stat line with the
    season-total yardage bonuses zeroed (they are non-linear in a fractional line). K: FG made by
    distance (ESPN's 0-39 bucket is valued at the mean of the league's 20-29 / 30-39 rates), misses,
    PATs. DST: sacks / INTs / fumble recoveries / forced fumbles / safeties / blocked kicks / TDs plus
    the points-allowed tiers, redistributing ESPN's expected games per tier uniformly over the integer
    scores of each ESPN tier and valuing each score with the league's own tiers. Rows for positions
    without a projection get NaN.
    """
    out = pd.Series(np.nan, index=espn.index, dtype=float)
    if espn.empty:
        return out
    pos = espn["position"].astype(str)
    s = cfg.points
    sk = pos.isin(["QB", "RB", "WR", "TE"])
    if sk.any():
        scoring = {k: (0.0 if (k.startswith("bonus_") and not k.startswith("bonus_rec_")) else v) for k, v in cfg.scoring.items()}
        sub_cfg = LeagueConfig.from_dict({**cfg.to_dict(), "scoring": scoring})
        sub = espn.loc[sk].copy()
        if "fumbles_lost" in sub.columns:
            sub["rushing_fumbles_lost"] = pd.to_numeric(sub["fumbles_lost"], errors="coerce")
        out.loc[sk] = player_points(sub, sub_cfg).to_numpy()
    k = pos.eq("K")
    if k.any():
        sub = espn.loc[k]
        short = 0.5 * (s("fgm_20_29") + s("fgm_30_39"))
        pts = (short * _num(sub, "fg_made_0_39") + s("fgm_40_49") * _num(sub, "fg_made_40_49")
               + s("fgm_50p") * _num(sub, "fg_made_50p") + s("fgm") * _num(sub, "fg_made")
               + s("fgmiss") * _num(sub, "fg_missed") + s("xpm") * _num(sub, "pat_made") + s("xpmiss") * _num(sub, "pat_missed"))
        out.loc[k] = pts.to_numpy()
    d = pos.eq("DST")
    if d.any():
        sub = espn.loc[d]
        pts = (s("sack") * _num(sub, "def_sacks") + s("int") * _num(sub, "def_interceptions")
               + s("fum_rec") * _num(sub, "fumble_recovery_opp") + s("ff") * _num(sub, "def_fumbles_forced")
               + s("safe") * _num(sub, "def_safeties") + s("blk_kick") * _num(sub, "blocked_kicks")
               + s("def_td") * _num(sub, "def_tds"))
        tiers = cfg.pts_allowed_tiers()
        if tiers:
            for col, lo, hi in _ESPN_PA_TIERS:
                if col not in sub.columns:
                    continue
                avg = float(np.mean([_tier_value(p, tiers) for p in range(lo, hi + 1)]))
                pts = pts + avg * _num(sub, col)
        out.loc[d] = pts.to_numpy()
    return out


# ---------------------------------------------------------------------------
# projector
# ---------------------------------------------------------------------------

@dataclass
class SeasonPositionModel:
    position: str
    features: list[str]
    fppg: lgb.Booster
    games: lgb.Booster
    quantiles: dict[float, lgb.Booster]
    params: dict[str, Any] = field(default_factory=dict)
    rounds: dict[str, int] = field(default_factory=dict)
    resid: ResidualBuckets = field(default_factory=ResidualBuckets)
    metrics: dict[str, Any] = field(default_factory=dict)


class SeasonProjector:
    """Per-position season-long models + market curve + blend weights (see module docstring)."""

    def __init__(self, cfg: LeagueConfig, num_threads: int = 4, seed: int = 0, model_dir: str | Path | None = None):
        self.cfg = cfg
        self.num_threads = int(num_threads)
        self.seed = int(seed)
        self.model_dir = Path(model_dir) if model_dir else season_model_dir(cfg)
        self.models: dict[str, SeasonPositionModel] = {}
        self.curve_total = MarketCurve()
        self.curve_fppg = MarketCurve()
        self.espn_games_factor: dict[str, float] = {}
        self.blend_weights: dict[str, float] = dict(DEFAULT_BLEND_WEIGHTS)
        self.fit_info: dict[str, Any] = {}

    def _params(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        p = {**_BASE_PARAMS, "num_threads": self.num_threads, "seed": self.seed, "bagging_seed": self.seed,
             "feature_fraction_seed": self.seed}
        if extra:
            p.update(extra)
        return p

    # ------------------------------------------------------------------ fit
    def fit(self, season_matrix: pd.DataFrame, min_season: int = 2010, holdout_season: int | None = None,
            positions: Sequence[str] | None = None, fast: bool = False) -> "SeasonProjector":
        """Train on season-matrix rows with targets (``y_games`` not NaN) and ``season >= min_season``.

        ``holdout_season`` (default: the latest season) drives early stopping / tuning / residual
        buckets; every model is then refit on all seasons. Also fits the ADP -> points market curves
        on the training rows (``fit_market_curves``).
        """
        df = season_matrix[season_matrix["y_games"].notna() & (season_matrix["season"] >= int(min_season))]
        if df.empty:
            raise ValueError("no season training rows")
        if holdout_season is None:
            holdout_season = int(df["season"].max())
        feats_all = [c for c in df.columns if c.startswith(("r_", "x_", "t_", "o_", "a_", "m_", "d_"))]
        self.fit_info = {"min_season": int(min_season), "holdout_season": int(holdout_season),
                         "seasons": sorted(int(s) for s in df["season"].unique()), "n_rows": int(len(df))}
        for pos in (positions or POSITIONS):
            sub = df[df["position"].astype(str).eq(pos)]
            if len(sub) < 60:
                log.warning("season fit: %d rows for %s; skipped", len(sub), pos)
                continue
            t0 = time.perf_counter()
            self.models[pos] = self._fit_position(pos, sub, feats_all, int(holdout_season), fast)
            m = self.models[pos].metrics
            log.info("season fit %s: holdout total MAE %.1f spearman %.3f (%.1fs)", pos, m.get("holdout_total_mae", float("nan")),
                     m.get("holdout_total_spearman", float("nan")), time.perf_counter() - t0)
        self.fit_market_curves(df)
        return self

    def fit_market_curves(self, season_matrix: pd.DataFrame) -> "SeasonProjector":
        """Isotonic ADP -> season total / FP per game curves on rows with an ADP (and targets)."""
        df = season_matrix[season_matrix["y_games"].notna()] if "y_games" in season_matrix.columns else season_matrix
        adp_era = df[df["season"] >= 2015] if "season" in df.columns else df  # tail = undrafted mean of the ADP era
        self.curve_total = MarketCurve().fit(adp_era, rank_col="m_adp", y_col="y_total")
        self.curve_fppg = MarketCurve().fit(adp_era[adp_era["y_games"] >= 1] if "y_games" in adp_era.columns else adp_era, rank_col="m_adp", y_col="y_fppg")
        self.espn_games_factor = {}
        if "m_adp" in df.columns and "y_games" in df.columns:
            adp = df[pd.to_numeric(df["m_adp"], errors="coerce").notna()]
            if len(adp):
                season_games = np.where(adp["season"].to_numpy() >= 2021, 17.0, 16.0)
                avail = pd.Series(adp["y_games"].to_numpy(dtype=float) / season_games, index=adp.index)
                fac = avail.groupby(adp["position"].astype(str)).agg(["mean", "size"])
                self.espn_games_factor = {p: float(np.clip(r["mean"], 0.05, 1.0)) for p, r in fac.iterrows() if r["size"] >= 20}
        return self

    def _fit_position(self, pos: str, sub: pd.DataFrame, feats_all: list[str], holdout: int, fast: bool) -> SeasonPositionModel:
        nonnull = sub[feats_all].notna().mean()
        feats = [c for c in feats_all if nonnull[c] > 0.0]
        tr = sub[sub["season"] < holdout]
        va = sub[sub["season"] == holdout]
        have_holdout = len(va) >= 20 and len(tr) >= 60
        if not have_holdout:
            tr, va = sub, sub.iloc[0:0]
        ref = int(sub["season"].max())
        grid = _GRID_SKILL if (pos in ("QB", "RB", "WR", "TE") and not fast) else _GRID_SIMPLE
        if not have_holdout:
            grid = grid[:1]

        def wts(d: pd.DataFrame, games_weight: bool) -> np.ndarray:
            w = time_decay_weights(d["season"].to_numpy(), ref_season=ref)
            if games_weight:
                w = w * np.sqrt(np.clip(d["y_games"].to_numpy(dtype=float), 1.0, MAX_GAMES) / MAX_GAMES)
            return w

        # -- fppg model (rows with games)
        tr_g, va_g = tr[tr["y_games"] >= 1], va[va["y_games"] >= 1]
        X_tr, X_va = _frame(tr_g, feats), (_frame(va_g, feats) if have_holdout else None)
        y_tr, y_va = tr_g["y_fppg"].to_numpy(dtype=float), va_g["y_fppg"].to_numpy(dtype=float)
        best: tuple[float, dict[str, Any], int] | None = None
        for g in grid:
            p = self._params(g)
            b, r = _lgb_train(p, X_tr, y_tr, wts(tr_g, True), X_va, y_va, np.ones(len(va_g)), n_rounds=3000 if have_holdout else 400)
            score = float(np.sqrt(np.mean((b.predict(X_va, num_iteration=r) - y_va) ** 2))) if have_holdout else 0.0
            if best is None or score < best[0]:
                best = (score, p, r)
        assert best is not None
        _, params, r_fppg = best
        # -- games model (all rows)
        Xg_tr, Xg_va = _frame(tr, feats), (_frame(va, feats) if have_holdout else None)
        yg_tr, yg_va = tr["y_games"].to_numpy(dtype=float), va["y_games"].to_numpy(dtype=float)
        b_games, r_games = _lgb_train(params, Xg_tr, yg_tr, wts(tr, False), Xg_va, yg_va, np.ones(len(va)), n_rounds=3000 if have_holdout else 400)
        # -- quantiles of the total (all rows)
        yt_tr, yt_va = tr["y_total"].to_numpy(dtype=float), va["y_total"].to_numpy(dtype=float)
        q_rounds: dict[float, int] = {}
        q_pred: dict[float, np.ndarray] = {}
        for a in QUANTILE_LEVELS:
            qp = {**params, "objective": "quantile", "alpha": float(a), "metric": "quantile"}
            bq, rq = _lgb_train(qp, Xg_tr, yt_tr, wts(tr, False), Xg_va, yt_va, np.ones(len(va)), n_rounds=3000 if have_holdout else 400)
            q_rounds[a] = rq
            if have_holdout:
                q_pred[a] = bq.predict(Xg_va, num_iteration=rq)
        # -- holdout metrics
        metrics: dict[str, Any] = {"n_train": int(len(tr)), "n_holdout": int(len(va)), "holdout_season": holdout if have_holdout else None,
                                   "params": {k: params[k] for k in ("num_leaves", "learning_rate", "min_data_in_leaf")}}
        if have_holdout:
            b_f, _ = _lgb_train(params, X_tr, y_tr, wts(tr_g, True), n_rounds=r_fppg)
            fppg_h = np.clip(b_f.predict(Xg_va), 0.0, None)
            games_h = np.clip(b_games.predict(Xg_va, num_iteration=r_games), 0.0, MAX_GAMES)
            total_h = fppg_h * games_h
            played = yg_va >= 1
            metrics.update({
                "holdout_total_mae": float(np.mean(np.abs(total_h - yt_va))),
                "holdout_total_spearman": _spearman(total_h, yt_va),
                "holdout_fppg_mae": float(np.mean(np.abs(fppg_h[played] - va["y_fppg"].to_numpy(dtype=float)[played]))) if played.any() else float("nan"),
                "holdout_games_mae": float(np.mean(np.abs(games_h - yg_va))),
                "holdout_cov_10_90": float(np.mean((yt_va >= q_pred[0.10]) & (yt_va <= q_pred[0.90]))),
            })
            resid = ResidualBuckets.fit(total_h, yt_va)
        else:
            resid = ResidualBuckets(global_sd=float(np.std(yt_tr)))
        # -- refit on all rows
        scale = 1.0 + len(va) / max(len(tr), 1) if have_holdout else 1.0
        all_g = sub[sub["y_games"] >= 1]
        b_fppg, _ = _lgb_train(params, _frame(all_g, feats), all_g["y_fppg"].to_numpy(dtype=float), wts(all_g, True),
                               n_rounds=max(int(round(r_fppg * scale)), 20))
        X_all = _frame(sub, feats)
        w_all = wts(sub, False)
        b_games_f, _ = _lgb_train(params, X_all, sub["y_games"].to_numpy(dtype=float), w_all, n_rounds=max(int(round(r_games * scale)), 20))
        quantiles: dict[float, lgb.Booster] = {}
        yt_all = sub["y_total"].to_numpy(dtype=float)
        for a in QUANTILE_LEVELS:
            qp = {**params, "objective": "quantile", "alpha": float(a), "metric": "quantile"}
            quantiles[a], _ = _lgb_train(qp, X_all, yt_all, w_all, n_rounds=max(int(round(q_rounds[a] * scale)), 20))
        rounds = {"fppg": int(round(r_fppg * scale)), "games": int(round(r_games * scale)),
                  **{QUANTILE_COLS[a]: int(round(q_rounds[a] * scale)) for a in QUANTILE_LEVELS}}
        return SeasonPositionModel(position=pos, features=feats, fppg=b_fppg, games=b_games_f, quantiles=quantiles,
                                   params=dict(params), rounds=rounds, resid=resid, metrics=metrics)

    # -------------------------------------------------------------- predict
    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Season ProjectionTable (``week = 0``, ``source = 'model'``) for season-matrix-shaped rows."""
        if not self.models:
            raise RuntimeError("SeasonProjector has no trained models (call fit() or load())")
        parts = []
        for pos, pm in self.models.items():
            sub = rows[rows["position"].astype(str).eq(pos)]
            if sub.empty:
                continue
            X = _frame(sub, pm.features)
            fppg = np.clip(pm.fppg.predict(X), 0.0, None)
            games = np.clip(pm.games.predict(X), 0.0, MAX_GAMES)
            mean = fppg * games
            q = {QUANTILE_COLS[a]: np.clip(pm.quantiles[a].predict(X), 0.0, None) for a in QUANTILE_LEVELS}
            out = pd.DataFrame({
                "player_id": sub["player_id"].to_numpy(), "season": sub["season"].to_numpy(), "week": 0,
                "name": sub.get("name", pd.Series(index=sub.index)).to_numpy(), "position": pos,
                "team": sub.get("team", pd.Series(index=sub.index)).to_numpy(), "opponent": None,
                "p_play": 1.0, "mean": mean, "mean_if_play": mean, "games": games, "fppg": fppg, **q,
            }, index=sub.index)
            out["sd_bucket"] = pm.resid.lookup(mean)
            parts.append(out)
        if not parts:
            raise ValueError("no rows for any trained position")
        out = pd.concat(parts).sort_index()
        out = _fix_quantiles(out)
        spread = (out["q90"] - out["q10"]).to_numpy(dtype=float) / _Q_SPREAD_Z
        out["sd"] = np.maximum(0.5 * spread + 0.5 * out["sd_bucket"].to_numpy(dtype=float), 1.0)
        out["source"] = "model"
        out = out.drop(columns=["sd_bucket"])[PROJ_COLS]
        return validate_projection_table(out.reset_index(drop=True))

    # ---------------------------------------------------------------- blend
    def set_blend_weights(self, weights: Mapping[str, float]) -> None:
        w_model = float(weights.get("model", 0.5))
        w_market = float(weights.get("market", 1.0 - w_model))
        tot = max(w_model + w_market, 1e-9)
        self.blend_weights = {"model": w_model / tot, "market": w_market / tot}

    def blend(self, table: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
        """Blend a model ProjectionTable with market signals (see module docstring).

        ``market`` columns (any subset): ``player_id, adp, ecr, espn_proj_ppr, espn_full, adp_implied,
        ecr_implied, espn_scaled``. Appends ``model_mean, market_mean, n_market, adp, ecr, espn_proj (ESPN's
        own PPR total), espn_full, adp_implied, ecr_implied, espn_scaled, w_model, w_adp, w_ecr, w_espn``.
        """
        out = table.copy()
        signals = [c for c in ("adp_implied", "ecr_implied", "espn_scaled") if c in market.columns]
        m = market.drop_duplicates("player_id").set_index(market.drop_duplicates("player_id")["player_id"].astype(str))
        pid = out["player_id"].astype(str)
        for c in ("adp", "ecr", "espn_proj_ppr", "espn_full", "adp_implied", "ecr_implied", "espn_scaled"):
            out[c] = pid.map(m[c]).astype(float) if c in m.columns else np.nan
        out = out.rename(columns={"espn_proj_ppr": "espn_proj"})
        sig = out[signals].to_numpy(dtype=float) if signals else np.zeros((len(out), 0))
        n_avail = np.isfinite(sig).sum(axis=1) if signals else np.zeros(len(out), dtype=int)
        market_mean = np.full(len(out), np.nan)
        if signals:
            has = n_avail > 0
            market_mean[has] = np.nanmean(sig[has], axis=1)
        w_model_base = float(self.blend_weights.get("model", 0.5))
        w_market_base = 1.0 - w_model_base
        w_model = np.where(n_avail > 0, w_model_base, 1.0)
        w_market = 1.0 - w_model
        model_mean = out["mean"].to_numpy(dtype=float)
        final = w_model * model_mean + np.where(n_avail > 0, w_market * np.nan_to_num(market_mean), 0.0)
        delta = final - model_mean
        for c in ("q10", "q25", "q50", "q75", "q90"):
            out[c] = np.maximum(out[c].to_numpy(dtype=float) + delta, 0.0)
        out["model_mean"] = model_mean
        out["market_mean"] = market_mean
        out["n_market"] = n_avail
        out["mean"] = final
        out["mean_if_play"] = final / out["p_play"].clip(lower=1e-6)
        games = out["games"].to_numpy(dtype=float)
        out["fppg"] = np.where(games > 0.25, final / np.maximum(games, 0.25), out["fppg"])
        out["w_model"] = w_model
        per = np.where(n_avail > 0, w_market / np.maximum(n_avail, 1), 0.0)
        for c, name in (("adp_implied", "w_adp"), ("ecr_implied", "w_ecr"), ("espn_scaled", "w_espn")):
            out[name] = np.where(np.isfinite(out[c].to_numpy(dtype=float)), per, 0.0) if c in signals else 0.0
        out["source"] = np.where(n_avail > 0, "blend", "model")
        out.attrs["blend_weights"] = {"model": w_model_base, "market": w_market_base}
        return validate_projection_table(out)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path | None = None) -> Path:
        d = Path(path) if path else self.model_dir
        d.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {"scoring_hash": self.cfg.scoring_hash(), "positions": {}, "fit_info": self.fit_info,
                                "blend_weights": self.blend_weights, "curve_total": self.curve_total.to_dict(),
                                "curve_fppg": self.curve_fppg.to_dict(), "espn_games_factor": self.espn_games_factor,
                                "seed": self.seed}
        for pos, pm in self.models.items():
            pm.fppg.save_model(str(d / f"{pos}_fppg.txt"))
            pm.games.save_model(str(d / f"{pos}_games.txt"))
            for a, b in pm.quantiles.items():
                b.save_model(str(d / f"{pos}_{QUANTILE_COLS[a]}.txt"))
            meta["positions"][pos] = {"features": pm.features, "params": pm.params, "rounds": pm.rounds,
                                      "resid": pm.resid.to_dict(), "metrics": pm.metrics}
        with open(d / "meta.json", "w") as f:
            json.dump(meta, f, indent=1, default=_json_default)
        log.info("saved season models to %s", d)
        return d

    @classmethod
    def load(cls, cfg: LeagueConfig, path: str | Path | None = None) -> "SeasonProjector":
        d = Path(path) if path else season_model_dir(cfg)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no trained season models at {d} (run ff.models.backtest.train_all)")
        with open(meta_path) as f:
            meta = json.load(f)
        self = cls(cfg, seed=int(meta.get("seed", 0)), model_dir=d)
        self.fit_info = meta.get("fit_info", {})
        self.blend_weights = dict(meta.get("blend_weights", DEFAULT_BLEND_WEIGHTS))
        self.curve_total = MarketCurve.from_dict(meta.get("curve_total", {}))
        self.curve_fppg = MarketCurve.from_dict(meta.get("curve_fppg", {}))
        self.espn_games_factor = {k: float(v) for k, v in (meta.get("espn_games_factor") or {}).items()}
        for pos, m in meta["positions"].items():
            self.models[pos] = SeasonPositionModel(
                position=pos, features=list(m["features"]), fppg=lgb.Booster(model_file=str(d / f"{pos}_fppg.txt")),
                games=lgb.Booster(model_file=str(d / f"{pos}_games.txt")),
                quantiles={a: lgb.Booster(model_file=str(d / f"{pos}_{QUANTILE_COLS[a]}.txt")) for a in QUANTILE_LEVELS},
                params=dict(m.get("params", {})), rounds=dict(m.get("rounds", {})),
                resid=ResidualBuckets.from_dict(m.get("resid", {})), metrics=dict(m.get("metrics", {})))
        return self


# ---------------------------------------------------------------------------
# market signals for a draft season + CLI-facing projection
# ---------------------------------------------------------------------------

def market_signals(cfg: LeagueConfig, rows: pd.DataFrame, season: int, curve: MarketCurve, ids: Any = None,
                   use_espn: bool = True, games_factor: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Market signals for season-prediction rows: ``player_id, adp, ecr, espn_proj_ppr, adp_implied, ecr_implied,
    espn_full, espn_scaled``.

    ``adp`` / ``ecr`` come from the rows' ``m_adp`` / ``m_ecr`` features (FFC ADP, FantasyPros draft ECR);
    ``espn_full`` re-scores the cached ESPN season projection under ``cfg`` and ``espn_scaled`` multiplies it
    by the position's availability factor ``games_factor`` (1.0 when not given). NaN when unavailable.
    """
    out = pd.DataFrame({"player_id": rows["player_id"].astype(str).to_numpy()}, index=rows.index)
    pos = rows["position"].astype(str)
    out["adp"] = pd.to_numeric(rows["m_adp"], errors="coerce").to_numpy() if "m_adp" in rows.columns else np.nan
    out["ecr"] = pd.to_numeric(rows["m_ecr"], errors="coerce").to_numpy() if "m_ecr" in rows.columns else np.nan
    out["adp_implied"] = curve.predict(pos, out["adp"]) if curve else np.nan
    out["ecr_implied"] = curve.predict(pos, out["ecr"]) if curve else np.nan
    out["espn_proj_ppr"] = np.nan
    out["espn_full"] = np.nan
    out["espn_scaled"] = np.nan
    if use_espn:
        try:
            from ff.data.market import load_espn_projections
            e = load_espn_projections(season, ids=ids)
            if e is not None and len(e):
                e = e[e["player_id"].notna() & e["proj_pts"].notna()].drop_duplicates("player_id").copy()
                e["espn_scaled"] = espn_points_under_scoring(e, cfg)
                e = e.set_index(e["player_id"].astype(str))
                out["espn_proj_ppr"] = out["player_id"].map(e["proj_pts"]).astype(float)
                out["espn_full"] = out["player_id"].map(e["espn_scaled"]).astype(float)
                fac = pos.map(lambda p: float((games_factor or {}).get(p, 1.0))).to_numpy(dtype=float)
                out["espn_scaled"] = out["espn_full"].to_numpy(dtype=float) * fac
        except Exception as exc:  # pragma: no cover - cache / network problems
            log.warning("ESPN season projections unavailable for %d: %s", season, exc)
    return out


def apply_free_agent_cap(table: pd.DataFrame, cap: float = FREE_AGENT_GAMES_CAP) -> pd.DataFrame:
    """Cap ``games`` (and scale ``mean`` / quantiles / ``sd`` proportionally) for rows without a team.

    Season-prediction rows keep last season's players and the ESPN / ADP lists even when the player is
    not on any roster at the snapshot; such unsigned free agents get at most ``cap`` expected games and a
    ``note`` column value ``'unsigned'``.
    """
    out = table.copy()
    if "note" not in out.columns:
        out["note"] = ""
    team = out["team"] if "team" in out.columns else pd.Series(None, index=out.index)
    fa = team.isna() | team.astype(str).str.strip().isin(["", "None", "nan", "FA"])
    if not fa.any():
        return out
    games = out["games"].to_numpy(dtype=float)
    new_games = np.where(fa, np.minimum(games, cap), games)
    ratio = np.where(games > 1e-9, new_games / np.maximum(games, 1e-9), 1.0)
    for c in ("mean", "mean_if_play", "q10", "q25", "q50", "q75", "q90", "sd"):
        if c in out.columns:
            out[c] = out[c].to_numpy(dtype=float) * ratio
    out["games"] = new_games
    out.loc[fa, "note"] = "unsigned"
    return out


def project_season(cfg: LeagueConfig, season: int = 2026, projector: SeasonProjector | None = None,
                   ids: Any = None, use_espn: bool = True) -> pd.DataFrame:
    """Blended draft ProjectionTable (``week = 0``) for ``season`` from the saved season models.

    Rows come from :func:`ff.features.build.build_season_prediction_rows`; the blend follows the module
    docstring with the projector's fitted ``blend_weights``; players without a team on the roster
    snapshot are capped by :func:`apply_free_agent_cap`. Extra columns document the components.
    """
    from ff.features.build import build_season_prediction_rows
    proj = projector or SeasonProjector.load(cfg)
    rows = build_season_prediction_rows(cfg, season=season, ids=ids)
    table = proj.predict(rows)
    market = market_signals(cfg, rows, season, proj.curve_total, ids=ids, use_espn=use_espn, games_factor=proj.espn_games_factor)
    out = proj.blend(table, market)
    out = apply_free_agent_cap(out)
    return out.sort_values("mean", ascending=False).reset_index(drop=True)
