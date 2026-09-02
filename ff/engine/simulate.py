"""Correlated Monte Carlo scoring, matchup win probability and season/playoff simulation.

Pure functions of ProjectionTable rows (``ff.schemas.PROJ_COLS``), a
:class:`ff.config.LeagueConfig` and a :class:`ff.platforms.base.LeagueSnapshot`.
No data files, no network.

Sampling model (Gaussian copula)
--------------------------------
``Z = N @ A.T`` with ``N`` iid standard normals and ``A A^T = C`` the within-game
correlation matrix from :func:`ff.models.calibration.build_correlation_matrix`;
``U = Φ(Z)`` are correlated uniforms and each player's score is
``Distribution.ppf(U)`` (mixture of a DNP atom at 0 and the monotone quantile
interpolant). Players in different NFL games are independent.

Common random numbers
---------------------
:class:`SeasonSimulator` samples **every rostered player** (plus
``extra_players``) each week in a deterministic order, so two simulators built
from the same seed and the same player universe see identical noise; only the
lineups differ. :func:`evaluate_roster_change` uses this to get low-noise deltas.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ff.config import NON_LINEUP_SLOTS, LeagueConfig
from ff.engine.lineup import assign_slots, eligibility_matrix, optimize_lineup
from ff.models.calibration import (
    QuantileParams, build_correlation_matrix, build_quantile_params, correlation_factor, nearest_psd, ppf_mixture,
)
from ff.platforms.base import LeagueSnapshot
from ff.schemas import normalize_position
from ff.utils import get_logger

log = get_logger(__name__)

#: Roster slots whose players cannot be started (in addition to BN which can).
UNPLAYABLE_SLOTS = ("IR", "TAXI")
#: Coefficient of variation of weekly points given active, by position (season -> weekly fallback).
WEEKLY_CV = {"QB": 0.35, "RB": 0.50, "WR": 0.55, "TE": 0.60, "K": 0.45, "DST": 0.60}


# ---------------------------------------------------------------------------
# Correlated score sampler
# ---------------------------------------------------------------------------

def _resolve_corr(rows: pd.DataFrame, corr: Any) -> np.ndarray:
    """Turn a correlation spec into a PSD matrix aligned with ``rows``.

    ``None`` -> literature defaults; a mapping ``{(pos_a, pos_b, relation): rho}``
    (``{}`` = independent); or a ready ``(k, k)`` matrix.
    """
    k = len(rows)
    if isinstance(corr, np.ndarray):
        if corr.shape != (k, k):
            raise ValueError(f"corr matrix shape {corr.shape} does not match {k} rows")
        return nearest_psd(corr)
    if corr is not None and not isinstance(corr, Mapping):
        raise TypeError("corr must be None, a mapping keyed by (pos_a, pos_b, relation) or a numpy matrix")
    return build_correlation_matrix(rows, corr)


def _game_key(team: Any, opp: Any) -> str:
    t = "" if team is None or (isinstance(team, float) and np.isnan(team)) else str(team)
    o = "" if opp is None or (isinstance(opp, float) and np.isnan(opp)) else str(opp)
    return "|".join(sorted((t, o)))


@dataclass
class ScoreSampler:
    """Pre-computed copula factor + quantile interpolants for a fixed set of rows."""

    rows: pd.DataFrame
    params: QuantileParams
    C: np.ndarray
    A: np.ndarray
    player_ids: list[str]
    index: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, rows: pd.DataFrame, corr: Any = None, sort: bool = False) -> "ScoreSampler":
        df = rows.copy()
        df["player_id"] = df["player_id"].astype(str)
        df = df.drop_duplicates("player_id", keep="first")
        if sort and len(df):
            opp = df["opponent"] if "opponent" in df.columns else pd.Series([None] * len(df), index=df.index)
            key = [_game_key(t, o) for t, o in zip(df["team"], opp)] if "team" in df.columns else [""] * len(df)
            df = df.assign(_gk=key).sort_values(["_gk", "player_id"], kind="stable").drop(columns="_gk")
        df = df.reset_index(drop=True)
        if "opponent" not in df.columns:
            df["opponent"] = None
        if "team" not in df.columns:
            df["team"] = None
        params = build_quantile_params(df)
        C = _resolve_corr(df, corr) if len(df) else np.zeros((0, 0))
        A = correlation_factor(C)
        ids = df["player_id"].tolist()
        return cls(df, params, C, A, ids, {p: i for i, p in enumerate(ids)})

    @property
    def k(self) -> int:
        return len(self.player_ids)

    def sample_normals(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((int(n), self.k))

    def scores_from_normals(self, N: np.ndarray) -> np.ndarray:
        if self.k == 0:
            return np.zeros((N.shape[0], 0))
        Z = N @ self.A.T
        return ppf_mixture(self.params, ndtr(Z))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(n, k)`` correlated scores, columns in ``self.player_ids`` order."""
        return self.scores_from_normals(self.sample_normals(n, rng))

    def columns(self, player_ids: Iterable[str]) -> np.ndarray:
        return np.array([self.index[str(p)] for p in player_ids if str(p) in self.index], dtype=int)

    def means(self) -> np.ndarray:
        return pd.to_numeric(self.rows["mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def sample_scores(proj_rows: pd.DataFrame, n: int, rng: np.random.Generator, corr: Any = None) -> np.ndarray:
    """``(n, k)`` matrix of correlated fantasy scores, column ``j`` = row ``j`` of ``proj_rows``.

    Rows with duplicate ``player_id`` keep the first occurrence (later
    duplicates get the same column as the first).
    """
    sampler = ScoreSampler.build(proj_rows, corr=corr, sort=False)
    S = sampler.sample(n, rng)
    ids = proj_rows["player_id"].astype(str).tolist()
    if len(ids) == sampler.k:
        return S
    return S[:, sampler.columns(ids)]


def matchup_win_prob(my_rows: pd.DataFrame, opp_rows: pd.DataFrame, cfg: LeagueConfig | None = None,
                     n: int = 10000, rng: np.random.Generator | None = None,
                     corr: Any = None) -> tuple[float, float, float, float, float]:
    """``(p_win, my_mean, opp_mean, my_sd, opp_sd)`` for two starting lineups.

    ``my_rows`` / ``opp_rows`` are the *starters'* ProjectionTable rows (use
    :func:`ff.engine.lineup.optimize_lineup` first for a full roster). Both
    lineups are drawn from ONE joint sample so shared-game correlations are
    respected; ties count 0.5. Means/sds are the Monte Carlo totals.
    """
    rng = np.random.default_rng(20260901) if rng is None else rng
    my = my_rows.copy()
    my["player_id"] = my["player_id"].astype(str)
    opp = opp_rows.copy()
    opp["player_id"] = opp["player_id"].astype(str)
    my = my.drop_duplicates("player_id")
    opp = opp.drop_duplicates("player_id")
    joint = pd.concat([my, opp[~opp["player_id"].isin(my["player_id"])]], ignore_index=True)
    sampler = ScoreSampler.build(joint, corr=corr, sort=False)
    S = sampler.sample(n, rng)
    my_tot = S[:, sampler.columns(my["player_id"])].sum(axis=1) if len(my) else np.zeros(n)
    opp_tot = S[:, sampler.columns(opp["player_id"])].sum(axis=1) if len(opp) else np.zeros(n)
    p = float(np.mean(my_tot > opp_tot) + 0.5 * np.mean(my_tot == opp_tot))
    return p, float(my_tot.mean()), float(opp_tot.mean()), float(my_tot.std()), float(opp_tot.std())


# ---------------------------------------------------------------------------
# One league week
# ---------------------------------------------------------------------------

@dataclass
class WeekSample:
    """Team totals for one simulated league week."""

    week: int
    team_ids: list[str]
    team_scores: np.ndarray                       # (n, T)
    lineups: dict[str, list[str]]                 # team_id -> starter player_ids
    expected: np.ndarray                          # (T,) sum of projected means of the starters
    sampler: ScoreSampler
    player_scores: np.ndarray                     # (n, k) in sampler order

    def score_of(self, team_id: str) -> np.ndarray:
        return self.team_scores[:, self.team_ids.index(str(team_id))]


def _week_rows(table: pd.DataFrame, week: int | None) -> pd.DataFrame:
    df = table
    if week is not None and "week" in df.columns and df["week"].nunique() > 1:
        df = df[df["week"].astype(int) == int(week)]
    df = df.copy()
    df["player_id"] = df["player_id"].astype(str)
    return df.drop_duplicates("player_id", keep="first")


def _norm_rosters(rosters: pd.DataFrame) -> pd.DataFrame:
    r = rosters.copy()
    r["team_id"] = r["team_id"].astype(str)
    r["player_id"] = r["player_id"].astype(str)
    if "slot" not in r.columns:
        r["slot"] = "BN"
    return r


def _team_lineups(proj: pd.DataFrame, rosters: pd.DataFrame, cfg: LeagueConfig, team_ids: Sequence[str],
                  lineups: str = "optimal") -> dict[str, list[str]]:
    """Starter ids per team (mean-optimal, or the platform's set lineup when ``lineups='current'``)."""
    slots = cfg.roster.starter_slots()
    pidx = {p: i for i, p in enumerate(proj["player_id"].tolist())}
    positions_all = [normalize_position(p) or str(p).upper() for p in proj["position"]]
    means_all = pd.to_numeric(proj["mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    out: dict[str, list[str]] = {}
    for tid in team_ids:
        r = rosters[rosters["team_id"] == str(tid)]
        slot = r["slot"].astype(object)
        playable = r[~slot.isin(UNPLAYABLE_SLOTS)]
        if lineups == "current":
            set_ = playable[slot.loc[playable.index].notna() & ~slot.loc[playable.index].isin(NON_LINEUP_SLOTS)]
            if len(set_):
                out[str(tid)] = [p for p in set_["player_id"] if p in pidx]
                continue
        idx = [pidx[p] for p in playable["player_id"] if p in pidx]
        if not idx:
            out[str(tid)] = []
            continue
        pos = [positions_all[i] for i in idx]
        vals = means_all[idx]
        assign, _ = assign_slots(vals, pos, slots, cfg)
        out[str(tid)] = [proj["player_id"].iat[idx[i]] for i in np.flatnonzero(assign >= 0)]
    return out


def simulate_week(proj: pd.DataFrame, rosters: pd.DataFrame, cfg: LeagueConfig, n: int,
                  rng: np.random.Generator, corr: Any = None, extra_players: Iterable[str] = (),
                  lineups: str = "optimal", team_ids: Sequence[str] | None = None,
                  week: int | None = None) -> WeekSample:
    """Sample every rostered player once and total each team's best lineup.

    ``proj`` is the week's ProjectionTable; ``rosters`` follows
    ``LeagueSnapshot.rosters`` (``team_id, player_id, slot``). Players absent
    from ``proj`` score 0 (bye / out). ``extra_players`` are sampled too (for
    common-random-number comparisons). ``lineups='current'`` uses the slots set
    on the platform when present, else the mean-optimal lineup.
    """
    proj = _week_rows(proj, week)
    ros = _norm_rosters(rosters)
    tids = [str(t) for t in (team_ids if team_ids is not None else ros["team_id"].drop_duplicates().tolist())]
    universe = set(ros["player_id"]) | {str(p) for p in extra_players}
    rows = proj[proj["player_id"].isin(universe)]
    sampler = ScoreSampler.build(rows, corr=corr, sort=True)
    S = sampler.scores_from_normals(sampler.sample_normals(n, rng))
    lu = _team_lineups(sampler.rows, ros, cfg, tids, lineups=lineups)
    T = len(tids)
    M = np.zeros((sampler.k, T))
    means = sampler.means()
    expected = np.zeros(T)
    for t, tid in enumerate(tids):
        cols = sampler.columns(lu[tid])
        M[cols, t] = 1.0
        expected[t] = means[cols].sum() if len(cols) else 0.0
    team_scores = S @ M if sampler.k else np.zeros((n, T))
    return WeekSample(int(week or 0), tids, team_scores, lu, expected, sampler, S)


# ---------------------------------------------------------------------------
# Season simulator
# ---------------------------------------------------------------------------

@dataclass
class SeasonSimResult:
    """Output of :meth:`SeasonSimulator.run`.

    ``per_team`` columns: ``team_id, team_name, exp_wins, exp_losses, playoff_odds,
    bye_odds, title_odds, finals_odds, avg_seed, exp_points`` (sorted by title odds).
    Raw per-simulation arrays are kept for downstream analysis.
    """

    per_team: pd.DataFrame
    meta: dict[str, Any]
    team_ids: list[str]
    wins: np.ndarray            # (n, T) final regular-season wins (ties count 0.5)
    points: np.ndarray          # (n, T) final regular-season points for
    rank: np.ndarray            # (n, T) final regular-season rank (0 = top seed)
    champion: np.ndarray        # (n,) team index of the champion
    finalist: np.ndarray        # (n, T) bool

    def team(self, team_id: str) -> dict[str, Any]:
        row = self.per_team[self.per_team["team_id"] == str(team_id)]
        if row.empty:
            raise KeyError(team_id)
        return row.iloc[0].to_dict()


def weekly_from_season(season_table: pd.DataFrame, n_weeks: int = 17) -> pd.DataFrame:
    """Coarse per-week ProjectionTable from season-long rows (``week == 0``).

    ``p_play = games / n_weeks``, ``mean_if_play = fppg`` and quantiles from a
    position-typical coefficient of variation. Byes are not modelled. Used as a
    fallback by :class:`SeasonSimulator` when a week has no weekly projections.
    """
    df = season_table.copy()
    df["player_id"] = df["player_id"].astype(str)
    fppg = pd.to_numeric(df.get("fppg"), errors="coerce")
    games = pd.to_numeric(df.get("games"), errors="coerce")
    mean = pd.to_numeric(df.get("mean"), errors="coerce")
    fppg = fppg.fillna(mean / games.clip(lower=1)).fillna(0.0)
    games = games.fillna(n_weeks * 0.9)
    p = (games / n_weeks).clip(0.05, 1.0)
    pos = df["position"].astype(str).str.upper()
    cv = pos.map(WEEKLY_CV).fillna(0.5)
    sd_play = (cv * fppg.abs()).clip(lower=1.0)
    from ff.models.calibration import Z_LEVELS
    out = df[["player_id", "name", "position", "team", "season"]].copy() if "season" in df.columns else \
        df[["player_id", "name", "position", "team"]].copy()
    out["week"] = 0
    out["opponent"] = None
    out["p_play"] = p.to_numpy()
    out["mean_if_play"] = fppg.to_numpy()
    out["mean"] = (p * fppg).to_numpy()
    var = p * sd_play ** 2 + p * (1 - p) * fppg ** 2
    out["sd"] = np.sqrt(var).to_numpy()
    for q, z in zip(["q10", "q25", "q50", "q75", "q90"], Z_LEVELS):
        out[q] = (fppg + sd_play * (z * 0.9 if z < 0 else z * 1.15)).to_numpy()
    out["games"] = games.to_numpy()
    out["fppg"] = fppg.to_numpy()
    out["source"] = "season_fallback"
    return out


def _bracket_order(size: int) -> list[int]:
    """Standard bracket seed order (0-based) for a power-of-two bracket: 8 -> [0,7,3,4,1,6,2,5]."""
    order = [0]
    while len(order) < size:
        m = len(order) * 2
        order = [x for s in order for x in (s, m - 1 - s)]
    return order


class SeasonSimulator:
    """Monte Carlo rest-of-season simulation: standings, playoff seeds, bracket, champion.

    Parameters
    ----------
    snapshot : league state (teams' records, rosters, schedule with recorded scores).
    projections_by_week : ``{week: ProjectionTable}`` for remaining weeks (a single
        multi-week table is accepted too). A missing week falls back to the
        nearest available week's table (logged) or to ``week 0`` season rows.
    cfg : league config (default ``snapshot.config``).
    rng : numpy Generator (default seeded).
    corr : correlation spec (see :func:`sample_scores`).
    extra_players : ids sampled every week even if unrostered (common random numbers).
    lineups : ``'optimal'`` (every team starts its mean-optimal lineup every week) or
        ``'current'`` (this week's platform lineups when set, optimal afterwards).
    standings_from : ``'teams'`` (records in ``snapshot.teams``), ``'schedule'``
        (recompute from recorded scores) or ``'auto'``.
    """

    def __init__(self, snapshot: LeagueSnapshot, projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame,
                 cfg: LeagueConfig | None = None, rng: np.random.Generator | None = None, corr: Any = None,
                 extra_players: Iterable[str] = (), lineups: str = "optimal", standings_from: str = "auto"):
        self.snapshot = snapshot
        self.cfg = cfg or snapshot.config
        self.rng = np.random.default_rng(20260901) if rng is None else rng
        self.corr = corr
        self.extra_players = {str(p) for p in extra_players}
        self.lineups = lineups
        self.standings_from = standings_from
        self.projections: dict[int, pd.DataFrame] = self._index_projections(projections_by_week)
        self.fallbacks: dict[int, str] = {}

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _index_projections(proj: Mapping[int, pd.DataFrame] | pd.DataFrame) -> dict[int, pd.DataFrame]:
        out: dict[int, pd.DataFrame] = {}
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

    def table_for_week(self, week: int) -> pd.DataFrame | None:
        """Projection rows for ``week`` with nearest-week / season-row fallback."""
        if week in self.projections:
            return _week_rows(self.projections[week], week)
        weekly = sorted(w for w in self.projections if w > 0)
        if weekly:
            below = [w for w in weekly if w < week]
            src = max(below) if below else min(weekly)
            self.fallbacks[week] = f"week {src} projections"
            return _week_rows(self.projections[src], src)
        if 0 in self.projections:
            self.fallbacks[week] = "season-long rows"
            return weekly_from_season(self.projections[0])
        return None

    def _playoff_structure(self) -> tuple[int, int, int, list[list[int]]]:
        """``(P, byes, bracket_size, weeks_per_round)``."""
        po = self.cfg.playoffs
        P = max(1, int(po.teams))
        size = 1 << max(0, (P - 1).bit_length())
        byes = size - P
        if int(po.byes) != byes:
            log.warning("playoffs.byes=%s inconsistent with %s teams; using %s byes (bracket of %s)", po.byes, P, byes, size)
        rounds = int(math.log2(size)) if size > 1 else 0
        weeks: list[list[int]] = []
        w = int(po.start_week)
        for r in range(rounds):
            if r == rounds - 1 and po.two_week_championship:
                weeks.append([w, w + 1])
                w += 2
            else:
                weeks.append([w])
                w += 1
        return P, byes, size, weeks

    # ---------------------------------------------------------------- run
    def run(self, n: int = 2000) -> SeasonSimResult:
        t0 = time.perf_counter()
        n = int(n)
        cfg = self.cfg
        snap = self.snapshot
        teams = snap.teams.copy()
        teams["team_id"] = teams["team_id"].astype(str)
        tids = teams["team_id"].tolist()
        T = len(tids)
        tix = {t: i for i, t in enumerate(tids)}
        sched = snap.schedule.copy()
        for c in ("home_team_id", "away_team_id"):
            sched[c] = sched[c].astype(str)
        sched["week"] = pd.to_numeric(sched["week"], errors="coerce").fillna(0).astype(int)
        sched["playoff"] = sched["playoff"].fillna(False).astype(bool) if "playoff" in sched.columns else False
        for c in ("home_score", "away_score"):
            sched[c] = pd.to_numeric(sched[c], errors="coerce") if c in sched.columns else np.nan
        sched = sched[sched["home_team_id"].isin(tix) & sched["away_team_id"].isin(tix)]
        reg_weeks = int(cfg.regular_season_weeks)
        reg = sched[(~sched["playoff"]) & (sched["week"] <= reg_weeks) & (sched["week"] >= 1)]
        recorded = reg["home_score"].notna() & reg["away_score"].notna()
        played, unplayed = reg[recorded], reg[~recorded]

        # base standings
        wins = np.zeros(T); losses = np.zeros(T); ties = np.zeros(T); pf = np.zeros(T)
        mode = self.standings_from
        if mode == "auto":
            rec_cols = pd.to_numeric(teams.get("wins"), errors="coerce").fillna(0).sum() + \
                pd.to_numeric(teams.get("losses"), errors="coerce").fillna(0).sum()
            mode = "schedule" if (rec_cols == 0 and len(played)) else "teams"
        if mode == "teams":
            wins = pd.to_numeric(teams.get("wins"), errors="coerce").fillna(0).to_numpy(dtype=float)
            losses = pd.to_numeric(teams.get("losses"), errors="coerce").fillna(0).to_numpy(dtype=float)
            ties = pd.to_numeric(teams.get("ties"), errors="coerce").fillna(0).to_numpy(dtype=float)
            pf = pd.to_numeric(teams.get("points_for"), errors="coerce").fillna(0).to_numpy(dtype=float)
        else:
            for g in played.itertuples():
                h, a = tix[g.home_team_id], tix[g.away_team_id]
                pf[h] += g.home_score; pf[a] += g.away_score
                if g.home_score > g.away_score:
                    wins[h] += 1; losses[a] += 1
                elif g.home_score < g.away_score:
                    wins[a] += 1; losses[h] += 1
                else:
                    ties[h] += 1; ties[a] += 1

        # weekly team scores for every week we need
        P, byes, size, round_weeks = self._playoff_structure()
        sim_weeks = sorted(set(unplayed["week"].tolist()) | {w for ws in round_weeks for w in ws})
        week_scores: dict[int, np.ndarray] = {}
        week_expected: dict[int, np.ndarray] = {}
        missing_weeks: list[int] = []
        for w in sim_weeks:
            table = self.table_for_week(w)
            if table is None or table.empty:
                missing_weeks.append(w)
                week_scores[w] = np.zeros((n, T))
                week_expected[w] = np.zeros(T)
                continue
            lu = self.lineups if (w == min(sim_weeks) and self.lineups == "current") else "optimal"
            ws = simulate_week(table, snap.rosters, cfg, n, self.rng, corr=self.corr,
                               extra_players=self.extra_players, lineups=lu, team_ids=tids, week=w)
            week_scores[w] = ws.team_scores
            week_expected[w] = ws.expected
        if missing_weeks:
            log.warning("no projections for weeks %s; those weeks score 0 for everyone", missing_weeks)

        # regular season
        W = np.repeat(wins[None, :], n, axis=0)
        L = np.repeat(losses[None, :], n, axis=0)
        TI = np.repeat(ties[None, :], n, axis=0)
        PF = np.repeat(pf[None, :], n, axis=0)
        for g in unplayed.itertuples():
            h, a = tix[g.home_team_id], tix[g.away_team_id]
            hs, as_ = week_scores[g.week][:, h], week_scores[g.week][:, a]
            hw = hs > as_; aw = as_ > hs; tie = ~hw & ~aw
            W[:, h] += hw; W[:, a] += aw
            L[:, h] += aw; L[:, a] += hw
            TI[:, h] += tie; TI[:, a] += tie
            PF[:, h] += hs; PF[:, a] += as_
        eff_wins = W + 0.5 * TI
        noise = self.rng.random((n, T)) * 1e-6
        key = eff_wins * 1e6 + PF + noise
        order = np.argsort(-key, axis=1, kind="stable")          # order[i, s] = team at seed s
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(T)[None, :].repeat(n, 0), axis=1)

        # recorded playoff results (week -> T x T margin matrix, NaN when not played)
        rec_po: dict[int, np.ndarray] = {}
        po_games = sched[sched["playoff"] | (sched["week"] > reg_weeks)]
        po_games = po_games[po_games["home_score"].notna() & po_games["away_score"].notna()]
        for g in po_games.itertuples():
            R = rec_po.setdefault(int(g.week), np.full((T, T), np.nan))
            h, a = tix[g.home_team_id], tix[g.away_team_id]
            R[h, a] = g.home_score - g.away_score
            R[a, h] = g.away_score - g.home_score

        champion, finalist = self._playoffs(order, week_scores, rec_po, P, byes, size, round_weeks, n, T)

        # aggregate
        sims = np.arange(n)
        champ_mask = np.zeros((n, T), dtype=bool)
        if T:
            champ_mask[sims, champion] = True
        per = pd.DataFrame({
            "team_id": tids,
            "team_name": teams["team_name"].astype(str).tolist() if "team_name" in teams.columns else tids,
            "exp_wins": W.mean(axis=0),
            "exp_losses": L.mean(axis=0),
            "playoff_odds": (rank < P).mean(axis=0),
            "bye_odds": (rank < byes).mean(axis=0),
            "title_odds": champ_mask.mean(axis=0),
            "finals_odds": finalist.mean(axis=0),
            "avg_seed": (rank + 1).mean(axis=0),
            "exp_points": PF.mean(axis=0),
        }).sort_values(["title_odds", "playoff_odds", "exp_wins"], ascending=False).reset_index(drop=True)
        meta = {
            "n": n, "teams": T, "standings_from": mode, "weeks_simulated": sim_weeks,
            "regular_season_weeks_simulated": sorted(set(unplayed["week"].tolist())),
            "games_recorded": int(len(played)), "games_simulated": int(len(unplayed)),
            "playoff_teams": P, "byes": byes, "bracket_size": size, "round_weeks": round_weeks,
            "reseed": bool(cfg.playoffs.reseed), "fallbacks": dict(self.fallbacks), "missing_weeks": missing_weeks,
            "week_expected": {int(w): {t: float(v) for t, v in zip(tids, e)} for w, e in week_expected.items()},
            "elapsed_s": time.perf_counter() - t0,
        }
        return SeasonSimResult(per, meta, tids, eff_wins, PF, rank, champion, finalist)

    # ------------------------------------------------------------ playoffs
    def _playoffs(self, order: np.ndarray, week_scores: dict[int, np.ndarray], rec_po: dict[int, np.ndarray],
                  P: int, byes: int, size: int, round_weeks: list[list[int]], n: int, T: int) -> tuple[np.ndarray, np.ndarray]:
        """Simulate the bracket. Returns ``(champion team index (n,), finalist mask (n, T))``."""
        sims = np.arange(n)
        finalist = np.zeros((n, T), dtype=bool)
        if T == 0:
            return np.zeros(n, dtype=int), finalist
        if size <= 1 or P <= 1:
            champ = order[:, 0]
            finalist[sims, champ] = True
            return champ, finalist

        def margin(weeks: list[int], ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
            m = np.zeros(n)
            for w in weeks:
                S = week_scores.get(w)
                sim_m = (S[sims, ta] - S[sims, tb]) if S is not None else np.zeros(n)
                R = rec_po.get(w)
                if R is not None:
                    rec = R[ta, tb]
                    sim_m = np.where(np.isnan(rec), sim_m, rec)
                m += sim_m
            return m

        reseed = bool(self.cfg.playoffs.reseed)
        n_rounds = len(round_weeks)
        if reseed:
            alive = np.zeros((n, P), dtype=bool)   # by seed index
            alive[:, :] = True
            for r in range(n_rounds):
                surv = np.flatnonzero(alive[0])  # same count in every sim; per-sim indices differ -> compute per row
                idx = np.argwhere(alive)
                m = int(alive[0].sum())
                seeds_alive = idx[:, 1].reshape(n, m)             # sorted ascending per row (argwhere is row-major)
                if r == 0:
                    n_games = (P - byes) // 2
                    players = seeds_alive[:, byes:]               # seeds without a bye
                else:
                    n_games = m // 2
                    players = seeds_alive
                if r == n_rounds - 1:
                    fa, fb = order[sims, players[:, 0]], order[sims, players[:, -1]]
                    finalist[sims, fa] = True; finalist[sims, fb] = True
                for j in range(n_games):
                    sa, sb = players[:, j], players[:, players.shape[1] - 1 - j]
                    ta, tb = order[sims, sa], order[sims, sb]
                    mg = margin(round_weeks[r], ta, tb)
                    loser = np.where(mg >= 0, sb, sa)              # better seed advances on a tie
                    alive[sims, loser] = False
            champ_seed = np.argmax(alive, axis=1)
            champ = order[sims, champ_seed]
            return champ, finalist
        # fixed bracket
        bo = _bracket_order(size)
        slots = np.full((n, size), -1, dtype=int)
        for pos, seed in enumerate(bo):
            if seed < P:
                slots[:, pos] = seed
        for r in range(n_rounds):
            m = slots.shape[1]
            nxt = np.full((n, m // 2), -1, dtype=int)
            if r == n_rounds - 1:
                for pos in range(m):
                    finalist[sims, order[sims, np.where(slots[:, pos] >= 0, slots[:, pos], 0)]] |= slots[:, pos] >= 0
            for j in range(m // 2):
                sa, sb = slots[:, 2 * j], slots[:, 2 * j + 1]
                both = (sa >= 0) & (sb >= 0)
                winner = np.where(sa >= 0, sa, sb)
                if both.any():
                    a_, b_ = np.where(both, sa, 0), np.where(both, sb, 0)
                    hi = np.minimum(a_, b_); lo = np.maximum(a_, b_)
                    ta, tb = order[sims, hi], order[sims, lo]
                    mg = margin(round_weeks[r], ta, tb)
                    w_ = np.where(mg >= 0, hi, lo)
                    winner = np.where(both, w_, winner)
                nxt[:, j] = winner
            slots = nxt
        champ_seed = slots[:, 0]
        champ = order[sims, np.where(champ_seed >= 0, champ_seed, 0)]
        return champ, finalist


# ---------------------------------------------------------------------------
# Roster-change evaluation (common random numbers)
# ---------------------------------------------------------------------------

_ODDS_KEYS = ["title_odds", "playoff_odds", "exp_wins", "bye_odds", "finals_odds", "exp_points"]


def apply_roster_change(snapshot: LeagueSnapshot, team_id: str, add: Iterable[str] = (), drop: Iterable[str] = ()) -> LeagueSnapshot:
    """Copy of ``snapshot`` with ``add`` on ``team_id``'s bench and ``drop`` removed (free agents updated)."""
    add = [str(p) for p in add]; drop = [str(p) for p in drop]
    ros = _norm_rosters(snapshot.rosters)
    ros = ros[~((ros["team_id"] == str(team_id)) & ros["player_id"].isin(drop))]
    ros = ros[~ros["player_id"].isin(add)]  # a traded-in player leaves his old team
    new = pd.DataFrame({"team_id": str(team_id), "player_id": add, "slot": "BN", "acquired": "eval"}) if add else None
    ros = pd.concat([ros, new], ignore_index=True) if new is not None else ros.reset_index(drop=True)
    fa = snapshot.free_agents.copy()
    if "player_id" in fa.columns:
        fa["player_id"] = fa["player_id"].astype(str)
        fa = fa[~fa["player_id"].isin(add)]
        if drop:
            fa = pd.concat([fa, pd.DataFrame({"player_id": drop})], ignore_index=True).drop_duplicates("player_id")
    return LeagueSnapshot(config=snapshot.config, season=snapshot.season, week=snapshot.week, teams=snapshot.teams,
                          rosters=ros, schedule=snapshot.schedule, free_agents=fa, transactions=snapshot.transactions,
                          draft_picks=snapshot.draft_picks, my_team_id=snapshot.my_team_id,
                          unmapped_players=list(snapshot.unmapped_players), fetched_at=snapshot.fetched_at)


def evaluate_roster_change(snapshot: LeagueSnapshot, projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame,
                           cfg: LeagueConfig | None = None, team_id: str | None = None, add: Iterable[str] = (),
                           drop: Iterable[str] = (), n: int = 1000, rng: np.random.Generator | None = None,
                           seed_sync: bool = True, corr: Any = None) -> dict[str, dict[str, float]]:
    """Title/playoff/expected-win impact of adding ``add`` and dropping ``drop`` on ``team_id``.

    Returns ``{"before": {...}, "after": {...}, "delta": {...}}`` with keys
    ``title_odds, playoff_odds, exp_wins, bye_odds, finals_odds, exp_points``.
    With ``seed_sync`` both runs use the same seed and the same player universe
    (common random numbers) so ``delta`` isolates the roster change.
    """
    cfg = cfg or snapshot.config
    team_id = str(snapshot.my_team_id if team_id is None else team_id)
    rng = np.random.default_rng(20260901) if rng is None else rng
    extra = {str(p) for p in add} | {str(p) for p in drop}
    after_snap = apply_roster_change(snapshot, team_id, add, drop)
    if seed_sync:
        seed = int(rng.integers(0, 2**31 - 1))
        rng_b, rng_a = np.random.default_rng(seed), np.random.default_rng(seed)
    else:
        rng_b = rng_a = rng
    before = SeasonSimulator(snapshot, projections_by_week, cfg, rng_b, corr=corr, extra_players=extra).run(n).team(team_id)
    after = SeasonSimulator(after_snap, projections_by_week, cfg, rng_a, corr=corr, extra_players=extra).run(n).team(team_id)
    b = {k: float(before[k]) for k in _ODDS_KEYS}
    a = {k: float(after[k]) for k in _ODDS_KEYS}
    return {"before": b, "after": a, "delta": {k: a[k] - b[k] for k in _ODDS_KEYS}}


# ---------------------------------------------------------------------------
# Weekly matchup table
# ---------------------------------------------------------------------------

def weekly_matchup_table(snapshot: LeagueSnapshot, proj_week: pd.DataFrame, cfg: LeagueConfig | None = None,
                         n: int = 10000, rng: np.random.Generator | None = None, corr: Any = None,
                         week: int | None = None, lineups: str = "optimal") -> pd.DataFrame:
    """Win probability of every matchup in ``week`` (default ``snapshot.week``) from ONE joint sample.

    Columns: ``week, home_team_id, home_team_name, away_team_id, away_team_name,
    home_exp, away_exp, home_sd, away_sd, home_win_prob, away_win_prob``.
    ``lineups='current'`` uses lineups already set on the platform when available.
    """
    cfg = cfg or snapshot.config
    rng = np.random.default_rng(20260901) if rng is None else rng
    wk = int(snapshot.week if week is None else week)
    teams = snapshot.teams.copy()
    teams["team_id"] = teams["team_id"].astype(str)
    names = dict(zip(teams["team_id"], teams["team_name"].astype(str))) if "team_name" in teams.columns else {}
    tids = teams["team_id"].tolist()
    ws = simulate_week(proj_week, snapshot.rosters, cfg, n, rng, corr=corr, lineups=lineups, team_ids=tids, week=wk)
    sched = snapshot.schedule.copy()
    sched["week"] = pd.to_numeric(sched["week"], errors="coerce").fillna(0).astype(int)
    games = sched[sched["week"] == wk]
    recs = []
    for g in games.itertuples():
        h, a = str(g.home_team_id), str(g.away_team_id)
        if h not in ws.team_ids or a not in ws.team_ids:
            continue
        hs, as_ = ws.score_of(h), ws.score_of(a)
        p_home = float(np.mean(hs > as_) + 0.5 * np.mean(hs == as_))
        recs.append({"week": wk, "home_team_id": h, "home_team_name": names.get(h, h), "away_team_id": a,
                     "away_team_name": names.get(a, a), "home_exp": float(hs.mean()), "away_exp": float(as_.mean()),
                     "home_sd": float(hs.std()), "away_sd": float(as_.std()),
                     "home_win_prob": p_home, "away_win_prob": 1.0 - p_home})
    cols = ["week", "home_team_id", "home_team_name", "away_team_id", "away_team_name", "home_exp", "away_exp",
            "home_sd", "away_sd", "home_win_prob", "away_win_prob"]
    return pd.DataFrame(recs, columns=cols)


__all__ = [
    "ScoreSampler", "sample_scores", "matchup_win_prob", "WeekSample", "simulate_week", "SeasonSimResult",
    "SeasonSimulator", "weekly_from_season", "apply_roster_change", "evaluate_roster_change", "weekly_matchup_table",
    "UNPLAYABLE_SLOTS",
]
