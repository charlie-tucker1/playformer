"""Trade evaluation and trade-target search.

Pure functions of a rest-of-season ProjectionTable (``week == 0`` rows), a
:class:`ff.config.LeagueConfig` and a :class:`ff.platforms.base.LeagueSnapshot`;
optional weekly tables enable title-odds deltas through the season simulator.

Valuation
---------
Rosters are valued with :class:`ff.engine.waivers.ValueContext` in **VORP
units** (``Σ starter VORP`` of the best lineup + ``bench_weight × Σ positive
bench VORP``; replacement levels from :mod:`ff.engine.values`).  A 2-for-1
therefore consolidates correctly: the side that ends up with a free roster
spot fills it with the best available free agent (``snapshot.free_agents``,
falling back to unrostered projected players), and the side that must cut a
player loses that player's bench value.

For the other manager's eyes the same roster arithmetic is repeated with
*market* values (FantasyPros ECR, DynastyProcess trade values, …) so that a
proposal looks acceptable to them (``their_market_delta >= 0``) while our
model says we win (``my_delta > 0``).

Title odds
----------
When ``projections_by_week`` is supplied the before/after leagues are run
through :class:`ff.engine.simulate.SeasonSimulator` on common random numbers
(same seed, same sampled player universe) so ``title_odds_after - before`` is
a low-noise estimate of the trade's championship impact for both teams.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.engine.waivers import (
    ValueContext, active_roster, free_agent_ids, starter_reference_value, weeks_left,
)
from ff.platforms.base import LeagueSnapshot
from ff.schemas import POSITIONS
from ff.utils import get_logger

log = get_logger(__name__)

MARKET_VALUE_COLS = ("market_value", "trade_value", "value", "value_1qb", "value_2qb", "dp_value_1qb", "dp_value_2qb",
                     "auction_value")
MARKET_RANK_COLS = ("ecr", "rank_ecr", "ecr_1qb", "ecr_2qb", "dp_ecr_1qb", "rank", "overall_rank", "adp", "market_rank")
PROPOSAL_COLS = ["other_team_id", "other_team_name", "give_ids", "give_names", "get_ids", "get_names", "package",
                 "my_delta", "their_delta", "their_market_delta", "fairness", "fills_need", "my_lineup_delta",
                 "their_lineup_delta", "my_delta_title", "rationale"]
VERDICTS = ("accept", "decline", "counter")


@dataclass
class TradeSettings:
    """Knobs for the trade engine."""

    bench_weight: float = 0.30      # bench VORP weight in roster value
    accept_margin: float = 0.05     # accept when my delta >= margin × starter reference value
    title_noise: float = 0.01       # Monte Carlo sd of a title-odds delta (~0.01 at 800-1000 sims)
    market_tolerance: float = 0.05  # their market delta must be >= -tolerance × market scale
    top_n: int = 7                  # players per side considered by the target search
    max_per_team: int = 3           # proposals kept per counterparty
    sim_top: int = 5                # proposals simulated for title odds (when weekly tables are given)
    packages: tuple[str, ...] = ("1x1", "2x1", "1x2")
    rank_curve: float = 0.04        # value = 10000 × exp(-rank_curve × (rank - 1)) for rank-type market inputs


DEFAULT_TRADE_SETTINGS = TradeSettings()


# ---------------------------------------------------------------------------
# Market values
# ---------------------------------------------------------------------------

def _rank_to_value(rank: np.ndarray | float, curve: float = DEFAULT_TRADE_SETTINGS.rank_curve) -> np.ndarray | float:
    return 10000.0 * np.exp(-curve * (np.asarray(rank, dtype=float) - 1.0))


def market_value_map(market_values: pd.DataFrame | Mapping[str, float] | None, cfg: LeagueConfig | None = None,
                     settings: TradeSettings | None = None) -> dict[str, float]:
    """Normalise market inputs to ``{player_id: value}`` (higher = more valuable).

    Accepts a mapping, or a DataFrame with ``player_id`` and either a value column
    (:data:`MARKET_VALUE_COLS`; ``value_2qb``/``ecr_2qb`` preferred in superflex leagues) or a rank column
    (:data:`MARKET_RANK_COLS`, converted with ``10000 × exp(-0.04 × (rank - 1))``). Returns ``{}`` for ``None``.
    """
    s = settings or DEFAULT_TRADE_SETTINGS
    if market_values is None:
        return {}
    if not isinstance(market_values, pd.DataFrame):
        return {str(k): float(v) for k, v in dict(market_values).items() if v is not None and not pd.isna(v)}
    df = market_values
    if df.empty or "player_id" not in df.columns:
        return {}
    sf = bool(cfg is not None and cfg.is_superflex())
    value_cols = list(MARKET_VALUE_COLS)
    rank_cols = list(MARKET_RANK_COLS)
    if sf:
        value_cols = ["value_2qb", "dp_value_2qb"] + [c for c in value_cols if c not in ("value_2qb", "dp_value_2qb")]
        rank_cols = ["ecr_2qb"] + [c for c in rank_cols if c != "ecr_2qb"]
    vc = next((c for c in value_cols if c in df.columns), None)
    if vc is not None:
        vals = pd.to_numeric(df[vc], errors="coerce")
    else:
        rc = next((c for c in rank_cols if c in df.columns), None)
        if rc is None:
            raise ValueError(f"market_values needs a value column {MARKET_VALUE_COLS} or a rank column {MARKET_RANK_COLS}")
        vals = pd.Series(_rank_to_value(pd.to_numeric(df[rc], errors="coerce").to_numpy(), s.rank_curve), index=df.index)
    out: dict[str, float] = {}
    for pid, v in zip(df["player_id"], vals):
        if pid is None or pd.isna(pid) or pd.isna(v):
            continue
        pid = str(pid)
        if pid not in out or v > out[pid]:
            out[pid] = float(v)
    return out


def market_context(ctx: ValueContext, market: Mapping[str, float], cfg: LeagueConfig,
                   settings: TradeSettings | None = None) -> ValueContext:
    """A :class:`ValueContext` whose values are market values (model-ranked fallback for unlisted players).

    Players missing from ``market`` get ``curve(model overall rank)`` scaled to the listed values' magnitude,
    so every rostered player has a market price. Replacement levels are recomputed in market units.
    """
    s = settings or DEFAULT_TRADE_SETTINGS
    if not market:
        return ctx
    ids = sorted(ctx.values, key=lambda p: -ctx.vorp_of(p))
    model_rank = {p: i + 1 for i, p in enumerate(ids)}
    listed = [(market[p], _rank_to_value(model_rank[p], s.rank_curve)) for p in ids if p in market]
    scale = float(np.median([m / c for m, c in listed if c > 0])) if listed else 1.0
    scale = scale if np.isfinite(scale) and scale > 0 else 1.0
    recs = []
    for p in set(ids) | set(market):
        v = market.get(p)
        if v is None:
            v = scale * float(_rank_to_value(model_rank.get(p, len(ids) + 1), s.rank_curve))
        recs.append({"player_id": p, "position": ctx.positions.get(p, "UNK"), "name": ctx.names.get(p, p),
                     "team": ctx.teams.get(p), "mean": float(v), "week": 0, "season": 0, "games": np.nan, "fppg": np.nan})
    frame = pd.DataFrame(recs)
    frame = frame[frame["position"].isin(POSITIONS)]
    mctx = ValueContext.build(frame, cfg, weeks=ctx.weeks)
    for p, pos in ctx.positions.items():  # keep positions of players known only to the model
        mctx.positions.setdefault(p, pos)
    return mctx


def _scale(ctx: ValueContext) -> float:
    """Typical top-``teams`` player VORP in this context's units (tolerance / fairness scale)."""
    vals = [ctx.top_avg.get(p, 0.0) - ctx.replacement.get(p, 0.0) for p in ("QB", "RB", "WR", "TE")]
    vals = [v for v in vals if v > 0]
    return float(np.mean(vals)) if vals else 1.0


# ---------------------------------------------------------------------------
# Post-trade roster arithmetic
# ---------------------------------------------------------------------------

def _prefill(ctx: ValueContext, roster: Sequence[str], fa_pool: Sequence[str], taken: set[str]) -> tuple[list[str], list[str]]:
    """``(roster_filled, picks)``: fill open roster spots with the best free agents *before* any trade, so a
    trade's delta isolates the trade (open spots are worth the best free agent whether or not we trade)."""
    size = int(ctx.cfg.roster.roster_size())
    roster = [str(p) for p in roster]
    if len(roster) >= size:
        return roster, []
    pool = [p for p in fa_pool if p not in roster and p not in taken]
    pool.sort(key=lambda p: -ctx.vorp_of(p))
    picks = pool[: size - len(roster)]
    return roster + picks, picks


def _after_roster(ctx: ValueContext, roster: Sequence[str], give: Sequence[str], get: Sequence[str],
                  fa_pool: Sequence[str], taken: set[str]) -> tuple[list[str], list[str], list[str]]:
    """``(roster_after, fills, cuts)``: apply the swap, fill open spots from ``fa_pool`` (best VORP first,
    skipping ``taken``), cut the lowest-VORP non-starters when over the roster limit."""
    size = int(ctx.cfg.roster.roster_size())
    give_s = {str(p) for p in give}
    after = [p for p in roster if p not in give_s] + [str(p) for p in get if str(p) not in roster]
    fills: list[str] = []
    cuts: list[str] = []
    if len(after) < size:
        pool = [p for p in fa_pool if p not in after and p not in taken]
        pool.sort(key=lambda p: -ctx.vorp_of(p))
        fills = pool[: size - len(after)]
        after += fills
    elif len(after) > size:
        starters = set(ctx.lineup(after)[0])
        cands = sorted((p for p in after if p not in starters),
                       key=lambda p: (ctx.has_projection(p), ctx.vorp_of(p)))
        cuts = cands[: len(after) - size]
        after = [p for p in after if p not in set(cuts)]
    return after, fills, cuts


def _fairness(delta_me: float, delta_them: float, scale: float) -> float:
    return float(math.tanh((delta_me - delta_them) / max(scale, 1e-9)))


# ---------------------------------------------------------------------------
# Trade evaluation
# ---------------------------------------------------------------------------

@dataclass
class TradeEvaluation:
    """Result of :func:`evaluate_trade` (all deltas are *after − before*).

    ``value_delta_*`` are roster values in VORP units; ``lineup_*`` are weekly expected points of the best
    lineup built from ``fppg``; title/playoff odds are NaN unless weekly projections were supplied;
    ``fairness`` ∈ [-1, 1] (+1 = heavily favours me, 0 = balanced, -1 = heavily favours them);
    ``verdict`` ∈ ``{'accept', 'decline', 'counter'}``; ``counter`` lists players to ask for in addition
    when the offer falls short.
    """

    my_team_id: str
    other_team_id: str
    give: list[str]
    get: list[str]
    value_delta_me: float
    value_delta_them: float
    lineup_delta_me: float
    lineup_delta_them: float
    lineup_before_me: float
    lineup_after_me: float
    lineup_before_them: float
    lineup_after_them: float
    fairness: float
    verdict: str
    explanation: list[str] = field(default_factory=list)
    title_odds_before_me: float = float("nan")
    title_odds_after_me: float = float("nan")
    title_odds_before_them: float = float("nan")
    title_odds_after_them: float = float("nan")
    playoff_odds_before_me: float = float("nan")
    playoff_odds_after_me: float = float("nan")
    playoff_odds_before_them: float = float("nan")
    playoff_odds_after_them: float = float("nan")
    market_delta_me: float = float("nan")
    market_delta_them: float = float("nan")
    my_fill: list[str] = field(default_factory=list)
    my_cut: list[str] = field(default_factory=list)
    their_fill: list[str] = field(default_factory=list)
    their_cut: list[str] = field(default_factory=list)
    counter: list[str] = field(default_factory=list)
    players: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def title_delta_me(self) -> float:
        return float(self.title_odds_after_me - self.title_odds_before_me)

    @property
    def title_delta_them(self) -> float:
        return float(self.title_odds_after_them - self.title_odds_before_them)

    def summary(self) -> str:
        names = {}
        if isinstance(self.players, pd.DataFrame) and len(self.players):
            names = {str(p): (n if isinstance(n, str) and n else str(p)) for p, n in zip(self.players["player_id"], self.players["name"])}
        give = ", ".join(names.get(str(p), str(p)) for p in self.give)
        get = ", ".join(names.get(str(p), str(p)) for p in self.get)
        head = (f"{self.verdict.upper()}: give {give} for {get} "
                f"(value {self.value_delta_me:+.1f} me / {self.value_delta_them:+.1f} them, "
                f"lineup {self.lineup_delta_me:+.1f} ppg, fairness {self.fairness:+.2f}")
        if not np.isnan(self.title_odds_before_me):
            head += f", title odds {100 * self.title_delta_me:+.1f} pp"
        head += ")"
        return "\n".join([head, *[f"- {e}" for e in self.explanation]])


def _players_frame(ctx: ValueContext, give: Sequence[str], get: Sequence[str], market: Mapping[str, float]) -> pd.DataFrame:
    recs = []
    for side, ids in (("give", give), ("get", get)):
        for p in ids:
            recs.append({"player_id": p, "name": ctx.name(p), "position": ctx.position(p), "team": ctx.teams.get(p),
                         "side": side, "ros_mean": ctx.value(p), "fppg": float(ctx.fppg.get(p, 0.0)),
                         "vorp": ctx.vorp_of(p), "market_value": market.get(p, np.nan)})
    return pd.DataFrame(recs, columns=["player_id", "name", "position", "team", "side", "ros_mean", "fppg", "vorp",
                                       "market_value"])


def _validate_sides(snapshot: LeagueSnapshot, my_team_id: str, other_team_id: str, give: Sequence[str],
                    get: Sequence[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    my_active, _ = active_roster(snapshot, my_team_id)
    their_active, _ = active_roster(snapshot, other_team_id)
    give = [str(p) for p in give]
    get = [str(p) for p in get]
    bad = [p for p in give if p not in set(my_active)]
    if bad:
        raise ValueError(f"cannot give players not on {my_team_id}'s active roster: {bad}")
    bad = [p for p in get if p not in set(their_active)]
    if bad:
        raise ValueError(f"cannot get players not on {other_team_id}'s active roster: {bad}")
    if not give and not get:
        raise ValueError("a trade needs at least one player on one side")
    if str(my_team_id) == str(other_team_id):
        raise ValueError("cannot trade with yourself")
    return my_active, their_active, give, get


def _simulate_trade(snapshot: LeagueSnapshot, weekly: Mapping[int, pd.DataFrame], cfg: LeagueConfig, me: str, them: str,
                    give: list[str], get: list[str], my_fill: list[str], my_cut: list[str], their_fill: list[str],
                    their_cut: list[str], n: int, rng: np.random.Generator, corr: Any, my_pre: Sequence[str] = (),
                    their_pre: Sequence[str] = ()) -> dict[str, dict[str, float]]:
    """Season-simulate before/after the trade on common random numbers; returns odds for both teams."""
    from ff.engine.simulate import SeasonSimulator, apply_roster_change

    base = snapshot
    if my_pre:
        base = apply_roster_change(base, me, add=list(my_pre))
    if their_pre:
        base = apply_roster_change(base, them, add=list(their_pre))
    after = apply_roster_change(base, me, add=get + my_fill, drop=give + my_cut)
    after = apply_roster_change(after, them, add=give + their_fill, drop=get + their_cut)
    universe = set(give) | set(get) | set(my_fill) | set(my_cut) | set(their_fill) | set(their_cut)
    seed = int(rng.integers(0, 2**31 - 1))
    before = SeasonSimulator(base, weekly, cfg, np.random.default_rng(seed), corr=corr, extra_players=universe).run(n)
    post = SeasonSimulator(after, weekly, cfg, np.random.default_rng(seed), corr=corr, extra_players=universe).run(n)
    out = {}
    for tag, tid in (("me", me), ("them", them)):
        b, a = before.team(tid), post.team(tid)
        out[tag] = {"title_before": float(b["title_odds"]), "title_after": float(a["title_odds"]),
                    "playoff_before": float(b["playoff_odds"]), "playoff_after": float(a["playoff_odds"])}
    return out


def evaluate_trade(snapshot: LeagueSnapshot, proj_ros: pd.DataFrame, cfg: LeagueConfig | None, my_team_id: str,
                   other_team_id: str, give: Sequence[str], get: Sequence[str],
                   projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame | None = None, n_sims: int = 800,
                   rng: np.random.Generator | None = None, market_values: pd.DataFrame | Mapping[str, float] | None = None,
                   settings: TradeSettings | None = None, ctx: ValueContext | None = None, corr: Any = None,
                   suggest_counter: bool = True) -> TradeEvaluation:
    """Evaluate giving ``give`` (my players) for ``get`` (``other_team_id``'s players).

    Roster value (VORP units, see module docstring) and weekly lineup expected points are computed for both
    teams before/after. Open roster spots that exist *before* the trade are pre-filled with the best free
    agents on both sides (so the delta isolates the trade); spots freed *by* the trade are filled from the
    remaining pool (best VORP first) and excess players are cut (lowest VORP non-starters), which is what
    makes 2-for-1 packages comparable. With
    ``projections_by_week`` the title/playoff odds of both teams are simulated on common random numbers.
    ``market_values`` (optional) adds ``market_delta_*`` — the same arithmetic in the market's units — and a
    counter-suggestion when the offer falls short. Raises ``ValueError`` when a player is not on the
    stated roster.
    """
    cfg = cfg or snapshot.config
    s = settings or DEFAULT_TRADE_SETTINGS
    rng = np.random.default_rng(20260901) if rng is None else rng
    me, them = str(my_team_id), str(other_team_id)
    my_active, their_active, give, get = _validate_sides(snapshot, me, them, give, get)
    wl = weeks_left(snapshot, cfg)
    ctx = ctx or ValueContext.build(proj_ros, cfg, weeks=wl, start_week=snapshot.week)
    market = market_value_map(market_values, cfg, s)
    mctx = market_context(ctx, market, cfg, s) if market else None
    fa_pool = [p for p in free_agent_ids(snapshot, proj_ros) if ctx.has_projection(p)]

    my_active, my_pre = _prefill(ctx, my_active, fa_pool, set())
    their_active, their_pre = _prefill(ctx, their_active, fa_pool, set(my_pre))
    taken = set(my_pre) | set(their_pre)
    my_after, my_fill, my_cut = _after_roster(ctx, my_active, give, get, fa_pool, taken)
    their_after, their_fill, their_cut = _after_roster(ctx, their_active, get, give, fa_pool, taken | set(my_fill))
    bw = s.bench_weight
    v_me_b = ctx.roster_value(my_active, bw, fill=False)
    v_me_a = ctx.roster_value(my_after, bw, fill=False)
    v_th_b = ctx.roster_value(their_active, bw, fill=False)
    v_th_a = ctx.roster_value(their_after, bw, fill=False)
    l_me_b = ctx.lineup(my_active, ctx.fppg)[1]
    l_me_a = ctx.lineup(my_after, ctx.fppg)[1]
    l_th_b = ctx.lineup(their_active, ctx.fppg)[1]
    l_th_a = ctx.lineup(their_after, ctx.fppg)[1]
    d_me, d_th = v_me_a - v_me_b, v_th_a - v_th_b
    scale = starter_reference_value(cfg, wl)
    fairness = _fairness(d_me, d_th, scale)

    m_me = m_th = float("nan")
    if mctx is not None:
        m_me = mctx.roster_value(my_after, bw, fill=False) - mctx.roster_value(my_active, bw, fill=False)
        m_th = mctx.roster_value(their_after, bw, fill=False) - mctx.roster_value(their_active, bw, fill=False)

    weekly = {}
    if projections_by_week is not None:
        from ff.engine.waivers import _index_projections
        weekly = _index_projections(projections_by_week)
    sim: dict[str, dict[str, float]] = {}
    if weekly:
        sim = _simulate_trade(snapshot, weekly, cfg, me, them, give, get, my_fill, my_cut, their_fill, their_cut,
                              int(n_sims), rng, corr, my_pre=my_pre, their_pre=their_pre)

    eps = s.accept_margin * scale
    d_title = (sim["me"]["title_after"] - sim["me"]["title_before"]) if sim else float("nan")
    verdict = _verdict(d_me, d_title, eps, s.title_noise)

    # explanation
    expl: list[str] = []
    for p in give:
        expl.append(f"give {ctx.name(p)} ({ctx.position(p)}): ROS {ctx.value(p):.0f} pts, VORP {ctx.vorp_of(p):+.0f}"
                    + (f", market {market[p]:.0f}" if p in market else ""))
    for p in get:
        expl.append(f"get {ctx.name(p)} ({ctx.position(p)}): ROS {ctx.value(p):.0f} pts, VORP {ctx.vorp_of(p):+.0f}"
                    + (f", market {market[p]:.0f}" if p in market else ""))
    if my_pre or their_pre:
        expl.append("open roster spots pre-filled with free agents before valuing the trade: "
                    + ", ".join(ctx.name(p) for p in my_pre + their_pre))
    if my_fill:
        expl.append("my freed spot(s) filled with " + ", ".join(f"{ctx.name(p)} (VORP {ctx.vorp_of(p):+.0f})" for p in my_fill))
    if my_cut:
        expl.append("I must cut " + ", ".join(f"{ctx.name(p)} (VORP {ctx.vorp_of(p):+.0f})" for p in my_cut))
    if their_fill:
        expl.append("their freed spot(s) filled with " + ", ".join(ctx.name(p) for p in their_fill))
    if their_cut:
        expl.append("they must cut " + ", ".join(ctx.name(p) for p in their_cut))
    expl.append(f"roster value: me {d_me:+.1f}, them {d_th:+.1f} (VORP units; starter reference {scale:.0f})")
    expl.append(f"weekly lineup: me {l_me_b:.1f} -> {l_me_a:.1f} ({l_me_a - l_me_b:+.1f} ppg), "
                f"them {l_th_b:.1f} -> {l_th_a:.1f} ({l_th_a - l_th_b:+.1f} ppg)")
    if mctx is not None:
        expl.append(f"market view: me {m_me:+.0f}, them {m_th:+.0f} (market units)")
    if sim:
        expl.append(f"title odds: me {100 * sim['me']['title_before']:.1f}% -> {100 * sim['me']['title_after']:.1f}%, "
                    f"them {100 * sim['them']['title_before']:.1f}% -> {100 * sim['them']['title_after']:.1f}% "
                    f"({int(n_sims)} sims, common random numbers)")
    expl.append(f"fairness {fairness:+.2f} (+1 favours me, -1 favours them)")

    counter: list[str] = []
    if suggest_counter and verdict != "accept":
        counter = _counter_suggestion(ctx, mctx, my_active, their_active, give, get, fa_pool, s, eps)
        if counter:
            expl.append("counter: ask for " + ", ".join(ctx.name(p) for p in counter) + " as well")
    expl.append({"accept": "verdict: accept — my roster value (or simulated title odds) improves beyond the margin",
                 "decline": "verdict: decline — my roster value (or simulated title odds) falls",
                 "counter": "verdict: counter — roughly even; ask for more"}[verdict])

    return TradeEvaluation(
        my_team_id=me, other_team_id=them, give=give, get=get, value_delta_me=float(d_me), value_delta_them=float(d_th),
        lineup_delta_me=float(l_me_a - l_me_b), lineup_delta_them=float(l_th_a - l_th_b),
        lineup_before_me=float(l_me_b), lineup_after_me=float(l_me_a), lineup_before_them=float(l_th_b),
        lineup_after_them=float(l_th_a), fairness=fairness, verdict=verdict, explanation=expl,
        title_odds_before_me=sim["me"]["title_before"] if sim else float("nan"),
        title_odds_after_me=sim["me"]["title_after"] if sim else float("nan"),
        title_odds_before_them=sim["them"]["title_before"] if sim else float("nan"),
        title_odds_after_them=sim["them"]["title_after"] if sim else float("nan"),
        playoff_odds_before_me=sim["me"]["playoff_before"] if sim else float("nan"),
        playoff_odds_after_me=sim["me"]["playoff_after"] if sim else float("nan"),
        playoff_odds_before_them=sim["them"]["playoff_before"] if sim else float("nan"),
        playoff_odds_after_them=sim["them"]["playoff_after"] if sim else float("nan"),
        market_delta_me=float(m_me), market_delta_them=float(m_th), my_fill=my_fill, my_cut=my_cut,
        their_fill=their_fill, their_cut=their_cut, counter=counter, players=_players_frame(ctx, give, get, market),
    )


def _verdict(d_me: float, d_title: float, eps: float, noise: float) -> str:
    """Accept / decline / counter from the roster-value delta and (when simulated) the title-odds delta.

    Title odds are the objective: a clearly positive delta (>= 1.5 sd) accepts unless the value delta is
    badly negative (< -2 × margin); a clearly negative one declines. Otherwise the value delta decides:
    ``>= margin`` accept, ``<= -margin`` decline, in between counter.
    """
    if not np.isnan(d_title):
        if d_title <= -1.5 * noise:
            return "decline"
        if d_title >= 1.5 * noise and d_me > -2 * eps:
            return "accept"
        if d_me >= eps and d_title > -noise:
            return "accept"
        if d_me <= -eps:
            return "decline"
        return "counter"
    if d_me >= eps:
        return "accept"
    if d_me <= -eps:
        return "decline"
    return "counter"


def _counter_suggestion(ctx: ValueContext, mctx: ValueContext | None, my_active: list[str], their_active: list[str],
                        give: list[str], get: list[str], fa_pool: list[str], s: TradeSettings, eps: float) -> list[str]:
    """Smallest single add-on from their roster that makes the deal acceptable to me and still market-neutral."""
    bw = s.bench_weight
    v_me_b = ctx.roster_value(my_active, bw, fill=False)
    tol = -s.market_tolerance * _scale(mctx) if mctx is not None else -s.market_tolerance * _scale(ctx)
    best: tuple[float, str] | None = None
    for extra in their_active:
        if extra in get:
            continue
        new_get = get + [extra]
        my_after, _, _ = _after_roster(ctx, my_active, give, new_get, fa_pool, set())
        d_me = ctx.roster_value(my_after, bw, fill=False) - v_me_b
        if d_me < eps:
            continue
        vctx = mctx or ctx
        th_after, _, _ = _after_roster(ctx, their_active, new_get, give, fa_pool, set())
        d_th_m = vctx.roster_value(th_after, bw, fill=False) - vctx.roster_value(their_active, bw, fill=False)
        if d_th_m < tol:
            continue
        key = ctx.value(extra)   # cheapest add-on that works
        if best is None or key < best[0]:
            best = (key, extra)
    return [best[1]] if best else []


# ---------------------------------------------------------------------------
# Target finder
# ---------------------------------------------------------------------------

def _packages(mine: list[str], theirs: list[str], ctx: ValueContext, kinds: Iterable[str]) -> list[tuple[tuple[str, ...], tuple[str, ...], str]]:
    out: list[tuple[tuple[str, ...], tuple[str, ...], str]] = []
    kinds = set(kinds)
    if "1x1" in kinds:
        out += [((g,), (r,), "1x1") for g in mine for r in theirs]
    if "2x1" in kinds:
        for g1, g2 in itertools.combinations(mine, 2):
            top = max(ctx.value(g1), ctx.value(g2))
            out += [((g1, g2), (r,), "2x1") for r in theirs if ctx.value(r) > top]
    if "1x2" in kinds:
        for r1, r2 in itertools.combinations(theirs, 2):
            top = max(ctx.value(r1), ctx.value(r2))
            out += [((g,), (r1, r2), "1x2") for g in mine if ctx.value(g) > top]
    return out


def find_trade_targets(snapshot: LeagueSnapshot, proj_ros: pd.DataFrame, cfg: LeagueConfig | None, my_team_id: str,
                       market_values: pd.DataFrame | Mapping[str, float] | None = None, max_results: int = 10,
                       projections_by_week: Mapping[int, pd.DataFrame] | pd.DataFrame | None = None,
                       n_sims: int = 500, rng: np.random.Generator | None = None, settings: TradeSettings | None = None,
                       other_team_ids: Sequence[str] | None = None, corr: Any = None) -> pd.DataFrame:
    """Search 1-for-1, 2-for-1 and 1-for-2 packages with every other team and return the best proposals.

    A proposal is kept when my model roster-value delta is positive **and** the counterparty's roster
    value under ``market_values`` (model values when ``None``) does not fall by more than
    ``market_tolerance × scale`` — i.e. they should see it as a win or a wash. Proposals that fill a
    positional need of theirs (their ``d``-th best player at the position is near replacement level) are
    boosted. Columns (:data:`PROPOSAL_COLS`): ``other_team_id, other_team_name, give_ids, give_names, get_ids,
    get_names, package, my_delta, their_delta, their_market_delta, fairness, fills_need, my_lineup_delta,
    their_lineup_delta, my_delta_title`` (simulated for the top ``sim_top`` when weekly tables are given, else
    NaN) and ``rationale``. At most ``max_per_team`` proposals per counterparty; sorted best first.
    """
    cfg = cfg or snapshot.config
    s = settings or DEFAULT_TRADE_SETTINGS
    rng = np.random.default_rng(20260901) if rng is None else rng
    me = str(my_team_id)
    wl = weeks_left(snapshot, cfg)
    ctx = ValueContext.build(proj_ros, cfg, weeks=wl, start_week=snapshot.week)
    market = market_value_map(market_values, cfg, s)
    mctx = market_context(ctx, market, cfg, s) if market else ctx
    fa_pool = [p for p in free_agent_ids(snapshot, proj_ros) if ctx.has_projection(p)]
    my_active, _ = active_roster(snapshot, me)
    my_active, my_pre = _prefill(ctx, my_active, fa_pool, set())
    mine = sorted((p for p in my_active if ctx.has_projection(p) and p not in my_pre), key=lambda p: -ctx.value(p))[: s.top_n]
    bw = s.bench_weight
    v_me_b = ctx.roster_value(my_active, bw, fill=False)
    l_me_b = ctx.lineup(my_active, ctx.fppg)[1]
    scale = starter_reference_value(cfg, wl)
    eps = s.accept_margin * scale
    m_tol = -s.market_tolerance * _scale(mctx)
    names = {}
    if "team_name" in snapshot.teams.columns:
        names = dict(zip(snapshot.teams["team_id"].astype(str), snapshot.teams["team_name"].astype(str)))
    others = [str(t) for t in (other_team_ids if other_team_ids is not None else snapshot.team_ids()) if str(t) != me]

    recs: list[dict[str, Any]] = []
    for other in others:
        their_active, _ = active_roster(snapshot, other)
        if not their_active:
            continue
        their_active, their_pre = _prefill(ctx, their_active, fa_pool, set(my_pre))
        taken = set(my_pre) | set(their_pre)
        theirs = sorted((p for p in their_active if ctx.has_projection(p) and p not in their_pre),
                        key=lambda p: -ctx.value(p))[: s.top_n]
        needs = ctx.positional_needs(their_active)
        v_th_b = ctx.roster_value(their_active, bw, fill=False)
        m_th_b = mctx.roster_value(their_active, bw, fill=False)
        l_th_b = ctx.lineup(their_active, ctx.fppg)[1]
        team_recs: list[dict[str, Any]] = []
        for give, get, kind in _packages(mine, theirs, ctx, s.packages):
            my_after, my_fill, my_cut = _after_roster(ctx, my_active, give, get, fa_pool, taken)
            d_me = ctx.roster_value(my_after, bw, fill=False) - v_me_b
            if d_me < eps:
                continue
            th_after, th_fill, th_cut = _after_roster(ctx, their_active, get, give, fa_pool, taken | set(my_fill))
            d_th_m = mctx.roster_value(th_after, bw, fill=False) - m_th_b
            if d_th_m < m_tol:
                continue
            d_th = ctx.roster_value(th_after, bw, fill=False) - v_th_b
            l_th_a = ctx.lineup(th_after, ctx.fppg)[1]
            fills = any(needs.get(ctx.position(p), 0.0) >= 0.5 for p in give)
            team_recs.append({
                "other_team_id": other, "other_team_name": names.get(other, other), "give_ids": list(give),
                "give_names": " + ".join(ctx.name(p) for p in give), "get_ids": list(get),
                "get_names": " + ".join(ctx.name(p) for p in get), "package": kind, "my_delta": float(d_me),
                "their_delta": float(d_th), "their_market_delta": float(d_th_m), "fairness": _fairness(d_me, d_th, scale),
                "fills_need": bool(fills), "my_lineup_delta": float(ctx.lineup(my_after, ctx.fppg)[1] - l_me_b),
                "their_lineup_delta": float(l_th_a - l_th_b), "my_delta_title": np.nan,
                "aux_score": float(d_me) * (1.25 if fills else 1.0), "aux_fill": my_fill, "aux_cut": my_cut,
                "aux_th_fill": th_fill, "aux_th_cut": th_cut, "aux_th_pre": their_pre,
            })
        team_recs.sort(key=lambda r: -r["aux_score"])
        recs += team_recs[: s.max_per_team]
    if not recs:
        return pd.DataFrame(columns=PROPOSAL_COLS)
    recs.sort(key=lambda r: -r["aux_score"])
    recs = recs[: int(max_results)]

    weekly = {}
    if projections_by_week is not None:
        from ff.engine.waivers import _index_projections
        weekly = _index_projections(projections_by_week)
    if weekly:
        for r in recs[: s.sim_top]:
            try:
                sim = _simulate_trade(snapshot, weekly, cfg, me, r["other_team_id"], list(r["give_ids"]), list(r["get_ids"]),
                                      r["aux_fill"], r["aux_cut"], r["aux_th_fill"], r["aux_th_cut"], int(n_sims), rng, corr,
                                      my_pre=my_pre, their_pre=r["aux_th_pre"])
                r["my_delta_title"] = sim["me"]["title_after"] - sim["me"]["title_before"]
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("trade simulation failed for %s: %s", r["get_ids"], exc)
        recs.sort(key=lambda r: (-(r["my_delta_title"] if not np.isnan(r["my_delta_title"]) else -np.inf), -r["aux_score"]))

    for r in recs:
        bits = [f"{r['package']}: give {r['give_names']} for {r['get_names']} ({r['other_team_name']})",
                f"my roster value {r['my_delta']:+.0f}, lineup {r['my_lineup_delta']:+.1f} ppg"]
        if market:
            bits.append(f"market view for them {r['their_market_delta']:+.0f}" + (" (they win)" if r["their_market_delta"] > 0 else " (even)"))
        else:
            bits.append(f"their model value {r['their_delta']:+.0f}")
        if r["fills_need"]:
            bits.append("fills their " + "/".join(sorted({ctx.position(p) for p in r["give_ids"]})) + " need")
        if r["aux_fill"]:
            bits.append("I pick up " + ", ".join(ctx.name(p) for p in r["aux_fill"]))
        if r["aux_th_cut"]:
            bits.append("they cut " + ", ".join(ctx.name(p) for p in r["aux_th_cut"]))
        if not np.isnan(r["my_delta_title"]):
            bits.append(f"title odds {100 * r['my_delta_title']:+.1f} pp")
        r["rationale"] = "; ".join(bits)
    df = pd.DataFrame(recs)
    return df[PROPOSAL_COLS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def trade_report(evaluation: TradeEvaluation | None = None, proposals: pd.DataFrame | None = None,
                 snapshot: LeagueSnapshot | None = None, top: int = 10) -> str:
    """Markdown report for a trade evaluation and/or a proposal table from :func:`find_trade_targets`."""
    lines: list[str] = []
    week = f" — week {snapshot.week}" if snapshot is not None else ""
    lines += [f"# Trade report{week}", ""]
    if evaluation is not None:
        e = evaluation
        lines += [f"## Evaluation: {e.verdict.upper()}", "",
                  f"Give: {', '.join(e.give)}  |  Get: {', '.join(e.get)} (team {e.other_team_id})", ""]
        if len(e.players):
            cols = ["side", "name", "position", "team", "ros_mean", "fppg", "vorp", "market_value"]
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("|" + "|".join("---" for _ in cols) + "|")
            for r in e.players[cols].itertuples(index=False):
                cells = [("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.1f}" if isinstance(v, float) else str(v))) for v in r]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        lines += ["| metric | me | them |", "|---|---|---|",
                  f"| roster value (VORP) | {e.value_delta_me:+.1f} | {e.value_delta_them:+.1f} |",
                  f"| lineup ppg | {e.lineup_before_me:.1f} -> {e.lineup_after_me:.1f} ({e.lineup_delta_me:+.1f}) | "
                  f"{e.lineup_before_them:.1f} -> {e.lineup_after_them:.1f} ({e.lineup_delta_them:+.1f}) |"]
        if not np.isnan(e.title_odds_before_me):
            lines.append(f"| title odds | {100 * e.title_odds_before_me:.1f}% -> {100 * e.title_odds_after_me:.1f}% | "
                         f"{100 * e.title_odds_before_them:.1f}% -> {100 * e.title_odds_after_them:.1f}% |")
            lines.append(f"| playoff odds | {100 * e.playoff_odds_before_me:.1f}% -> {100 * e.playoff_odds_after_me:.1f}% | "
                         f"{100 * e.playoff_odds_before_them:.1f}% -> {100 * e.playoff_odds_after_them:.1f}% |")
        if not np.isnan(e.market_delta_me):
            lines.append(f"| market value | {e.market_delta_me:+.0f} | {e.market_delta_them:+.0f} |")
        lines.append(f"| fairness | {e.fairness:+.2f} | |")
        lines.append("")
        lines += [f"- {x}" for x in e.explanation]
        lines.append("")
    if proposals is not None:
        lines += [f"## Trade targets (top {top})", ""]
        if proposals.empty:
            lines.append("_No proposal beats the margin and looks fair on the market._")
        else:
            cols = ["other_team_name", "package", "give_names", "get_names", "my_delta", "their_market_delta", "fairness",
                    "fills_need", "my_lineup_delta", "my_delta_title"]
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("|" + "|".join("---" for _ in cols) + "|")
            for r in proposals.head(top)[cols].itertuples(index=False):
                cells = []
                for c, v in zip(cols, r):
                    if isinstance(v, float) and np.isnan(v):
                        cells.append("")
                    elif c == "my_delta_title":
                        cells.append(f"{100 * v:+.1f} pp")
                    elif isinstance(v, float):
                        cells.append(f"{v:+.1f}" if c in ("my_delta", "their_market_delta", "fairness", "my_lineup_delta") else f"{v:.1f}")
                    else:
                        cells.append(str(v))
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            for i, r in enumerate(proposals.head(top).itertuples(index=False), 1):
                lines.append(f"{i}. {r.rationale}")
    return "\n".join(lines) + "\n"


__all__ = [
    "TradeSettings", "DEFAULT_TRADE_SETTINGS", "TradeEvaluation", "PROPOSAL_COLS", "VERDICTS", "market_value_map",
    "market_context", "evaluate_trade", "find_trade_targets", "trade_report",
]
