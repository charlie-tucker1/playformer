"""Draft board, live draft assistant (Monte Carlo lookahead) and draft simulation.

The assistant answers "who should I take *now*?" by maximising the expected
value of my final roster, not the value of the next player alone:

    score(c) = V(R ∪ {c}) − V(R) + E_sim[ best gain at my next pick | c taken ]
               (+ optional lookahead to the pick after that)

where ``V`` is the projected points of the best starting lineup I can field
from roster ``R`` plus a discounted bench value, and the expectation is taken
over Monte Carlo draws of the other managers' picks (ADP with noise, need-aware
positional constraints). The same machinery gives ``p_available_next`` for every
candidate ("you can wait on him") and powers full-draft simulations that
benchmark the strategy against an ADP-following drafter.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.engine.values import ValueSettings, add_value_columns
from ff.schemas import POSITIONS, SKILL_POSITIONS, validate_projection_table
from ff.utils import get_logger, normalize_name

log = get_logger(__name__)

BOARD_COLS = [
    "player_id", "name", "position", "team", "bye", "mean", "sd", "fppg", "games", "p_play",
    "vorp", "vols", "tier", "pos_rank", "overall_rank", "auction_value",
    "adp", "adp_sd", "ecr", "espn_proj", "market_pick", "market_sd", "market_rank",
]


# ---------------------------------------------------------------------------
# Draft state
# ---------------------------------------------------------------------------

@dataclass
class DraftState:
    n_teams: int
    my_slot: int                     # 1-indexed draft slot
    rounds: int
    draft_type: str = "snake"        # snake | linear | auction
    third_round_reversal: bool = False
    picks: list[tuple[int, int, str]] = field(default_factory=list)   # (pick_no, team_slot, player_id)
    keepers: dict[int, list[str]] = field(default_factory=dict)       # team_slot -> player_ids
    prices: dict[str, float] = field(default_factory=dict)            # auction: player_id -> $

    # ------------------------------------------------------------- order
    def pick_order(self) -> list[int]:
        order: list[int] = []
        for r in range(1, self.rounds + 1):
            forward = list(range(1, self.n_teams + 1))
            if self.draft_type == "linear":
                order.extend(forward)
                continue
            if self.third_round_reversal and r >= 3:
                rev = r % 2 == 1   # round 3 reversed, 4 forward, ...
            else:
                rev = r % 2 == 0
            order.extend(forward[::-1] if rev else forward)
        return order

    def total_picks(self) -> int:
        return self.n_teams * self.rounds

    def team_on_clock(self, pick_no: int | None = None) -> int:
        pick_no = self.next_pick_no() if pick_no is None else pick_no
        return self.pick_order()[pick_no - 1]

    def next_pick_no(self) -> int:
        return len(self.picks) + 1

    def round_of(self, pick_no: int) -> int:
        return (pick_no - 1) // self.n_teams + 1

    def current_round(self) -> int:
        return self.round_of(min(self.next_pick_no(), self.total_picks()))

    def is_complete(self) -> bool:
        return len(self.picks) >= self.total_picks()

    def my_pick_numbers(self) -> list[int]:
        return [i + 1 for i, slot in enumerate(self.pick_order()) if slot == self.my_slot]

    def my_future_picks(self, after_pick_no: int | None = None) -> list[int]:
        """My pick numbers strictly after ``after_pick_no`` (default: after the pick on the clock)."""
        after = self.next_pick_no() if after_pick_no is None else after_pick_no
        return [p for p in self.my_pick_numbers() if p > after]

    def my_next_pick(self) -> int | None:
        """The next pick that is mine, including the one on the clock."""
        for p in self.my_pick_numbers():
            if p >= self.next_pick_no():
                return p
        return None

    def is_my_pick(self) -> bool:
        return not self.is_complete() and self.team_on_clock() == self.my_slot

    # ------------------------------------------------------------- rosters
    def roster(self, team_slot: int | None = None) -> list[str]:
        slot = self.my_slot if team_slot is None else team_slot
        ids = list(self.keepers.get(slot, []))
        ids.extend(pid for _, s, pid in self.picks if s == slot)
        return ids

    def drafted_ids(self) -> set[str]:
        ids = {pid for _, _, pid in self.picks}
        for ks in self.keepers.values():
            ids.update(ks)
        return ids

    def add_pick(self, player_id: str, team_slot: int | None = None, price: float | None = None) -> None:
        if player_id in self.drafted_ids():
            raise ValueError(f"{player_id} already drafted")
        pick_no = self.next_pick_no()
        slot = self.team_on_clock(pick_no) if team_slot is None else team_slot
        self.picks.append((pick_no, slot, player_id))
        if price is not None:
            self.prices[player_id] = float(price)

    def undo(self) -> tuple[int, int, str] | None:
        if not self.picks:
            return None
        last = self.picks.pop()
        self.prices.pop(last[2], None)
        return last

    @classmethod
    def from_config(cls, cfg: LeagueConfig, my_slot: int | None = None) -> "DraftState":
        return cls(n_teams=cfg.teams, my_slot=my_slot or cfg.draft.my_pick, rounds=cfg.draft.rounds,
                   draft_type=cfg.draft.type, third_round_reversal=cfg.draft.third_round_reversal)


# ---------------------------------------------------------------------------
# Roster valuation (fast greedy lineup filling)
# ---------------------------------------------------------------------------

class RosterValuer:
    """Value of a roster = best-lineup projected points + bench_weight × bench VORP."""

    def __init__(self, cfg: LeagueConfig, bench_weight: float = 0.25, bye_penalty: float = 0.02,
                 stack_bonus: float = 0.0, replacement: dict[str, float] | None = None):
        self.cfg = cfg
        self.bench_weight = bench_weight
        self.bye_penalty = bye_penalty
        self.stack_bonus = stack_bonus
        # value credited to an unfilled starting slot: a replacement-level (waiver) player
        self.replacement = {p: float(v) for p, v in (replacement or {}).items()}
        roster = cfg.roster
        self.dedicated = roster.dedicated_starters()
        flex = roster.flex_slots()
        # narrower eligibility first (greedy is optimal for nested eligibility)
        self.flex = sorted(((s, tuple(roster.eligible_positions(s))) for s, n in flex.items() for _ in range(n)),
                           key=lambda x: len(x[1]))
        self.bench_slots = roster.bench_size()

    def lineup(self, players: list[tuple[str, float, float, str, int]]) -> tuple[float, list[int]]:
        """players: list of (position, value, vorp, team, bye). Returns (lineup points, starter idx)."""
        by_pos: dict[str, list[int]] = {}
        for i, p in enumerate(players):
            by_pos.setdefault(p[0], []).append(i)
        for pos in by_pos:
            by_pos[pos].sort(key=lambda i: -players[i][1])
        starters: list[int] = []
        ptr = {pos: 0 for pos in by_pos}
        empty_value = 0.0
        for pos, n in self.dedicated.items():
            lst = by_pos.get(pos, [])
            for _ in range(n):
                if ptr.get(pos, 0) < len(lst):
                    starters.append(lst[ptr[pos]])
                    ptr[pos] += 1
                else:
                    empty_value += self.replacement.get(pos, 0.0)
        for _, eligible in self.flex:
            best_i, best_v = None, -np.inf
            for pos in eligible:
                lst = by_pos.get(pos, [])
                k = ptr.get(pos, 0)
                if k < len(lst) and players[lst[k]][1] > best_v:
                    best_i, best_v = lst[k], players[lst[k]][1]
            repl = max((self.replacement.get(pos, 0.0) for pos in eligible), default=0.0)
            if best_i is not None and best_v >= repl:
                starters.append(best_i)
                ptr[players[best_i][0]] += 1
            else:
                empty_value += repl
        return float(sum(players[i][1] for i in starters) + empty_value), starters

    def value(self, players: list[tuple[str, float, float, str, int]]) -> float:
        pts, starters = self.lineup(players)
        sset = set(starters)
        bench = sorted((max(players[i][2], 0.0) for i in range(len(players)) if i not in sset), reverse=True)
        pts += self.bench_weight * sum(bench[: self.bench_slots])
        if self.bye_penalty and starters:
            byes = [players[i][4] for i in starters if players[i][4]]
            if byes:
                counts = pd.Series(byes).value_counts()
                over = int((counts - 2).clip(lower=0).sum())    # starters beyond 2 sharing a bye
                if over:
                    pts -= self.bye_penalty * pts * over / max(len(starters), 1)
        if self.stack_bonus and starters:
            qbs = [players[i][3] for i in starters if players[i][0] == "QB"]
            if qbs:
                mates = sum(1 for i in starters if players[i][0] in ("WR", "TE") and players[i][3] in qbs)
                pts += self.stack_bonus * pts * min(mates, 2) / max(len(starters), 1)
        return pts


# ---------------------------------------------------------------------------
# Draft board
# ---------------------------------------------------------------------------

class DraftBoard:
    """Season projections + values + market signals, one row per player."""

    def __init__(self, table: pd.DataFrame, cfg: LeagueConfig):
        self.table = table.reset_index(drop=True)
        self.cfg = cfg
        self._by_id = {pid: i for i, pid in enumerate(self.table["player_id"])}

    @classmethod
    def build(cls, proj_season: pd.DataFrame, cfg: LeagueConfig, adp: pd.DataFrame | None = None,
              ecr: pd.DataFrame | None = None, espn: pd.DataFrame | None = None,
              bye_weeks: pd.Series | dict | None = None, settings: ValueSettings | None = None) -> "DraftBoard":
        proj = validate_projection_table(proj_season, strict=False)
        proj = proj[proj["week"] == 0].copy()
        proj = proj.drop_duplicates("player_id")
        proj = proj[proj["position"].isin(POSITIONS)]
        tbl = add_value_columns(proj, cfg, settings)
        # market columns are attached from the feeds below; a projection table that already carries them
        # (e.g. the blended season projection) must not collide with the merge
        for c in ("adp", "adp_sd", "ecr", "espn_proj"):
            if c in tbl.columns:
                src = {"adp": adp, "adp_sd": adp, "ecr": ecr, "espn_proj": espn}[c]
                if src is not None and len(src):
                    tbl = tbl.drop(columns=c)
                elif c == "adp_sd" and adp is not None and len(adp):
                    tbl = tbl.drop(columns=c)
        if adp is not None and len(adp):
            a = adp.drop_duplicates("player_id")[["player_id", "adp"] + (["adp_sd"] if "adp_sd" in adp.columns else [])]
            tbl = tbl.merge(a, on="player_id", how="left")
        if "adp" not in tbl.columns:
            tbl["adp"] = np.nan
        if "adp_sd" not in tbl.columns:
            tbl["adp_sd"] = np.nan
        if ecr is not None and len(ecr):
            e = ecr.drop_duplicates("player_id")[["player_id", "rank_ecr"]].rename(columns={"rank_ecr": "ecr"})
            tbl = tbl.merge(e, on="player_id", how="left")
        if "ecr" not in tbl.columns:
            tbl["ecr"] = np.nan
        if espn is not None and len(espn):
            e = espn.drop_duplicates("player_id")[["player_id", "proj_pts"]].rename(columns={"proj_pts": "espn_proj"})
            tbl = tbl.merge(e, on="player_id", how="left")
        if "espn_proj" not in tbl.columns:
            tbl["espn_proj"] = np.nan
        if "bye" not in tbl.columns:
            tbl["bye"] = np.nan
        if bye_weeks is not None:
            bw = pd.Series(bye_weeks)
            tbl["bye"] = tbl["bye"].fillna(tbl["team"].map(bw))
        tbl["bye"] = pd.to_numeric(tbl["bye"], errors="coerce").fillna(0).astype(int)
        # expected draft position for the opponent model
        model_pick = tbl["overall_rank"].astype(float)
        market = tbl["adp"].astype(float)
        market = market.fillna(tbl["ecr"].astype(float))
        n_drafted = cfg.teams * cfg.draft.rounds
        market = market.fillna(np.maximum(model_pick + 12, n_drafted * 0.6 + model_pick))
        tbl["market_pick"] = market
        tbl["market_sd"] = tbl["adp_sd"].astype(float).fillna(0.16 * tbl["market_pick"] + 2.5).clip(lower=1.5)
        tbl["market_rank"] = tbl["market_pick"].rank(method="first").astype(int)
        for c in BOARD_COLS:
            if c not in tbl.columns:
                tbl[c] = np.nan
        tbl = tbl.sort_values(["vorp", "mean"], ascending=False).reset_index(drop=True)
        tbl["merge_name"] = tbl["name"].map(normalize_name)
        return cls(tbl[BOARD_COLS + ["merge_name"] + [c for c in tbl.columns if c not in BOARD_COLS + ["merge_name"]]], cfg)

    @property
    def replacement(self) -> dict[str, float]:
        """Replacement-level season value per position (from ff.engine.values)."""
        if "replacement_value" not in self.table.columns:
            return {}
        return self.table.groupby("position")["replacement_value"].first().astype(float).to_dict()

    # ------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self.table)

    def row(self, player_id: str) -> pd.Series:
        return self.table.iloc[self._by_id[player_id]]

    def available(self, drafted: Iterable[str]) -> pd.DataFrame:
        d = set(drafted)
        return self.table[~self.table["player_id"].isin(d)]

    def find(self, query: str, n: int = 5, position: str | None = None) -> pd.DataFrame:
        q = normalize_name(query)
        tbl = self.table if position is None else self.table[self.table["position"] == position.upper()]
        exact = tbl[tbl["merge_name"] == q]
        if len(exact):
            return exact.head(n)
        contains = tbl[tbl["merge_name"].str.contains(q, regex=False)]
        if len(contains):
            return contains.head(n)
        names = tbl["merge_name"].tolist()
        close = difflib.get_close_matches(q, names, n=n, cutoff=0.6)
        return tbl[tbl["merge_name"].isin(close)].head(n)

    # ------------------------------------------------------------ export
    def to_frame(self, top: int | None = None) -> pd.DataFrame:
        cols = ["overall_rank", "name", "position", "team", "bye", "tier", "pos_rank", "mean", "fppg", "games",
                "vorp", "vols", "auction_value", "adp", "ecr", "espn_proj", "market_rank", "sd", "player_id"]
        out = self.table[cols].copy()
        out["value_vs_adp"] = (out["adp"] - out["overall_rank"]).round(1)
        return out if top is None else out.head(top)

    def to_csv(self, path) -> None:
        self.to_frame().round(2).to_csv(path, index=False)

    def to_markdown(self, top: int = 200) -> str:
        f = self.to_frame(top).round(1)
        lines = [f"# Draft board — {self.cfg.name} ({self.cfg.scoring_preset}, {self.cfg.teams} teams, {self.cfg.draft.type})", "",
                 "Rank = model rank by VORP (value over replacement). `value_vs_adp` > 0 means the market drafts him later than we would.", "",
                 "| # | Player | Pos | Team | Bye | Tier | PosRk | Proj | FPPG | G | VORP | $ | ADP | ECR | ESPN | Δ vs ADP |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in f.iterrows():
            def fmt(x):
                return "" if pd.isna(x) else (f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}")
            lines.append(f"| {r.overall_rank} | {r['name']} | {r.position} | {r.team} | {fmt(r.bye)} | {fmt(r.tier)} | "
                         f"{r.position}{fmt(r.pos_rank)} | {fmt(r['mean'])} | {fmt(r.fppg)} | {fmt(r.games)} | {fmt(r.vorp)} | "
                         f"{fmt(r.auction_value)} | {fmt(r.adp)} | {fmt(r.ecr)} | {fmt(r.espn_proj)} | {fmt(r.value_vs_adp)} |")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Opponent model + Monte Carlo assistant
# ---------------------------------------------------------------------------

@dataclass
class AssistantSettings:
    n_sims: int = 300
    n_candidates: int = 14
    lookahead: int = 2               # my future picks to look ahead (0, 1 or 2)
    m_next: int = 60                 # candidate pool size at my next pick
    m_next2: int = 30                # pool size at the pick after that
    bench_weight: float = 0.25
    bye_penalty: float = 0.02
    stack_bonus: float = 0.0
    kdst_rounds_from_end: int = 2    # K/DST only considered in the last N rounds (unless needed)
    max_qb: int | None = None        # None -> 2 (3 in superflex)
    max_te: int = 2
    max_k: int = 1
    max_dst: int = 1
    late_kdst_pool: bool = True
    seed: int = 7


class OpponentModel:
    """Sample the other managers' picks: ADP + noise, with need/cap penalties."""

    def __init__(self, board: DraftBoard, cfg: LeagueConfig, settings: AssistantSettings):
        self.board = board
        self.cfg = cfg
        self.s = settings
        self.dedicated = cfg.roster.dedicated_starters()
        self.superflex = cfg.is_superflex()

    def position_penalty(self, counts: dict[str, int], pos: str, rounds_left: int, need_slots: int) -> float:
        """Additive penalty to the sampled pick position for a team considering ``pos``."""
        c = counts.get(pos, 0)
        pen = 0.0
        if pos == "QB":
            cap = 2 if self.superflex else 1
            if c >= cap:
                pen += 45.0 if c == cap else 400.0
        elif pos == "TE":
            if c >= 1:
                pen += 30.0 if c == 1 else 300.0
        elif pos in ("RB", "WR"):
            if c >= 5:
                pen += 25.0 * (c - 4)
        elif pos in ("K", "DST"):
            if c >= 1:
                pen += 1000.0
            elif rounds_left > self.s.kdst_rounds_from_end:
                pen += 60.0 * (rounds_left - self.s.kdst_rounds_from_end)
        # need: unfilled dedicated starter with few picks left -> strong preference
        req = self.dedicated.get(pos, 0)
        if c < req and rounds_left <= need_slots + 1:
            pen -= 300.0
        return pen

    def simulate(self, state: DraftState, avail: pd.DataFrame, stop_before_picks: list[int], n_sims: int,
                 rng: np.random.Generator, my_placeholder: bool = True) -> list[np.ndarray]:
        """Simulate picks from the current pick until each of ``stop_before_picks``.

        Returns, for each stop pick, a boolean matrix (n_sims × n_avail) of
        availability right before that pick. Between two of my picks the
        placeholder for my own pick removes the best-market available player.
        """
        n = len(avail)
        pick_now = state.next_pick_no()
        order = state.pick_order()
        pos = avail["position"].to_numpy()
        exp_pick = avail["market_pick"].to_numpy(dtype=float)
        sd = avail["market_sd"].to_numpy(dtype=float)
        rosters = {t: state.roster(t) for t in range(1, state.n_teams + 1)}
        pos_of = dict(zip(self.board.table["player_id"], self.board.table["position"]))
        base_counts = {t: pd.Series([pos_of.get(p, "?") for p in rosters[t]]).value_counts().to_dict() for t in rosters}
        total = state.total_picks()
        pos_index = {p: np.where(pos == p)[0] for p in POSITIONS}
        results: list[np.ndarray] = []
        stops = sorted(stop_before_picks)
        for _ in range(n_sims):
            x = exp_pick + sd * rng.standard_normal(n)
            alive = np.ones(n, dtype=bool)
            counts = {t: dict(base_counts[t]) for t in base_counts}
            out_for_sim: list[np.ndarray] = []
            p = pick_now
            for stop in stops:
                while p < stop and p <= total:
                    team = order[p - 1]
                    rounds_left = state.rounds - state.round_of(p) + 1
                    if team == state.my_slot:
                        # placeholder for my own earlier pick: best market player
                        cand = np.where(alive)[0]
                        if len(cand):
                            j = cand[np.argmin(x[cand])]
                            alive[j] = False
                            counts[team][pos[j]] = counts[team].get(pos[j], 0) + 1
                        p += 1
                        continue
                    need_slots = sum(max(self.dedicated.get(q, 0) - counts[team].get(q, 0), 0) for q in self.dedicated)
                    best_j, best_x = -1, np.inf
                    for q, idx in pos_index.items():
                        if len(idx) == 0:
                            continue
                        alive_q = idx[alive[idx]]
                        if len(alive_q) == 0:
                            continue
                        pen = self.position_penalty(counts[team], q, rounds_left, need_slots)
                        jq = alive_q[np.argmin(x[alive_q])]
                        xq = x[jq] + pen
                        if xq < best_x:
                            best_j, best_x = jq, xq
                    if best_j >= 0:
                        alive[best_j] = False
                        counts[team][pos[best_j]] = counts[team].get(pos[best_j], 0) + 1
                    p += 1
                out_for_sim.append(alive.copy())
            results.append(out_for_sim)
        return [np.vstack([r[i] for r in results]) for i in range(len(stops))]


class DraftAssistant:
    """Recommends picks by Monte Carlo lookahead over the other managers' picks."""

    def __init__(self, board: DraftBoard, cfg: LeagueConfig, settings: AssistantSettings | None = None,
                 rng: np.random.Generator | None = None):
        self.board = board
        self.cfg = cfg
        self.s = settings or AssistantSettings()
        self.rng = rng or np.random.default_rng(self.s.seed)
        self.valuer = RosterValuer(cfg, self.s.bench_weight, self.s.bye_penalty, self.s.stack_bonus, board.replacement)
        self.opp = OpponentModel(board, cfg, self.s)
        t = board.table
        self._tuple = {r.player_id: (r.position, float(r.mean), float(r.vorp), str(r.team), int(r.bye))
                       for r in t[["player_id", "position", "mean", "vorp", "team", "bye"]].itertuples(index=False)}

    # ------------------------------------------------------------ helpers
    def roster_tuples(self, ids: Iterable[str]) -> list[tuple]:
        return [self._tuple[i] for i in ids if i in self._tuple]

    def roster_value(self, ids: Iterable[str]) -> float:
        return self.valuer.value(self.roster_tuples(ids))

    def _caps(self) -> dict[str, int]:
        max_qb = self.s.max_qb if self.s.max_qb is not None else (3 if self.cfg.is_superflex() else 2)
        return {"QB": max_qb, "TE": self.s.max_te, "K": self.s.max_k, "DST": self.s.max_dst, "RB": 99, "WR": 99}

    def _eligible_candidates(self, state: DraftState, avail: pd.DataFrame) -> pd.DataFrame:
        my = self.roster_tuples(state.roster())
        counts = pd.Series([p[0] for p in my]).value_counts().to_dict() if my else {}
        caps = self._caps()
        rounds_left = state.rounds - state.current_round() + 1
        need = {q: max(self.valuer.dedicated.get(q, 0) - counts.get(q, 0), 0) for q in self.valuer.dedicated}
        keep = []
        for pos in avail["position"].unique():
            if counts.get(pos, 0) >= caps.get(pos, 99):
                continue
            if pos in ("K", "DST") and rounds_left > self.s.kdst_rounds_from_end and need.get(pos, 0) == 0:
                continue
            if pos in ("K", "DST") and rounds_left > self.s.kdst_rounds_from_end and need.get(pos, 0) > 0 and rounds_left > sum(need.values()) + 1:
                continue
            keep.append(pos)
        a = avail[avail["position"].isin(keep)]
        # forced fill: if remaining picks == unfilled required starters, only those positions
        unfilled = {q: n for q, n in need.items() if n > 0}
        if unfilled and rounds_left <= sum(unfilled.values()):
            a = a[a["position"].isin(unfilled)]
        return a

    # ------------------------------------------------------------ main
    def recommend(self, state: DraftState, n: int = 8, n_sims: int | None = None) -> pd.DataFrame:
        if state.is_complete():
            return pd.DataFrame()
        n_sims = self.s.n_sims if n_sims is None else n_sims
        avail = self.board.available(state.drafted_ids())
        elig = self._eligible_candidates(state, avail)
        my_ids = state.roster()
        my = self.roster_tuples(my_ids)
        v_now = self.valuer.value(my)
        pick_no = state.next_pick_no()
        # candidate set: top by VORP + top by market among eligible
        cands = pd.concat([elig.head(self.s.n_candidates), elig.nsmallest(6, "market_pick")]).drop_duplicates("player_id")
        cand_ids = cands["player_id"].tolist()
        gain_now = {c: self.valuer.value(my + [self._tuple[c]]) - v_now for c in cand_ids}
        future = state.my_future_picks()[: self.s.lookahead]
        rows = []
        if not future or n_sims <= 0:
            for c in cand_ids:
                r = self.board.row(c)
                rows.append({"player_id": c, "name": r["name"], "position": r["position"], "team": r["team"],
                             "score": gain_now[c], "gain_now": gain_now[c], "future_gain": 0.0,
                             "p_available_next": np.nan, "vorp": r["vorp"], "mean": r["mean"], "tier": r["tier"],
                             "adp": r["adp"], "market_pick": r["market_pick"]})
            return self._finish(rows, n, pick_no)
        # simulate the other managers up to my next pick(s)
        avail_r = avail.reset_index(drop=True)
        masks = self.opp.simulate(state, avail_r, future, n_sims, self.rng)
        idx_of = {pid: i for i, pid in enumerate(avail_r["player_id"])}
        # pools for lookahead gains
        rounds_left_next = state.rounds - state.round_of(future[0]) + 1
        pool1 = self._eligible_pool(avail_r, my, self.s.m_next, rounds_left_next)
        for c in cand_ids:
            base = my + [self._tuple[c]]
            v_base = self.valuer.value(base)
            gains1 = {j: self.valuer.value(base + [self._tuple[j]]) - v_base for j in pool1 if j != c}
            js = np.array([idx_of[j] for j in gains1], dtype=int)
            gvals = np.array(list(gains1.values()))
            m1 = masks[0][:, js] if len(js) else np.zeros((n_sims, 0), dtype=bool)
            fut = np.zeros(n_sims)
            best_j_idx = np.full(n_sims, -1)
            if m1.shape[1]:
                scored = np.where(m1, gvals[None, :], -np.inf)
                best_j_idx = scored.argmax(axis=1)
                fut = np.where(m1.any(axis=1), scored.max(axis=1), 0.0)
            if len(future) > 1 and self.s.lookahead > 1 and m1.shape[1]:
                # second lookahead: greedy best at the following pick given j
                jlist = list(gains1.keys())
                pool2 = self._eligible_pool(avail_r, my, self.s.m_next2, state.rounds - state.round_of(future[1]) + 1)
                cache: dict[str, np.ndarray] = {}
                for u in np.unique(best_j_idx):
                    if u < 0:
                        continue
                    j = jlist[u]
                    base2 = base + [self._tuple[j]]
                    v2 = self.valuer.value(base2)
                    ks = [k for k in pool2 if k not in (c, j)]
                    g2 = np.array([self.valuer.value(base2 + [self._tuple[k]]) - v2 for k in ks])
                    kidx = np.array([idx_of[k] for k in ks], dtype=int)
                    sel = best_j_idx == u
                    m2 = masks[1][sel][:, kidx]
                    sc2 = np.where(m2, g2[None, :], -np.inf)
                    add = np.where(m2.any(axis=1), sc2.max(axis=1), 0.0)
                    fut[sel] += add
            p_avail = float(masks[0][:, idx_of[c]].mean()) if c in idx_of else np.nan
            r = self.board.row(c)
            rows.append({"player_id": c, "name": r["name"], "position": r["position"], "team": r["team"],
                         "score": gain_now[c] + float(fut.mean()), "gain_now": gain_now[c], "future_gain": float(fut.mean()),
                         "p_available_next": p_avail, "vorp": r["vorp"], "mean": r["mean"], "tier": r["tier"],
                         "adp": r["adp"], "market_pick": r["market_pick"]})
        return self._finish(rows, n, pick_no)

    def _eligible_pool(self, avail: pd.DataFrame, my: list[tuple], m: int, rounds_left: int) -> list[str]:
        counts = pd.Series([p[0] for p in my]).value_counts().to_dict() if my else {}
        caps = self._caps()
        ok = avail[[counts.get(p, 0) < caps.get(p, 99) for p in avail["position"]]]
        if rounds_left > self.s.kdst_rounds_from_end:
            ok = ok[~ok["position"].isin(["K", "DST"])]
        return ok.head(m)["player_id"].tolist()

    def _finish(self, rows: list[dict], n: int, pick_no: int) -> pd.DataFrame:
        df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
        if df.empty:
            return df
        df["reach"] = (pick_no - df["market_pick"]).round(1)   # >0: market would have taken him earlier (value)
        reasons = []
        for _, r in df.iterrows():
            bits = []
            if r["vorp"] >= df["vorp"].max() - 1e-9:
                bits.append("best VORP available")
            if pd.notna(r["p_available_next"]):
                if r["p_available_next"] >= 0.7:
                    bits.append(f"likely still there next pick ({r['p_available_next']:.0%}) — can wait")
                elif r["p_available_next"] <= 0.25:
                    bits.append(f"gone by next pick ({r['p_available_next']:.0%}) — now or never")
            if r["reach"] >= 8:
                bits.append(f"value: falling {r['reach']:.0f} picks past market")
            elif r["reach"] <= -12:
                bits.append(f"reach of {-r['reach']:.0f} picks vs market")
            if r["gain_now"] > 0 and r["future_gain"] < 0.5 * r["gain_now"]:
                bits.append("fills a starting slot")
            reasons.append("; ".join(bits))
        df["reason"] = reasons
        cols = ["name", "position", "team", "score", "gain_now", "future_gain", "p_available_next", "vorp", "mean",
                "tier", "adp", "market_pick", "reach", "reason", "player_id"]
        return df[cols].head(n)


# ---------------------------------------------------------------------------
# Full draft simulation (strategy benchmark)
# ---------------------------------------------------------------------------

def _adp_pick(avail: pd.DataFrame, counts: dict[str, int], rounds_left: int, opp: OpponentModel,
              rng: np.random.Generator, noise: bool = True) -> str:
    x = avail["market_pick"].to_numpy(dtype=float)
    if noise:
        x = x + avail["market_sd"].to_numpy(dtype=float) * rng.standard_normal(len(avail))
    need_slots = sum(max(opp.dedicated.get(q, 0) - counts.get(q, 0), 0) for q in opp.dedicated)
    pen = np.array([opp.position_penalty(counts, p, rounds_left, need_slots) for p in avail["position"]])
    return str(avail["player_id"].to_numpy()[np.argmin(x + pen)])


def simulate_draft(board: DraftBoard, cfg: LeagueConfig, my_strategy: str = "assistant", my_slot: int | None = None,
                   n_sims: int = 3, assistant_sims: int = 80, rng: np.random.Generator | None = None,
                   settings: AssistantSettings | None = None) -> pd.DataFrame:
    """Run complete drafts; opponents follow ADP+noise. Returns one row per simulated draft
    with my roster, lineup points and roster value. Strategies: assistant | adp | vorp."""
    rng = rng or np.random.default_rng(11)
    settings = settings or AssistantSettings()
    assistant = DraftAssistant(board, cfg, settings, rng)
    out = []
    for sim in range(n_sims):
        state = DraftState.from_config(cfg, my_slot)
        while not state.is_complete():
            team = state.team_on_clock()
            avail = board.available(state.drafted_ids())
            if avail.empty:
                break
            rounds_left = state.rounds - state.current_round() + 1
            if team == state.my_slot:
                if my_strategy == "assistant":
                    rec = assistant.recommend(state, n=1, n_sims=assistant_sims)
                    pid = rec["player_id"].iloc[0] if len(rec) else avail["player_id"].iloc[0]
                elif my_strategy == "vorp":
                    elig = assistant._eligible_candidates(state, avail)
                    pid = (elig if len(elig) else avail)["player_id"].iloc[0]
                else:  # adp follower with need-aware penalties, no noise
                    counts = pd.Series([assistant._tuple[p][0] for p in state.roster()]).value_counts().to_dict() if state.roster() else {}
                    pid = _adp_pick(avail, counts, rounds_left, assistant.opp, rng, noise=False)
            else:
                counts = pd.Series([assistant._tuple[p][0] for p in state.roster(team)]).value_counts().to_dict() if state.roster(team) else {}
                pid = _adp_pick(avail, counts, rounds_left, assistant.opp, rng, noise=True)
            state.add_pick(pid, team)
        my = state.roster()
        tuples = assistant.roster_tuples(my)
        lineup_pts, starters = assistant.valuer.lineup(tuples)
        names = [board.row(p)["name"] for p in my]
        out.append({"sim": sim, "strategy": my_strategy, "lineup_points": lineup_pts,
                    "roster_value": assistant.valuer.value(tuples),
                    "starters": [names[i] for i in starters], "roster": names, "player_ids": my})
    return pd.DataFrame(out)


def compare_strategies(board: DraftBoard, cfg: LeagueConfig, n_sims: int = 3, assistant_sims: int = 80,
                       rng: np.random.Generator | None = None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(5)
    frames = [simulate_draft(board, cfg, s, n_sims=n_sims, assistant_sims=assistant_sims,
                             rng=np.random.default_rng(rng.integers(1 << 30))) for s in ("assistant", "adp", "vorp")]
    df = pd.concat(frames, ignore_index=True)
    return df.groupby("strategy")[["lineup_points", "roster_value"]].agg(["mean", "std"]).round(1)


# ---------------------------------------------------------------------------
# Auction helper
# ---------------------------------------------------------------------------

class AuctionAssistant:
    """Dynamic auction pricing: re-inflate values as money and players leave the pool."""

    def __init__(self, board: DraftBoard, cfg: LeagueConfig):
        self.board = board
        self.cfg = cfg

    def inflation(self, state: DraftState) -> float:
        spent = float(sum(state.prices.values()))
        drafted = state.drafted_ids()
        total = float(self.cfg.draft.budget) * self.cfg.teams
        spots = self.cfg.roster.roster_size() * self.cfg.teams
        remaining_spots = max(spots - len(drafted), 1)
        remaining_money = max(total - spent - 1.0 * remaining_spots, 0.0)
        avail = self.board.available(drafted).head(remaining_spots)
        surplus = float((avail["auction_value"] - 1.0).clip(lower=0).sum())
        return remaining_money / surplus if surplus > 0 else 1.0

    def prices(self, state: DraftState) -> pd.DataFrame:
        infl = self.inflation(state)
        avail = self.board.available(state.drafted_ids()).copy()
        avail["adjusted_value"] = (1.0 + (avail["auction_value"] - 1.0).clip(lower=0) * infl).round(0)
        return avail[["player_id", "name", "position", "team", "mean", "vorp", "auction_value", "adjusted_value"]]

    def max_bid(self, player_id: str, state: DraftState, my_budget_left: float, my_spots_left: int) -> float:
        p = self.prices(state)
        row = p[p["player_id"] == player_id]
        if row.empty:
            return 0.0
        cap = my_budget_left - max(my_spots_left - 1, 0) * 1.0
        return float(min(row["adjusted_value"].iloc[0], cap))


# ---------------------------------------------------------------------------
# Interactive loop (used by `ff draft --live`)
# ---------------------------------------------------------------------------

HELP = """commands:
  <name>            record the pick for the team on the clock (fuzzy match; add position e.g. 'chase wr')
  me <name>         record MY pick
  rec               show recommendations for my next pick
  board [pos] [n]   show the best available (optionally by position)
  roster [slot]     show a roster (default mine)
  undo              undo the last pick
  skip              record an unknown player for the team on the clock (placeholder)
  status            picks made, who is on the clock, my next pick
  quit              exit
"""


def interactive_draft(board: DraftBoard, cfg: LeagueConfig, state: DraftState | None = None,
                      settings: AssistantSettings | None = None, input_fn=input, print_fn=print) -> DraftState:
    state = state or DraftState.from_config(cfg)
    assistant = DraftAssistant(board, cfg, settings)
    pd.set_option("display.width", 200)
    print_fn(HELP)

    def show_rec():
        rec = assistant.recommend(state, n=8)
        print_fn(f"\n=== Pick {state.next_pick_no()} (round {state.current_round()}) — recommendations for slot {state.my_slot} ===")
        print_fn(rec.drop(columns=["player_id"]).round(2).to_string(index=False))

    while not state.is_complete():
        if state.is_my_pick():
            show_rec()
        try:
            cmd = input_fn(f"[pick {state.next_pick_no()} / team {state.team_on_clock()}] > ").strip()
        except EOFError:
            break
        if not cmd:
            continue
        parts = cmd.split()
        op = parts[0].lower()
        if op == "quit":
            break
        if op == "rec":
            show_rec(); continue
        if op == "status":
            print_fn(f"picks made: {len(state.picks)}; on clock: team {state.team_on_clock()}; my next picks: {state.my_future_picks()[:3]}")
            continue
        if op == "undo":
            last = state.undo()
            print_fn(f"undid {last}" if last else "nothing to undo"); continue
        if op == "board":
            pos = parts[1].upper() if len(parts) > 1 and parts[1].upper() in POSITIONS else None
            n = int(parts[-1]) if parts[-1].isdigit() else 15
            av = board.available(state.drafted_ids())
            if pos:
                av = av[av["position"] == pos]
            print_fn(av[["overall_rank", "name", "position", "team", "tier", "mean", "vorp", "adp", "ecr"]].head(n).round(1).to_string(index=False))
            continue
        if op == "roster":
            slot = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else state.my_slot
            ids = state.roster(slot)
            print_fn(board.table[board.table["player_id"].isin(ids)][["name", "position", "team", "mean", "vorp"]].round(1).to_string(index=False) if ids else "(empty)")
            continue
        if op == "skip":
            state.add_pick(f"UNKNOWN_{state.next_pick_no()}")
            continue
        mine = op == "me"
        query = " ".join(parts[1:] if mine else parts)
        pos = None
        if query.split() and query.split()[-1].upper() in POSITIONS:
            pos = query.split()[-1].upper(); query = " ".join(query.split()[:-1])
        matches = board.find(query, n=5, position=pos)
        matches = matches[~matches["player_id"].isin(state.drafted_ids())]
        if matches.empty:
            print_fn(f"no match for {query!r}"); continue
        if len(matches) > 1 and matches["merge_name"].iloc[0] != normalize_name(query):
            print_fn(matches[["name", "position", "team"]].to_string()); 
            print_fn("ambiguous — be more specific (add position)"); continue
        pid = matches["player_id"].iloc[0]
        team = state.my_slot if mine else None
        if mine and not state.is_my_pick():
            print_fn("note: it is not your pick; recording it for your slot anyway")
        state.add_pick(pid, team)
        print_fn(f"pick {state.next_pick_no() - 1}: team {state.picks[-1][1]} -> {matches['name'].iloc[0]}")
    return state


__all__ = ["DraftState", "DraftBoard", "DraftAssistant", "AssistantSettings", "RosterValuer", "OpponentModel",
           "simulate_draft", "compare_strategies", "AuctionAssistant", "interactive_draft", "BOARD_COLS"]
