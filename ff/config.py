"""League configuration: scoring, roster, league size, draft, playoffs, platform.

Scoring keys follow Sleeper's naming so a Sleeper league imports 1:1; ESPN and
Yahoo settings are converted by the platform adapters. Any key absent from a
league's scoring dict scores 0 points.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ff.utils import hash_dict

# ---------------------------------------------------------------------------
# Scoring presets (Sleeper key names)
# ---------------------------------------------------------------------------

STANDARD_SCORING: dict[str, float] = {
    # passing
    "pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0, "pass_2pt": 2.0,
    # rushing
    "rush_yd": 0.1, "rush_td": 6.0, "rush_2pt": 2.0,
    # receiving
    "rec": 0.0, "rec_yd": 0.1, "rec_td": 6.0, "rec_2pt": 2.0, "bonus_rec_te": 0.0,
    # misc offense
    "fum_lost": -2.0, "fum": 0.0, "st_td": 6.0,
    # kicking
    "fgm_0_19": 3.0, "fgm_20_29": 3.0, "fgm_30_39": 3.0, "fgm_40_49": 4.0, "fgm_50p": 5.0,
    "fgmiss": -1.0, "xpm": 1.0, "xpmiss": -1.0,
    # team defense / special teams
    "sack": 1.0, "int": 2.0, "fum_rec": 2.0, "ff": 1.0, "def_td": 6.0, "safe": 2.0,
    "blk_kick": 2.0, "def_st_td": 6.0,
    "pts_allow_0": 10.0, "pts_allow_1_6": 7.0, "pts_allow_7_13": 4.0, "pts_allow_14_20": 1.0,
    "pts_allow_21_27": 0.0, "pts_allow_28_34": -1.0, "pts_allow_35p": -4.0,
}
PPR_SCORING = {**STANDARD_SCORING, "rec": 1.0}
HALF_PPR_SCORING = {**STANDARD_SCORING, "rec": 0.5}
SCORING_PRESETS: dict[str, dict[str, float]] = {
    "standard": STANDARD_SCORING,
    "half_ppr": HALF_PPR_SCORING,
    "ppr": PPR_SCORING,
}

# Roster slot names (Sleeper naming) and default flex eligibility.
DEFAULT_ROSTER_SLOTS: dict[str, int] = {
    "QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "SUPER_FLEX": 0, "K": 1, "DEF": 1, "BN": 6, "IR": 1,
}
DEFAULT_FLEX_ELIGIBILITY: dict[str, list[str]] = {
    "FLEX": ["RB", "WR", "TE"],
    "SUPER_FLEX": ["QB", "RB", "WR", "TE"],
    "WRRB_FLEX": ["RB", "WR"],
    "REC_FLEX": ["WR", "TE"],
    "IDP_FLEX": [],
}
NON_LINEUP_SLOTS = ("BN", "IR", "TAXI")
SLOT_TO_POSITION = {"DEF": "DST"}  # slot names that differ from position names


@dataclass
class RosterConfig:
    slots: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_ROSTER_SLOTS))
    flex_eligibility: dict[str, list[str]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_FLEX_ELIGIBILITY))

    def starter_slots(self) -> list[str]:
        """Expanded list of lineup slot names, e.g. ['QB','RB','RB','WR','WR','TE','FLEX','K','DEF']."""
        out: list[str] = []
        for slot, n in self.slots.items():
            if slot in NON_LINEUP_SLOTS:
                continue
            out.extend([slot] * int(n))
        return out

    def n_starters(self) -> int:
        return len(self.starter_slots())

    def bench_size(self) -> int:
        return int(self.slots.get("BN", 0))

    def roster_size(self, include_ir: bool = False) -> int:
        n = self.n_starters() + self.bench_size()
        if include_ir:
            n += int(self.slots.get("IR", 0))
        return n

    def eligible_positions(self, slot: str) -> list[str]:
        if slot in self.flex_eligibility:
            return list(self.flex_eligibility[slot])
        return [SLOT_TO_POSITION.get(slot, slot)]

    def dedicated_starters(self) -> dict[str, int]:
        """Starting slots that accept exactly one position, keyed by position."""
        out: dict[str, int] = {}
        for slot, n in self.slots.items():
            if slot in NON_LINEUP_SLOTS or slot in self.flex_eligibility:
                continue
            pos = SLOT_TO_POSITION.get(slot, slot)
            out[pos] = out.get(pos, 0) + int(n)
        return out

    def flex_slots(self) -> dict[str, int]:
        return {s: int(n) for s, n in self.slots.items() if s in self.flex_eligibility and n}


@dataclass
class DraftConfig:
    type: str = "snake"          # snake | linear | auction
    rounds: int = 15
    my_pick: int = 6             # 1-indexed draft slot (snake/linear)
    budget: int = 200            # auction budget
    third_round_reversal: bool = False
    keepers: list[str] = field(default_factory=list)   # player_ids already on my roster


@dataclass
class PlayoffConfig:
    teams: int = 6
    start_week: int = 15
    end_week: int = 17
    byes: int = 2                 # first-round byes (top seeds)
    reseed: bool = True
    two_week_championship: bool = False


@dataclass
class PlatformConfig:
    platform: str = "manual"      # sleeper | espn | yahoo | manual
    league_id: str | None = None
    sleeper_username: str | None = None
    my_team_id: str | None = None      # roster_id (Sleeper) / teamId (ESPN)
    my_team_name: str | None = None
    espn_s2: str | None = None         # prefer env ESPN_S2
    swid: str | None = None            # prefer env ESPN_SWID
    # manual platform: CSV files (see configs/rosters.example.csv); default configs/rosters.csv etc.
    rosters_csv: str | None = None
    schedule_csv: str | None = None
    standings_csv: str | None = None

    def espn_cookies(self) -> dict[str, str] | None:
        s2 = self.espn_s2 or os.environ.get("ESPN_S2")
        swid = self.swid or os.environ.get("ESPN_SWID")
        if s2 and swid:
            return {"espn_s2": s2, "SWID": swid}
        return None


@dataclass
class LeagueConfig:
    name: str = "My League"
    season: int = 2026
    teams: int = 12
    scoring_preset: str = "ppr"
    scoring: dict[str, float] = field(default_factory=lambda: dict(PPR_SCORING))
    roster: RosterConfig = field(default_factory=RosterConfig)
    draft: DraftConfig = field(default_factory=DraftConfig)
    playoffs: PlayoffConfig = field(default_factory=PlayoffConfig)
    platform: PlatformConfig = field(default_factory=PlatformConfig)
    regular_season_weeks: int = 14      # last regular-season fantasy week
    faab_budget: int = 100
    waiver_type: str = "faab"           # faab | rolling | reverse_standings
    max_week: int = 17                  # last NFL week that counts (17 or 18)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LeagueConfig":
        d = copy.deepcopy(d or {})
        preset = d.get("scoring_preset", "ppr")
        base = dict(SCORING_PRESETS.get(preset, PPR_SCORING))
        base.update({k: float(v) for k, v in (d.get("scoring") or {}).items()})
        roster_d = d.get("roster") or {}
        roster = RosterConfig(
            slots={k: int(v) for k, v in (roster_d.get("slots") or DEFAULT_ROSTER_SLOTS).items()},
            flex_eligibility={**copy.deepcopy(DEFAULT_FLEX_ELIGIBILITY), **(roster_d.get("flex_eligibility") or {})},
        )
        return cls(
            name=d.get("name", "My League"),
            season=int(d.get("season", 2026)),
            teams=int(d.get("teams", 12)),
            scoring_preset=preset,
            scoring=base,
            roster=roster,
            draft=DraftConfig(**(d.get("draft") or {})),
            playoffs=PlayoffConfig(**(d.get("playoffs") or {})),
            platform=PlatformConfig(**(d.get("platform") or {})),
            regular_season_weeks=int(d.get("regular_season_weeks", 14)),
            faab_budget=int(d.get("faab_budget", 100)),
            waiver_type=d.get("waiver_type", "faab"),
            max_week=int(d.get("max_week", 17)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LeagueConfig":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def preset(cls, preset_name: str = "ppr", **overrides: Any) -> "LeagueConfig":
        d: dict[str, Any] = {"scoring_preset": preset_name}
        d.update(overrides)
        return cls.from_dict(d)

    # ------------------------------------------------------------ helpers
    def scoring_hash(self) -> str:
        """Short hash identifying the scoring rules (keys cached features/models)."""
        return hash_dict({k: v for k, v in self.scoring.items() if v})

    def points(self, key: str) -> float:
        return float(self.scoring.get(key, 0.0))

    def is_superflex(self) -> bool:
        return int(self.roster.slots.get("SUPER_FLEX", 0)) > 0

    def is_te_premium(self) -> bool:
        return self.points("bonus_rec_te") > 0

    def pts_allowed_tiers(self) -> list[tuple[int, int, float]]:
        """DST points-allowed tiers as (lo, hi_inclusive, points) sorted by lo."""
        tiers: list[tuple[int, int, float]] = []
        for k, v in self.scoring.items():
            m = re.fullmatch(r"pts_allow_(\d+)_(\d+)", k)
            if m:
                tiers.append((int(m.group(1)), int(m.group(2)), float(v)))
                continue
            m = re.fullmatch(r"pts_allow_(\d+)p", k)
            if m:
                tiers.append((int(m.group(1)), 10_000, float(v)))
                continue
            if k == "pts_allow_0":
                tiers.append((0, 0, float(v)))
        return sorted(tiers)

    def yds_allowed_tiers(self) -> list[tuple[int, int, float]]:
        tiers: list[tuple[int, int, float]] = []
        for k, v in self.scoring.items():
            m = re.fullmatch(r"yds_allow_(\d+)_(\d+)", k)
            if m:
                tiers.append((int(m.group(1)), int(m.group(2)), float(v)))
                continue
            m = re.fullmatch(r"yds_allow_(\d+)p", k)
            if m:
                tiers.append((int(m.group(1)), 10_000, float(v)))
            elif k == "yds_allow_0_100":
                tiers.append((0, 100, float(v)))
        return sorted(tiers)


# ---------------------------------------------------------------------------
# Platform settings converters
# ---------------------------------------------------------------------------

SLEEPER_ROSTER_ALIASES = {"DEF": "DEF", "K": "K", "SUPER_FLEX": "SUPER_FLEX", "FLEX": "FLEX",
                          "WRRB_FLEX": "WRRB_FLEX", "REC_FLEX": "REC_FLEX", "BN": "BN", "IR": "IR",
                          "TAXI": "TAXI", "QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE"}


def league_config_from_sleeper(league: dict[str, Any], **overrides: Any) -> LeagueConfig:
    """Build a LeagueConfig from a Sleeper ``GET /league/{id}`` JSON payload."""
    scoring = {k: float(v) for k, v in (league.get("scoring_settings") or {}).items()}
    slots: dict[str, int] = {}
    for s in league.get("roster_positions") or []:
        s = SLEEPER_ROSTER_ALIASES.get(s, s)
        slots[s] = slots.get(s, 0) + 1
    settings = league.get("settings") or {}
    rec = scoring.get("rec", 0.0)
    preset = "ppr" if rec >= 1 else ("half_ppr" if rec > 0 else "standard")
    # Sleeper publishes the complete list of scored stats: preset keys it does not mention score 0
    scoring = {**{k: 0.0 for k in SCORING_PRESETS[preset]}, **scoring}
    playoff_teams = int(settings.get("playoff_teams", 6))
    start_week = int(settings.get("playoff_week_start", 15))
    n_rounds = 1 + max(0, (playoff_teams - 1)).bit_length() if playoff_teams > 1 else 1
    if playoff_teams in (4, 8, 16):
        n_rounds = {4: 2, 8: 3, 16: 4}[playoff_teams]
    elif playoff_teams in (6, 12):
        n_rounds = {6: 3, 12: 4}[playoff_teams]
    two_week = int(settings.get("playoff_round_type", 0)) == 1
    end_week = start_week + n_rounds - 1 + (1 if two_week else 0)
    d = {
        "name": league.get("name", "Sleeper League"),
        "season": int(league.get("season", 2026)),
        "teams": int(settings.get("num_teams", league.get("total_rosters", 12))),
        "scoring_preset": preset,
        "scoring": scoring,
        "roster": {"slots": slots},
        "draft": {"rounds": int(settings.get("draft_rounds", 15))},
        "playoffs": {"teams": playoff_teams, "start_week": start_week, "end_week": end_week,
                     "byes": max(0, (2 ** n_rounds) - playoff_teams) if playoff_teams not in (4, 8, 16) else 0,
                     "two_week_championship": two_week},
        "platform": {"platform": "sleeper", "league_id": str(league.get("league_id"))},
        "regular_season_weeks": start_week - 1,
        "faab_budget": int(settings.get("waiver_budget", 100)),
        "waiver_type": "faab" if int(settings.get("waiver_type", 0)) == 2 else "rolling",
    }
    d.update(overrides)
    return LeagueConfig.from_dict(d)


# ESPN statId -> scoring key. Values are points per unit (yardage ids are per yard).
# Offense / kicking ids and the D/ST ids (93 blocked-kick TD, 97 blocked kicks, 103 INT TD, 104 fumble TD,
# 121-125 points-allowed tiers) were reconciled against ESPN's 2025 actuals; exotic ids are best effort.
ESPN_STAT_TO_KEY: dict[int, str] = {
    3: "pass_yd", 4: "pass_td", 19: "pass_2pt", 20: "pass_int",
    24: "rush_yd", 25: "rush_td", 26: "rush_2pt",
    42: "rec_yd", 43: "rec_td", 44: "rec_2pt", 53: "rec",
    72: "fum_lost", 68: "fum",
    74: "fgm_50p", 77: "fgm_40_49", 80: "fgm_0_39", 85: "fgmiss", 86: "xpm", 88: "xpmiss",
    64: "pass_sack",
    89: "pts_allow_0", 90: "pts_allow_1_6", 91: "pts_allow_7_13", 92: "pts_allow_14_17",
    93: "blk_kick_td", 95: "int", 96: "fum_rec", 97: "blk_kick", 98: "safe", 99: "sack", 106: "ff",
    101: "kr_td", 102: "pr_td", 103: "int_td", 104: "fum_rec_td",
    # points-allowed tiers 18+ (ids verified against ESPN's 2025 D/ST actuals: 121 = 18-21 ... 125 = 46+)
    121: "pts_allow_18_21", 122: "pts_allow_22_27", 123: "pts_allow_28_34", 124: "pts_allow_35_45", 125: "pts_allow_46p",
    # yards-allowed tiers
    128: "yds_allow_0_100", 129: "yds_allow_100_199", 130: "yds_allow_200_299", 131: "yds_allow_300_349",
    132: "yds_allow_350_399", 133: "yds_allow_400_449", 134: "yds_allow_450_499", 135: "yds_allow_500_549",
    136: "yds_allow_550p",
    17: "bonus_pass_yd_300", 18: "bonus_pass_yd_400", 37: "bonus_rush_yd_100", 38: "bonus_rush_yd_200",
    47: "bonus_rec_yd_100", 48: "bonus_rec_yd_200",
}
ESPN_SLOT_TO_ROSTER = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 23: "FLEX", 7: "SUPER_FLEX", 16: "DEF", 17: "K",
                       20: "BN", 21: "IR", 3: "WRRB_FLEX", 5: "REC_FLEX"}


def league_config_from_espn(settings: dict[str, Any], league_id: str | int, season: int, **overrides: Any) -> LeagueConfig:
    """Build a LeagueConfig from an ESPN ``mSettings`` view (``resp["settings"]``)."""
    scoring: dict[str, float] = {}
    for item in (settings.get("scoringSettings") or {}).get("scoringItems") or []:
        key = ESPN_STAT_TO_KEY.get(int(item.get("statId", -1)))
        if key:
            scoring[key] = float(item.get("points", 0.0))
    if "fgm_0_39" in scoring:
        v = scoring.pop("fgm_0_39")
        scoring.setdefault("fgm_0_19", v); scoring.setdefault("fgm_20_29", v); scoring.setdefault("fgm_30_39", v)
    for src, dst in (("blk_kick_td", "def_td"), ("fum_rec_td", "def_td"), ("int_td", "def_td"),
                     ("kr_td", "def_st_td"), ("pr_td", "def_st_td")):
        if src in scoring:
            scoring.setdefault(dst, scoring.pop(src))
        else:
            scoring.pop(src, None)
    slots: dict[str, int] = {}
    for sid, n in ((settings.get("rosterSettings") or {}).get("lineupSlotCounts") or {}).items():
        name = ESPN_SLOT_TO_ROSTER.get(int(sid))
        if name and int(n) > 0:
            slots[name] = slots.get(name, 0) + int(n)
    rec = scoring.get("rec", 0.0)
    preset = "ppr" if rec >= 1 else ("half_ppr" if rec > 0 else "standard")
    # ESPN lists every scored stat: preset keys absent from the league (e.g. the preset's 14-20 tier) score 0
    scoring = {**{k: 0.0 for k in SCORING_PRESETS[preset]}, **scoring}
    sched = settings.get("scheduleSettings") or {}
    playoff_teams = int(sched.get("playoffTeamCount", 6))
    reg_weeks = int(sched.get("matchupPeriodCount", 14))
    d = {
        "name": settings.get("name", "ESPN League"),
        "season": int(season),
        "teams": int(settings.get("size", 12)),
        "scoring_preset": preset,
        "scoring": scoring,
        "roster": {"slots": slots or DEFAULT_ROSTER_SLOTS},
        "playoffs": {"teams": playoff_teams, "start_week": reg_weeks + 1,
                     "end_week": reg_weeks + {2: 1, 4: 2, 6: 3, 8: 3}.get(playoff_teams, 3),
                     "byes": 2 if playoff_teams == 6 else 0},
        "platform": {"platform": "espn", "league_id": str(league_id)},
        "regular_season_weeks": reg_weeks,
        "faab_budget": int((settings.get("acquisitionSettings") or {}).get("acquisitionBudget", 100)),
        "waiver_type": "faab" if (settings.get("acquisitionSettings") or {}).get("acquisitionType") == "WAIVERS_TRADITIONAL" and (settings.get("acquisitionSettings") or {}).get("acquisitionBudget", 0) else "rolling",
    }
    d.update(overrides)
    return LeagueConfig.from_dict(d)
