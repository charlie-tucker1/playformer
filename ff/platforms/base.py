"""Platform-agnostic league snapshot (DESIGN.md §2.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ff.config import LeagueConfig

TEAM_COLS = ["team_id", "team_name", "owner", "wins", "losses", "ties", "points_for", "points_against",
             "faab_left", "waiver_priority"]
ROSTER_COLS = ["team_id", "player_id", "slot", "acquired"]
SCHEDULE_COLS = ["week", "home_team_id", "away_team_id", "home_score", "away_score", "playoff"]
TRANSACTION_COLS = ["week", "team_id", "type", "player_id", "faab_bid"]
DRAFT_COLS = ["pick_no", "round", "team_id", "player_id"]


def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


@dataclass
class LeagueSnapshot:
    config: LeagueConfig
    season: int
    week: int
    teams: pd.DataFrame = field(default_factory=lambda: _empty(TEAM_COLS))
    rosters: pd.DataFrame = field(default_factory=lambda: _empty(ROSTER_COLS))
    schedule: pd.DataFrame = field(default_factory=lambda: _empty(SCHEDULE_COLS))
    free_agents: pd.DataFrame = field(default_factory=lambda: _empty(["player_id"]))
    transactions: pd.DataFrame = field(default_factory=lambda: _empty(TRANSACTION_COLS))
    draft_picks: pd.DataFrame = field(default_factory=lambda: _empty(DRAFT_COLS))
    my_team_id: str | None = None
    unmapped_players: list[str] = field(default_factory=list)   # platform ids we could not map
    fetched_at: str | None = None

    # -------------------------------------------------------------- helpers
    def roster_of(self, team_id: str | None = None) -> list[str]:
        tid = self.my_team_id if team_id is None else team_id
        return self.rosters.loc[self.rosters["team_id"].astype(str) == str(tid), "player_id"].tolist()

    def my_roster(self) -> list[str]:
        return self.roster_of(self.my_team_id)

    def opponent_of(self, team_id: str | None = None, week: int | None = None) -> str | None:
        tid = str(self.my_team_id if team_id is None else team_id)
        wk = self.week if week is None else week
        s = self.schedule[self.schedule["week"].astype(int) == int(wk)]
        for _, row in s.iterrows():
            h, a = str(row["home_team_id"]), str(row["away_team_id"])
            if h == tid:
                return a
            if a == tid:
                return h
        return None

    def rostered_ids(self) -> set[str]:
        return set(self.rosters["player_id"].dropna().astype(str))

    def team_ids(self) -> list[str]:
        return self.teams["team_id"].astype(str).tolist()

    def validate(self) -> "LeagueSnapshot":
        for name, df, cols in (("teams", self.teams, TEAM_COLS), ("rosters", self.rosters, ROSTER_COLS),
                               ("schedule", self.schedule, SCHEDULE_COLS)):
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"LeagueSnapshot.{name} missing columns {missing}")
        return self
