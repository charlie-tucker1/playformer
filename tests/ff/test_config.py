from pathlib import Path

from ff.config import DEFAULT_ROSTER_SLOTS, LeagueConfig, league_config_from_espn, league_config_from_sleeper


def test_yaml_roundtrip(tmp_path: Path):
    cfg = LeagueConfig.preset("half_ppr", teams=10, name="Test")
    cfg.roster.slots["SUPER_FLEX"] = 1
    p = tmp_path / "league.yaml"
    cfg.to_yaml(p)
    back = LeagueConfig.from_yaml(p)
    assert back.teams == 10 and back.scoring["rec"] == 0.5 and back.is_superflex()
    assert back.scoring_hash() == cfg.scoring_hash()


def test_example_yaml_loads():
    cfg = LeagueConfig.from_yaml(Path(__file__).resolve().parents[2] / "configs" / "league.example.yaml")
    assert cfg.roster.n_starters() == 9
    assert cfg.roster.roster_size() == 15
    assert cfg.roster.dedicated_starters() == {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DST": 1}
    assert cfg.roster.eligible_positions("DEF") == ["DST"]
    assert cfg.roster.eligible_positions("FLEX") == ["RB", "WR", "TE"]


def test_scoring_hash_ignores_zero_keys():
    a = LeagueConfig.preset("ppr")
    b = LeagueConfig.preset("ppr", scoring={"some_unused_key": 0})
    assert a.scoring_hash() == b.scoring_hash()
    c = LeagueConfig.preset("ppr", scoring={"rec": 0.5})
    assert a.scoring_hash() != c.scoring_hash()


def test_sleeper_conversion():
    league = {
        "league_id": "123", "name": "SL", "season": "2026", "total_rosters": 12,
        "scoring_settings": {"rec": 0.5, "pass_td": 6, "bonus_rec_te": 0.5},
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "SUPER_FLEX", "K", "DEF", "BN", "BN", "BN", "IR"],
        "settings": {"num_teams": 12, "playoff_teams": 6, "playoff_week_start": 15, "waiver_budget": 200, "waiver_type": 2, "draft_rounds": 14},
    }
    cfg = league_config_from_sleeper(league)
    assert cfg.scoring_preset == "half_ppr" and cfg.scoring["pass_td"] == 6 and cfg.is_te_premium()
    assert cfg.roster.slots["RB"] == 2 and cfg.roster.slots["SUPER_FLEX"] == 1 and cfg.roster.slots["BN"] == 3
    assert cfg.playoffs.teams == 6 and cfg.playoffs.start_week == 15 and cfg.playoffs.end_week == 17
    assert cfg.faab_budget == 200 and cfg.waiver_type == "faab" and cfg.regular_season_weeks == 14
    assert cfg.platform.platform == "sleeper" and cfg.platform.league_id == "123"


def test_espn_conversion():
    settings = {
        "name": "ESPN L", "size": 10,
        "scoringSettings": {"scoringItems": [{"statId": 3, "points": 0.04}, {"statId": 4, "points": 4}, {"statId": 53, "points": 1},
                                             {"statId": 80, "points": 3}, {"statId": 89, "points": 5}]},
        "rosterSettings": {"lineupSlotCounts": {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "16": 1, "17": 1, "20": 7, "21": 1}},
        "scheduleSettings": {"playoffTeamCount": 4, "matchupPeriodCount": 14},
        "acquisitionSettings": {"acquisitionBudget": 100, "acquisitionType": "WAIVERS_TRADITIONAL"},
    }
    cfg = league_config_from_espn(settings, league_id=42, season=2026)
    assert cfg.teams == 10 and cfg.scoring["rec"] == 1 and cfg.scoring["fgm_20_29"] == 3 and cfg.scoring["pts_allow_0"] == 5
    assert cfg.roster.slots["BN"] == 7 and cfg.roster.slots["DEF"] == 1
    assert cfg.playoffs.teams == 4 and cfg.playoffs.start_week == 15 and cfg.playoffs.end_week == 16
    assert set(DEFAULT_ROSTER_SLOTS) >= {"QB", "RB"}
