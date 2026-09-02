import numpy as np
import pandas as pd
import pytest

from ff.config import LeagueConfig

TEAMS = ["KC", "BUF", "DET", "PHI", "SF", "DAL", "MIA", "CIN", "BAL", "LA", "GB", "MIN"]


def make_season_projections(seed: int = 0) -> pd.DataFrame:
    """Synthetic season-long ProjectionTable (week == 0) with realistic positional curves."""
    rng = np.random.default_rng(seed)
    rows = []
    for pos, n, top, decay in [("QB", 40, 380, 0.03), ("RB", 90, 330, 0.035), ("WR", 120, 330, 0.03),
                               ("TE", 50, 230, 0.05), ("K", 32, 150, 0.02), ("DST", 32, 140, 0.02)]:
        for i in range(n):
            m = top * np.exp(-decay * i) + rng.normal(0, 3)
            rows.append({"player_id": f"{pos}{i}", "name": f"{pos} {i}", "position": pos, "team": TEAMS[i % 12],
                         "season": 2026, "week": 0, "mean": m, "sd": 0.25 * m, "games": 16.0, "fppg": m / 16,
                         "p_play": 1.0, "q10": 0.6 * m, "q25": 0.8 * m, "q50": m, "q75": 1.2 * m, "q90": 1.4 * m,
                         "source": "model"})
    return pd.DataFrame(rows)


@pytest.fixture
def season_proj() -> pd.DataFrame:
    return make_season_projections()


@pytest.fixture
def ppr_cfg() -> LeagueConfig:
    return LeagueConfig.preset("ppr")


@pytest.fixture
def synthetic_adp(season_proj, ppr_cfg) -> pd.DataFrame:
    from ff.engine.values import add_value_columns
    rng = np.random.default_rng(1)
    v = add_value_columns(season_proj, ppr_cfg)
    adp = v[["player_id", "overall_rank"]].copy()
    adp["adp"] = (adp["overall_rank"] * np.exp(rng.normal(0, 0.25, len(adp)))).clip(1)
    return adp[adp["adp"] < 200][["player_id", "adp"]]
