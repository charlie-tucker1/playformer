import numpy as np
import pytest

from ff.config import LeagueConfig
from ff.engine.values import (ValueSettings, add_value_columns, jenks_tiers, last_starter_levels,
                              positional_scarcity, replacement_levels, replacement_ranks, starter_demand)


def test_starter_demand_allocates_flex(season_proj, ppr_cfg):
    d = starter_demand(season_proj, ppr_cfg)
    assert d["QB"] == 12 and d["K"] == 12 and d["DST"] == 12 and d["TE"] >= 12
    assert d["RB"] + d["WR"] + d["TE"] == 12 * (2 + 2 + 1 + 1)   # dedicated + 12 flex slots


def test_superflex_increases_qb_demand(season_proj):
    cfg = LeagueConfig.preset("ppr")
    cfg.roster.slots["SUPER_FLEX"] = 1
    d = starter_demand(season_proj, cfg)
    assert d["QB"] > 12


def test_replacement_levels_monotone(season_proj, ppr_cfg):
    ranks = replacement_ranks(season_proj, ppr_cfg)
    levels = replacement_levels(season_proj, ppr_cfg)
    last = last_starter_levels(season_proj, ppr_cfg)
    for p in ["QB", "RB", "WR", "TE"]:
        assert ranks[p] > 12
        assert levels[p] <= last[p]          # replacement is deeper than the last starter
    assert levels["K"] < levels["QB"]


def test_add_value_columns(season_proj, ppr_cfg):
    v = add_value_columns(season_proj, ppr_cfg)
    assert {"vorp", "vols", "tier", "pos_rank", "overall_rank", "auction_value"} <= set(v.columns)
    assert v["overall_rank"].is_monotonic_increasing
    assert (v["vorp"].diff().dropna() <= 1e-9).all()             # sorted by VORP desc
    top = v.head(15 * 12)
    assert abs(top["auction_value"].sum() - 200 * 12) < 0.02 * 200 * 12
    assert (v["auction_value"] >= 1).all()
    rb = v[v.position == "RB"].sort_values("mean", ascending=False)
    assert rb["tier"].is_monotonic_increasing and rb["tier"].iloc[0] == 1
    assert rb["pos_rank"].iloc[0] == 1
    # top overall player must be a skill position with the best VORP
    assert v.iloc[0]["position"] in {"RB", "WR"}


def test_scarcity_table(season_proj, ppr_cfg):
    t = positional_scarcity(season_proj, ppr_cfg)
    assert set(t["position"]) == {"QB", "RB", "WR", "TE", "K", "DST"}
    assert (t["replacement_rank"] > t["starters"]).all()


def test_jenks_breaks_obvious_groups():
    labels = jenks_tiers(np.array([100, 98, 90, 89, 88, 70, 69, 50, 49, 48, 20, 19.0]))
    assert labels[0] == 1 and labels[1] == 1
    assert labels[-1] == labels[-2] and labels[-1] > labels[0]
    assert len(set(labels)) >= 4
    assert list(jenks_tiers(np.array([5.0]))) == [1]
    assert len(jenks_tiers(np.array([]))) == 0


def test_value_settings_bench_weight(season_proj, ppr_cfg):
    shallow = replacement_levels(season_proj, ppr_cfg, ValueSettings(bench_weight=0.0))
    deep = replacement_levels(season_proj, ppr_cfg, ValueSettings(bench_weight=1.0))
    assert deep["RB"] < shallow["RB"]
