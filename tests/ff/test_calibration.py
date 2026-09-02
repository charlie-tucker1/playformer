import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import PchipInterpolator

from ff.models.calibration import (
    DEFAULT_CORRELATIONS, QUANTILE_LEVELS, CorrEstimate, Distribution, build_correlation_matrix,
    build_quantile_params, correlation_factor, estimate_residual_correlations, fix_quantiles, lookup_correlation,
    moments, nearest_psd, ppf_matrix, shrink_correlations,
)
from ff.models.calibration import _pchip_derivatives


def _row(position="WR", p_play=0.9, mip=14.0, q=(5.0, 8.5, 13.0, 18.0, 25.0), sd=None, pid="p1"):
    sd_play = (q[4] - q[0]) / 2.563
    var = p_play * sd_play**2 + p_play * (1 - p_play) * mip**2
    return {"player_id": pid, "name": pid, "position": position, "team": "KC", "season": 2026, "week": 1,
            "opponent": "BUF", "p_play": p_play, "mean": p_play * mip, "mean_if_play": mip,
            "sd": float(np.sqrt(var)) if sd is None else sd, "q10": q[0], "q25": q[1], "q50": q[2], "q75": q[3],
            "q90": q[4], "games": np.nan, "fppg": np.nan, "source": "test"}


# ------------------------------------------------------------------ fix_quantiles

def test_fix_quantiles_monotone_floor_and_fill():
    df = pd.DataFrame([
        {"position": "WR", "p_play": 1.0, "mean": 10, "mean_if_play": 10, "sd": 5, "q10": 9, "q25": 4, "q50": 10, "q75": 8, "q90": 20},
        {"position": "WR", "p_play": 1.0, "mean": 3, "mean_if_play": 3, "sd": 4, "q10": -2, "q25": 0, "q50": 3, "q75": 5, "q90": 9},
        {"position": "QB", "p_play": 1.0, "mean": 2, "mean_if_play": 2, "sd": 6, "q10": -6, "q25": -1, "q50": 2, "q75": 5, "q90": 9},
        {"position": "RB", "p_play": 0.8, "mean": 8, "mean_if_play": 10, "sd": 6, "q10": np.nan, "q25": np.nan, "q50": np.nan, "q75": np.nan, "q90": np.nan},
    ])
    out = fix_quantiles(df)
    q = out[["q10", "q25", "q50", "q75", "q90"]].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()
    assert out.loc[1, "q10"] == 0.0                     # WR floored at 0
    assert out.loc[2, "q10"] == -6.0                    # QB may be negative
    assert out.loc[3, ["q10", "q25", "q50", "q75", "q90"]].notna().all()
    assert out.loc[3, "q50"] == pytest.approx(10.0)
    assert (out["sd"] > 0).all()
    out2 = fix_quantiles(df, floor=0.0)
    assert out2.loc[2, "q10"] == 0.0


# ------------------------------------------------------------------ Distribution

def test_pchip_derivatives_match_scipy():
    rng = np.random.default_rng(0)
    y = np.sort(rng.normal(10, 5, (40, 5)), axis=1)
    y[5, :] = 3.0                                       # flat row
    y[6, 2:] = y[6, 1]                                  # partially flat
    d = _pchip_derivatives(QUANTILE_LEVELS, y)
    for j in range(len(y)):
        ref = PchipInterpolator(QUANTILE_LEVELS, y[j])(QUANTILE_LEVELS, 1)
        assert np.allclose(d[j], ref, atol=1e-9)


def test_distribution_round_trip_and_monotone():
    row = _row()
    D = Distribution.from_row(row)
    assert D.ppf_if_play(0.5) == pytest.approx(13.0)
    assert D.ppf_if_play(0.1) == pytest.approx(5.0)
    assert D.ppf_if_play(0.9) == pytest.approx(25.0)
    # mixture ppf hits q50 at u = (1-p) + p*0.5
    assert D.ppf(0.1 + 0.9 * 0.5) == pytest.approx(13.0)
    assert D.ppf(0.05) == 0.0
    u = np.linspace(1e-4, 1 - 1e-4, 5000)
    q = D.ppf(u)
    assert (np.diff(q) >= -1e-12).all()
    rng = np.random.default_rng(1)
    s = D.sample(200_000, rng)
    assert s.mean() == pytest.approx(D.mean(), abs=0.15)
    assert s.std() == pytest.approx(D.sd(), rel=0.03)
    assert D.mean() == pytest.approx(0.9 * D.mean_if_play(), rel=1e-6)
    assert 12.5 < D.mean_if_play() < 15.5              # right-skewed quantiles -> mean above median
    assert D.cdf(13.0) == pytest.approx(0.1 + 0.9 * 0.5, abs=0.01)


def test_mixture_zero_mass_equals_one_minus_p_play():
    row = _row(p_play=0.7, mip=16.0, q=(9.0, 12.0, 15.0, 19.0, 24.0))
    D = Distribution.from_row(row)
    s = D.sample(200_000, np.random.default_rng(2))
    assert (s == 0).mean() == pytest.approx(0.3, abs=0.01)
    assert (s < 0).sum() == 0
    D1 = Distribution.from_row(_row(p_play=1.0, mip=16.0, q=(9.0, 12.0, 15.0, 19.0, 24.0)))
    assert (D1.sample(50_000, np.random.default_rng(3)) == 0).mean() < 0.002


def test_position_floors():
    qb = Distribution.from_row(_row(position="QB", p_play=1.0, mip=4.0, q=(-4.0, 0.0, 4.0, 8.0, 12.0)))
    s = qb.sample(50_000, np.random.default_rng(4))
    assert s.min() < 0 and s.min() >= -10.0
    wr = Distribution.from_row(_row(position="WR", p_play=1.0, mip=4.0, q=(0.0, 1.0, 3.0, 6.0, 10.0)))
    s = wr.sample(50_000, np.random.default_rng(5))
    assert s.min() >= 0.0
    dst = Distribution.from_row(_row(position="DST", p_play=1.0, mip=6.0, q=(-2.0, 2.0, 6.0, 10.0, 15.0)))
    assert dst.floor == -12.0
    assert dst.ppf_if_play(1e-9) >= -12.0


def test_degenerate_row_is_point_mass():
    D = Distribution.from_row(_row(p_play=1.0, mip=0.0, q=(0.0, 0.0, 0.0, 0.0, 0.0), sd=1.0))
    s = D.sample(10_000, np.random.default_rng(6))
    assert np.all(s == 0.0)
    assert D.mean() == 0.0 and D.sd() == 0.0


def test_ppf_matrix_matches_rowwise_distribution():
    rows = pd.DataFrame([_row(pid="a"), _row(pid="b", position="QB", p_play=0.95, mip=20, q=(10, 15, 20, 25, 30)),
                         _row(pid="c", position="RB", p_play=0.6, mip=8, q=(2, 4, 7, 11, 16))])
    rng = np.random.default_rng(7)
    U = rng.random((500, 3))
    S = ppf_matrix(rows, U)
    assert S.shape == (500, 3)
    for j in range(3):
        D = Distribution.from_row(rows.iloc[j])
        assert np.allclose(S[:, j], D.ppf(U[:, j]))
    params = build_quantile_params(rows)
    assert np.allclose(ppf_matrix(rows, U, params=params), S)
    m = moments(params)
    assert list(m.columns) == ["mean_if_play", "sd_if_play", "mean", "sd"]
    assert np.allclose(m["mean"], m["mean_if_play"] * params.p_play)


def test_moments_symmetric_row_mean_equals_median():
    row = _row(position="QB", p_play=1.0, mip=20.0, q=(12.0, 16.0, 20.0, 24.0, 28.0))
    D = Distribution.from_row(row)
    assert D.mean_if_play() == pytest.approx(20.0, abs=0.05)
    assert D.sd_if_play() == pytest.approx((28 - 12) / 2.563, rel=0.15)


# ------------------------------------------------------------------ correlations

def test_lookup_and_default_correlations():
    assert lookup_correlation(None, "WR", "QB", "same_team") == DEFAULT_CORRELATIONS[("QB", "WR", "same_team")]
    assert lookup_correlation(None, "QB", "DST", "opponent") == -0.35
    assert lookup_correlation({}, "QB", "WR", "same_team") == 0.0
    assert lookup_correlation({("WR", "QB", "same_team"): 0.5}, "QB", "WR", "same_team") == 0.5


def test_build_correlation_matrix_ordering_and_psd():
    df = pd.DataFrame({
        "player_id": ["qb", "wr", "rb", "dst", "far"],
        "position": ["QB", "WR", "RB", "DST", "WR"],
        "team": ["KC", "KC", "BUF", "BUF", "DAL"],
        "opponent": ["BUF", "BUF", "KC", "KC", "NYG"],
    })
    C = build_correlation_matrix(df)
    assert C.shape == (5, 5)
    assert np.allclose(C, C.T) and np.allclose(np.diag(C), 1.0)
    assert C[0, 1] == pytest.approx(0.35)          # QB-WR same team
    assert C[0, 3] == pytest.approx(-0.35)         # QB vs opposing DST
    assert C[1, 3] == pytest.approx(-0.20)         # WR vs opposing DST
    assert C[2, 3] == pytest.approx(0.10)          # RB + own DST
    assert C[0, 2] == pytest.approx(-0.05)         # QB vs opposing RB
    assert C[4, :4].max() == 0.0 and C[:4, 4].max() == 0.0   # other game independent
    assert np.linalg.eigvalsh(C).min() > 0
    A = correlation_factor(C)
    assert np.allclose(A @ A.T, C, atol=1e-6)
    I = build_correlation_matrix(df, corr={})
    assert np.allclose(I, np.eye(5))


def test_nearest_psd_fixes_indefinite_matrix():
    M = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(M).min() < 0
    P = nearest_psd(M)
    assert np.linalg.eigvalsh(P).min() >= 0
    assert np.allclose(np.diag(P), 1.0)
    assert np.allclose(P, P.T)
    # many same-team players with strong negative correlations must still be PSD
    df = pd.DataFrame({"player_id": [f"rb{i}" for i in range(8)], "position": "RB", "team": "KC", "opponent": "BUF"})
    C = build_correlation_matrix(df, corr={("RB", "RB", "same_team"): -0.5})
    assert np.linalg.eigvalsh(C).min() >= -1e-9
    np.linalg.cholesky(C + 1e-9 * np.eye(8))


def test_estimate_residual_correlations_recovers_structure():
    rng = np.random.default_rng(11)
    recs = []
    for g in range(3000):
        e = rng.normal(size=3)
        q = e[0]
        w = 0.4 * q + np.sqrt(1 - 0.16) * e[1]
        d = -0.3 * q + np.sqrt(1 - 0.09) * e[2]
        base = {"season": 2024, "week": g % 17 + 1, "game_id": f"g{g}"}
        recs += [{**base, "team": "A", "opponent": "B", "position": "QB", "player_id": f"q{g}", "z": q},
                 {**base, "team": "A", "opponent": "B", "position": "WR", "player_id": f"w{g}", "z": w},
                 {**base, "team": "A", "opponent": "B", "position": "WR", "player_id": f"w2{g}", "z": rng.normal()},
                 {**base, "team": "B", "opponent": "A", "position": "DST", "player_id": f"d{g}", "z": d}]
    est = estimate_residual_correlations(pd.DataFrame(recs))
    assert est[("QB", "WR", "same_team")].corr == pytest.approx(0.2, abs=0.06)   # avg over 2 WRs (0.4, 0)
    assert est[("DST", "QB", "opponent")].corr == pytest.approx(-0.3, abs=0.06)
    assert est[("WR", "WR", "same_team")].n == 3000
    assert est[("QB", "WR", "same_team")].n == 6000
    assert ("DST", "WR", "opponent") in est
    shr = shrink_correlations(est, k=1e9)
    assert shr[("QB", "WR", "same_team")] == pytest.approx(0.35, abs=1e-3)   # fully shrunk to prior
    shr2 = shrink_correlations({("QB", "WR", "same_team"): CorrEstimate(0.1, 200)}, k=200)
    assert shr2[("QB", "WR", "same_team")] == pytest.approx(0.5 * 0.1 + 0.5 * 0.35)
