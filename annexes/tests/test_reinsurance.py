"""Contrôles du cœur actuariel : pytest annexes/tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from data import prepare, synthetic_portfolio            # noqa: E402
from frequency import fit_nb2                            # noqa: E402
from reinsurance import (exact_pure_premium, lognormal_layer_mean,  # noqa: E402
                         recovery, simulate)
from solvency import solvency_summary                        # noqa: E402


def test_recovery():
    assert recovery(7_500) == 5_500          # 7 500 - 2 000
    assert recovery(3_000) == 1_000
    assert recovery(1_500) == 0
    assert recovery(50_000) == 7_000


def test_closed_form_matches_direct_sampling():
    z = np.exp(np.random.default_rng(0).normal(5.25, 1.665 ** 0.5, 4_000_000))
    assert lognormal_layer_mean(5.25, 1.665) == pytest.approx(
        recovery(z).mean(), rel=0.02)


def test_monte_carlo_matches_closed_form():
    mu, m = np.full(20_000, 0.394), np.full(20_000, 5.25)
    _, ceded = simulate(mu, 3.16, m, 1.665, n_sim=1_000)
    assert ceded.mean() == pytest.approx(
        exact_pure_premium(mu, m, 1.665), rel=0.03)


def test_nb2_simulation_moments():
    """Avec sigma² ~ 0 et m = 0, la charge brute est le nombre de sinistres."""
    gross, _ = simulate(np.full(5_000, 0.394), 3.16, np.zeros(5_000), 1e-12,
                        n_sim=4_000)
    assert gross.mean() == pytest.approx(5_000 * 0.394, rel=0.01)
    assert gross.var() == pytest.approx(
        5_000 * (0.394 + 3.16 * 0.394 ** 2), rel=0.10)


def test_wider_layer_never_costs_less():
    """Une tranche contenue dans une autre ne peut pas coûter plus cher."""
    price = lambda low, high: lognormal_layer_mean(5.18, 1.66, low, high - low)
    assert price(6_000, 9_000) < price(3_000, 10_000)
    assert price(10_000, 13_000) < price(10_000, 25_000)
    assert price(2_000, 6_000) + price(6_000, 9_000) == pytest.approx(
        price(2_000, 9_000))


def test_solvency_ratio_is_equal_at_break_even():
    gross, ceded = simulate(np.full(5_000, 0.394), 3.16, np.full(5_000, 5.18),
                            1.66, n_sim=2_000)
    ceded, premium = ceded[:, 0], 1.3 * ceded.mean()     # prime chargée
    level = solvency_summary(gross, ceded, 0.0, premium)["break_even"]
    at_level = solvency_summary(gross, ceded, level, premium)
    assert at_level["SR_before"] == pytest.approx(at_level["SR_after"])
    above = solvency_summary(gross, ceded, level * 1.1, premium)
    assert above["SR_after"] > above["SR_before"]


def test_nb2_fit_is_calibrated():
    df = synthetic_portfolio(20_000)
    fit = fit_nb2(df)
    assert fit["mu"].mean() == pytest.approx(df["N_claims_year"].mean(), rel=0.05)
    assert fit["alpha"] == pytest.approx(3.0, rel=0.15)
    assert fit["aic_nb2"] < fit["aic_poisson"]


def test_prepare_reads_public_dataset_format():
    import pandas as pd
    row = {"Date_last_renewal": "05/11/2016", "Date_birth": "15/04/1956",
           "Date_driving_licence": "20/03/1976", "Distribution_channel": 0,
           "Payment": 0, "Premium": 222.5, "Cost_claims_year": 0.0,
           "N_claims_year": 0, "N_claims_history": 0, "Type_risk": 1, "Area": 0,
           "Second_driver": 0, "Power": 80, "Value_vehicle": 7068.0,
           "Type_fuel": "P", "Weight": 190}
    df = prepare(pd.DataFrame([row]))
    assert df.loc[0, "Age"] == pytest.approx(60.56, abs=0.01)
    assert df.loc[0, "Diesel"] == 0
