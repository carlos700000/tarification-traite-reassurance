"""Chargement, nettoyage et portefeuille synthétique de démonstration."""
import numpy as np
import pandas as pd

from config import SEED

CONTINUOUS = ["Age", "Licence_years", "Power", "Value_vehicle", "Weight",
              "N_claims_history"]
BINARY = ["Distribution_channel", "Payment", "Area", "Second_driver", "Diesel"]
RISK_TYPES = ["Risk_2", "Risk_3", "Risk_4"]          # modalité de référence : 1
FEATURES = CONTINUOUS + BINARY + RISK_TYPES


def load_portfolio(path):
    """Lit le CSV public (séparateur ';', dates jj/mm/aaaa) et le prépare."""
    raw = pd.read_csv(path, sep=";", low_memory=False)
    return prepare(raw)


def prepare(raw):
    """Construit les variables tarifaires ; valeurs manquantes -> médiane."""
    df = raw.copy()
    start = pd.to_datetime(df["Date_last_renewal"], format="%d/%m/%Y")
    birth = pd.to_datetime(df["Date_birth"], format="%d/%m/%Y")
    licence = pd.to_datetime(df["Date_driving_licence"], format="%d/%m/%Y")
    df["Renewal_date"] = start
    df["Age"] = (start - birth).dt.days / 365.25
    df["Licence_years"] = ((start - licence).dt.days / 365.25).clip(lower=0)
    df["Diesel"] = (df["Type_fuel"] == "D").astype(int)
    for k in (2, 3, 4):
        df[f"Risk_{k}"] = (df["Type_risk"] == k).astype(int)

    numeric = FEATURES + ["Premium", "Cost_claims_year", "N_claims_year"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    return df[["Renewal_date"] + numeric].reset_index(drop=True)


def synthetic_portfolio(n=105_555, seed=SEED):
    """Portefeuille FICTIF, de même format que le portefeuille préparé.

    Les ordres de grandeur (fréquence, surdispersion, sévérité lognormale) sont
    calés sur ceux du portefeuille réel. Il sert à exécuter et tester le code
    sans les données ; ses résultats ne décrivent PAS le portefeuille réel.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(47, 13, n), 18, 90)
    df = pd.DataFrame({
        "Renewal_date": pd.Timestamp("2015-11-01")
        + pd.to_timedelta(rng.integers(0, 1_125, n), unit="D"),
        "Age": age,
        "Licence_years": np.clip(age - 18 - rng.exponential(5, n), 0, None),
        "Power": np.clip(rng.normal(93, 32, n), 10, 400),
        "Value_vehicle": rng.lognormal(9.75, 0.42, n),
        "Weight": np.clip(rng.normal(1_190, 380, n), 100, 5_000),
        "N_claims_history": rng.negative_binomial(0.6, 0.18, n),
        "Distribution_channel": rng.binomial(1, 0.45, n),
        "Payment": rng.binomial(1, 0.35, n),
        "Area": rng.binomial(1, 0.27, n),
        "Second_driver": rng.binomial(1, 0.12, n),
        "Diesel": rng.binomial(1, 0.60, n),
    })
    risk = rng.choice([1, 2, 3, 4], n, p=[0.09, 0.13, 0.77, 0.01])
    for k in (2, 3, 4):
        df[f"Risk_{k}"] = (risk == k).astype(int)

    # Fréquence NB2 (mélange Poisson-Gamma), moyenne calée sur 0,394
    eta = (0.10 * np.minimum(df["N_claims_history"], 10) + 0.25 * df["Payment"]
           + 0.20 * df["Second_driver"] - 0.010 * (age - 47)
           + 0.004 * (df["Power"] - 93))
    mu = np.exp(eta)
    mu *= 0.394 / mu.mean()
    alpha = 3.0
    df["N_claims_year"] = rng.poisson(rng.gamma(1 / alpha, alpha * mu))

    # Coût moyen lognormal, avec un effet non linéaire (âge x puissance)
    m = (5.15 + 0.15 * np.log(df["Value_vehicle"] / 17_000)
         + 0.35 * ((age < 28) & (df["Power"] > 100)))
    z = np.exp(rng.normal(m, np.sqrt(1.65)))
    df["Cost_claims_year"] = df["N_claims_year"] * z

    # Prime commerciale
    log_p = (5.55 + 0.30 * df["Second_driver"] + 0.15 * df["Payment"]
             + 0.0025 * (df["Power"] - 93) + 0.03 * df["N_claims_history"]
             + 0.20 * np.log(df["Value_vehicle"] / 17_000)
             - 0.30 * (risk == 1) - 0.05 * df["Diesel"])
    df["Premium"] = np.exp(log_p + rng.normal(0, 0.30, n))
    return df
