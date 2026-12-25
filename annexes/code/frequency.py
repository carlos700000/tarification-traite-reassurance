"""Étape 2a - Fréquence : GLM NB2 et HistGradientBoosting (Poisson)."""
import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from config import SEED, TEST_SIZE
from data import CONTINUOUS, FEATURES


def standardised_design(df):
    """Centre-réduit les variables continues.

    Sans cela, la hessienne de la NB2 est mal conditionnée et BFGS peut
    converger vers une solution aberrante.
    """
    X = df[FEATURES].astype(float).copy()
    X[CONTINUOUS] = (X[CONTINUOUS] - X[CONTINUOUS].mean()) / X[CONTINUOUS].std()
    X = X.loc[:, X.nunique() > 1]
    return sm.add_constant(X)


def overdispersion_test(y, mu):
    """Cameron & Trivedi (1990), alternative NB2 : t-stat de l'OLS auxiliaire."""
    z = ((y - mu) ** 2 - y) / mu
    fit = sm.OLS(z, mu).fit()
    return float(np.asarray(fit.tvalues)[0]), float(np.asarray(fit.pvalues)[0])


def fit_nb2(df):
    """Ajuste Poisson puis NB2, initialisée sur les coefficients de Poisson."""
    X, y = standardised_design(df), df["N_claims_year"].to_numpy(float)
    poisson = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu_p = np.asarray(poisson.mu)
    alpha0 = max(float(((y - mu_p) ** 2 - y).sum() / (mu_p ** 2).sum()), 0.1)
    start = np.append(np.asarray(poisson.params), alpha0)
    nb2 = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(
        start_params=start, method="bfgs", maxiter=500, disp=False)

    mu, alpha = np.asarray(nb2.predict(X)), float(np.asarray(nb2.params)[-1])
    ratio = mu.mean() / y.mean()
    if not 0.95 < ratio < 1.05:
        raise RuntimeError(f"NB2 non calibrée : mu/N = {ratio:.2f}")
    t_stat, p_value = overdispersion_test(y, mu_p)
    return {"mu": mu, "alpha": alpha, "aic_poisson": poisson.aic,
            "aic_nb2": nb2.aic, "overdispersion_t": t_stat,
            "overdispersion_p": p_value}


def fit_ml_frequency(df):
    """HistGBM Poisson ; dispersion résiduelle mesurée hors échantillon."""
    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)
    model = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
        min_samples_leaf=100, early_stopping=True, random_state=SEED)
    model.fit(train[FEATURES], train["N_claims_year"])
    mu_test = model.predict(test[FEATURES])
    y_test = test["N_claims_year"].to_numpy(float)
    return {"mu": model.predict(df[FEATURES]),
            "dispersion": (y_test - mu_test).var() / mu_test.mean()}
