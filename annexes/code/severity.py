"""Étape 2b - Sévérité lognormale : OLS et HistGradientBoosting.

La base ne donne que le coût annuel total et le nombre de sinistres : la
sévérité est donc le coût MOYEN Z = Cost / N, et non un coût individuel.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from config import SEED, TEST_SIZE
from data import FEATURES


def claims_only(df):
    """Mask des polices sinistrées et coût moyen associé."""
    mask = ((df["N_claims_year"] > 0) & (df["Cost_claims_year"] > 0)).to_numpy()
    z = (df["Cost_claims_year"] / df["N_claims_year"])[mask].to_numpy(float)
    return mask, z


def compare_distributions(z):
    """AIC des cinq lois candidates (paramètre de position fixé à 0)."""
    laws = {"Lognormale": stats.lognorm, "Inverse gaussienne": stats.invgauss,
            "Pareto (Lomax)": stats.lomax, "Weibull": stats.weibull_min,
            "Gamma": stats.gamma}
    scale = np.median(z)            # normalisation : stabilise l'optimisation
    aic = {}
    for name, law in laws.items():
        params = law.fit(z / scale, floc=0)
        loglik = law.logpdf(z / scale, *params).sum() - len(z) * np.log(scale)
        aic[name] = 2 * (len(params) - 1) - 2 * loglik
    return pd.Series(aic).sort_values()


def mean_excess(z, thresholds):
    """Fonction d'excès moyen e(u) = E[Z - u | Z > u]."""
    return np.array([(z[z > u] - u).mean() for u in thresholds])


def fit_glm_severity(df):
    """Log-moyenne prédite pour toutes les polices, sinistrées ou non."""
    mask, z = claims_only(df)
    X = df[FEATURES].astype(float)
    X = sm.add_constant(X.loc[:, X[mask].nunique() > 1])
    fit = sm.OLS(np.log(z), X[mask]).fit()
    return {"m": np.asarray(fit.predict(X)),
            "sigma2": float(fit.mse_resid), "r2": float(fit.rsquared)}


def fit_ml_severity(df):
    """sigma² est estimé hors échantillon : le résidu in-sample est biaisé."""
    mask, z = claims_only(df)
    X, y = df.loc[mask, FEATURES], np.log(z)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.05, max_iter=200,
        max_leaf_nodes=15, min_samples_leaf=100, early_stopping=True,
        random_state=SEED).fit(X_tr, y_tr)
    resid = y_te - model.predict(X_te)
    return {"m": model.predict(df[FEATURES]),
            "sigma2": float(resid.var(ddof=1)),
            "r2": float(1 - (resid ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum())}
