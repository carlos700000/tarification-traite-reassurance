"""Étape 1 - Tarification assurance : GLM log-normal (Duan) et CatBoost.

La cible est la prime commerciale `Premium`.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import SEED
from data import BINARY, CONTINUOUS, FEATURES, RISK_TYPES


def out_of_time_split(df, test_size):
    """Les contrats les plus récents forment l'échantillon de test."""
    order = df["Renewal_date"].argsort(kind="stable").to_numpy()
    cut = int(len(df) * (1 - test_size))
    return df.iloc[order[:cut]], df.iloc[order[cut:]]


class DesignMatrix:
    """Six classes par quantile, indicatrices, interaction diesel x puissance."""

    def __init__(self, n_classes=6):
        self.n_classes = n_classes

    def fit(self, df):
        q = np.linspace(0, 1, self.n_classes + 1)[1:-1]
        self.edges = {c: np.unique(df[c].quantile(q)) for c in CONTINUOUS}
        return self

    def transform(self, df):
        out = {}
        for col, edges in self.edges.items():
            cls = np.searchsorted(edges, df[col].to_numpy(), side="left")
            for k in range(1, len(edges) + 1):       # classe 0 = référence
                out[f"{col}_c{k + 1}"] = (cls == k).astype(float)
        for col in BINARY + RISK_TYPES:
            out[col] = df[col].to_numpy(float)
        power = df["Power"].to_numpy(float)
        out["Diesel_x_Power"] = out["Diesel"] * power / 100
        X = pd.DataFrame(out, index=df.index)
        return sm.add_constant(X, has_constant="add")


def backward_elimination(X, y, threshold=0.05):
    """Retire une à une les variables dont la p-value dépasse le seuil."""
    X = X.loc[:, (X.nunique() > 1) | (X.columns == "const")]
    cols = list(X.columns)
    while True:
        pvalues = sm.OLS(y, X[cols]).fit().pvalues.drop("const")
        if pvalues.empty or pvalues.max() <= threshold:
            return cols
        cols.remove(pvalues.idxmax())


def drop_high_vif(X, cols, threshold=10.0):
    """Retire les variables les plus colinéaires tant que VIF > seuil."""
    cols = list(cols)
    while len(cols) > 2:
        values = X[cols].to_numpy()
        vif = pd.Series([variance_inflation_factor(values, i)
                         for i in range(1, len(cols))], index=cols[1:])
        if vif.max() <= threshold:
            break
        cols.remove(vif.idxmax())
    return cols


class LogNormalGLM:
    """OLS sur log(prime) ; retransformation par l'estimateur de Duan."""

    def fit(self, df):
        self.design = DesignMatrix().fit(df)
        X, y = self.design.transform(df), np.log(df["Premium"])
        self.columns = drop_high_vif(X, backward_elimination(X, y))
        self.result = sm.OLS(y, X[self.columns]).fit()
        self.smearing = float(np.exp(self.result.resid).mean())
        return self

    def predict(self, df):
        X = self.design.transform(df)[self.columns]
        return np.exp(self.result.predict(X)).to_numpy() * self.smearing


def compare_families(train, test, columns, design):
    """Compare les familles de GLM à lien log sur l'échantillon de test."""
    log = sm.families.links.Log()
    families = {
        "Poisson": sm.families.Poisson(log),
        "Tweedie p=1.2": sm.families.Tweedie(log, var_power=1.2),
        "Tweedie p=1.5": sm.families.Tweedie(log, var_power=1.5),
        "Gamma": sm.families.Gamma(log),
        "Tweedie p=2.5": sm.families.Tweedie(log, var_power=2.5),
        "Gaussienne": sm.families.Gaussian(log),
        "Inverse gaussienne": sm.families.InverseGaussian(log),
    }
    X_tr, X_te = (design.transform(d)[columns] for d in (train, test))
    # Départ à partir de l'OLS sur log(prime) : stabilise l'algorithme IRLS
    start = sm.OLS(np.log(train["Premium"]), X_tr).fit().params
    rows = {}
    for name, family in families.items():
        fit = sm.GLM(train["Premium"], X_tr, family=family).fit(
            start_params=start)
        rows[name] = metrics(test["Premium"], fit.predict(X_te))
    return pd.DataFrame(rows).T


def fit_catboost(train, iterations=8_000):
    """CatBoost avec arrêt anticipé sur une validation interne au train."""
    from catboost import CatBoostRegressor
    fit_part, valid = out_of_time_split(train, 0.15)
    cats = BINARY + RISK_TYPES
    as_cat = lambda d: d[FEATURES].astype({c: int for c in cats})
    model = CatBoostRegressor(iterations=iterations, learning_rate=0.05,
                              depth=6, loss_function="RMSE", cat_features=cats,
                              random_seed=SEED, verbose=False,
                              allow_writing_files=False)
    model.fit(as_cat(fit_part), fit_part["Premium"],
              eval_set=(as_cat(valid), valid["Premium"]),
              early_stopping_rounds=200)
    return lambda d: model.predict(as_cat(d))


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    gap = (pred - y) / y
    return {
        "MAE": np.abs(y - pred).mean(),
        "RMSE": np.sqrt(((y - pred) ** 2).mean()),
        "R2": 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "within_25pct": (np.abs(gap) <= 0.25).mean(),
        "within_50pct": (np.abs(gap) <= 0.50).mean(),
        "error_ge_300pct": (gap >= 3).mean(),
    }
