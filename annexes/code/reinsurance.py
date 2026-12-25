"""Étape 2c - Traité XoL : simulation Monte-Carlo et formule fermée."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from config import LIMIT, N_SIM, PRIORITY, SEED


def recovery(z, priority=PRIORITY, limit=LIMIT):
    """R(Z) = min((Z - M)+, L)."""
    return np.minimum(np.maximum(z - priority, 0.0), limit)


def simulate(mu, alpha, m, sigma2, layers=((PRIORITY, LIMIT),),
             n_sim=N_SIM, seed=SEED):
    """Simule `n_sim` années de portefeuille.

    N_i ~ NB2(mu_i, alpha) par mélange Poisson-Gamma ; pour chaque police
    sinistrée, un coût moyen Z_i ~ LogNormal(m_i, sigma2). La charge cédée est
    la somme des N_i * R(Z_i). Toutes les tranches partagent les mêmes tirages,
    ce qui rend leurs primes directement comparables.
    """
    rng = np.random.default_rng(seed)
    mu, m, sigma = np.asarray(mu), np.asarray(m), np.sqrt(sigma2)
    gross = np.empty(n_sim)
    ceded = np.empty((n_sim, len(layers)))
    for s in range(n_sim):
        n = rng.poisson(rng.gamma(1 / alpha, alpha * mu))
        idx = np.flatnonzero(n)
        counts = n[idx]
        z = np.exp(m[idx] + sigma * rng.standard_normal(len(idx)))
        gross[s] = counts @ z
        for j, (priority, limit) in enumerate(layers):
            ceded[s, j] = counts @ recovery(z, priority, limit)
    return gross, ceded


def lognormal_layer_mean(m, sigma2, priority=PRIORITY, limit=LIMIT):
    """E[min((Z - M)+, L)] exact pour Z ~ LogNormal(m, sigma2)."""
    s = np.sqrt(sigma2)

    def stop_loss(d):
        return (np.exp(m + sigma2 / 2) * norm.cdf((m + sigma2 - np.log(d)) / s)
                - d * norm.sf((np.log(d) - m) / s))
    return stop_loss(priority) - stop_loss(priority + limit)


def exact_pure_premium(mu, m, sigma2, priority=PRIORITY, limit=LIMIT):
    """Prime pure sans simulation : somme des mu_i * E[R(Z_i)].

    Sert de contrôle de la simulation Monte-Carlo.
    """
    return float(np.sum(mu * lognormal_layer_mean(m, sigma2, priority, limit)))


def risk_measures(x):
    var95, var99 = np.quantile(x, [0.95, 0.99])
    return pd.Series({"mean": x.mean(), "std": x.std(ddof=1),
                      "VaR95": var95, "VaR99": var99,
                      "TVaR99": x[x >= var99].mean()})
