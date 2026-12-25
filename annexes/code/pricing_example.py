"""Tarification du traité à partir des seuls paramètres estimés (sans données).

    python annexes/code/pricing_example.py

Le portefeuille est supposé homogène : même fréquence et même log-moyenne pour
toutes les polices. Les deux modèles partagent la log-moyenne ; l'écart de prime
vient donc de la variance de sévérité et, très peu, de la fréquence.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import LIMIT, OUTPUT_DIR, PRIORITY
from reinsurance import exact_pure_premium, risk_measures, simulate
from scipy.stats import norm
from solvency import scr

N_POLICIES = 105_555
ALPHA = 3.160544                 # surdispersion NB2
LOG_MEAN = 5.182                 # moyenne de log Z
MODELS = {"GLM": {"claims": 41_662, "sigma2": 1.665},
          "ML": {"claims": 41_515, "sigma2": 1.623}}
LAYERS = [(PRIORITY, LIMIT), (2_000, 4_000), (2_000, 10_000), (3_000, 7_000),
          (5_000, 10_000), (10_000, 15_000)]
COLORS = {"GLM": "#B23A2E", "ML": "#6E6E6E"}


def price(claims, sigma2):
    mu = np.full(N_POLICIES, claims / N_POLICIES)
    m = np.full(N_POLICIES, LOG_MEAN)
    gross, ceded = simulate(mu, ALPHA, m, sigma2)
    ceded = ceded[:, 0]
    exact = exact_pure_premium(mu, m, sigma2)
    mean_cost = np.exp(LOG_MEAN + sigma2 / 2)
    summary = {
        "sinistres attendus": claims,
        "coût moyen": mean_cost,
        "P(Z > M)": norm.sf((np.log(PRIORITY) - LOG_MEAN) / np.sqrt(sigma2)),
        "prime pure exacte": exact,
        "taux de cession": exact / (claims * mean_cost),
        **{f"cédé {k}": v for k, v in risk_measures(ceded).items()},
        "SCR brut": scr(gross), "SCR net": scr(gross - ceded),
        "réduction SCR": 1 - scr(gross - ceded) / scr(gross)}
    layers = [exact_pure_premium(mu, m, sigma2, *layer) for layer in LAYERS]
    return summary, layers, ceded


def plot(ceded, path):
    # Shows: Charge annuelle cédée : histogrammes, M€ en abscisse, GLM et ML.
    # Methods:
    # 1. 10 000 années simulées sur 105 555 polices (NB2 et coût lognormal).
    # 2. Traité appliqué au coût moyen de chaque police sinistrée.
    # 3. Traits verticaux : prime pure exacte, sans simulation.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(min(x.min() for x, _ in ceded.values()) / 1e6,
                       max(x.max() for x, _ in ceded.values()) / 1e6, 70)
    for name, (x, exact) in ceded.items():
        ax.hist(x / 1e6, bins=bins, density=True, histtype="stepfilled",
                alpha=0.25, color=COLORS[name])
        ax.hist(x / 1e6, bins=bins, density=True, histtype="step", lw=1.6,
                color=COLORS[name])
        ax.axvline(exact / 1e6, color=COLORS[name], ls="--", lw=1.2)
        side = 1 if name == "GLM" else -1
        ax.annotate(f"{name}\nprime pure {exact / 1e6:.2f} M€".replace(".", ","),
                    (exact / 1e6, 1), xycoords=("data", "axes fraction"),
                    xytext=(6 * side, -2), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="top",
                    color=COLORS[name], fontsize=10)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.set(xlabel="Charge annuelle cédée au réassureur (M€)", ylabel="Densité")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    summary, layers, ceded = {}, {}, {}
    for name, params in MODELS.items():
        summary[name], layers[name], x = price(**params)
        ceded[name] = (x, summary[name]["prime pure exacte"])
    summary = pd.DataFrame(summary)
    layers = pd.DataFrame(layers, index=pd.MultiIndex.from_tuples(
        LAYERS, names=["M", "L"]))
    print(summary.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(layers.to_string(float_format=lambda v: f"{v:,.0f}"))
    OUTPUT_DIR.mkdir(exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "exemple_resultats.csv")
    layers.to_csv(OUTPUT_DIR / "exemple_tranches.csv")
    plot(ceded, OUTPUT_DIR / "charge_cedee.png")


if __name__ == "__main__":
    main()
