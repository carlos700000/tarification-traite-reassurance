"""Exécute toute la chaîne : tarification -> réassurance -> solvabilité.

    python annexes/code/main.py                 # données réelles (data/)
    python annexes/code/main.py --synthetic     # portefeuille fictif
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import frequency
import insurance_pricing as pricing
import reinsurance
import severity
from config import (DATA_FILE, LIMIT, N_SIM, OUTPUT_DIR, PRIORITY, TEST_SIZE)
from data import load_portfolio, synthetic_portfolio
from solvency import solvency_summary

LAYERS = [(PRIORITY, LIMIT), (2_000, 4_000), (2_000, 10_000), (3_000, 7_000),
          (3_000, 10_000), (5_000, 10_000), (10_000, 15_000)]


def show(title, obj):
    print(f"\n--- {title} ---")
    print(obj.to_string(float_format=lambda v: f"{v:,.4g}")
          if hasattr(obj, "to_string") else obj)


def insurance_stage(df, iterations):
    train, test = pricing.out_of_time_split(df, TEST_SIZE)
    glm = pricing.LogNormalGLM().fit(train)
    table = {"Log-normale + Duan": pricing.metrics(test["Premium"],
                                                   glm.predict(test))}
    families = pricing.compare_families(train, test, glm.columns, glm.design)
    catboost = pricing.fit_catboost(train, iterations)
    table["CatBoost"] = pricing.metrics(test["Premium"], catboost(test))
    return pd.concat([pd.DataFrame(table).T, families])


def reinsurance_stage(df, n_sim):
    nb2 = frequency.fit_nb2(df)
    ml_freq = frequency.fit_ml_frequency(df)
    show("Fréquence", pd.Series({
        "alpha": nb2["alpha"], "AIC Poisson": nb2["aic_poisson"],
        "AIC NB2": nb2["aic_nb2"], "t surdispersion": nb2["overdispersion_t"],
        "dispersion résiduelle ML": ml_freq["dispersion"]}))
    show("Sévérité : AIC", severity.compare_distributions(
        severity.claims_only(df)[1]))

    # Les deux chaînes partagent alpha : seules mu, m et sigma² diffèrent
    chains = {"GLM": (nb2["mu"], severity.fit_glm_severity(df)),
              "ML": (ml_freq["mu"], severity.fit_ml_severity(df))}
    summary, sensitivity, ceded_by_chain = {}, {}, {}
    for name, (mu, sev) in chains.items():
        gross, ceded = reinsurance.simulate(
            mu, nb2["alpha"], sev["m"], sev["sigma2"], LAYERS, n_sim)
        main = ceded[:, 0]
        premium = main.mean()
        summary[name] = {
            "E[N]": mu.sum(), "sigma2": sev["sigma2"], "R2 log Z": sev["r2"],
            **reinsurance.risk_measures(main),
            "prime exacte": reinsurance.exact_pure_premium(
                mu, sev["m"], sev["sigma2"]),
            "taux de cession": premium / gross.mean(),
            **solvency_summary(gross, main, df["Premium"].sum(), premium)}
        sensitivity[name] = ceded.mean(axis=0)
        ceded_by_chain[name] = main
    index = pd.MultiIndex.from_tuples(LAYERS, names=["M", "L"])
    return (pd.DataFrame(summary), pd.DataFrame(sensitivity, index=index),
            ceded_by_chain)


def plot_ceded(ceded, path, synthetic):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, x), color in zip(ceded.items(), ["#B23A2E", "#7A7A7A"]):
        ax.hist(x / 1e6, bins=60, density=True, histtype="step", lw=1.8,
                color=color, label=f"{name} : prime pure {x.mean() / 1e6:.2f} M€")
    ax.set(xlabel="Charge annuelle cédée (M€)", ylabel="Densité")
    if synthetic:
        ax.set_title("Portefeuille fictif de démonstration", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true",
                        help="utilise un portefeuille fictif")
    parser.add_argument("--n-sim", type=int, default=N_SIM)
    parser.add_argument("--iterations", type=int, default=8_000,
                        help="nombre maximal d'arbres CatBoost")
    args = parser.parse_args()

    if args.synthetic:
        print("ATTENTION : portefeuille fictif, résultats sans valeur d'étude.")
        df = synthetic_portfolio()
    elif DATA_FILE.exists():
        df = load_portfolio(DATA_FILE)
    else:
        parser.error(f"{DATA_FILE} introuvable (voir data/README.md) ; "
                     "sinon, lancer avec --synthetic")

    OUTPUT_DIR.mkdir(exist_ok=True)
    prices = insurance_stage(df, args.iterations)
    show("Tarification assurance (test)", prices)
    summary, sensitivity, ceded = reinsurance_stage(df, args.n_sim)
    show("Réassurance et solvabilité (€)", summary)
    show("Sensibilité à la tranche (prime pure, €)", sensitivity)

    prices.to_csv(OUTPUT_DIR / "tarification.csv")
    summary.to_csv(OUTPUT_DIR / "reassurance.csv")
    sensitivity.to_csv(OUTPUT_DIR / "sensibilite.csv")
    plot_ceded(ceded, OUTPUT_DIR / "charge_cedee.png", args.synthetic)
    print(f"\nRésultats enregistrés dans {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
