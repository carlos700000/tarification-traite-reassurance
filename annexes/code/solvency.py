"""Étape 3 - Effet du traité sur le SCR et le ratio de solvabilité.

Fonds propres = primes - charge attendue. Après achat du traité, la cédante
paie la prime de réassurance mais ne supporte plus que la charge nette :
fonds propres = primes - E[S nette] - prime de réassurance.
"""
import numpy as np

from config import SCR_LEVEL


def scr(losses, level=SCR_LEVEL):
    """SCR = VaR 99,5 % - espérance."""
    return float(np.quantile(losses, level) - np.mean(losses))


def solvency_summary(gross, ceded, premium_income, reinsurance_premium):
    net = gross - ceded
    scr_gross, scr_net = scr(gross), scr(net)
    e_gross, e_net = float(gross.mean()), float(net.mean())
    return {
        "E_gross": e_gross, "E_net": e_net,
        "SCR_gross": scr_gross, "SCR_net": scr_net,
        "SCR_reduction": 1 - scr_net / scr_gross,
        "SR_before": (premium_income - e_gross) / scr_gross,
        "SR_after": (premium_income - e_net - reinsurance_premium) / scr_net,
        "break_even": break_even(e_gross, e_net, scr_gross, scr_net,
                                 reinsurance_premium)}


def break_even(e_gross, e_net, scr_gross, scr_net, reinsurance_premium):
    """Niveau de primes au-delà duquel le traité améliore le ratio."""
    if scr_gross <= scr_net:
        return float("inf")
    return ((e_net + reinsurance_premium) * scr_gross
            - e_gross * scr_net) / (scr_gross - scr_net)
