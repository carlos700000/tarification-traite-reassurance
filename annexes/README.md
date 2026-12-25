# Annexes informatiques

Ces scripts réimplémentent la méthode du TER. La chaîne complète (`main.py`) a été testée sur un portefeuille fictif ; son exécution sur les données réelles reste à faire.

## Contenu

| Fichier | Rôle |
|---|---|
| [`pricing_example.py`](code/pricing_example.py) | Résultats de réassurance et de solvabilité du README, à partir des paramètres estimés |
| [`main.py`](code/main.py) | Chaîne complète, de la prime d'assurance au SCR |
| [`data.py`](code/data.py) | Nettoyage, variables, portefeuille fictif |
| [`insurance_pricing.py`](code/insurance_pricing.py) | GLM log-normal et estimateur de Duan, sélection de variables, CatBoost |
| [`frequency.py`](code/frequency.py) | NB2, test de surdispersion, HistGBM Poisson |
| [`severity.py`](code/severity.py) | Choix de loi, OLS lognormal, HistGBM |
| [`reinsurance.py`](code/reinsurance.py) | Récupération XoL, Monte-Carlo, formule fermée |
| [`solvency.py`](code/solvency.py) | SCR, ratio de solvabilité, point mort |
| [`config.py`](code/config.py) | Tranche XoL, nombre de simulations, graine |

## Choix de modélisation

- La simulation est contrôlée par une **formule fermée** : pour une sévérité lognormale, la prime pure de la tranche se calcule exactement.
- Toutes les tranches sont évaluées sur les **mêmes tirages**, ce qui garantit des primes cohérentes entre elles.
- Un coût moyen est tiré **par police sinistrée**, puis multiplié par son nombre de sinistres.
- Le modèle de prime n'utilise pas les sinistres de l'année en cours, inconnus à la souscription.
- L'arrêt anticipé de CatBoost s'appuie sur une validation interne, et non sur l'échantillon de test.

## Tests

```bash
pytest annexes/tests
```

Ils vérifient l'accord entre Monte-Carlo et formule fermée, les moments de la loi NB2, la cohérence des primes entre tranches et le calcul du point mort de solvabilité.
