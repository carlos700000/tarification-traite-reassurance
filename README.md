<div align="center">

# Tarification d'un traité de réassurance non-vie

**GLM contre Machine Learning, de la prime d'assurance automobile au traité en excédent de sinistre (XoL)**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-GLM%20%7C%20NB2-4B6A9B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGBM-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient%20Boosting-FFCC00)
![Domaine](https://img.shields.io/badge/Domaine-R%C3%A9assurance-B23A2E)

*Travail d'étude et de recherche (TER) — Master Actuariat, ISFA · 2025-2026*
Alexandre Julien · Charles Millardet · Julie Revel-Mouroz
Encadrante : Anne Eyraud

[**Résultats**](#résultats) · [**Code et tests**](annexes/) · [**Données**](data/README.md)

</div>

> **In short.** Pricing a motor excess-of-loss reinsurance treaty with GLMs and machine learning: insurance premium models, frequency-severity modelling, Monte Carlo simulation and Solvency II capital impact.

---

## Sommaire

- [En bref](#en-bref)
- [Problématique](#problématique)
- [Données](#données)
- [Démarche](#démarche)
- [Résultats](#résultats)
- [Limites et perspectives](#limites-et-perspectives)
- [Structure du dépôt](#structure-du-dépôt)
- [Annexes : exécuter le code](#annexes--exécuter-le-code)
- [Équipe](#équipe)
- [Bibliographie](#bibliographie)

---

## En bref

Le Machine Learning prédit souvent mieux que les GLM en tarification d'assurance. Que devient cet avantage en réassurance, où le prix dépend de la queue de distribution et non de la moyenne ?

| | GLM | Machine Learning |
|---|---:|---:|
| Primes d'assurance prédites à ±25 % | 61,7 % | **69,0 %** |
| Coût moyen d'un sinistre | 409 € | 401 € |
| Prime pure du traité de réassurance | 1,99 M€ | 1,83 M€ |

- **En assurance**, CatBoost est plus précis contrat par contrat, mais les deux modèles donnent presque le même total de primes.
- **En réassurance**, 2 % d'écart sur le coût moyen deviennent 9 % sur la prime du traité : le prix est très sensible à la modélisation des coûts élevés.
- **En capital**, le traité réduit le SCR d'environ 25 à 30 %.

---

## Problématique

Un traité **XoL par sinistre** protège l'assureur contre les sinistres coûteux. Avec une priorité $M$ et une portée $L$, le réassureur paie :

$$R(Z) = \min\big((Z - M)^+,\ L\big)$$

L'étude retient **M = 2 000 €** et **L = 7 000 €** : le réassureur prend en charge la part du coût comprise entre 2 000 € et 9 000 €.

Tarifer ce traité demande la distribution complète des coûts. Un modèle qui ne prédit qu'une moyenne, même précise, ne suffit pas.

---

## Données

Portefeuille automobile de **105 555 polices-années** sur trois ans.

| Indicateur | Valeur |
|---|---:|
| Polices-années sans sinistre | 81,4 % |
| Fréquence moyenne | 0,39 sinistre par an |
| Coût annuel moyen par police | 153,56 € |
| Charge totale | 16,21 M€ |
| Prime commerciale moyenne | 315,89 € |

Les données ne sont pas incluses : voir [`data/README.md`](data/README.md).

---

## Démarche

```mermaid
flowchart TD
    D["Portefeuille automobile<br/>105 555 polices-années"] --> A["Étape 1 - Tarification assurance<br/>GLM log-normal et CatBoost"]
    D --> F["Étape 2 - Fréquence<br/>NB2 et HistGBM"]
    D --> S["Étape 2 - Sévérité<br/>Lognormale OLS et HistGBM"]
    F --> MC["Monte-Carlo<br/>10 000 années simulées"]
    S --> MC
    MC --> P["Prime pure du traité XoL"]
    P --> R["Étape 3 - Capital requis<br/>(SCR)"]
```

1. **Tarification assurance** : prédire la prime commerciale de chaque contrat, par un GLM log-normal corrigé par l'estimateur de Duan et par CatBoost.
2. **Tarification réassurance** : modéliser séparément le nombre et le coût des sinistres, puis simuler 10 000 années de portefeuille.
3. **Solvabilité** : mesurer l'effet du traité sur le capital requis par Solvabilité II (SCR).

---

## Résultats

### 1. Assurance : CatBoost plus précis, totaux équivalents

| Échantillon de test (21 111 contrats) | GLM log-normal | CatBoost |
|---|---:|---:|
| Prédictions à ±25 % | 61,7 % | **69,0 %** |
| Prédictions à ±50 % | 90,1 % | **92,0 %** |
| Erreurs ≥ 300 % | 0,35 % | **0,30 %** |
| Total des primes prédites, portefeuille entier (observé : 33,34 M€) | 33,61 M€ | 33,34 M€ |

Le GLM (R² = 0,475) reste directement interprétable, un atout pour justifier un tarif.

<details>
<summary>Répartition détaillée des erreurs relatives</summary>

| Écart entre prime prédite et prime réelle | GLM | CatBoost |
|---|---:|---:|
| Moins de −50 % | 2,40 % | 1,08 % |
| −50 % à −25 % | 11,39 % | 9,04 % |
| −25 % à 0 % | 27,34 % | 31,55 % |
| 0 % à 25 % | 34,38 % | 37,44 % |
| 25 % à 50 % | 17,00 % | 14,00 % |
| 50 % à 100 % | 5,42 % | 5,11 % |
| 100 % à 300 % | 1,73 % | 1,48 % |
| 300 % et plus | 0,35 % | 0,30 % |

</details>

### 2. Fréquence et sévérité : le choix des lois

<table>
<tr>
<td width="50%"><img src="figures/frequence_zeros.png" alt="Probabilité de zéro sinistre observée et prédite par chaque loi"></td>
<td width="50%"><img src="figures/severite_qqplot.png" alt="QQ-plot du logarithme des coûts contre la loi normale"></td>
</tr>
<tr>
<td><b>Fréquence.</b> La loi de Poisson sous-estime la part de polices sans sinistre (67 % contre 81 % observés). La binomiale négative NB2 s'en approche nettement plus (77 %) et reste simple à simuler.</td>
<td><b>Sévérité.</b> Le logarithme des coûts est proche d'une loi normale, d'où le choix de la lognormale. Des écarts subsistent aux extrêmes.</td>
</tr>
</table>

Autres graphiques : [corrélations](figures/correlations.png) · [fréquences en échelle log](figures/frequence_echelle_log.png) · [surdispersion](figures/frequence_surdispersion.png) · [AIC des lois de fréquence](figures/frequence_aic.png) · [distribution du log des coûts](figures/severite_log.png) · [fonction de survie](figures/severite_survie.png)

### 3. Réassurance : un petit écart de sévérité, amplifié par le traité

<p align="center"><img src="figures/charge_cedee.png" alt="Distribution simulée de la charge annuelle cédée : prime pure de 1,99 M€ pour le GLM et 1,83 M€ pour le ML" width="720"></p>

| Tranche M = 2 000 €, L = 7 000 € | GLM | ML | Écart GLM / ML |
|---|---:|---:|---:|
| Sinistres attendus par an | 41 662 | 41 515 | +0,4 % |
| Variance de log Z | 1,665 | 1,623 | +2,6 % |
| Coût moyen d'un sinistre | 409 € | 401 € | +2,1 % |
| Probabilité de dépasser la priorité | 3,0 % | 2,9 % | +5,6 % |
| **Prime pure du traité** | **1,99 M€** | **1,83 M€** | **+8,7 %** |
| VaR 99 % de la charge cédée | 2,33 M€ | 2,14 M€ | +8,8 % |
| Taux de cession | 11,7 % | 11,0 % | |

Prime pure selon la tranche :

| Priorité M | Portée L | GLM | ML |
|---:|---:|---:|---:|
| 2 000 € | 4 000 € | 1,74 M€ | 1,61 M€ |
| **2 000 €** | **7 000 €** | **1,99 M€** | **1,83 M€** |
| 2 000 € | 10 000 € | 2,09 M€ | 1,92 M€ |
| 3 000 € | 7 000 € | 1,16 M€ | 1,05 M€ |
| 5 000 € | 10 000 € | 0,56 M€ | 0,50 M€ |
| 10 000 € | 15 000 € | 0,17 M€ | 0,14 M€ |

### 4. Solvabilité : moins de capital requis

| | GLM | ML |
|---|---:|---:|
| SCR avant traité | 0,86 M€ | 0,79 M€ |
| SCR après traité | 0,61 M€ | 0,59 M€ |
| Réduction | 30 % | 26 % |

Le SCR est ici la VaR à 99,5 % de la charge annuelle, diminuée de son espérance.

> **Origine des chiffres.** Les parties 1 et 2 reprennent les résultats du TER. Les parties 3 et 4 ont été **recalculées après le TER**, à partir des paramètres estimés et d'un portefeuille homogène, avec [`pricing_example.py`](annexes/code/pricing_example.py). Elles remplacent les valeurs du rapport initial, dont la partie réassurance est en cours de révision.

---

## Limites et perspectives

- **Coût moyen et non coût individuel.** La base donne le coût total et le nombre de sinistres par police. Appliquer le traité à une moyenne lisse les sinistres extrêmes et sous-estime la prime.
- **Queue de distribution.** Les coûts les plus élevés dépassent ce que prévoit la lognormale. Une loi à queue plus épaisse au-delà d'un seuil (Pareto généralisée) est la prochaine étape.
- **Portefeuille homogène** pour les parties 3 et 4 : la charge totale simulée (environ 17 M€) dépasse légèrement la charge observée (16,2 M€).
- **Ratio sinistres sur primes de 49 %**, bas pour l'assurance automobile : le portefeuille n'est pas forcément représentatif du marché.
- **Suites possibles** : données sinistre par sinistre, inflation des coûts, bonus-malus, optimisation de la tranche (M, L).

---

## Structure du dépôt

```
.
├── README.md
├── figures/                     Graphiques
├── annexes/
│   ├── README.md                Guide du code
│   ├── code/                    Scripts Python
│   └── tests/                   Tests automatiques
├── data/README.md               Source et format des données
└── requirements.txt
```

---

## Annexes : exécuter le code

> Le code réimplémente la méthode du TER. La chaîne complète a été testée sur un portefeuille fictif ; son exécution sur les données réelles reste à faire.

```bash
git clone https://github.com/carlos700000/tarification-traite-reassurance.git
cd tarification-traite-reassurance
pip install -r requirements.txt

# Résultats des parties 3 et 4, sans données (quelques minutes)
python annexes/code/pricing_example.py

# Chaîne complète : démonstration sur un portefeuille fictif, sans téléchargement
python annexes/code/main.py --synthetic --n-sim 2000 --iterations 2000

# Chaîne complète sur les données réelles (voir data/README.md)
python annexes/code/main.py

# Tests
pytest annexes/tests
```

---

## Équipe

| Membre | Contribution principale |
|---|---|
| Charles Millardet | Préparation des données, tarification par GLM |
| Alexandre Julien | Préparation des données, tarification par CatBoost |
| Julie Revel-Mouroz | Réassurance, simulation Monte-Carlo, solvabilité |

---

## Bibliographie

1. **Walhin, J.-F.** (2007). *La réassurance*. Larcier.
2. **Denuit, M. & Charpentier, A.** (2004). *Mathématiques de l'assurance non-vie*, tomes I et II. Economica.
3. **Cameron, A. C. & Trivedi, P. K.** (1990). Regression-based tests for overdispersion in the Poisson model. *Journal of Econometrics*, 46(3), 347-364.
4. **Biber, L.** (2020). *Modélisation de la distribution de la sévérité en réassurance*. Mémoire d'actuariat, ISFA.
5. **Franquet, S.** (2018). *Modélisation de la fréquence des sinistres graves en assurance automobile*. Mémoire d'actuariat, ISFA.
