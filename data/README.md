# Données

Les données ne sont pas versionnées dans ce dépôt.

Le portefeuille étudié (105 555 lignes, trois ans d'observation) a le format et la taille du jeu public suivant :

> Lledó, J. & Pavía, J. M. *Dataset of an actual motor vehicle insurance portfolio*. Mendeley Data, licence CC BY 4.0. Également déposé sur openICPSR : <https://doi.org/10.3886/E193182V1>
>
> Article associé : Segura-Gisbert, J., Lledó, J. & Pavía, J. M. (2025). *European Actuarial Journal*, 15, 241-253. <https://doi.org/10.1007/s13385-024-00398-0>

## Installation

1. Télécharger `Motor vehicle insurance data.csv`.
2. Le placer dans ce dossier, sans le renommer.

Le script attend un séparateur `;` et des dates au format `jj/mm/aaaa`.

## Variables utilisées

| Variable préparée | Origine |
|---|---|
| `Age`, `Licence_years` | Dates de naissance et de permis, à la date de renouvellement |
| `Power`, `Value_vehicle`, `Weight`, `Diesel` | Caractéristiques du véhicule |
| `Risk_2` à `Risk_4` | Type de risque (référence : 1) |
| `Area`, `Distribution_channel`, `Payment`, `Second_driver` | Contrat |
| `N_claims_history` | Historique de sinistres |
| `Premium` | Cible de la tarification assurance |
| `N_claims_year`, `Cost_claims_year` | Cibles de fréquence et de sévérité |
