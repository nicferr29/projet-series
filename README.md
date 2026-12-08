# Prévoir les vélos à Rennes

Prévision à un jour du nombre de vélos à deux compteurs de Rennes (Place de Bretagne et Rue d'Isly), de novembre 2022 à juillet 2026, avec la météo et le calendrier. Le projet suit la méthodologie du cours en 5 étapes (p. 109).

## Organisation du dossier

```
projet-series/
├── data/                  données brutes et préparées (Excel)
├── scripts/
│   ├── preparation.py     étape 1 : nettoyer, découper, normaliser
│   ├── modeles.py         étapes 2-3 : naïf, random forest, RNN, LSTM, CNN, TCN, Chronos-3
│   ├── evaluation.py      étape 4 : test, graphiques d'erreurs, mise à jour du rapport
│   └── analyses.py        étape 5 : saisonnalité, calendrier, heures, pluie, tendance
├── resultats/             erreurs des modèles (MAE, RMSE, biais), écrites par les scripts
├── figures/               tous les graphiques, créés par les scripts
├── rapport_projet.html    rapport complet
└── Presentation Serie Temp v2.pptx
```

## Lancer le projet

Depuis le dossier `projet-series` :

```bash
pip install pandas numpy matplotlib openpyxl scikit-learn tensorflow keras keras-tcn chronos-forecasting
python scripts/preparation.py
python scripts/modeles.py
python scripts/evaluation.py
python scripts/analyses.py
```

`python scripts/modeles.py pluie` relance le test qui a fait retenir la pluie de 7 h à 19 h plutôt que celle de la journée entière.

Aucun chiffre n'est recopié à la main : `modeles.py` et `evaluation.py` écrivent leurs erreurs dans `resultats/`, puis `evaluation.py` trace les graphiques d'erreurs et met à jour les tableaux du rapport. Seules les phrases du rapport qui citent des chiffres sont à relire : `evaluation.py` affiche les chiffres clés à la fin.

## Résultat principal

Le RNN prévoit le lendemain avec 12 % d'erreur à Place de Bretagne et 8 % à Rue d'Isly sur l'année de test (juillet 2025 à juillet 2026), soit 43 % d'erreur en moins que la prévision naïve.
