# Prévoir les vélos à Rennes

Prévision à un jour du nombre de vélos à deux compteurs de Rennes (Place de Bretagne et Rue d'Isly), de novembre 2022 à juillet 2026, avec la météo et le calendrier. Le projet suit la méthodologie du cours en 5 étapes (p. 109).

## Organisation du dossier

```
projet-series/
├── data/            données brutes et préparées
│   ├── donnees_combinees_journalier.xlsx
│   ├── donnees_combinees_horaire.xlsx
│   └── donnees_preparees.xlsx      (créé par l'étape 1)
├── scripts/         code, une étape par script
│   ├── etape1_preparation.py       préparer, découper, normaliser
│   ├── etape2_reference.py         naïf et random forest
│   ├── etape3_modeles.py           RNN, LSTM, CNN, TCN, Chronos-3
│   ├── etape3_pluie_journee.py     test : pluie de 7 h à 19 h
│   ├── etape4_evaluation.py        évaluation sur le test
│   ├── etape5_analyses.py          saisonnalité, calendrier, heures, pluie
│   └── graphiques_presentation.py  graphiques d'erreurs pour les diapos
├── figures/         graphiques créés par les scripts
├── presentation/    plan de la soutenance et graphiques des diapos
│   └── illustrations/  visuels décoratifs (pas des données exactes)
└── rapports/        rapport complet et résumé (HTML)
```

## Lancer le projet

Depuis le dossier `projet-series` :

```bash
pip install pandas numpy matplotlib openpyxl scikit-learn keras keras-tcn chronos-forecasting
python scripts/etape1_preparation.py
python scripts/etape2_reference.py
python scripts/etape3_modeles.py
python scripts/etape4_evaluation.py
python scripts/etape5_analyses.py
```

## Résultat principal

Le RNN prévoit le lendemain avec 12 % d'erreur à Place de Bretagne et 8 % à Rue d'Isly sur l'année de test (juillet 2025 à juillet 2026), soit 43 % d'erreur en moins que la prévision naïve.
