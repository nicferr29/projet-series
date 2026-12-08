# -*- coding: utf-8 -*-
"""
ETAPE 2 : POSER UNE REFERENCE
-----------------------------
Méthodologie du cours (p. 109), étape 2 : « prévision naïve et modèle
simple ». Les modèles de l'étape 3 devront faire mieux que ces références.

Deux références :
1. la prévision naïve « même jour la semaine précédente » : pour prévoir un
   lundi, on prend le nombre de vélos du lundi d'avant, sur le même compteur ;
2. un random forest sur des lags (le modèle simple du cours), qui utilise
   aussi le calendrier et la météo du jour à prévoir.

Le random forest apprend sur le train. Evaluation sur la période de
validation. Le test est gardé pour l'étape 4.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from etape1_preparation import (DOSSIER_RESULTATS, VARIABLES_CALENDRIER,
                                VARIABLES_METEO, preparer_donnees)

PERIODE_EVALUATION = "validation"
GRAINE = 42

LAGS = [1, 7, 14, 28]   # nombre de vélos 1, 7, 14 et 28 jours avant
VARIABLES_RF = (
    [f"lag_{k}" for k in LAGS]
    + ["moyenne_7_jours", "moyenne_28_jours"]
    + ["compteur", "jour_semaine", "mois"]
    + VARIABLES_CALENDRIER
    + VARIABLES_METEO
)
NOMS_JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def prevision_meme_jour_semaine_precedente(donnees):
    """Nombre de vélos 7 jours plus tôt, sur le même compteur.

    La grille de l'étape 1 a une ligne par jour et par compteur, dans l'ordre
    des dates : décaler de 7 lignes revient à remonter de 7 jours. Si le
    compteur n'avait pas de comptage fiable ce jour-là, il n'y a pas de
    prévision (NaN)."""
    ecarts = donnees.groupby("compteur_id")["date"].diff().dropna()
    assert (ecarts == pd.Timedelta(days=1)).all(), "la grille doit avoir une ligne par jour"
    return donnees.groupby("compteur_id")["passages"].shift(7)


def ajouter_lags(donnees):
    """Variables « décalées » (cours p. 51), calculées compteur par compteur.
    Elles n'utilisent que le passé : le nombre de vélos du jour à prévoir
    n'y entre jamais. Un jour sans comptage reste vide (NaN) : le random
    forest de scikit-learn sait faire avec."""
    passages = donnees.groupby("compteur_id")["passages"]
    for k in LAGS:
        donnees[f"lag_{k}"] = passages.shift(k)
    # Moyennes des jours précédents (shift(1) : on s'arrête à la veille).
    donnees["moyenne_7_jours"] = passages.transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).mean())
    donnees["moyenne_28_jours"] = passages.transform(
        lambda s: s.shift(1).rolling(28, min_periods=14).mean())
    # Un seul modèle pour les deux compteurs : il doit savoir lequel il prévoit.
    donnees["compteur"] = (donnees["compteur_id"] == donnees["compteur_id"].iloc[0]).astype(int)
    return donnees


def prevision_random_forest(donnees):
    """Entraîne le random forest sur le train et prévoit toutes les dates.
    Le calendrier et la météo sont ceux du jour à prévoir (en pratique : le
    calendrier est connu, la météo vient d'une prévision météo)."""
    train = donnees[(donnees["periode"] == "train")].dropna(subset=["passages"])
    modele = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                   random_state=GRAINE, n_jobs=-1)
    modele.fit(train[VARIABLES_RF], train["passages"])
    return pd.Series(modele.predict(donnees[VARIABLES_RF]), index=donnees.index)


def mae(reel, prevision):
    """Erreur moyenne, en nombre de vélos par jour."""
    return float(np.mean(np.abs(reel - prevision)))


def rmse(reel, prevision):
    """Comme la MAE, mais les grosses erreurs pèsent plus lourd."""
    return float(np.sqrt(np.mean((reel - prevision) ** 2)))


def evaluer(donnees, colonnes, periode_evaluee=PERIODE_EVALUATION):
    """Erreurs de chaque prévision sur la période d'évaluation, compteur par
    compteur. Pour comparer équitablement, on ne garde que les jours où la
    réalité et TOUTES les prévisions existent."""
    periode = donnees[donnees["periode"] == periode_evaluee]
    comparable = periode.dropna(subset=["passages"] + colonnes)
    lignes = []
    for nom, g in comparable.groupby("compteur_nom"):
        for colonne in colonnes:
            lignes.append({
                "compteur": nom,
                "prévision": colonne,
                "jours évalués": len(g),
                "MAE": mae(g["passages"], g[colonne]),
                "RMSE": rmse(g["passages"], g[colonne]),
                "MAE en %": 100 * mae(g["passages"], g[colonne]) / g["passages"].mean(),
            })
    return pd.DataFrame(lignes).round(0)


# Noms affichés dans les fichiers de résultats, les graphiques et le rapport.
NOMS_COURTS = {"naïf : même jour semaine précédente": "Naïf", "random forest": "Random forest"}


def enregistrer_erreurs(tableau, nom_fichier):
    """Enregistre un tableau d'erreurs dans resultats/. Les graphiques de
    présentation et le rapport relisent ce fichier : plus aucun chiffre
    n'est recopié à la main."""
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    tableau = tableau.rename(columns={"prévision": "modèle"})
    tableau["modèle"] = tableau["modèle"].replace(NOMS_COURTS)
    tableau.to_csv(DOSSIER_RESULTATS / nom_fichier, sep=";", index=False, encoding="utf-8-sig")
    print(f"Erreurs enregistrées dans resultats/{nom_fichier}")


def main():
    donnees, _ = preparer_donnees()
    colonne = "naïf : même jour semaine précédente"
    donnees[colonne] = prevision_meme_jour_semaine_precedente(donnees)
    donnees = ajouter_lags(donnees)
    donnees["random forest"] = prevision_random_forest(donnees)

    # Quelques jours pour voir comment la prévision est construite.
    exemple = donnees[(donnees["periode"] == PERIODE_EVALUATION)
                      & (donnees["compteur_nom"].str.contains("Bretagne"))].head(10)
    exemple = pd.DataFrame({
        "date": exemple["date"].dt.date,
        "jour": exemple["date"].dt.dayofweek.map(dict(enumerate(NOMS_JOURS))),
        "réel": exemple["passages"],
        "prévision (7 jours avant)": exemple[colonne],
        "erreur": exemple["passages"] - exemple[colonne],
    })
    print("\n--- EXEMPLE : Place de Bretagne, début de la validation ---")
    print(exemple.to_string(index=False))

    print(f"\n--- ERREURS SUR LA PERIODE DE {PERIODE_EVALUATION.upper()} ---")
    print("MAE = erreur moyenne en vélos par jour ; MAE en % = rapportée à la moyenne.\n")
    print(evaluer(donnees, [colonne, "random forest"]).to_string(index=False))


if __name__ == "__main__":
    main()
