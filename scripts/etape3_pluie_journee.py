# -*- coding: utf-8 -*-
"""
ETAPE 3 (complément) : LA PLUIE AUX HEURES OU L'ON ROULE
---------------------------------------------------------
Au départ, les modèles recevaient precipitation_totale_mm : la pluie de
minuit à minuit. Or une averse à 3 h du matin ne décourage personne.
L'étape 5 l'a confirmé : la pluie de 7 h à 19 h fait baisser le trafic
de 8 à 27 %.

Ce script compare, sur la période de validation, le random forest et le
RNN avec :
- A : la pluie de la journée entière (l'ancienne version) ;
- B : la pluie de 7 h à 19 h (pluie_7h_19h_mm, la version retenue dans
  etape1_preparation.py après ce test).

Seule la colonne de pluie change ; tout le reste est identique.
Le RNN dépend de son tirage aléatoire de départ : on le lance avec 3
graines dans chaque version et on fait la moyenne.
"""

import pandas as pd

from etape1_preparation import preparer_donnees
from etape2_reference import ajouter_lags, mae, prevision_random_forest
from etape3_modeles import modele_rnn, prevision_reseau

GRAINES = [42, 7, 2024]
JOUR_PLUVIEUX_MM = 2             # pour regarder à part les jours de vraie pluie


def avec_pluie_journee_entiere(donnees):
    """Copie des données où la colonne de pluie des modèles contient la
    pluie de minuit à minuit. On garde le nom pluie_7h_19h_mm pour que les
    modèles des étapes 2 et 3 l'utilisent sans changement ; la version
    normalisée est recalculée avec les statistiques du train, comme à
    l'étape 1."""
    d = donnees.copy()
    d["pluie_7h_19h_mm"] = d["precipitation_totale_mm"]
    train = d[d["periode"] == "train"]["pluie_7h_19h_mm"]
    d["pluie_7h_19h_mm_norm"] = (d["pluie_7h_19h_mm"] - train.mean()) / train.std()
    return d


def erreurs(d, colonne, jours):
    """MAE par compteur, sur tous les jours évalués et sur les jours pluvieux."""
    resultat = {}
    for nom, g in d.loc[jours].groupby("compteur_nom"):
        court = "Place de Bretagne" if "Bretagne" in nom else "Rue d'Isly"
        pluvieux = g[g["pluie_jour_mm"] > JOUR_PLUVIEUX_MM]
        resultat[f"{court} : tous"] = mae(g["passages"], g[colonne])
        resultat[f"{court} : pluie > 2 mm"] = mae(pluvieux["passages"], pluvieux[colonne])
    return resultat


def main():
    donnees, stats_passages = preparer_donnees()
    donnees = ajouter_lags(donnees)
    versions = {"A : pluie 0 h-24 h": avec_pluie_journee_entiere(donnees),
                "B : pluie 7 h-19 h": donnees}

    manquants = donnees["pluie_7h_19h_mm"].isna().sum()
    print(f"Lignes sans pluie horaire : {manquants}")
    correlation = donnees["precipitation_totale_mm"].corr(
        donnees["pluie_7h_19h_mm"])   # ignore le jour manquant
    print(f"Corrélation entre les deux pluies : {correlation:.2f}")

    lignes = []
    predictions = {}
    for nom, d in versions.items():
        d = d.copy()
        d["random forest"] = prevision_random_forest(d)
        print(f"\n--- {nom} : RNN, {len(GRAINES)} graines ---")
        for graine in GRAINES:
            d[f"RNN {graine}"] = prevision_reseau(d, stats_passages, modele_rnn, graine)
        predictions[nom] = d

    # Mêmes jours pour toutes les prévisions : validation, comptage et
    # toutes les prévisions présents dans les deux versions.
    colonnes = ["random forest"] + [f"RNN {g}" for g in GRAINES]
    jours = None
    for d in predictions.values():
        ok = (d["periode"] == "validation") & d[["passages"] + colonnes].notna().all(axis=1)
        jours = ok if jours is None else jours & ok
    jours = jours[jours].index
    pluie_jour = donnees["pluie_7h_19h_mm"]

    for nom, d in predictions.items():
        d["pluie_jour_mm"] = pluie_jour
        lignes.append({"version": nom, "modèle": "random forest",
                       **erreurs(d, "random forest", jours)})
        rnn = [erreurs(d, f"RNN {g}", jours) for g in GRAINES]
        lignes.append({"version": nom, "modèle": f"RNN (moyenne de {len(GRAINES)} graines)",
                       **pd.DataFrame(rnn).mean().to_dict()})
        lignes.append({"version": nom, "modèle": "RNN : écart entre graines (max - min)",
                       **(pd.DataFrame(rnn).max() - pd.DataFrame(rnn).min()).to_dict()})

    tableau = pd.DataFrame(lignes).set_index(["modèle", "version"]).sort_index()
    n_pluie = (predictions["B : pluie 7 h-19 h"].loc[jours, "pluie_jour_mm"] > JOUR_PLUVIEUX_MM).sum()
    print(f"\n--- MAE SUR LA VALIDATION ({len(jours)} lignes jour x compteur, dont {n_pluie} "
          f"avec plus de {JOUR_PLUVIEUX_MM} mm entre 7 h et 19 h) ---")
    print(tableau.round(0).to_string())


if __name__ == "__main__":
    main()
