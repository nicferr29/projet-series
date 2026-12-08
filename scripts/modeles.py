# -*- coding: utf-8 -*-
"""
ETAPES 2 ET 3 : REFERENCES ET MODELES
-------------------------------------
Méthodologie du cours (p. 109) : poser une référence (étape 2), puis
modéliser (étape 3). Tous les modèles prévoient le nombre de vélos du
lendemain, compteur par compteur, et sont comparés sur la validation.

- Références : naïf « même jour la semaine précédente » et random forest sur
  des lags, avec le calendrier et la météo du jour à prévoir.
- Réseaux (Keras) : RNN (p. 70-71), LSTM (p. 83), CNN et TCN (p. 97). Chaque
  échantillon = une fenêtre de 14 jours (vélos + calendrier et météo du
  LENDEMAIN) et le nombre de vélos du jour suivant. EarlyStopping sur les
  20 % les plus récents du train ; la validation reste intacte.
- Chronos-3 en zero-shot (p. 106) : déjà entraîné, il ne voit que les vélos.

Lancement :
    python scripts/modeles.py          comparaison des 7 modèles sur la
                                       validation -> resultats/erreurs_validation.csv
    python scripts/modeles.py pluie    test : pluie 0 h-24 h ou 7 h-19 h ?

Installation :
    pip install keras tensorflow keras-tcn chronos-forecasting
Keras utilise TensorFlow s'il est installé, sinon PyTorch (torch).
"""

import importlib.util
import os
import sys

if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("tensorflow") is None:
    os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping
from keras.layers import (LSTM, Conv1D, Dense, Dropout, Flatten, Input,
                          MaxPooling1D, SimpleRNN)
from keras.models import Sequential
from sklearn.ensemble import RandomForestRegressor

from preparation import (DOSSIER_RESULTATS, VARIABLES_CALENDRIER, VARIABLES_METEO,
                         preparer_donnees)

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


SEQ_LENGTH = 14          # deux semaines : le cycle hebdomadaire est couvert


FORECAST_HORIZON = 1     # prévision à 1 jour


# Variables du lendemain ajoutées à chaque pas de temps (météo normalisée).
VARIABLES_EXOGENES = VARIABLES_CALENDRIER + [f"{v}_norm" for v in VARIABLES_METEO]


def build_data_seq(data, cible, seq_length, forecast_horizon=1):
    """Fenêtres glissantes, comme la fonction du cours (p. 70). Ajout : une
    fenêtre qui contient un jour sans comptage est ignorée."""
    X, y, jours_prevus = [], [], []
    for t in range(len(data) - seq_length - forecast_horizon + 1):
        fenetre = data[t:t + seq_length]
        futur = cible[t + seq_length:t + seq_length + forecast_horizon]
        if np.isnan(fenetre).any() or np.isnan(futur).any():
            continue
        X.append(fenetre)
        y.append(futur)
        jours_prevus.append(t + seq_length)
    return X, y, jours_prevus


def construire_fenetres(donnees):
    """Fenêtres compteur par compteur. Renvoie X, y et, pour chaque fenêtre,
    l'index de la ligne de `donnees` qu'elle prévoit."""
    X, y, lignes = [], [], []
    for _, g in donnees.groupby("compteur_id"):
        data = np.column_stack([
            g["passages_norm"].to_numpy(),
            g[VARIABLES_EXOGENES].shift(-1).to_numpy(),   # conditions du lendemain
        ]).astype("float32")
        cible = g["passages_norm"].to_numpy().astype("float32")
        X_c, y_c, jours = build_data_seq(data, cible, SEQ_LENGTH, FORECAST_HORIZON)
        X += X_c
        y += y_c
        lignes += [g.index[j] for j in jours]
    X, y, lignes = np.array(X), np.array(y), np.array(lignes)

    # Tri par date : validation_split prend ainsi les jours les plus récents.
    ordre = np.argsort(donnees.loc[lignes, "date"].to_numpy(), kind="stable")
    return X[ordre], y[ordre], lignes[ordre]


def modele_rnn(n_variables):
    """Le RNN de la page 71."""
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        SimpleRNN(64, activation="relu", return_sequences=True),
        SimpleRNN(32, activation="relu"),
        Dropout(0.2),
        Dense(FORECAST_HORIZON),
    ])


def modele_lstm(n_variables):
    """La version LSTM de la page 83 : seul le modèle change. Chaque couche a
    une mémoire longue (cell state) et des portes qui choisissent quoi
    oublier, quoi ajouter et quoi transmettre."""
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(FORECAST_HORIZON),
    ])


def modele_cnn(n_variables):
    """Le CNN 1D de la page 97 : 64 filtres de 3 jours glissent le long de la
    fenêtre et repèrent des motifs locaux (hausse, creux du week-end...)."""
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        Conv1D(filters=64, kernel_size=3, activation="relu"),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation="relu"),
        Dropout(0.2),
        Dense(FORECAST_HORIZON),
    ])


def modele_tcn(n_variables):
    """Le TCN dilaté de la page 97 (bibliothèque keras-tcn, le tcn.py du
    cours), avec les mêmes réglages. Convolutions causales (chaque sortie
    ne regarde que le passé) et dilatations 1, 2, 4, ..., 32 par défaut :
    champ réceptif de 127 jours, plus que nos 14 jours de fenêtre. Comme le
    note le cours, la dilatation sert donc peu avec une fenêtre courte."""
    import tcn   # pip install keras-tcn (demande TensorFlow)
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        tcn.TCN(kernel_size=2,
                use_skip_connections=False,
                use_batch_norm=False,
                use_layer_norm=False),   # use_weight_norm : absent de la version pip, désactivé dans le cours
        Dense(FORECAST_HORIZON, activation="linear"),
    ])


def prevision_reseau(donnees, stats_passages, construire_modele, graine=GRAINE):
    """Entraîne le réseau sur les fenêtres du train et prévoit toutes les
    fenêtres. Renvoie une colonne alignée sur `donnees` (NaN si pas de
    fenêtre complète pour ce jour)."""
    X, y, lignes = construire_fenetres(donnees)
    train = (donnees.loc[lignes, "periode"] == "train").to_numpy()

    keras.utils.set_random_seed(graine)
    modele = construire_modele(X.shape[2])
    modele.compile(optimizer="adam", loss="mse")
    early_stopping = EarlyStopping(monitor="val_loss", patience=10,
                                   restore_best_weights=True)
    history = modele.fit(X[train], y[train], epochs=500, batch_size=32,
                         validation_split=0.2, callbacks=[early_stopping], verbose=0)
    print(f"X_train {X[train].shape} (échantillons, jours, variables) ; "
          f"arrêt après {len(history.history['loss'])} epochs")

    # Retour à l'échelle des vélos : passages = passages_norm * std + mean.
    yhat_norm = np.asarray(modele.predict(X, verbose=0))[:, 0]
    compteurs = donnees.loc[lignes, "compteur_id"]
    yhat = yhat_norm * compteurs.map(stats_passages["std"]).to_numpy() \
        + compteurs.map(stats_passages["mean"]).to_numpy()

    prevision = np.full(len(donnees), np.nan)
    prevision[donnees.index.get_indexer(lignes)] = np.maximum(0, yhat)
    return prevision


def prevision_chronos(donnees, periode_prevue=PERIODE_EVALUATION):
    """Chronos-3 en zero-shot (cours p. 106) : un modèle déjà entraîné par
    Amazon sur des milliers de séries. Pas d'entraînement ici : on lui donne
    l'historique des vélos d'un compteur jusqu'à la veille, il prévoit le
    lendemain. Il ne voit ni la météo ni le calendrier.

    Pour chaque jour de la période d'évaluation, on construit une série
    « historique jusqu'à la veille » (les jours sans comptage restent NaN,
    Chronos sait faire avec). cross_learning=False : chaque série est
    prévue seule, sinon les séries d'un même lot (qui contiennent des jours
    plus récents) se transmettraient le futur."""
    import torch
    from chronos import Chronos3Pipeline   # pip install chronos-forecasting
    # Chronos tourne sous PyTorch. Après TensorFlow, PyTorch en plusieurs
    # threads plante (segmentation fault) sur Mac : un seul thread suffit.
    torch.set_num_threads(1)
    pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

    a_prevoir = donnees[(donnees["periode"] == periode_prevue) & donnees["passages"].notna()]
    historiques = []
    for i, ligne in a_prevoir.iterrows():
        passe = donnees[(donnees["compteur_id"] == ligne["compteur_id"])
                        & (donnees["date"] < ligne["date"])]
        historiques.append(pd.DataFrame({"id": str(i), "date": passe["date"],
                                         "passages": passe["passages"]}))
    resultat = pipeline.predict_df(pd.concat(historiques), prediction_length=1,
                                   quantile_levels=[0.1, 0.5, 0.9],
                                   id_column="id", timestamp_column="date",
                                   target="passages", cross_learning=False)
    print(f"{len(a_prevoir)} jours prévus, chacun avec son propre historique")

    # « predictions » = la médiane des scénarios de Chronos.
    prevision = pd.Series(np.nan, index=donnees.index)
    prevision.loc[resultat["id"].astype(int).to_numpy()] = np.maximum(0, resultat["predictions"].to_numpy())
    return prevision


# --------------- TEST : LA PLUIE AUX HEURES OU L'ON ROULE ---------------
# Au départ, la pluie donnée aux modèles était celle de minuit à minuit. Ce
# test compare, sur la validation, le random forest et le RNN (3 graines)
# avec la pluie de la journée entière (A) ou de 7 h à 19 h (B, retenue).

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


def tester_pluie():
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


def main():
    """Comparaison des 7 modèles sur la validation, mêmes jours pour tous."""
    donnees, stats_passages = preparer_donnees()
    naif = "naïf : même jour semaine précédente"
    donnees[naif] = prevision_meme_jour_semaine_precedente(donnees)
    donnees = ajouter_lags(donnees)
    donnees["random forest"] = prevision_random_forest(donnees)

    reseaux = {"RNN": modele_rnn, "LSTM": modele_lstm, "CNN": modele_cnn, "TCN": modele_tcn}
    for nom, construire in reseaux.items():
        print(f"\n--- {nom} ---")
        donnees[nom] = prevision_reseau(donnees, stats_passages, construire)
    print("\n--- Chronos-3 zero-shot ---")
    donnees["Chronos-3"] = prevision_chronos(donnees)

    print("\n--- ERREURS SUR LA PERIODE DE VALIDATION (mêmes jours pour tous) ---")
    erreurs = evaluer(donnees, [naif, "random forest", *reseaux, "Chronos-3"])
    print(erreurs.to_string(index=False))
    enregistrer_erreurs(erreurs, "erreurs_validation.csv")


if __name__ == "__main__":
    tester_pluie() if sys.argv[1:] == ["pluie"] else main()
