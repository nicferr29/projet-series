# -*- coding: utf-8 -*-
"""
ETAPE 3 : MODELISER
-------------------
Méthodologie du cours (p. 109), étape 3 : « RNN, LSTM, TCN, puis Chronos-3
ou TimesFM en zero-shot ».

Modèles : le RNN (p. 70-71), le LSTM (p. 83), le CNN et le TCN (p. 97),
puis Chronos-3 en zero-shot (p. 106), comparés aux références de l'étape 2
sur les mêmes jours de validation.

Comme dans le cours :
- chaque échantillon = une fenêtre de SEQ_LENGTH jours (X) et le nombre de
  vélos du jour suivant (y) ;
- deux couches SimpleRNN, Dropout, EarlyStopping ;
- validation_split=0.2 : les 20 % les plus récents du train servent à
  arrêter l'entraînement. La période de validation de l'étape 1 reste
  intacte pour comparer les modèles.

Comme le random forest, le RNN reçoit le calendrier et la météo du jour à
prévoir : à chaque jour de la fenêtre, on lui donne le nombre de vélos du
jour et le calendrier et la météo du LENDEMAIN. Le dernier pas de la
fenêtre porte donc les conditions du jour à prévoir.

Installation :
    pip install keras keras-tcn chronos-forecasting openpyxl
Keras utilise TensorFlow s'il est installé, sinon PyTorch (torch).
"""

import importlib.util
import os

if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("tensorflow") is None:
    os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping
from keras.layers import (LSTM, Conv1D, Dense, Dropout, Flatten, Input,
                          MaxPooling1D, SimpleRNN)
from keras.models import Sequential

from etape1_preparation import VARIABLES_CALENDRIER, VARIABLES_METEO, preparer_donnees
from etape2_reference import (PERIODE_EVALUATION, ajouter_lags, enregistrer_erreurs, evaluer,
                              prevision_meme_jour_semaine_precedente,
                              prevision_random_forest)

SEQ_LENGTH = 14          # deux semaines : le cycle hebdomadaire est couvert
FORECAST_HORIZON = 1     # prévision à 1 jour
GRAINE = 42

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


def main():
    donnees, stats_passages = preparer_donnees()

    # Les références de l'étape 2.
    naif = "naïf : même jour semaine précédente"
    donnees[naif] = prevision_meme_jour_semaine_precedente(donnees)
    donnees = ajouter_lags(donnees)
    donnees["random forest"] = prevision_random_forest(donnees)

    print("\n--- RNN (cours p. 70-71) ---")
    donnees["RNN"] = prevision_reseau(donnees, stats_passages, modele_rnn)

    print("\n--- LSTM (cours p. 83) ---")
    donnees["LSTM"] = prevision_reseau(donnees, stats_passages, modele_lstm)

    print("\n--- CNN (cours p. 97) ---")
    donnees["CNN"] = prevision_reseau(donnees, stats_passages, modele_cnn)

    print("\n--- TCN dilaté (cours p. 97) ---")
    donnees["TCN"] = prevision_reseau(donnees, stats_passages, modele_tcn)

    print("\n--- Chronos-3 zero-shot (cours p. 106) ---")
    donnees["Chronos-3"] = prevision_chronos(donnees)

    print("\n--- ERREURS SUR LA PERIODE DE VALIDATION (mêmes jours pour tous) ---")
    erreurs = evaluer(donnees, [naif, "random forest", "RNN", "LSTM", "CNN", "TCN",
                                "Chronos-3"])
    print(erreurs.to_string(index=False))
    enregistrer_erreurs(erreurs, "erreurs_validation.csv")


if __name__ == "__main__":
    main()
