"""Etapes 2 et 3 : références et modèles, comparés sur la validation.

Prévision du nombre de vélos du lendemain, pour chaque compteur :
naïf (même jour la semaine d'avant), random forest, RNN, LSTM, CNN, TCN
et Chronos-3 (pré-entraîné, sans réentraînement).

    python scripts/modeles.py          -> resultats/erreurs_validation.csv
    python scripts/modeles.py pluie    test pluie 0h-24h / 7h-19h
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

LAGS = [1, 7, 14, 28]
VARIABLES_RF = (
    [f"lag_{k}" for k in LAGS]
    + ["moyenne_7_jours", "moyenne_28_jours"]
    + ["compteur", "jour_semaine", "mois"]
    + VARIABLES_CALENDRIER
    + VARIABLES_METEO
)

SEQ_LENGTH = 14          # 2 semaines
FORECAST_HORIZON = 1
# à chaque pas de la fenêtre : les vélos du jour + calendrier/météo du lendemain
VARIABLES_EXOGENES = VARIABLES_CALENDRIER + [f"{v}_norm" for v in VARIABLES_METEO]

NOMS_COURTS = {"naïf : même jour semaine précédente": "Naïf", "random forest": "Random forest"}


# --- références ---

def prevision_meme_jour_semaine_precedente(donnees):
    # la grille a une ligne par jour, donc shift(7) = 7 jours avant
    ecarts = donnees.groupby("compteur_id")["date"].diff().dropna()
    assert (ecarts == pd.Timedelta(days=1)).all(), "la grille doit avoir une ligne par jour"
    return donnees.groupby("compteur_id")["passages"].shift(7)


def ajouter_lags(donnees):
    passages = donnees.groupby("compteur_id")["passages"]
    for k in LAGS:
        donnees[f"lag_{k}"] = passages.shift(k)
    # moyennes jusqu'à la veille
    donnees["moyenne_7_jours"] = passages.transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).mean())
    donnees["moyenne_28_jours"] = passages.transform(
        lambda s: s.shift(1).rolling(28, min_periods=14).mean())
    # un seul RF pour les 2 compteurs
    donnees["compteur"] = (donnees["compteur_id"] == donnees["compteur_id"].iloc[0]).astype(int)
    return donnees


def prevision_random_forest(donnees):
    train = donnees[(donnees["periode"] == "train")].dropna(subset=["passages"])
    modele = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                   random_state=GRAINE, n_jobs=-1)
    modele.fit(train[VARIABLES_RF], train["passages"])
    return pd.Series(modele.predict(donnees[VARIABLES_RF]), index=donnees.index)


# --- erreurs ---

def mae(reel, prevision):
    return float(np.mean(np.abs(reel - prevision)))


def rmse(reel, prevision):
    return float(np.sqrt(np.mean((reel - prevision) ** 2)))


def evaluer(donnees, colonnes, periode_evaluee=PERIODE_EVALUATION):
    # mêmes jours pour toutes les prévisions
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


def enregistrer_erreurs(tableau, nom_fichier):
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    tableau = tableau.rename(columns={"prévision": "modèle"})
    tableau["modèle"] = tableau["modèle"].replace(NOMS_COURTS)
    tableau.to_csv(DOSSIER_RESULTATS / nom_fichier, sep=";", index=False, encoding="utf-8-sig")
    print(f"Erreurs enregistrées dans resultats/{nom_fichier}")


# --- réseaux de neurones ---

def build_data_seq(data, cible, seq_length, forecast_horizon=1):
    # comme dans le cours (p. 70), en sautant les fenêtres avec un jour manquant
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
    X, y, lignes = [], [], []
    for _, g in donnees.groupby("compteur_id"):
        data = np.column_stack([
            g["passages_norm"].to_numpy(),
            g[VARIABLES_EXOGENES].shift(-1).to_numpy(),
        ]).astype("float32")
        cible = g["passages_norm"].to_numpy().astype("float32")
        X_c, y_c, jours = build_data_seq(data, cible, SEQ_LENGTH, FORECAST_HORIZON)
        X += X_c
        y += y_c
        lignes += [g.index[j] for j in jours]
    X, y, lignes = np.array(X), np.array(y), np.array(lignes)

    # tri par date pour que validation_split prenne les jours les plus récents
    ordre = np.argsort(donnees.loc[lignes, "date"].to_numpy(), kind="stable")
    return X[ordre], y[ordre], lignes[ordre]


def modele_rnn(n_variables):
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        SimpleRNN(64, activation="relu", return_sequences=True),
        SimpleRNN(32, activation="relu"),
        Dropout(0.2),
        Dense(FORECAST_HORIZON),
    ])


def modele_lstm(n_variables):
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(FORECAST_HORIZON),
    ])


def modele_cnn(n_variables):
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
    # réglages du cours ; champ réceptif de 127 jours pour une fenêtre de 14
    import tcn   # pip install keras-tcn
    return Sequential([
        Input(shape=(SEQ_LENGTH, n_variables)),
        tcn.TCN(kernel_size=2,
                use_skip_connections=False,
                use_batch_norm=False,
                use_layer_norm=False),   # use_weight_norm n'existe pas dans la version pip
        Dense(FORECAST_HORIZON, activation="linear"),
    ])


def prevision_reseau(donnees, stats_passages, construire_modele, graine=GRAINE):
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

    # retour en nombre de vélos
    yhat_norm = np.asarray(modele.predict(X, verbose=0))[:, 0]
    compteurs = donnees.loc[lignes, "compteur_id"]
    yhat = yhat_norm * compteurs.map(stats_passages["std"]).to_numpy() \
        + compteurs.map(stats_passages["mean"]).to_numpy()

    prevision = np.full(len(donnees), np.nan)
    prevision[donnees.index.get_indexer(lignes)] = np.maximum(0, yhat)
    return prevision


# --- Chronos ---

def prevision_chronos(donnees, periode_prevue=PERIODE_EVALUATION):
    # zero-shot : pour chaque jour, on donne l'historique jusqu'à la veille
    # (vélos seulement, pas de météo ni de calendrier)
    import torch
    from chronos import Chronos3Pipeline   # pip install chronos-forecasting
    torch.set_num_threads(1)   # sinon plantage sur Mac après TensorFlow
    pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

    a_prevoir = donnees[(donnees["periode"] == periode_prevue) & donnees["passages"].notna()]
    historiques = []
    for i, ligne in a_prevoir.iterrows():
        passe = donnees[(donnees["compteur_id"] == ligne["compteur_id"])
                        & (donnees["date"] < ligne["date"])]
        historiques.append(pd.DataFrame({"id": str(i), "date": passe["date"],
                                         "passages": passe["passages"]}))
    # cross_learning=False : sinon les séries d'un même lot se passent le futur
    resultat = pipeline.predict_df(pd.concat(historiques), prediction_length=1,
                                   quantile_levels=[0.1, 0.5, 0.9],
                                   id_column="id", timestamp_column="date",
                                   target="passages", cross_learning=False)
    print(f"{len(a_prevoir)} jours prévus, chacun avec son propre historique")

    prevision = pd.Series(np.nan, index=donnees.index)
    prevision.loc[resultat["id"].astype(int).to_numpy()] = np.maximum(0, resultat["predictions"].to_numpy())
    return prevision


# --- test : pluie de la journée entière (A) ou de 7h à 19h (B, retenue) ---

GRAINES = [42, 7, 2024]
JOUR_PLUVIEUX_MM = 2


def avec_pluie_journee_entiere(donnees):
    # on remplace le contenu de la colonne pour que les modèles n'aient rien à changer
    d = donnees.copy()
    d["pluie_7h_19h_mm"] = d["precipitation_totale_mm"]
    train = d[d["periode"] == "train"]["pluie_7h_19h_mm"]
    d["pluie_7h_19h_mm_norm"] = (d["pluie_7h_19h_mm"] - train.mean()) / train.std()
    return d


def erreurs(d, colonne, jours):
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
    correlation = donnees["precipitation_totale_mm"].corr(donnees["pluie_7h_19h_mm"])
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

    # jours où tout existe dans les 2 versions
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
    tableau = evaluer(donnees, [naif, "random forest", *reseaux, "Chronos-3"])
    print(tableau.to_string(index=False))
    enregistrer_erreurs(tableau, "erreurs_validation.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["pluie"]:
        tester_pluie()
    else:
        main()
