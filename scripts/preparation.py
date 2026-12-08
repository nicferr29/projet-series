# -*- coding: utf-8 -*-
"""
ETAPE 1 : PREPARER LES DONNEES
------------------------------
Méthodologie du cours (p. 109), étape 1 :
« découpage train / validation / test dans l'ordre du temps ;
normalisation calculée sur le train ».

Ce script :
1. charge le fichier journalier et ne garde que les comptages fiables ;
2. met les données sur une grille régulière : une ligne par jour et par
   compteur, les jours sans comptage fiable restant vides (NaN) ;
3. découpe la période en train / validation / test, dans l'ordre du temps ;
4. normalise avec les statistiques du train uniquement.

Les étapes suivantes l'importent :
    from preparation import preparer_donnees
    donnees, stats_passages = preparer_donnees()

Lancé seul (python scripts/preparation.py), il affiche un résumé et
enregistre data/donnees_preparees.xlsx et le graphique figures/etape1_donnees.png.

Installation :
    pip install pandas numpy matplotlib openpyxl
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------- PARAMETRES -----------------------------

# Racine du projet : les scripts sont dans scripts/, les données dans data/
# et les graphiques dans figures/.
DOSSIER = Path(__file__).resolve().parent.parent
DOSSIER_DATA = DOSSIER / "data"
DOSSIER_FIGURES = DOSSIER / "figures"
DOSSIER_RESULTATS = DOSSIER / "resultats"   # erreurs des modèles (modeles.py, evaluation.py)
FICHIER_JOURNALIER = DOSSIER_DATA / "donnees_combinees_journalier.xlsx"
FICHIER_HORAIRE = DOSSIER_DATA / "donnees_combinees_horaire.xlsx"

# Découpage dans l'ordre du temps. La validation et le test couvrent chacun
# une année complète : toutes les saisons, vacances et jours fériés y sont.
DEBUT_VALIDATION = pd.Timestamp("2024-07-01")
DEBUT_TEST = pd.Timestamp("2025-07-01")

# Le calendrier et la météo sont les mêmes pour les deux compteurs à une
# date donnée (vérifié sur le fichier) : ce sont des propriétés de la date.
VARIABLES_CALENDRIER = [
    "weekend", "jour_ferie", "vacances_scolaires_zone_b", "greve_nationale"
]
# Météo du fichier journalier. Il contient aussi temperature_min_c,
# temperature_max_c, pluie_totale_mm, vent_max_kmh et humidite_moy_pct, à
# ajouter au besoin.
METEO_JOURNALIERE = ["temperature_moy_c", "precipitation_totale_mm", "vent_moy_kmh"]

# Pluie : seulement celle tombée de 7 h à 19 h, quand on roule (calculée
# avec le fichier horaire). Une averse à 3 h du matin ne décourage personne.
# Testé avec « python scripts/modeles.py pluie » : erreur les jours de pluie -14 % (RNN).
HEURES_JOURNEE = range(7, 20)

# Météo donnée aux modèles.
VARIABLES_METEO = ["temperature_moy_c", "pluie_7h_19h_mm", "vent_moy_kmh"]


# ----------------------------- PREPARATION -----------------------------

def charger():
    df = pd.read_excel(FICHIER_JOURNALIER)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["compteur_id"] = df["compteur_id"].astype(str)
    return df


def nettoyer_passages(df):
    """Marque chaque comptage comme fiable ou non, et vide ceux qui ne le
    sont pas. Un jour vide (NaN) n'est jamais remplacé par 0 : ce serait
    une fausse journée sans vélo."""
    df = df.copy()
    df["statut"] = "ok"
    # Le compteur n'a pas fonctionné toute la journée.
    df.loc[df["jour_complet"] != 1, "statut"] = "journée incomplète"
    # Journée « complète » mais 0 vélo, plusieurs jours de suite : le
    # compteur était en panne (aucune vraie journée ne tombe à 0 dans ces
    # rues, même le jour de Noël, autour de 150 à 350 vélos).
    panne = (df["passages_total"] == 0) & (df["statut"] == "ok")
    df.loc[panne, "statut"] = "panne (0 vélo)"
    df["passages"] = df["passages_total"].where(df["statut"] == "ok")
    return df


def mettre_sur_grille(df, debut):
    """Une ligne par jour et par compteur, de `debut` à la dernière date du
    compteur. Les jours absents du fichier deviennent des lignes vides : un
    décalage d'une ligne (lag) correspond ainsi toujours à un jour."""
    grilles = []
    for compteur, g in df.groupby("compteur_id"):
        jours = pd.date_range(debut, g["date"].max(), freq="D")
        grille = pd.DataFrame({
            "date": jours,
            "compteur_id": compteur,
            "compteur_nom": g["compteur_nom"].iloc[0],
        })
        grille = grille.merge(g[["date", "passages", "statut"]], on="date", how="left")
        grilles.append(grille)
    donnees = pd.concat(grilles, ignore_index=True)
    donnees["statut"] = donnees["statut"].fillna("absent du fichier")
    return donnees


def pluie_heures_de_jour():
    """Pluie (mm) tombée de 7 h à 19 h, par date. La météo est la même pour
    les deux compteurs : on la prend une fois par date et par heure."""
    h = pd.read_excel(FICHIER_HORAIRE, usecols=["date", "heure", "precipitation_mm"])
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    h = h[h["heure"].isin(HEURES_JOURNEE)]
    return h.groupby(["date", "heure"])["precipitation_mm"].first().groupby("date").sum()


def ajouter_calendrier_meteo(donnees, df):
    """Ajoute le calendrier et la météo de chaque date, y compris les jours
    où un compteur n'a pas de comptage."""
    par_date = df.groupby("date")[VARIABLES_CALENDRIER + METEO_JOURNALIERE].first()
    donnees = donnees.merge(par_date, left_on="date", right_index=True, how="left")
    donnees["pluie_7h_19h_mm"] = donnees["date"].map(pluie_heures_de_jour())
    donnees["jour_semaine"] = donnees["date"].dt.dayofweek    # 0 = lundi
    donnees["mois"] = donnees["date"].dt.month
    return donnees


def decouper(donnees):
    donnees["periode"] = np.select(
        [donnees["date"] < DEBUT_VALIDATION, donnees["date"] < DEBUT_TEST],
        ["train", "validation"],
        default="test",
    )
    return donnees


def normaliser(donnees):
    """Centre et réduit avec les statistiques du train uniquement : le
    modèle ne doit rien savoir de la validation ni du test (cours p. 68).
    Le nombre de vélos est normalisé compteur par compteur, car Place de
    Bretagne compte environ 2,5 fois plus de vélos que Rue d'Isly."""
    train = donnees[donnees["periode"] == "train"]

    stats_passages = train.groupby("compteur_id")["passages"].agg(["mean", "std"])
    moyenne = donnees["compteur_id"].map(stats_passages["mean"])
    ecart_type = donnees["compteur_id"].map(stats_passages["std"])
    donnees["passages_norm"] = (donnees["passages"] - moyenne) / ecart_type

    for col in VARIABLES_METEO:
        donnees[f"{col}_norm"] = (donnees[col] - train[col].mean()) / train[col].std()
    # Le calendrier vaut déjà 0 ou 1 : rien à normaliser.
    return donnees, stats_passages


def preparer_donnees():
    """Renvoie (donnees, stats_passages).

    donnees : une ligne par jour et par compteur, avec les colonnes
        passages (NaN si pas de comptage fiable), passages_norm, statut,
        le calendrier, la météo (brute et _norm) et periode
        (train / validation / test).
    stats_passages : moyenne et écart-type du train par compteur, pour
        remettre une prévision normalisée à l'échelle des vélos :
        passages = passages_norm * std + mean.
    """
    df = nettoyer_passages(charger())

    # La météo n'existe dans le fichier qu'à partir de novembre 2022. Avant,
    # seul Rue d'Isly a des comptages, et la période 2019-2022 contient les
    # confinements. On commence donc au premier jour avec météo.
    debut = df.loc[df[METEO_JOURNALIERE].notna().all(axis=1), "date"].min()

    donnees = mettre_sur_grille(df, debut)
    donnees = ajouter_calendrier_meteo(donnees, df)
    donnees = decouper(donnees)
    donnees, stats_passages = normaliser(donnees)
    return donnees, stats_passages


# ----------------------------- CONTROLES -----------------------------

def plages(dates):
    """Regroupe des dates en plages consécutives : « 2023-05-06 → 2023-05-11 »."""
    dates = pd.Series(sorted(dates))
    if dates.empty:
        return []
    groupes = (dates.diff() != pd.Timedelta(days=1)).cumsum()
    resultat = []
    for _, g in dates.groupby(groupes):
        debut, fin = g.iloc[0].date(), g.iloc[-1].date()
        resultat.append(f"{debut}" if debut == fin else f"{debut} → {fin} ({len(g)} j)")
    return resultat


def afficher_resume(donnees, stats_passages):
    print("\n--- PERIODE ---")
    print(f"Du {donnees['date'].min().date()} au {donnees['date'].max().date()}")

    print("\n--- QUALITE DES COMPTAGES (jours par compteur) ---")
    qualite = donnees.pivot_table(index="compteur_nom", columns="statut",
                                  values="date", aggfunc="count", fill_value=0)
    print(qualite.to_string())

    print("\n--- JOURS DE PANNE RETIRES (0 vélo sur une journée complète) ---")
    for nom, g in donnees[donnees["statut"] == "panne (0 vélo)"].groupby("compteur_nom"):
        print(f"{nom} : {', '.join(plages(g['date']))}")

    print("\n--- DECOUPAGE TRAIN / VALIDATION / TEST ---")
    decoupage = (donnees.dropna(subset=["passages"])
                 .groupby(["periode", "compteur_nom"], sort=False)
                 .agg(debut=("date", "min"), fin=("date", "max"),
                      jours_utilisables=("passages", "size"),
                      velos_par_jour=("passages", "mean")))
    decoupage["debut"] = decoupage["debut"].dt.date
    decoupage["fin"] = decoupage["fin"].dt.date
    print(decoupage.round(0).to_string())

    print("\n--- NORMALISATION (statistiques du train) ---")
    noms = donnees.drop_duplicates("compteur_id").set_index("compteur_id")["compteur_nom"]
    print(stats_passages.rename(index=noms).round(0).to_string())

    manquants = donnees[VARIABLES_CALENDRIER + VARIABLES_METEO].isna().sum()
    if manquants.any():
        print("\nATTENTION, valeurs manquantes dans le calendrier ou la météo :")
        print(manquants[manquants > 0].to_string())


def tracer(donnees, fichier):
    """Contrôle visuel : la série de chaque compteur, les périodes et les
    jours retirés. Les trous de la courbe sont les jours sans comptage."""
    texte, texte_secondaire = "#191919", "#666666"
    serie, panne = "#257de0", "#dc3c3d"
    fond = {"validation": "#efefef", "test": "#e0e0e0"}

    compteurs = list(donnees.groupby("compteur_id"))
    fig, axes = plt.subplots(len(compteurs), 1, figsize=(12, 3.4 * len(compteurs)),
                             sharex=True)
    for ax, (_, g) in zip(np.atleast_1d(axes), compteurs):
        for periode, couleur in fond.items():
            p = g[g["periode"] == periode]
            ax.axvspan(p["date"].min(), p["date"].max() + pd.Timedelta(days=1),
                       color=couleur, lw=0, zorder=0)
        for periode in ["train", "validation", "test"]:
            p = g[g["periode"] == periode]
            milieu = p["date"].min() + (p["date"].max() - p["date"].min()) / 2
            ax.text(milieu, 1.02, periode, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=texte_secondaire, fontsize=9)

        ax.plot(g["date"], g["passages"], color=serie, lw=0.9, zorder=2)
        jours_panne = g[g["statut"] == "panne (0 vélo)"]
        ax.plot(jours_panne["date"], np.zeros(len(jours_panne)), "|", color=panne,
                ms=9, mew=1.5, zorder=3, label="panne (0 vélo) : jour retiré")

        ax.set_title(g["compteur_nom"].iloc[0], loc="left", color=texte,
                     fontsize=11, pad=16)
        ax.set_ylabel("Vélos par jour", color=texte_secondaire)
        ax.set_ylim(bottom=-150)
        ax.grid(axis="y", color="#d9d9d9", lw=0.6)
        ax.set_axisbelow(True)
        for cote in ["top", "right"]:
            ax.spines[cote].set_visible(False)
        ax.tick_params(colors=texte_secondaire)
        if len(jours_panne):
            ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=texte)

    fig.suptitle("Étape 1 : données préparées (les trous de la courbe sont les jours "
                 "sans comptage fiable)", x=0.01, ha="left", color=texte, fontsize=12)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    plt.close(fig)


def main():
    donnees, stats_passages = preparer_donnees()
    afficher_resume(donnees, stats_passages)

    DOSSIER_FIGURES.mkdir(exist_ok=True)
    donnees.to_excel(DOSSIER_DATA / "donnees_preparees.xlsx", index=False)
    tracer(donnees, DOSSIER_FIGURES / "etape1_donnees.png")
    print("\nFichiers générés :")
    print("- data/donnees_preparees.xlsx (une ligne par jour et par compteur)")
    print("- figures/etape1_donnees.png (contrôle visuel)")


if __name__ == "__main__":
    main()
