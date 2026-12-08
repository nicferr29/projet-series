# -*- coding: utf-8 -*-
"""
ETAPE 5 : CONCLURE
------------------
Méthodologie du cours (p. 109), étape 5. Au-delà de la prévision, ce que
les données disent de l'usage du vélo aux deux compteurs :

1. Y a-t-il de la saisonnalité ? (semaine, année)
2. Un compteur augmente-t-il pendant que l'autre stagne ?
3. A quelles heures passe-t-on le plus ?
4. Roule-t-on moins quand il pleut ?
4 bis. Week-ends, vacances, jours fériés, grèves : quel effet ?
5. Synthèse : quel axe faudrait-il agrandir en priorité ?

Pour comparer les deux compteurs, qui n'ont pas le même niveau (environ 2 700
vélos par jour à Place de Bretagne, 1 000 à Rue d'Isly), on utilise souvent
un INDICE : le nombre de vélos du jour divisé par la moyenne des 365 jours
qui l'entourent, fois 100. L'indice 100 est le niveau moyen de l'année ; 80
veut dire 20 % de moins que d'habitude. Diviser par cette moyenne glissante
retire aussi la tendance : la hausse de Place de Bretagne ne fausse pas la
comparaison entre les mois.

Seuls les jours de comptage fiable de l'étape 1 sont utilisés (à partir du
10 novembre 2022, pannes retirées).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etape1_preparation import (DOSSIER_FIGURES, FICHIER_HORAIRE,
                                FICHIER_JOURNALIER, preparer_donnees)

DOSSIER = DOSSIER_FIGURES   # les graphiques de l'étape 5 vont dans figures/
NOMS_JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
NOMS_MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin",
             "juil.", "août", "sept.", "oct.", "nov.", "déc."]

# Les 12 derniers mois complets : le niveau actuel, pour les heures.
DEBUT_DERNIERE_ANNEE = pd.Timestamp("2025-07-01")
FIN_DERNIERE_ANNEE = pd.Timestamp("2026-06-30")

# Pluie : celle tombée de 7 h à 19 h (quand on roule), calculée à l'étape 1.
CLASSES_PLUIE = [-0.01, 0.2, 2, 8, np.inf]
NOMS_PLUIE = ["sec (< 0,2 mm)", "faible (0,2 à 2 mm)", "modérée (2 à 8 mm)", "forte (> 8 mm)"]

# Couleurs : une par compteur (toujours la même), textes en gris.
COULEURS = ["#257de0", "#f47230"]
TEXTE, TEXTE_SECONDAIRE, GRILLE = "#191919", "#666666", "#d9d9d9"


# ----------------------------- OUTILS -----------------------------

def habiller(ax, titre):
    """Style commun : titre à gauche, grille horizontale discrète."""
    ax.set_title(titre, loc="left", color=TEXTE, fontsize=11)
    ax.grid(axis="y", color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)
    for cote in ["top", "right"]:
        ax.spines[cote].set_visible(False)
    ax.tick_params(colors=TEXTE_SECONDAIRE)


def enregistrer(fig, titre, fichier):
    fig.suptitle(titre, x=0.01, ha="left", color=TEXTE, fontsize=12)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    plt.close(fig)


def ajouter_indice(donnees):
    """Indice = vélos du jour / moyenne des 365 jours autour x 100.
    min_periods=250 : il faut au moins 250 jours comptés dans l'année
    autour, sinon pas d'indice (début et fin de la série)."""
    tendance = donnees.groupby("compteur_id")["passages"].transform(
        lambda s: s.rolling(365, center=True, min_periods=250).mean())
    donnees["indice"] = 100 * donnees["passages"] / tendance
    return donnees


# ----------------------------- 1. SAISONNALITE -----------------------------

def profil(donnees, colonne, noms):
    """Indice moyen par jour de la semaine (ou par mois), compteur par
    compteur. Une colonne par compteur, une ligne par jour (ou mois)."""
    tableau = donnees.pivot_table(index=colonne, columns="compteur_nom",
                                  values="indice", aggfunc="mean")
    tableau.index = [noms[i] for i in (tableau.index if colonne == "jour_semaine"
                                       else tableau.index - 1)]
    return tableau


def tracer_saisonnalite(semaine, annee, fichier):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [7, 12]})
    for ax, tableau, titre in zip(axes, [semaine, annee],
                                  ["Cycle de la semaine", "Cycle de l'année"]):
        ax.axhline(100, color=TEXTE_SECONDAIRE, lw=0.8, ls="--", zorder=1)
        x = range(len(tableau))
        for couleur, nom in zip(COULEURS, tableau.columns):
            ax.plot(x, tableau[nom], color=couleur, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, zorder=3, label=nom)
        etiquettes = [n[:3] + "." if n in NOMS_JOURS else n for n in tableau.index]   # lundi -> lun.
        ax.set_xticks(list(x), etiquettes)
        habiller(ax, titre)
    axes[0].set_ylabel("Indice (100 = niveau moyen de l'année)", color=TEXTE_SECONDAIRE)
    axes[0].text(len(semaine) - 1, 101.5, "moyenne", color=TEXTE_SECONDAIRE,
                 fontsize=8, ha="right", va="bottom")
    axes[1].legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXTE)
    enregistrer(fig, "Saisonnalité : vélos par rapport au niveau moyen de l'année", fichier)


# ----------------------------- 2. TENDANCE -----------------------------

def tendance_annuelle(donnees):
    """Vélos par jour, année par année (de juillet à juin : on a 3 années
    complètes). Chaque mois pèse pareil : moyenne des 12 moyennes
    mensuelles, pour qu'un mois avec beaucoup de jours en panne ne fausse
    pas l'année."""
    d = donnees.dropna(subset=["passages"]).copy()
    debut = np.where(d["date"].dt.month >= 7, d["date"].dt.year, d["date"].dt.year - 1)
    d["annee"] = [f"{a}-{str(a + 1)[2:]}" for a in debut]
    mensuel = d.groupby(["compteur_nom", "annee", d["date"].dt.month])["passages"].mean()
    annuel = mensuel.groupby(["compteur_nom", "annee"]).agg(["mean", "count"])
    annuel = annuel[annuel["count"] == 12]["mean"].unstack("compteur_nom")   # années complètes
    evolution = 100 * annuel.pct_change()
    return annuel, evolution


def tracer_tendance(donnees, fichier):
    """Moyenne des 365 derniers jours : la saisonnalité disparaît, il ne
    reste que la tendance."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for couleur, (nom, g) in zip(COULEURS, donnees.groupby("compteur_nom")):
        moyenne_annuelle = g.set_index("date")["passages"].rolling(365, min_periods=250).mean()
        ax.plot(moyenne_annuelle.index, moyenne_annuelle, color=couleur, lw=2, label=nom)
        dernier = moyenne_annuelle.dropna()
        ax.text(dernier.index[-1], dernier.iloc[-1] + 60, f"{dernier.iloc[-1]:.0f}",
                color=TEXTE, fontsize=9, ha="right", va="bottom")
    ax.set_ylim(0, None)
    ax.set_ylabel("Vélos par jour (moyenne des 365 derniers jours)", color=TEXTE_SECONDAIRE)
    habiller(ax, "")
    ax.legend(loc="center left", frameon=False, fontsize=9, labelcolor=TEXTE)
    enregistrer(fig, "Tendance : niveau moyen sur un an glissant", fichier)


# ----------------------------- 3. HEURES -----------------------------

def charger_horaire(donnees):
    """Le fichier horaire, limité aux jours de comptage fiable (étape 1)."""
    h = pd.read_excel(FICHIER_HORAIRE, usecols=["date", "heure", "compteur_id",
                                                "passages", "precipitation_mm"])
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    h["compteur_id"] = h["compteur_id"].astype(str)
    return h


def profil_horaire(horaire, donnees):
    """Vélos moyens par heure, sur la dernière année complète, séparément
    pour les jours ouvrés et pour les week-ends et jours fériés."""
    jours_ok = donnees.dropna(subset=["passages"])
    jours_ok = jours_ok[jours_ok["date"].between(DEBUT_DERNIERE_ANNEE, FIN_DERNIERE_ANNEE)]
    h = horaire.drop(columns="passages").merge(
        jours_ok[["date", "compteur_id", "compteur_nom", "jour_semaine", "jour_ferie"]],
        on=["date", "compteur_id"])
    h = h.merge(horaire[["date", "heure", "compteur_id", "passages"]],
                on=["date", "heure", "compteur_id"])
    repos = (h["jour_semaine"] >= 5) | (h["jour_ferie"] == 1)
    h["type_jour"] = np.where(repos, "week-end et jours fériés", "jours ouvrés")
    return h.pivot_table(index="heure", columns=["type_jour", "compteur_nom"],
                         values="passages", aggfunc="mean")


def tracer_heures(profils, fichier):
    types = ["jours ouvrés", "week-end et jours fériés"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, type_jour in zip(axes, types):
        for couleur, nom in zip(COULEURS, profils[type_jour].columns):
            ax.plot(profils.index, profils[(type_jour, nom)], color=couleur, lw=2,
                    marker="o", ms=4, mec="white", mew=1, label=nom)
        ax.set_xticks(range(0, 24, 2), [f"{h} h" for h in range(0, 24, 2)])
        habiller(ax, type_jour.capitalize())
    axes[0].set_ylabel("Vélos par heure (moyenne)", color=TEXTE_SECONDAIRE)
    axes[1].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXTE)
    enregistrer(fig, "Heures : vélos par heure, juillet 2025 à juin 2026", fichier)


def coucher_soleil(jour, latitude=48.11, longitude=-1.68):
    """Heure locale (heures décimales) du coucher du soleil à Rennes.
    Formules astronomiques simplifiées (précision de quelques minutes)."""
    n = jour.dayofyear
    declinaison = np.radians(23.44 * np.sin(2 * np.pi * (284 + n) / 365))
    b = 2 * np.pi * (n - 81) / 364
    equation_du_temps = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)   # minutes
    lat = np.radians(latitude)
    cos_h = ((np.sin(np.radians(-0.833)) - np.sin(lat) * np.sin(declinaison))
             / (np.cos(lat) * np.cos(declinaison)))
    angle_horaire = np.degrees(np.arccos(cos_h))
    coucher_utc = 12 - longitude / 15 - equation_du_temps / 60 + angle_horaire / 15
    instant = pd.Timestamp(jour.date(), tz="UTC") + pd.Timedelta(hours=coucher_utc)
    local = instant.tz_convert("Europe/Paris")   # gère l'heure d'été
    return local.hour + local.minute / 60


def profil_heures_par_mois(horaire, donnees):
    """Part des vélos de la journée passant à chaque heure, mois par mois,
    sur les jours ouvrés de toute la période. On regarde la PART (et non
    le nombre) pour comparer la forme de la journée entre l'été et
    l'hiver, qui n'ont pas le même nombre de vélos."""
    jours_ok = donnees.dropna(subset=["passages"])
    jours_ok = jours_ok[(jours_ok["jour_semaine"] < 5) & (jours_ok["jour_ferie"] == 0)]
    h = horaire.merge(jours_ok[["date", "compteur_id", "compteur_nom", "mois"]],
                      on=["date", "compteur_id"])
    moyenne = h.groupby(["compteur_nom", "mois", "heure"])["passages"].mean()
    part = 100 * moyenne / moyenne.groupby(["compteur_nom", "mois"]).transform("sum")
    return part.unstack("heure")


def tracer_heures_par_mois(parts, fichier):
    from matplotlib.colors import LinearSegmentedColormap
    bleus = LinearSegmentedColormap.from_list(
        "bleus", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    couchers = [coucher_soleil(pd.Timestamp(2025, m, 15)) for m in range(1, 13)]
    compteurs = parts.index.get_level_values("compteur_nom").unique()
    vmax = parts.to_numpy().max()

    fig, axes = plt.subplots(1, len(compteurs), figsize=(13, 5.2), sharey=True)
    for ax, nom in zip(axes, compteurs):
        tableau = parts.loc[nom]
        image = ax.imshow(tableau.to_numpy(), aspect="auto", cmap=bleus, vmin=0, vmax=vmax)
        # La case « 18 » couvre 18 h-19 h : une heure t tombe à x = t - 0.5.
        ax.plot([c - 0.5 for c in couchers], range(12), color="#e0115f", lw=1.5,
                marker="o", ms=4, label="coucher du soleil (15 du mois)")
        ax.set_xticks(range(0, 24, 2), [f"{h} h" for h in range(0, 24, 2)])
        ax.set_yticks(range(12), NOMS_MOIS)
        ax.set_title(nom, loc="left", color=TEXTE, fontsize=11)
        ax.tick_params(colors=TEXTE_SECONDAIRE, length=0)
        for cote in ax.spines.values():
            cote.set_visible(False)
    axes[-1].legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXTE)
    barre = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    barre.set_label("% des vélos de la journée", color=TEXTE_SECONDAIRE)
    barre.outline.set_visible(False)
    fig.suptitle("Heures d'affluence selon le mois (jours ouvrés) : "
                 "part des vélos de la journée à chaque heure",
                 x=0.01, ha="left", color=TEXTE, fontsize=12)
    fig.savefig(fichier, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- 4. PLUIE -----------------------------

def effet_pluie(donnees):
    """Ecart de fréquentation selon la pluie, par rapport à un jour sec
    comparable.

    On ne compare pas directement jours de pluie et jours secs : il pleut
    plus en hiver, et en hiver on roule déjà moins. On compare chaque jour
    à l'indice moyen des jours du même compteur, même jour de semaine et
    même mois (le « jour attendu »). Les jours fériés sont retirés."""
    # pluie_7h_19h_mm vient de l'étape 1 (fichier horaire).
    d = donnees.dropna(subset=["indice", "pluie_7h_19h_mm"])
    d = d[d["jour_ferie"] == 0]

    attendu = d.groupby(["compteur_id", "jour_semaine", "mois"])["indice"].transform("mean")
    d["rapport"] = d["indice"] / attendu
    d["pluie"] = pd.cut(d["pluie_7h_19h_mm"], CLASSES_PLUIE, labels=NOMS_PLUIE)

    tableau = d.groupby(["compteur_nom", "pluie"], observed=True)["rapport"].agg(["mean", "size"])
    # Ecart par rapport aux jours secs, en %.
    sec = tableau.xs(NOMS_PLUIE[0], level="pluie")["mean"]
    tableau["écart vs jour sec (%)"] = 100 * (tableau["mean"] / sec.reindex(
        tableau.index.get_level_values("compteur_nom")).to_numpy() - 1)
    tableau = tableau.rename(columns={"size": "jours"})[["jours", "écart vs jour sec (%)"]]
    return tableau


def tracer_pluie(tableau, fichier):
    ecarts = tableau["écart vs jour sec (%)"].unstack("compteur_nom").loc[NOMS_PLUIE[1:]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    largeur = 0.38
    x = np.arange(len(ecarts))
    for k, (couleur, nom) in enumerate(zip(COULEURS, ecarts.columns)):
        position = x + (k - 0.5) * (largeur + 0.02)
        barres = ax.bar(position, ecarts[nom], width=largeur, color=couleur, label=nom)
        for barre, valeur in zip(barres, ecarts[nom]):
            ax.text(barre.get_x() + barre.get_width() / 2, valeur - 0.6, f"{valeur:.0f} %",
                    ha="center", va="top", color=TEXTE, fontsize=9)
    ax.axhline(0, color=TEXTE_SECONDAIRE, lw=0.8)
    ax.set_xticks(x, [f"pluie {n}" for n in ecarts.index])
    ax.set_ylim(ecarts.min().min() - 6, 2)
    ax.set_ylabel("Écart vs un jour sec comparable (%)", color=TEXTE_SECONDAIRE)
    habiller(ax, "")
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXTE)
    enregistrer(fig, "Pluie (de 7 h à 19 h) : vélos en moins par rapport à un jour sec", fichier)


# ----------------------- 4 bis. CALENDRIER -----------------------

def reparer_accents(texte):
    """Les noms du fichier ont des accents abîmés (« No√´l ») : l'UTF-8 a
    été relu comme du Mac Roman. On refait le chemin inverse."""
    try:
        return texte.encode("mac_roman").decode("utf-8")
    except (UnicodeError, AttributeError):
        return texte


def noms_vacances():
    """Nom des vacances scolaires (zone B) de chaque date."""
    df = pd.read_excel(FICHIER_JOURNALIER, usecols=["date", "nom_vacances"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    noms = df.dropna().drop_duplicates("date").set_index("date")["nom_vacances"]
    return noms.map(reparer_accents).str.replace("Vacances ", "", regex=False)


def effets_calendrier(donnees):
    """Ecart de chaque type de jour par rapport à un jour ouvré « normal »
    (lundi-vendredi, hors vacances, férié et grève) du même compteur et du
    même mois. Comparer dans le même mois évite de confondre l'effet des
    vacances d'été avec celui de la saison.

    Limite : en août, il n'y a aucun jour ouvré normal (tout est en
    vacances) : les jours d'août n'ont pas de référence et sont écartés."""
    d = donnees.dropna(subset=["indice"]).copy()
    ouvre = d["jour_semaine"] < 5
    ferie = d["jour_ferie"] == 1
    vacances = d["vacances_scolaires_zone_b"] == 1
    greve = d["greve_nationale"] == 1
    normal = ouvre & ~ferie & ~vacances & ~greve

    reference = d[normal].groupby(["compteur_id", "mois"])["indice"].mean()
    cle = pd.MultiIndex.from_frame(d[["compteur_id", "mois"]])
    d["ecart"] = 100 * (d["indice"].to_numpy() / reference.reindex(cle).to_numpy() - 1)
    d = d.dropna(subset=["ecart"])
    d["vacances_nom"] = d["date"].map(noms_vacances())

    ouvre, ferie = d["jour_semaine"] < 5, d["jour_ferie"] == 1
    vacances, greve = d["vacances_scolaires_zone_b"] == 1, d["greve_nationale"] == 1
    categories = {
        "samedi": (d["jour_semaine"] == 5) & ~ferie,
        "dimanche": d["jour_semaine"] == 6,
        "jour férié (lun.-ven.)": ouvre & ferie,
        "vacances scolaires (lun.-ven.)": ouvre & vacances & ~ferie & ~greve,
        "grève nationale (lun.-ven.)": ouvre & greve & ~ferie,
    }
    lignes = []
    for nom_categorie, masque in categories.items():
        for compteur, g in d[masque].groupby("compteur_nom"):
            lignes.append({"type de jour": nom_categorie, "compteur_nom": compteur,
                           "jours": len(g), "écart (%)": g["ecart"].mean()})
    effets = pd.DataFrame(lignes).set_index(["type de jour", "compteur_nom"])

    vac = d[ouvre & vacances & ~ferie & ~greve]
    par_vacances = vac.groupby(["vacances_nom", "compteur_nom"])["ecart"].agg(["size", "mean"])
    par_vacances.columns = ["jours", "écart (%)"]
    return effets, par_vacances


def tracer_barres(tableau, ordre, titre, fichier):
    """Barres horizontales groupées : une ligne par catégorie, une barre par
    compteur, valeur écrite au bout de la barre."""
    ecarts = tableau["écart (%)"].unstack("compteur_nom").reindex(ordre)
    fig, ax = plt.subplots(figsize=(10, 0.75 * len(ordre) + 1.4))
    hauteur = 0.36
    y = np.arange(len(ordre))
    for k, (couleur, nom) in enumerate(zip(COULEURS, ecarts.columns)):
        position = y + (k - 0.5) * (hauteur + 0.04)
        ax.barh(position, ecarts[nom], height=hauteur, color=couleur, label=nom)
        for py, valeur in zip(position, ecarts[nom]):
            # Valeur au bout de la barre, du côté où elle pousse.
            ax.text(valeur + (1 if valeur >= 0 else -1), py, f"{valeur:+.0f} %",
                    ha="left" if valeur >= 0 else "right", va="center",
                    color=TEXTE, fontsize=9)
    ax.axvline(0, color=TEXTE_SECONDAIRE, lw=0.8)
    ax.set_yticks(y, ordre)
    ax.invert_yaxis()
    ax.set_xlim(ecarts.min().min() - 12, max(3, ecarts.max().max() + 10))
    ax.set_xlabel("Écart vs un jour ouvré normal du même mois (%)", color=TEXTE_SECONDAIRE)
    ax.grid(axis="x", color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)
    for cote in ["top", "right", "left"]:
        ax.spines[cote].set_visible(False)
    ax.tick_params(colors=TEXTE_SECONDAIRE, length=0)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXTE)
    enregistrer(fig, titre, fichier)


# ----------------------------- MAIN -----------------------------

def main():
    donnees, _ = preparer_donnees()
    donnees = ajouter_indice(donnees)

    # 1. Saisonnalité
    semaine = profil(donnees, "jour_semaine", NOMS_JOURS)
    annee = profil(donnees, "mois", NOMS_MOIS)
    print("\n--- 1. SAISONNALITE : CYCLE DE LA SEMAINE (indice, 100 = moyenne) ---")
    print(semaine.round(0).to_string())
    print("\n--- 1. SAISONNALITE : CYCLE DE L'ANNEE (indice, 100 = moyenne) ---")
    print(annee.round(0).to_string())
    tracer_saisonnalite(semaine, annee, DOSSIER / "etape5_saisonnalite.png")

    # 2. Tendance
    annuel, evolution = tendance_annuelle(donnees)
    print("\n--- 2. TENDANCE : VELOS PAR JOUR, ANNEE DE JUILLET A JUIN ---")
    print(annuel.round(0).to_string())
    print("\nEvolution d'une année sur l'autre (%) :")
    print(evolution.round(1).to_string())
    tracer_tendance(donnees, DOSSIER / "etape5_tendance.png")

    # 3. Heures
    horaire = charger_horaire(donnees)
    profils = profil_horaire(horaire, donnees)
    print("\n--- 3. HEURES : VELOS PAR HEURE, JUILLET 2025 A JUIN 2026 ---")
    print(profils.round(0).to_string())
    for type_jour in profils.columns.levels[0]:
        for nom in profils[type_jour].columns:
            serie = profils[(type_jour, nom)]
            print(f"{type_jour}, {nom} : pointe à {serie.idxmax()} h "
                  f"({serie.max():.0f} vélos), "
                  f"{100 * serie.loc[[7, 8, 17, 18]].sum() / serie.sum():.0f} % des "
                  f"vélos de la journée entre 7-9 h et 17-19 h")
    tracer_heures(profils, DOSSIER / "etape5_heures.png")

    parts = profil_heures_par_mois(horaire, donnees)
    soir = parts.loc[:, 20:23].sum(axis=1).unstack("compteur_nom")
    soir.index = NOMS_MOIS
    print("\n--- 3 bis. PART DES VELOS DE LA JOURNEE APRES 20 H (jours ouvrés, %) ---")
    print(soir.round(1).to_string())
    print("Coucher du soleil le 15 du mois :",
          ", ".join(f"{NOMS_MOIS[m - 1]} {int(c)} h {int(c % 1 * 60):02d}"
                    for m in range(1, 13)
                    for c in [coucher_soleil(pd.Timestamp(2025, m, 15))]))
    tracer_heures_par_mois(parts, DOSSIER / "etape5_heures_mois.png")

    # 4. Pluie
    pluie = effet_pluie(donnees)
    print("\n--- 4. PLUIE (de 7 h à 19 h), à jour de semaine et mois égaux ---")
    print(pluie.round(1).to_string())
    tracer_pluie(pluie, DOSSIER / "etape5_pluie.png")

    # 4 bis. Calendrier
    effets, par_vacances = effets_calendrier(donnees)
    print("\n--- 4 bis. CALENDRIER : ECART VS UN JOUR OUVRE NORMAL DU MEME MOIS ---")
    print(effets.round(1).to_string())
    print("\nVacances scolaires, par période (jours ouvrés) :")
    print(par_vacances.round(1).to_string())
    tracer_barres(effets, list(effets.index.get_level_values(0).unique()),
                  "Calendrier : vélos en plus ou en moins par rapport à un jour ouvré normal",
                  DOSSIER / "etape5_calendrier.png")
    ordre_vacances = ["de la Toussaint", "de Noël", "d'hiver", "de printemps", "d'été"]
    ordre_vacances = [v for v in ordre_vacances
                      if v in par_vacances.index.get_level_values(0)]
    tracer_barres(par_vacances, ordre_vacances,
                  "Vacances scolaires (lun.-ven.) : écart selon la période",
                  DOSSIER / "etape5_vacances.png")

    print("\nGraphiques (dans figures/) : etape5_saisonnalite.png, etape5_tendance.png, "
          "etape5_heures.png, etape5_heures_mois.png, etape5_pluie.png, "
          "etape5_calendrier.png, etape5_vacances.png")


if __name__ == "__main__":
    main()
