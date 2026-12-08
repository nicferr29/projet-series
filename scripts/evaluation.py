"""Etape 4 : évaluation sur le test.

Le naïf, le random forest, le RNN (réentraînés sur train + validation) et
Chronos-3 sont mesurés une seule fois sur le test. Le script écrit ensuite
resultats/erreurs_test.csv, les graphiques d'erreurs et les tableaux du rapport.

    python scripts/evaluation.py           test complet (après modeles.py)
    python scripts/evaluation.py rapport   graphiques + rapport seulement, à partir de resultats/
"""

import json
import re
import sys

import matplotlib.pyplot as plt
import pandas as pd

from modeles import (ajouter_lags, enregistrer_erreurs, evaluer, modele_rnn,
                     prevision_chronos, prevision_meme_jour_semaine_precedente,
                     prevision_random_forest, prevision_reseau)
from preparation import DOSSIER, DOSSIER_FIGURES, DOSSIER_RESULTATS, preparer_donnees

PERIODE_TEST = "test"
RAPPORT = DOSSIER / "rapport_projet.html"
MODELE_RETENU = "RNN"
# (motif dans le nom du compteur, nom court, couleur matplotlib, couleur du rapport)
COMPTEURS = [("Bretagne", "Place de Bretagne", "#257de0", "var(--pb)"),
             ("Isly", "Rue d'Isly", "#f47230", "var(--ri)")]
TEXTE, TEXTE_SECONDAIRE, GRILLE = "#191919", "#666666", "#d9d9d9"

# colonnes "ce qu'il voit" et "paramètres" du tableau du rapport
DESCRIPTION = {
    "Naïf": ("les vélos d'il y a 7 jours", "0"),
    "Random forest": ("lags, moyennes, météo, calendrier", "300 arbres"),
    "RNN": ("14 jours + météo et calendrier du lendemain", "~8 000"),
    "LSTM": ("idem", "~31 000"),
    "CNN": ("idem", "~21 000"),
    "TCN": ("idem", "~92 000"),
    "Chronos-3": ("les vélos seulement", "pré-entraîné"),
}


def biais(donnees, colonnes):
    # erreur moyenne avec son signe (négatif = prévoit trop peu)
    test = donnees[donnees["periode"] == PERIODE_TEST].dropna(subset=["passages"] + colonnes)
    lignes = []
    for nom, g in test.groupby("compteur_nom"):
        ligne = {"compteur": nom, "vélos réels par jour": g["passages"].mean()}
        for colonne in colonnes:
            ligne[colonne] = (g[colonne] - g["passages"]).mean()
        lignes.append(ligne)
    return pd.DataFrame(lignes).round(0)


def habiller(ax):
    ax.grid(color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)
    for cote in ["top", "right"]:
        ax.spines[cote].set_visible(False)
    ax.tick_params(colors=TEXTE_SECONDAIRE)


def tracer_test(donnees, fichier):
    test = donnees[donnees["periode"] == PERIODE_TEST]
    groupes = list(test.groupby("compteur_nom"))
    fig, axes = plt.subplots(len(groupes), 1, figsize=(12, 3.3 * len(groupes)), sharex=True)
    for ax, (nom, g) in zip(axes, groupes):
        couleur = next(c for cle, _, c, _ in COMPTEURS if cle in nom)
        ax.plot(g["date"], g["passages"], color="#8a8a8a", lw=1.1, label="réel")
        ax.plot(g["date"], g["RNN"], color=couleur, lw=1.1, label="prévision du RNN (la veille)")
        ax.set_title(nom, loc="left", color=TEXTE, fontsize=11)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Vélos par jour", color=TEXTE_SECONDAIRE)
        habiller(ax)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower left", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("Étape 4 : prévision à 1 jour du RNN sur l'année de test",
                 x=0.01, ha="left", color=TEXTE, fontsize=12)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    plt.close(fig)


def lire(nom_fichier):
    return pd.read_csv(DOSSIER_RESULTATS / nom_fichier, sep=";", encoding="utf-8-sig")


def du_compteur(tableau, cle):
    return tableau[tableau["compteur"].str.contains(cle)].set_index("modèle")


def tracer_erreurs(tableau, titre, fichier):
    n = len(du_compteur(tableau, "Bretagne"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * n + 1.8))
    for ax, (cle, nom, couleur, _) in zip(axes, COMPTEURS):
        mae = du_compteur(tableau, cle)["MAE"].astype(int)
        barres = ax.barh(mae.index, mae.values, color=couleur, height=0.62)
        for barre, v in zip(barres, mae.values):
            ax.text(v + mae.max() * 0.015, barre.get_y() + barre.get_height() / 2,
                    f"{v}", va="center", color=TEXTE, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, mae.max() * 1.15)
        ax.set_title(nom, loc="left", color=TEXTE, fontsize=12)
        ax.set_xlabel("Erreur moyenne (vélos par jour)", color=TEXTE_SECONDAIRE)
        habiller(ax)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, labelsize=11)
    fig.suptitle(titre, x=0.01, ha="left", color=TEXTE, fontsize=13)
    fig.tight_layout()
    fig.savefig(fichier, dpi=200)
    plt.close(fig)


def entier(x):
    return None if pd.isna(x) else int(round(x))


def signe(x):
    x = int(round(x))
    return f"+{x}" if x > 0 else (f"−{-x}" if x < 0 else "0")


def maj_rapport(val, test):
    # réécrit le bloc /* DONNEES */ ... /* FIN DONNEES */ du rapport
    js = lambda v: json.dumps(v, ensure_ascii=False)
    pb, ri = du_compteur(val, "Bretagne"), du_compteur(val, "Isly")
    lignes_v = []
    for modele in pb.index:
        decrit, params = DESCRIPTION.get(modele, ("", ""))
        ligne = ["Naïf (semaine précédente)" if modele == "Naïf" else modele, decrit, params,
                 entier(pb.loc[modele, "MAE"]), entier(pb.loc[modele, "RMSE"]),
                 entier(ri.loc[modele, "MAE"]), entier(ri.loc[modele, "RMSE"])]
        lignes_v.append(" " + js(ligne + ([1] if modele == MODELE_RETENU else [])))

    groupes, jours_test = [], []
    for cle, nom, _, couleur_css in COMPTEURS:
        t = du_compteur(test, cle)
        jours_test.append(str(int(t["jours évalués"].iloc[0])))
        lignes = [[m, entier(r["MAE en %"]), entier(r["MAE"]), entier(r["RMSE"]), signe(r["biais"])]
                  + ([1] if m == MODELE_RETENU else []) for m, r in t.iterrows()]
        groupes.append(f' {{g:{js(nom)},c:"{couleur_css}",m:{js(lignes)}}}')

    jours_val = (f"{int(pb['jours évalués'].iloc[0])} à Place de Bretagne, "
                 f"{int(ri['jours évalués'].iloc[0])} à Rue d'Isly")
    bloc = ("/* DONNEES : écrites par scripts/evaluation.py à partir de resultats/. "
            "Ne pas modifier à la main. */\n"
            "const V=[\n" + ",\n".join(lignes_v) + "\n];\n"
            "const T=[\n" + ",\n".join(groupes) + "\n];\n"
            f"const JOURS={{val:{js(jours_val)},test:{js(' et '.join(jours_test))}}};\n"
            "/* FIN DONNEES */")
    texte = RAPPORT.read_text(encoding="utf-8")
    motif = re.compile(r"/\* DONNEES.*?/\* FIN DONNEES \*/", re.S)
    if not motif.search(texte):
        raise ValueError("Bloc /* DONNEES */ introuvable dans rapport_projet.html")
    RAPPORT.write_text(motif.sub(lambda _: bloc, texte, count=1), encoding="utf-8")
    print("Mis à jour : rapport_projet.html")

    # chiffres cités dans le texte du rapport, à relire à la main
    print("\nA vérifier dans le texte du rapport (test, modèle retenu) :")
    for cle, nom, _, _ in COMPTEURS:
        t = du_compteur(test, cle)
        r, naif = t.loc[MODELE_RETENU], t.loc["Naïf"]
        print(f"- {nom} : {MODELE_RETENU} {entier(r['MAE en %'])} % d'erreur, MAE {entier(r['MAE'])}, "
              f"RMSE {entier(r['RMSE']) or '–'}, biais {signe(r['biais'])} "
              f"({100 * (r['MAE'] / naif['MAE'] - 1):+.0f} % par rapport au naïf)")


def mettre_a_jour():
    if not (DOSSIER_RESULTATS / "erreurs_validation.csv").exists():
        print("\nresultats/erreurs_validation.csv absent : lancer d'abord scripts/modeles.py")
        return
    DOSSIER_FIGURES.mkdir(exist_ok=True)
    val, test = lire("erreurs_validation.csv"), lire("erreurs_test.csv")
    tracer_erreurs(val, "Validation (juillet 2024 à juin 2025) : erreur de chaque modèle",
                   DOSSIER_FIGURES / "erreurs_validation.png")
    tracer_erreurs(test, "Test (juillet 2025 à juillet 2026) : erreur des modèles retenus",
                   DOSSIER_FIGURES / "erreurs_test.png")
    print("Graphiques : figures/erreurs_validation.png, figures/erreurs_test.png")
    maj_rapport(val, test)


def main():
    donnees, stats_passages = preparer_donnees()

    # entraînement final sur train + validation
    donnees["periode"] = donnees["periode"].replace({"validation": "train"})
    for periode, (debut, fin) in donnees.groupby("periode")["date"].agg(["min", "max"]).iterrows():
        print(f"{periode} : du {debut.date()} au {fin.date()}")

    naif = "naïf : même jour semaine précédente"
    donnees[naif] = prevision_meme_jour_semaine_precedente(donnees)
    donnees = ajouter_lags(donnees)
    donnees["random forest"] = prevision_random_forest(donnees)
    print("\n--- RNN (entraîné sur train + validation) ---")
    donnees["RNN"] = prevision_reseau(donnees, stats_passages, modele_rnn)
    print("\n--- Chronos-3 zero-shot ---")
    donnees["Chronos-3"] = prevision_chronos(donnees, PERIODE_TEST)

    colonnes = [naif, "random forest", "RNN", "Chronos-3"]
    print("\n--- ERREURS SUR LA PERIODE DE TEST (mêmes jours pour tous) ---")
    erreurs = evaluer(donnees, colonnes, PERIODE_TEST)
    print(erreurs.to_string(index=False))
    print("\n--- BIAIS SUR LE TEST (prévision - réel, en vélos par jour) ---")
    tableau_biais = biais(donnees, colonnes)
    print(tableau_biais.to_string(index=False))
    biais_long = tableau_biais.melt(id_vars="compteur", value_vars=colonnes,
                                    var_name="prévision", value_name="biais")
    enregistrer_erreurs(erreurs.merge(biais_long, on=["compteur", "prévision"]),
                        "erreurs_test.csv")

    DOSSIER_FIGURES.mkdir(exist_ok=True)
    tracer_test(donnees, DOSSIER_FIGURES / "etape4_test.png")
    print("\nGraphique : figures/etape4_test.png")
    mettre_a_jour()


if __name__ == "__main__":
    if sys.argv[1:] == ["rapport"]:
        mettre_a_jour()
    else:
        main()
