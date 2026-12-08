# -*- coding: utf-8 -*-
"""
GRAPHIQUES POUR LA PRESENTATION
-------------------------------
Les erreurs des modèles en barres, pour les diapos. Les chiffres sont lus
dans resultats/erreurs_validation.csv (écrit par etape3_modeles.py) et
resultats/erreurs_test.csv (écrit par etape4_evaluation.py) : rien n'est
recopié à la main. Relancer ce script après les étapes 3 et 4.

Enregistre figures/erreurs_validation.png et figures/erreurs_test.png.
"""

import matplotlib.pyplot as plt
import pandas as pd

from etape1_preparation import DOSSIER_FIGURES, DOSSIER_RESULTATS

COULEURS = {"Place de Bretagne": "#257de0", "Rue d'Isly": "#f47230"}
TEXTE, TEXTE_SECONDAIRE, GRILLE = "#191919", "#666666", "#d9d9d9"


def nom_court(compteur):
    return "Place de Bretagne" if "Bretagne" in compteur else "Rue d'Isly"


def lire_erreurs(nom_fichier):
    """{compteur : {modèle : MAE}} dans l'ordre du fichier."""
    tableau = pd.read_csv(DOSSIER_RESULTATS / nom_fichier, sep=";", encoding="utf-8-sig")
    erreurs = {}
    for _, ligne in tableau.iterrows():
        erreurs.setdefault(nom_court(ligne["compteur"]), {})[ligne["modèle"]] = int(ligne["MAE"])
    return dict(sorted(erreurs.items()))   # Place de Bretagne à gauche


def tracer(erreurs, titre, fichier):
    """Un panneau par compteur (échelles différentes : ~2 700 et ~1 000
    vélos par jour), une barre par modèle, la valeur au bout."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(next(iter(erreurs.values()))) + 1.8))
    for ax, (compteur, valeurs) in zip(axes, erreurs.items()):
        modeles = list(valeurs)
        barres = ax.barh(modeles, list(valeurs.values()), color=COULEURS[compteur], height=0.62)
        for barre, v in zip(barres, valeurs.values()):
            ax.text(v + max(valeurs.values()) * 0.015, barre.get_y() + barre.get_height() / 2,
                    f"{v}", va="center", color=TEXTE, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(valeurs.values()) * 1.15)
        ax.set_title(compteur, loc="left", color=TEXTE, fontsize=12)
        ax.set_xlabel("Erreur moyenne (vélos par jour)", color=TEXTE_SECONDAIRE)
        ax.grid(axis="x", color=GRILLE, lw=0.6)
        ax.set_axisbelow(True)
        for cote in ["top", "right", "left"]:
            ax.spines[cote].set_visible(False)
        ax.tick_params(colors=TEXTE_SECONDAIRE, length=0, labelsize=11)
    fig.suptitle(titre, x=0.01, ha="left", color=TEXTE, fontsize=13)
    fig.tight_layout()
    fig.savefig(fichier, dpi=200)
    plt.close(fig)


def main():
    DOSSIER_FIGURES.mkdir(exist_ok=True)
    tracer(lire_erreurs("erreurs_validation.csv"),
           "Validation (juillet 2024 à juin 2025) : erreur de chaque modèle",
           DOSSIER_FIGURES / "erreurs_validation.png")
    tracer(lire_erreurs("erreurs_test.csv"),
           "Test (juillet 2025 à juillet 2026) : erreur des modèles retenus",
           DOSSIER_FIGURES / "erreurs_test.png")
    print("Graphiques enregistrés : figures/erreurs_validation.png, figures/erreurs_test.png")


if __name__ == "__main__":
    main()
