# -*- coding: utf-8 -*-
"""
GRAPHIQUES POUR LA PRESENTATION
-------------------------------
Les erreurs des modèles en barres, pour les diapos. Les chiffres sont ceux
affichés par etape3_modeles.py (validation) et etape4_evaluation.py (test),
avec la pluie de 7 h à 19 h. Relancer ces scripts et recopier les MAE ici
si les données changent.

Enregistre presentation/04_erreurs_validation.png et
presentation/06_erreurs_test.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt

DOSSIER = Path(__file__).resolve().parent.parent / "presentation"
COULEURS = {"Place de Bretagne": "#257de0", "Rue d'Isly": "#f47230"}
TEXTE, TEXTE_SECONDAIRE, GRILLE = "#191919", "#666666", "#d9d9d9"

# MAE en vélos par jour (mêmes jours pour tous les modèles).
VALIDATION = {
    "Place de Bretagne": {"Naïf": 440, "Random forest": 249, "RNN": 253, "LSTM": 283,
                          "CNN": 318, "TCN": 474, "Chronos-3": 261},
    "Rue d'Isly": {"Naïf": 173, "Random forest": 91, "RNN": 89, "LSTM": 121,
                   "CNN": 117, "TCN": 174, "Chronos-3": 98},
}
TEST = {
    "Place de Bretagne": {"Naïf": 588, "Random forest": 394, "RNN": 335, "Chronos-3": 331},
    "Rue d'Isly": {"Naïf": 155, "Random forest": 79, "RNN": 85, "Chronos-3": 90},
}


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
    DOSSIER.mkdir(exist_ok=True)
    tracer(VALIDATION, "Validation (juillet 2024 à juin 2025) : erreur de chaque modèle",
           DOSSIER / "04_erreurs_validation.png")
    tracer(TEST, "Test (juillet 2025 à juillet 2026) : erreur des modèles retenus",
           DOSSIER / "06_erreurs_test.png")
    print("Graphiques enregistrés dans", DOSSIER)


if __name__ == "__main__":
    main()
