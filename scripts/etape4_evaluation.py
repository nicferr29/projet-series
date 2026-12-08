# -*- coding: utf-8 -*-
"""
ETAPE 4 : EVALUER
-----------------
Méthodologie du cours (p. 109), étape 4 : l'examen final, sur la période de
TEST (à partir du 1er juillet 2025), qu'aucun modèle n'a vue jusqu'ici.

Modèles retenus à l'étape 3 :
- le naïf « même jour la semaine précédente » (la référence) ;
- le random forest et le RNN (les deux meilleurs sur la validation) ;
- Chronos-3 en zero-shot.

Le choix des modèles est fait : la validation n'a plus besoin de rester à
part. Les modèles sont donc réentraînés sur train + validation, pour
profiter de l'année la plus récente. La normalisation reste celle de
l'étape 1 (calculée sur le train) : c'est juste un changement d'échelle.

On mesure :
- la MAE et la RMSE, comme à l'étape 3 ;
- le biais = erreur moyenne avec son signe. Négatif : le modèle prévoit
  trop peu en moyenne (par exemple s'il rate la hausse de Place de
  Bretagne).
"""

import matplotlib.pyplot as plt
import pandas as pd

from etape1_preparation import DOSSIER_FIGURES, preparer_donnees
from etape2_reference import (ajouter_lags, enregistrer_erreurs, evaluer,
                              prevision_meme_jour_semaine_precedente,
                              prevision_random_forest)
from etape3_modeles import modele_rnn, prevision_chronos, prevision_reseau

PERIODE_TEST = "test"


def biais(donnees, colonnes):
    """Erreur moyenne (prévision - réel), avec son signe, sur les jours de
    test où toutes les prévisions existent."""
    test = donnees[donnees["periode"] == PERIODE_TEST].dropna(subset=["passages"] + colonnes)
    lignes = []
    for nom, g in test.groupby("compteur_nom"):
        ligne = {"compteur": nom, "vélos réels par jour": g["passages"].mean()}
        for colonne in colonnes:
            ligne[colonne] = (g[colonne] - g["passages"]).mean()
        lignes.append(ligne)
    return pd.DataFrame(lignes).round(0)


def tracer_test(donnees, fichier):
    """Réel et prévision du RNN sur l'année de test, un graphique par
    compteur. Les trous sont les jours sans comptage fiable."""
    couleurs = {"Bretagne": "#257de0", "Isly": "#f47230"}
    test = donnees[donnees["periode"] == PERIODE_TEST]
    groupes = list(test.groupby("compteur_nom"))
    fig, axes = plt.subplots(len(groupes), 1, figsize=(12, 3.3 * len(groupes)), sharex=True)
    for ax, (nom, g) in zip(axes, groupes):
        couleur = next(c for cle, c in couleurs.items() if cle in nom)
        ax.plot(g["date"], g["passages"], color="#8a8a8a", lw=1.1, label="réel")
        ax.plot(g["date"], g["RNN"], color=couleur, lw=1.1, label="prévision du RNN (la veille)")
        ax.set_title(nom, loc="left", color="#191919", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Vélos par jour", color="#666666")
        ax.grid(axis="y", color="#d9d9d9", lw=0.6)
        ax.set_axisbelow(True)
        for cote in ["top", "right"]:
            ax.spines[cote].set_visible(False)
        ax.tick_params(colors="#666666")
        ax.legend(loc="lower left", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("Étape 4 : prévision à 1 jour du RNN sur l'année de test",
                 x=0.01, ha="left", color="#191919", fontsize=12)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    plt.close(fig)


def main():
    donnees, stats_passages = preparer_donnees()

    # Entraînement final : la validation rejoint le train.
    donnees["periode"] = donnees["periode"].replace({"validation": "train"})
    dates = donnees.groupby("periode")["date"].agg(["min", "max"])
    for periode, (debut, fin) in dates.iterrows():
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
    print("Négatif = le modèle prévoit trop peu en moyenne.\n")
    tableau_biais = biais(donnees, colonnes)
    print(tableau_biais.to_string(index=False))

    # Un seul fichier pour le test : MAE, RMSE, MAE en % et biais.
    biais_long = tableau_biais.melt(id_vars="compteur", value_vars=colonnes,
                                    var_name="prévision", value_name="biais")
    enregistrer_erreurs(erreurs.merge(biais_long, on=["compteur", "prévision"]),
                        "erreurs_test.csv")

    DOSSIER_FIGURES.mkdir(exist_ok=True)
    tracer_test(donnees, DOSSIER_FIGURES / "etape4_test.png")
    print("\nGraphique : figures/etape4_test.png")


if __name__ == "__main__":
    main()
