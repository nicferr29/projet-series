# Présentation : prévoir les vélos à Rennes

13 diapos, environ 12 minutes. Pour chaque diapo : le titre, le texte à mettre à l'écran (court), le graphique à insérer (dans le dossier `figures/` du projet) et ce qu'il faut dire à l'oral.

**Fil rouge : on sait prévoir les vélos du lendemain à environ 10 % près (étapes 1 à 4), et les données expliquent l'usage du vélo (étape 5).**

Conseils de mise en forme :
- Un message par diapo : le titre est la conclusion, pas le sujet (« Les petits modèles gagnent » plutôt que « Résultats »).
- Le graphique prend la plus grande partie de la diapo ; 3 puces maximum à côté.
- Couleurs à garder partout : **bleu = Place de Bretagne**, **orange = Rue d'Isly**.

---

## 1. Titre

**À l'écran :** Prévoir le nombre de vélos à Rennes · Place de Bretagne et Rue d'Isly · novembre 2022 à juillet 2026 · noms, cours, date

**Graphique :** aucun (une photo d'un compteur ou d'une piste si vous en avez une)

**À dire :** « Nous avons voulu prévoir combien de vélos passeront demain devant deux compteurs de Rennes, et comprendre ce qui fait varier ce nombre. »

---

## 2. Les données : 2 compteurs, 3,5 ans, météo et calendrier

**À l'écran :**
- Vélos par jour à 2 compteurs (environ 2 700 et 1 000 vélos par jour)
- + météo (température, pluie, vent) + calendrier (week-end, fériés, vacances, grèves)
- Pannes retirées · découpage train / validation / test dans l'ordre du temps

**Graphique :** `figures/etape1_donnees.png`

**À dire :**
- On commence le 10 novembre 2022, premier jour avec la météo.
- 24 jours « à 0 vélo » à Place de Bretagne sont des pannes du capteur, pas de vrais zéros : on les a retirés. Pareil pour 84 journées incomplètes à Rue d'Isly.
- Le test (juillet 2025 à juillet 2026) n'est utilisé qu'une seule fois, à la fin : c'est l'examen final des modèles.

---

## 3. La méthode du cours, en 5 étapes

**À l'écran :** 5 cases reliées par des flèches : Préparer → Référence → Modéliser → Évaluer → Conclure

**Graphique :** à faire dans PowerPoint (Insertion → SmartArt → Processus)

**À dire :**
- On suit la méthode de la page 109 du cours.
- Normalisation calculée sur le train seulement, pour ne rien laisser fuir du futur.
- Chaque modèle doit battre une référence simple, sinon il ne sert à rien.

---

## 4. Les petits modèles font mieux que les gros

**À l'écran :**
- Référence naïve (même jour la semaine précédente) : 19 % d'erreur
- Random forest et RNN : environ 2 fois moins d'erreur
- LSTM, CNN, TCN : plus gros, moins bons

**Graphique :** `figures/erreurs_validation.png`

**À dire :**
- Erreur moyenne en vélos par jour sur la période de validation, mêmes jours pour tous.
- Le TCN fait aussi mal que le naïf.
- Chronos-3 est un modèle déjà entraîné par Amazon : sans aucun apprentissage et sans météo, il est presque au niveau des meilleurs.

---

## 5. Pourquoi : peu de données, donc petit modèle

**À l'écran :** un tableau

| Modèle | Paramètres | Ce qu'il voit |
|---|---|---|
| Random forest | 300 arbres | lags + météo + calendrier |
| RNN | ~8 000 | 14 jours + météo du lendemain |
| LSTM | ~31 000 | idem |
| TCN | ~92 000 | idem |

**Graphique :** aucun, le tableau suffit

**À dire :**
- On n'a qu'environ 1 000 fenêtres d'entraînement. Plus un modèle a de paramètres, plus il apprend du bruit.
- Le LSTM est fait pour une mémoire très longue, alors que 14 jours suffisent ici. Le TCN est conçu pour voir 127 jours, et il n'en reçoit que 14.
- La pluie est comptée de 7 h à 19 h, aux heures où l'on roule : l'erreur baisse de 14 à 18 % les jours de pluie.

---

## 6. Sur le test : 12 % et 8 % d'erreur avec le RNN

**À l'écran :**
- RNN : 12 % d'erreur à Place de Bretagne, 8 % à Rue d'Isly
- −43 % d'erreur par rapport au naïf
- Le random forest rate la hausse de Place de Bretagne

**Graphique :** `figures/erreurs_test.png`

**À dire :**
- Le test, c'est une année que les modèles n'ont jamais vue.
- À Place de Bretagne, le random forest prévoit 186 vélos de trop peu par jour : un arbre ne sait pas répondre au-delà des valeurs vues pendant l'entraînement, et le trafic les a dépassées.
- On retient le RNN. Chronos-3 est une bonne solution de secours, sans entraînement.

---

## 7. La prévision suit le rythme, mais reste sous les pics

**À l'écran :**
- Le RNN suit la semaine et le creux de Noël
- Il sous-estime les jours exceptionnels (jusqu'à environ 5 800 vélos)

**Graphique :** `figures/etape4_test.png`

**À dire :**
- Gris = réel, couleur = prévision faite la veille.
- Les pics d'octobre-novembre 2025 et de juin 2026 dépassent tout ce que le modèle a vu : c'est de là que vient son biais (−101 vélos par jour).
- Les trous : le RNN a besoin de 14 jours de comptage consécutifs.

---

## 8. Mardi et septembre sont les plus chargés

**À l'écran :**
- Le dimanche : deux fois moins de vélos qu'un jour moyen
- Creux en janvier et en août, pic à la rentrée de septembre

**Graphique :** `figures/etape5_saisonnalite.png`

**À dire :**
- 100 = un jour normal pour ce compteur. On compare au niveau moyen de l'année autour, ce qui retire la tendance.
- Place de Bretagne chute plus fort le week-end et en hiver : c'est plutôt un axe domicile-travail.

---

## 9. Fériés et dimanches : moitié moins de vélos

**À l'écran :**
- Jour férié : −59 % · dimanche : −54 % · samedi : −26 %
- Vacances scolaires : −24 %
- Grèves nationales : pas d'effet visible

**Graphique :** `figures/etape5_calendrier.png` (en option, `figures/etape5_vacances.png` : Noël est la période la plus creuse, −46 %)

**À dire :**
- Chaque type de jour est comparé à un jour de semaine normal du même mois, pour ne pas confondre l'effet des vacances avec celui de la saison.
- Les grèves ne portent que sur une quinzaine de jours : on ne peut pas conclure.

---

## 10. Des pointes à 8 h et 18 h : un usage domicile-travail

**À l'écran :**
- 385 vélos à 8 h à Place de Bretagne
- 37 % du trafic dans les 4 heures de pointe
- Le week-end, le pic se déplace vers 11 h

**Graphique :** `figures/etape5_heures.png` (en option, `figures/etape5_heures_mois.png` : les pointes ne bougent pas avec le coucher du soleil)

**À dire :**
- Ce sont les horaires de travail qui fixent les pointes, pas la lumière : en hiver, la pointe du soir se fait de nuit.
- Rue d'Isly est plus étalée sur la journée.

---

## 11. Plus il pleut, moins on roule

**À l'écran :**
- Pluie faible : −8 % · modérée : −17 % · forte : −27 %

**Graphique :** `figures/etape5_pluie.png`

**À dire :**
- On compte la pluie de 7 h à 19 h, et on compare à un jour sec de même jour de la semaine et de même mois.
- Un jour de forte pluie est souvent aussi venteux et frais : l'effet mesuré est celui du mauvais temps en général.

---

## 12. Place de Bretagne a bondi, Rue d'Isly est stable

**À l'écran :**
- Place de Bretagne : +16 % en 2025-26 (environ 2 750 vélos par jour)
- Rue d'Isly : stable, environ 1 000

**Graphique :** `figures/etape5_tendance.png`

**À dire :**
- Le bond se fait en deux mois, en octobre-novembre 2025. Les données ne disent pas pourquoi : nouvel aménagement, report de trafic depuis une autre rue, ou compteur changé.

---

## 13. Conclusion : le RNN pour prévoir, Place de Bretagne à renforcer

**À l'écran :**
- Prévision à 1 jour : RNN, 8 à 12 % d'erreur
- Ce qui compte : le jour de la semaine, le calendrier, la pluie aux heures de vélo
- Axe à renforcer : Place de Bretagne (2,7 fois plus de vélos, pointes 3,4 fois plus fortes, en hausse)
- Limites : capacité des pistes inconnue, cause du bond à expliquer, RNN sensible à sa graine aléatoire

**Graphique :** aucun

**À dire :** « Merci, avez-vous des questions ? »

---

## Questions probables du jury (et réponses)

- **Pourquoi ne pas avoir pris le LSTM, qui est plus puissant ?** Il est plus gros pour peu de données, et sa mémoire longue ne sert pas sur 14 jours. Il fait moins bien que le RNN (283 contre 253 sur la validation).
- **Le RNN est-il vraiment meilleur que le random forest ?** Sur la validation, ils sont à égalité. Sur le test, le RNN gagne à Place de Bretagne parce que le random forest ne suit pas la hausse. Le résultat du RNN varie d'environ 25 vélos par jour selon sa graine aléatoire.
- **Comment avez-vous évité la triche ?** Découpage dans l'ordre du temps, normalisation calculée sur le train seulement, test utilisé une seule fois, météo du jour à prévoir considérée comme une prévision météo disponible la veille.
- **La météo du lendemain, on ne la connaît pas vraiment ?** C'est vrai : on utilise la météo réellement observée, donc nos erreurs sont un peu optimistes. En vrai, il faudrait utiliser une prévision météo.
- **Pourquoi Chronos-3 est-il si bon sans météo ?** Il a appris sur des milliers de séries ce qu'est un cycle hebdomadaire. Il suit aussi la hausse, puisqu'il lit tout l'historique récent.
