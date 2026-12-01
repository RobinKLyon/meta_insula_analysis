# Méthodes du pipeline PBLT

## Signal, époques et positions

Le montage soustrait le signal du contact N à celui de N+1 sur la même tige, avant la transformation spectrale. Les deux canaux doivent être identifiés comme SEEG utilisables. Les époques sont centrées sur l’échantillon de feedback du BIDS. Le rapprochement avec beh.tsv enrichit les essais grâce aux séquences de codes concordantes et conserve les codes BIDS pour la classification.

| Code interne | Feedback |
| --- | --- |
| 0 | Gain manqué, 0 |
| 1 | Perte, −1 |
| 2 | Gain, +1 |
| 3 | Perte évitée, 0 |

Les tapers DPSS sont ceux du calcul multitaper MNE conservé dans **src/spectral.py**. Le YAML décrit le pas temporel, la grille de fréquences, les cycles aux basses fréquences, la durée de fenêtre aux hautes fréquences, le lissage et la fréquence de resampling. La puissance peut être conservée en V² ou écrite en dB re 1 µV². Le spectre tient compte de la fréquence de Nyquist de l’acquisition d’origine, y compris après resampling.

La coordonnée vient en priorité du bipôle natif, puis du milieu des contacts, puis des coordonnées de contacts du classeur. Chaque dérivé enregistre cette provenance. Dans **julich_contact**, le contact insulaire peut définir la position et le label de la paire. Le BIDS actuel indique des coordonnées cartésiennes en millimètres et un gabarit MNI d’origine indéterminé. La parcellation utilise l’espace MNI du Jülich-Brain. La figure projette ces coordonnées vers les vertices insulaires fsLR et conserve la distance de projection.

## Puissance intégrée et catégories de réponse

La correction de baseline précède l’intégration. Avec **raw**, la puissance sauvegardée est intégrée directement. Avec **div** et **log_div**, la puissance en dB revient en échelle linéaire avant le calcul du rapport. Une intégration trapézoïdale en fréquence est normalisée par la largeur nominale de la bande, puis une deuxième intégration trapézoïdale utilise la fenêtre d’intérêt. La génération de référence utilise **0–1 s, raw, dB**.

Pour chaque bipôle et bande, les tests de Mann–Whitney bilatéraux comparent gain contre gain manqué, perte contre perte évitée et gain contre perte. La correction Benjamini–Hochberg est appliquée entre bandes au sein d’un bipôle pour chaque contraste. Une réponse est positive ou négative selon le signe de la différence de médianes après sélection par la p-value ajustée. La combinaison gain et perte définit les catégories gain seul, perte seule, les deux à préférence gain, les deux à préférence perte, les deux sans préférence significative et aucune réponse significative.

### Barplots et Fisher

Chaque barplot simple affiche, par bande et région, les pourcentages de sites à réponse positive et négative parmi les sites ayant les essais requis pour ce contraste. La couleur sombre signale un test exact de Fisher significatif pour le signe et la bande. Le tableau 2×2 oppose dorsal et ventral et croise les sites répondant dans le sens considéré avec les autres sites testés. Fisher est bilatéral. Le seuil historique est 0,05 sans correction supplémentaire entre bandes. Le YAML permet d’appliquer une correction à cette famille de tests. Le postérieur est affiché en clair et les tests utilisent les deux régions antérieures. Les CSV incluent le nombre testé par région, les nombres de répondants, l’odds ratio et les deux p-values.

Les barplots empilés affichent les catégories conjointes séparément par signe, avec la palette d’origine. Leur dénominateur est la population ayant les deux comparaisons gain et perte dans la bande. Le Fisher par bande compte des sites. Le regroupement intra-patient est pris en compte dans les modèles mixtes.

## Cartes de t, fenêtres temporelles et courbes de réponse

Les cartes spectrales du premier module calculent le t de Welch par site entre deux conditions avant l’agrégation. Le paramètre de pondération contrôle l’unité de moyenne. Avec la pondération par patient, les cartes sont d’abord moyennées entre les sites d’un patient, puis entre les patients. Avec la pondération par site, les sites disponibles contribuent à poids égal. Le nombre de contributions valides est sauvegardé par cellule.

**temporal_response_categories** intègre la puissance de chaque essai dans une succession de fenêtres. Les modes interval et cumulative traitent respectivement des fenêtres de largeur fixe et des fenêtres progressives à partir de 0. Les tests et catégories sont recalculés pour chaque fenêtre. La correction BH groupe les fenêtres testées par site, bande et contraste dans cette exécution. Les courbes reproduisent les effectifs par catégorie et le lissage facultatif de l’ancien code.

**tfr_power_by_response_category** conserve le calcul historique. Les catégories proviennent des tests sur la fenêtre d’intégration, puis le t de Welch est calculé à chaque point temporel pour les événements +1 et −1. La référence historique de ces deux courbes est le code 0, gain manqué. Les tests temporels de perte et les barplots de perte utilisent le code 3, perte évitée. Les courbes agrègent les t par site avec leur erreur standard et indiquent la fenêtre d’intégration.

## Modèles mixtes

L’interaction d’intérêt est la pente de réponse ventrale moins dorsale. Le modèle historique par bande ajuste les effets régionaux et l’interaction avec le feedback, avec des effets fixes par site et un intercept aléatoire patient. Le modèle secondaire de pentes ajoute les interactions site–feedback. Le modèle conjoint estime les effets **bande × feedback × région** sur toutes les bandes et les quatre codes. Il inclut le patient et les composantes de variance associées au site, au site × bande, au site × feedback et à l’essai.

Les deux modèles produisent des contrastes de gain, de perte et de gain contre perte. Le nom historique **loss_zero_vs_minus1** conserve l’orientation 0 − (−1) dans les modèles. Les barplots de perte, les catégories et les cartes t définissent la direction (−1) − 0. Pour une même comparaison, les p-values bilatérales sont invariantes à cette inversion. Les graphiques standardisés divisent par l’écart-type de bande de l’ajustement. Les intervalles, estimations, p-values ajustées et diagnostics sont écrits pour les deux modèles.

## Cartes insulaires et désaccords

Les vues fusionnées reportent les deux hémisphères sur une surface commune. Les catégories utilisent la palette historique. Pour une vue en t, la couleur est le t de Welch gain contre perte sur les mesures intégrées. La colonne nommée **t_value** dans l’export CSV historique à sept champs encode le contraste médian de la catégorie. Les exports détaillés indiquent aussi **overall_t**. [Lecture des tableaux de désaccords](README_DESACCORDS.md)
