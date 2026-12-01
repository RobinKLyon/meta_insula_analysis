# Lire les désaccords anatomiques

L’audit rapproche les cohortes par **site_id** et compare la présence du bipôle, son label et sa coordonnée. Les réponses proviennent d’un calcul unique par bipôle et bande à partir des dérivés BIDS. Le périmètre par défaut est dorsal et ventral. Les sites pINS font partie de la cohorte Excel postérieure et figurent dans les cartes complètes. Pour étendre l’audit au postérieur, ajouter **posterior** à **comparisons.regions** dans le YAML des analyses.

## Méthodes comparées

- **julich** attribue le label de la position bipolaire selon le Jülich-Brain.
- **excel** sélectionne les bipôles dont le contact positif est dans aINS ou pINS. Les labels dorsal et ventral d’aINS viennent de l’annotation Jülich du classeur, complétée par l’export archivé. pINS désigne le postérieur.
- **julich_contact** permet au contact insulaire de définir le label et la position de la paire lorsque le second contact est hors insula selon la règle du YAML TFR.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| overlap.csv | Une ligne par paire de méthodes et les effectifs de sites uniques. |
| sites_et_reponses.csv | Tous les bipôles dans le périmètre de chaque paire, avec leurs réponses par bande. |
| desaccords_bipoles_julich_roi_excel.csv | Sous-ensemble présentant un désaccord de présence, région ou position. |
| README.md | Effectifs calculés pour le jeu de données et les paramètres de cette exécution. |
| comparaison_<bande>_<signe>.png | Vue fusionnée des bipôles impliqués dans au moins un désaccord, avec un panneau par méthode. |
| fig et data | Panneaux individuels et tables des points qui ont été visualisés. |

Les cartes **comparisons/fig/insula** montrent les cohortes complètes. Les cartes de **comparisons/desaccords** montrent seulement les bipôles concernés par l’audit. Leurs panneaux utilisent la région et la position propres à chaque méthode.

## Colonnes du CSV

| Champ | Signification |
| --- | --- |
| site_id, patient, positive, negative | Identifiant stable du bipôle, patient BIDS et contacts du montage N+1 − N. |
| method_a, method_b | Deux méthodes rapprochées sur cette ligne. |
| position_a, position_b | Sous-régions retenues pour chaque méthode dans le périmètre de l’audit. Un champ vide indique une absence dans le périmètre. |
| X_a, Y_a, Z_a et X_b, Y_b, Z_b | Coordonnées MNI en millimètres pour chaque méthode. |
| coordinate_source_a, coordinate_source_b | Origine des coordonnées, incluant le BIDS, le milieu des contacts ou le recours au classeur. |
| anchor_contact_a, anchor_contact_b | Contact monopolaire qui fournit la position si la règle du contact mixte s’applique. |
| label_source_a, label_source_b | Origine du label, incluant le classeur, un export Jülich ou l’atlas. |
| roi_excel_region, bipole_label, bids_localization_source | Feuille ROI du contact positif, label de la position bipolaire et provenance BIDS de la localisation. |
| distance_mm | Distance euclidienne entre les deux positions du site commun. |
| disagreement | only_a et only_b pour une présence unique, region pour deux régions différentes, position pour une région commune et une distance supérieure à 10⁻⁶ mm. |
| band, gain_response, loss_response, overall_response | Bande et directions des trois comparaisons. |
| positive_category, negative_category | Catégories affichées dans les cartes et barplots. |
| p_raw_*, p_fdr_*, n_* | Résultats par site et bande, p-values et effectifs des essais. |

Le CSV est délimité par des points-virgules et contient une ligne par bipôle, paire de méthodes et bande. Les effectifs de **overlap.csv** comptent des bipôles uniques, indépendamment des répétitions par bande.

## Régénération

Depuis **pblt_insula_analysis**, exécuter le module **intermediate_to_analysis.run**. Avec des données intermédiaires déjà calculées, **--only responses** reconstruit les CSV et le README. **--only insula** reconstruit ensuite les panneaux. [Guide d’exécution](README.md) · [Méthodes](README_THEORIQUE.md)
