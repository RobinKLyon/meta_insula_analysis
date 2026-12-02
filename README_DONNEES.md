# Cycle de vie des données et réutilisation des analyses

Le pipeline lit le BIDS indiqué dans `paths.bids` dans [config.yaml](config.yaml). Pour PBLT, les dérivés sont sous `E:/DATA_PBLT_BIDS_intranat/derivatives/pblt-insula/`. Les exemples de fits et l’analyse annexe sont sous `outputs/` dans `meta_insula_analysis`. Ces dossiers contiennent des données locales et doivent être archivés selon les règles de stockage du projet.

## Données sauvegardées à chaque étape

| Étape | Fichiers | Réutilisation |
| --- | --- | --- |
| Inventaire | `recordings.tsv`, tables de bipôles et d’événements `*_desc-pbltbipoles_sites.tsv` et `*_desc-pbltepochs_events.tsv` | Elles tracent les runs inventoriés, les sites et les essais retenus ou exclus. `selected_sites.tsv` donne la cohorte par méthode de localisation. |
| TFR et SEEGMA par essai | Un `*_desc-pbltbipolar_tfr.h5` par run | Le HDF5 conserve `power` avec les axes essai, site, fréquence et temps. Il contient les identifiants `trial_id`, `site_id`, l’échantillon d’ancrage, la condition et son code brut. Le groupe `specparam` contient, s’il est demandé, l’exposant, l’offset, les valeurs périodiques, le R² et l’indicateur de validité par essai et bipôle. |
| Manifeste des dérivés | `tfr_manifest.json` | Il lie les HDF5 à la configuration, aux sources BIDS, à la sélection et à l’audit de chaque run. Une exécution indique notamment si un run a été calculé, repris ou complété. |
| Tables intermédiaires | `intermediate_data/<variante>/{trials.tsv.gz,sites.tsv,counts.tsv,metadata.json}` | `trials.tsv.gz` contient une ligne par paire `(trial_id, site_id)`. `sites.tsv` rattache les coordonnées et régions à chaque méthode. Un même site physique peut appartenir à plusieurs sélections anatomiques. `counts.tsv` donne les effectifs par région et condition. |
| Statistiques temps-fréquence | `*_desc-pbltwelch_stats.h5` par patient et `group/tfr/` | Les HDF5 contiennent les cartes et tests par site. `group/tfr/` regroupe les cartes, tableaux et figures de groupe, avec la pondération et les réglages de contraste. |
| Analyses finales | `group/analysis/<variante>/` | Les tests par site sont dans `site_responses.tsv`. Chaque sélection anatomique a ses tableaux, figures, diagnostics LMM et logs. `comparisons/` rassemble les comparaisons entre sélections. `config.json` indique les réglages effectifs et la provenance. |
| Figures d’ajustement | `paths.fit_examples` | Les PNG, TSV et métadonnées permettent de retrouver les essais, les paramètres SEEGMA et leurs résultats. |
| Analyse annexe sur la tâche entière | `paths.output` | `fenetres_runs.tsv` trace les portions de signal utilisées. `fits_sites.tsv` et `spectres.tsv.gz` contiennent les fits et courbes d’un spectre moyen de tâche par site. Les cartes et corrélations exploitent ces résultats et les t-values de la variante désignée par `analysis.response_variant`. |

Les profils `tfr_integration` et `seegma_integration` lisent les mêmes HDF5 quand leurs réglages spectraux correspondent. Le premier calcule ses valeurs de bande à partir des TFR. Le second place les valeurs des pics SEEGMA dans les mêmes colonnes de bande. Les deux peuvent inclure l’exposant et l’offset par essai. `metadata.json` donne la source des bandes, les colonnes exportées et les réglages utiles à l’interprétation. Le profil `tfr_only` utilise les dossiers sans sous-dossier de variante. `aperiodic_analysis` lit les tables de `tfr_integration` et publie ses résultats dans `outputs/seegma_aperiodic_analysis/`.

Les analyses finales font la jointure entre essais, sites et réponses à partir de `site_id`. Les libellés, codes et contrastes viennent du JSON de la tâche. Avec `measures: all`, les tests par site, barplots et modèles prennent toutes les mesures déclarées dans les tables intermédiaires. Les traces temporelles lisent les axes des TFR. Les mesures manquantes sont écrites `n/a` dans les tables, avec `specparam_fit_ok` et le R² lorsqu’un fit a été demandé.

## Signatures et publication

Une signature est une empreinte SHA-256 des entrées utiles au calcul. Les métadonnées de fichiers incluent le chemin, la taille et la date de modification précise. Le cache vérifie ces métadonnées sans relire intégralement les enregistrements bruts et les tableaux HDF5 volumineux.

- **Par run.** La signature HDF5 `signature` prend en compte l’algorithme TFR, la version de MNE, les réglages d’époque et de TFR, les versions des fichiers sources et la liste des essais. Le pipeline vérifie les jeux de données attendus ainsi que la couverture de la sélection. Il peut reprendre la puissance existante pour compléter les bipôles ou les fits. Le groupe `specparam` a sa propre signature, calculée avec les réglages du modèle et l’identité du moteur SEEGMA/specparam. Lors d’une modification du calcul numérique, mettre à jour l’identifiant d’algorithme correspondant dans `tfr.py` ou `spectral_features.py`.
- **Manifeste amont.** `signature` correspond à la préparation complète. `settings` regroupe les paramètres, la tâche et les localisations. `raw_signature` couvre les enregistrements et les fichiers associés détectés, les événements, les tables de canaux et de comportement, les classeurs ROI et l’exécutable de l’atlas. `derivatives_signature` couvre le fichier des sites sélectionnés et les HDF5 publiés. Un appel normal peut reprendre directement le manifeste quand ces contrôles concordent. Les manifestes historiques sont lisibles avec `--from-derivatives` et les vérifications disponibles. Un appel normal ajoute les nouvelles signatures au manifeste.
- **Tables, statistiques et figures.** Chaque étape enregistre son empreinte et la liste de ses fichiers dans `.cache/<étape>.json` à côté des résultats. L’empreinte porte sur les entrées, les réglages utilisés et la version du code et des bibliothèques. La réutilisation exige une signature identique et des fichiers de sortie présents avec leurs métadonnées enregistrées. `--only` a son propre marqueur par famille et par dossier d’analyse. Quand deux commandes modifient une sortie commune, ses métadonnées invalident le marqueur de l’autre commande au prochain contrôle.
- **Annexe SEEGMA.** `.cache/whole_task_fits.json` suit les spectres et les paramètres globaux. `.cache/whole_task_reports.json` suit les cartes et corrélations. Une mise à jour des t-values relance les rapports à partir des fits sauvegardés.

Les marqueurs sont publiés à la fin de l’étape. Une interruption avant la publication entraîne une reprise de l’étape au prochain appel. Les HDF5 et les tables partagées sont publiés par remplacement de fichiers temporaires. Un verrou d’écriture protège chaque dossier de cache pendant sa mise à jour et se libère à la fin du processus. Les diagnostics de modèles individuels font partie des résultats lorsque l’analyse arrive à son terme.

## Reprendre, comparer et archiver

Avec le Python d’analyse, depuis `meta_insula_analysis`.

```powershell
& $python -B -m scripts.run_pipeline --profile tfr_integration
& $python -B -m scripts.run_pipeline --profile seegma_integration --reuse-tfr
& $python -B -m intermediate_to_analysis.run --profile tfr_integration --only models
& $python -B -m supp_analyses.whole_task_aperiodic
```

Le lancement normal vérifie les sources BIDS et peut actualiser le manifeste. `--reuse-tfr` et `--from-derivatives` repartent des HDF5 enregistrés et vérifient leur compatibilité avec le profil demandé. Si le signal, les événements, les réglages de TFR ou les paramètres SEEGMA changent, l’appel normal réévalue le cache et recalcule ce qui est nécessaire. Un changement de mesure ou de fenêtre d’intégration peut suffire à invalider la table intermédiaire. Un changement de contraste statistique invalide les résultats concernés.

Une sortie supprimée ou remplacée invalide le marqueur qui la référence. Pour refaire volontairement une famille de rapports avec les mêmes entrées, retirer le fichier `.cache/<étape>.json` de cette famille, puis relancer sa commande. Les sorties en cours et les journaux sont complétés dans leurs dossiers habituels. Le marqueur décrit les fichiers produits lors de l’exécution signée. Les sorties plus anciennes portant d’autres noms peuvent rester physiquement sur disque.

Le cache conserve la version courante de chaque fichier à son emplacement. Pour garder une version précise, copier ensemble le dossier de résultats, son dossier `.cache`, les métadonnées, la configuration et le manifeste correspondants. Les marqueurs gardent les chemins de l’exécution qui les a produits. Un déplacement du dossier de résultats déclenche une nouvelle validation. Conserver les HDF5 sources si cette version doit permettre de refaire les analyses sans réextraire le signal. Les deux profils d’intégration ont des emplacements dédiés pour conserver leurs tables et leurs rapports côte à côte.
