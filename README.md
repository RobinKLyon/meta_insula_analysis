# Pipeline PBLT de l’insula à partir de BIDS

Le dossier **src** contient le calcul spectral, les tests, les modèles et les fonctions de figure repris du projet historique. `scripts.run_pipeline` enchaîne les deux étapes avec le profil choisi dans le fichier de configuration commun. [Méthodes et conventions](README_THEORIQUE.md) · [Cycle de vie des données et signatures de cache](README_DONNEES.md) · [Lire les désaccords](README_DESACCORDS.md).
Pour le scatter de la réponse de chaque plot dans l'insula, le script utilise https://github.com/RobinKLyon/insula_plotter_visualisation.git . 

## Lancer le pipeline

Depuis **meta_insula_analysis**, avec le Python qui dispose de MNE, pandas, SciPy, h5py, statsmodels, Matplotlib et PyYAML. Les profils avec ajustement spectral utilisent aussi `specparam`. Le fichier commun indique les exécutables pour la parcellation avec siibra et pour les surfaces avec nibabel et Pillow. Les XLSX requièrent openpyxl.

~~~powershell
$python = 'C:/Users/Robin/anaconda3/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

& $python -B -m scripts.run_pipeline
~~~

`paths.bids` pointe vers **E:/DATA_PBLT_BIDS_intranat**. Les localisations proviennent des tables d’électrodes BIDS écrites par Gin2BIDS. Le profil courant est `tfr_integration`. `seegma_integration` utilise les pics ajustés pour les valeurs par bande. `tfr_only` calcule les intégrales TFR seules et `aperiodic_analysis` sélectionne l’exposant et l’offset pour les analyses. [Configuration commune](config.yaml)

Pour changer de profil, modifier `profile` dans le YAML ou passer `--profile` à la commande. Les deux étapes peuvent aussi se lancer séparément.

~~~powershell
& $python -B -m bids_to_analysis_tfr.run --profile tfr_integration
& $python -B -m intermediate_to_analysis.run --profile tfr_integration
~~~

- **--from-derivatives** repart des TFR enregistrées. Les tables et les analyses déjà valides sont réutilisées. La forme courte **scripts.run_pipeline --reuse-tfr** enchaîne les deux étapes sur ce cache.
- **--through events**, **--through tfr** et **--through intermediate** arrêtent la première commande à une étape précise.
- **--only responses**, **--only models**, **--only temporal** et **--only insula** relancent une famille de la deuxième commande. Les deux dernières lisent le tableau des réponses compatible avec les données et le seuil en cours.
- **models.per_band** et **models.all_bands** choisissent les deux ajustements. **temporal_response_categories.mode** choisit les fenêtres successives, cumulatives ou les deux. **barplots.fisher** règle le seuil et la correction des tests Fisher.

## Choisir une tâche et les mesures

Dans `config.yaml`, renseigner `task` avec la valeur de l’entité BIDS `task-…` et `task_config` avec le JSON de la tâche. Le JSON indique la colonne de `events.tsv`, les valeurs qui constituent chaque condition et les listes de contrastes pour les TFR, les barplots et les LMM. `outcomes: [A, B]` donne la direction `A − B` des statistiques. Le LMM utilise l’ordre `[référence, test]`, personnalisable avec `model_outcomes`. Pour une autre tâche, dupliquer le JSON PBLT et adapter les événements et les contrastes. Omettre `response_categories` si la tâche ne comporte pas de regroupement gain/perte. [JSON PBLT](task_configs/pblt.json)

PBLT écrit dans `derivatives/pblt-insula`. Les autres tâches écrivent dans `derivatives/pblt-insula-task-<tâche>`. On peut changer les contrastes en réutilisant les époques si le codage des événements reste identique.

`intermediate.measures` sélectionne `band_power`, `aperiodic_exponent`, `aperiodic_offset` ou `periodic_<bande>`. Le profil SEEGMA utilise la bibliothèque locale dans `src/seegma-main`. Les listes `barplots.measures` et `models.measures` permettent de choisir les mesures analysées dans `intermediate_data`. [Réglages et exemples de fits](configs/seegma/README.md)

## Les huit étapes BIDS


| Étape | Fichier         | Traitement                                                                                                                                                                     |
| -------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1      | bids_inputs.py  | Explore les acquisitions iEEG, vérifie les fréquences et les noms et identifie les paires SEEG adjacentes utilisables.                                                       |
| 2      | locations.py    | Lit les positions fournies par IntrAnat dans les tables d’électrodes BIDS. Pour les positions issues du classeur, un milieu peut être calculé à partir des deux contacts. |
| 3      | parcellation.py | Utilise les annotations exportées pour la position correspondante ou calcule l’affectation Jülich au poids maximal.                                                         |
| 4      | sites.py        | Sélectionne les régions de chaque méthode et conserve les positions, labels, sources et éventuelles ancres.                                                                |
| 5      | events.py       | Vérifie onset, échantillon et limites de l’époque. Associe les feedbacks et les données comportementales comportant des séquences concordantes.                          |
| 6      | tfr.py          | Calcule la différence N+1 − N, resample, puis estime la puissance par DPSS MNE. Les HDF5 communs contiennent les essais, sites, fréquences et temps.                        |
| 7      | intermediate.py | Exporte les mesures choisies. Un même essai et bipôle produit une seule ligne, reliée aux cohortes par `site_id`.                                                            |
| 8      | tfr_analysis.py | Calcule les cartes de t de Welch, le t par région et les nombres de sites responsifs par intervalle. La pondération et l’échelle des couleurs sont réglables.             |

La méthode **excel** prend le contact positif N+1 dans aINS pour les labels dorsal ou ventral, et dans pINS pour le postérieur. Les labels aINS proviennent du classeur ou de l’export Jülich archivé. La méthode **julich_contact** prend la position du contact insulaire avec la règle du contact mixte activée. Les trois méthodes lisent les mêmes TFR pour les bipôles communs. Un nouveau bipôle complète le cache du run concerné.

## Organisation des dérivés

~~~text
E:/DATA_PBLT_BIDS_intranat/derivatives/pblt-insula/
  dataset_description.json
  tfr_manifest.json
  recordings.tsv
  selected_sites.tsv
  sub-*/ieeg/
    *_desc-pbltbipoles_sites.tsv
    *_desc-pbltepochs_events.tsv
    *_desc-pbltbipolar_tfr.h5
    *_desc-pbltwelch_stats.h5
  intermediate_data/
    tfr_integration/  seegma_integration/
      trials.tsv.gz
      sites.tsv
      counts.tsv
      metadata.json
  group/
    tfr/
    analysis/
      tfr_integration/  seegma_integration/
        site_responses.tsv
        config.json
        julich/  excel/  julich_contact/  comparisons/
~~~

Dans chaque dossier d’analyse, par exemple `group/analysis/tfr_integration`, on retrouve cette organisation.

~~~text
      config.json
      julich/  excel/  julich_contact/
        config.json
        compte_rendu.txt
        logs/
        data/
          summary/
          gain_loss_responses/
          mixed_model_regression/
          mixed_model_regression_all_bands/
          temporal_response_categories/
          tfr_power_by_response_category/
          insula/
        fig/summary/
          minus1_vs_plus1/
          plus1_vs_zero/
          minus1_vs_zero/
          plus1_vs_zero_and_zero_vs_minus1/
          mixed_model_regression/
          mixed_model_regression_all_bands/
          temporal_response_categories/
          tfr_power_by_response_category/
          mni_sites/
        insula_plot/
      comparisons/
        fig/
        desaccords/
~~~

Chaque cohorte reproduit le rangement historique **data** et **fig/summary**. Les figures des modèles incluent les contrastes régionaux et leurs forest plots en unités brutes et standardisées, ainsi que les pentes de sites du modèle par bande. Les cartes MNI reprennent les parcours **with_neither** et **without_neither**, avec une vue insulaire fusionnée. Les deux fichiers de configuration effectifs, le manifest spectral, les versions logicielles et les paramètres de chaque famille accompagnent les résultats. Les logs contiennent les diagnostics de génération et les avertissements des modèles.

Le dossier **comparisons** contient les figures juxtaposées, l’audit dorsal–ventral et un README généré avec les effectifs de l’exécution. Les données des patients et les dérivés restent dans le BIDS local. Le dépôt du pipeline contient les scripts, la documentation et le masque d’atlas nécessaire au rendu.

Les commandes à lancer séparément pour la préparation, la bidification, le calcul des TFR et les analyses sont dans le [guide de préparation PBLT](../prepare_pblt_data_to_bidification/README.md).
