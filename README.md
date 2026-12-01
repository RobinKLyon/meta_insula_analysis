# Pipeline PBLT de l’insula à partir de BIDS

Les deux étapes se lancent avec les routines de ce projet. Le dossier **src** contient le calcul spectral, les tests, les modèles et les fonctions de figure repris du projet historique. Le dossier **scripts** contient la commande qui enchaîne les deux fichiers YAML. [Méthodes et conventions](README_THEORIQUE.md) · [Lire les désaccords](README_DESACCORDS.md)

## Lancer le pipeline

Depuis **pblt_insula_analysis**, avec le Python qui dispose de MNE, pandas, SciPy, h5py, statsmodels, Matplotlib et PyYAML. Le YAML TFR désigne le Python avec siibra pour la parcellation. Le YAML analyses désigne celui qui dispose de nibabel et Pillow pour les surfaces. Les XLSX requièrent openpyxl.

~~~powershell
$python = 'C:/Users/Robin/anaconda3/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

& $python -B -m scripts.run_pipeline
~~~

Les deux YAML partent de leurs dossiers respectifs et pointent vers **DATA/PBLT_BIDS**. Le premier indique aussi les classeurs ROI et l’environnement de l’atlas. Le second indique les surfaces fsLR et les options des analyses. Les classeurs, le BIDS et les surfaces de référence sont des entrées de données. Le code de Data_manadgement et celui de l’ancien visualiseur peuvent être retirés du parcours d’exécution. [YAML des TFR](bids_to_analysis_tfr/config.yaml) · [YAML des analyses](intermediate_to_analysis/config.yaml)

Pour choisir d’autres YAML, passer **--tfr chemin.yaml** et **--analysis chemin.yaml** à la commande. Pour travailler par étape, utiliser les appels suivants.

~~~powershell
& $python -B -m bids_to_analysis_tfr.run --config bids_to_analysis_tfr/config.yaml
& $python -B -m intermediate_to_analysis.run --config intermediate_to_analysis/config.yaml
~~~

- **--from-derivatives** au premier appel repart des TFR déjà validées et refait les mesures intégrées. La forme courte **scripts.run_pipeline --reuse-tfr** fait de même avant de lancer les analyses.
- **--through events**, **--through tfr** et **--through intermediate** arrêtent la première commande à une étape précise.
- **--only responses**, **--only models**, **--only temporal** et **--only insula** relancent une famille de la deuxième commande. Les deux dernières lisent le tableau des réponses compatible avec les données et le seuil en cours.
- **models.per_band** et **models.all_bands** choisissent les deux ajustements. **temporal_response_categories.mode** choisit les fenêtres successives, cumulatives ou les deux. **barplots.fisher** règle le seuil et la correction des tests Fisher.

## Les huit étapes BIDS

| Étape | Fichier | Traitement |
| --- | --- | --- |
| 1 | bids_inputs.py | Explore les acquisitions iEEG, vérifie les fréquences et les noms et identifie les paires SEEG adjacentes utilisables. |
| 2 | locations.py | Résout les positions MNI par priorité, bipôle BIDS, milieu des deux contacts BIDS puis recours au classeur. |
| 3 | parcellation.py | Utilise les annotations exportées pour la position correspondante ou calcule l’affectation Jülich au poids maximal. |
| 4 | sites.py | Sélectionne les régions de chaque méthode et conserve les positions, labels, sources et éventuelles ancres. |
| 5 | events.py | Vérifie onset, échantillon et limites de l’époque. Associe les feedbacks et les données comportementales comportant des séquences concordantes. |
| 6 | tfr.py | Calcule la différence N+1 − N, resample, puis estime la puissance par DPSS MNE. Les HDF5 communs contiennent les essais, sites, fréquences et temps. |
| 7 | intermediate.py | Applique la baseline et intègre par bande puis en temps. Un même essai et bipôle produit une seule ligne, reliée aux cohortes par site_id. |
| 8 | tfr_analysis.py | Calcule les cartes de t de Welch, le t par région et les nombres de sites responsifs par intervalle. La pondération et l’échelle des couleurs sont réglables. |

La méthode **excel** prend le contact positif N+1 dans aINS pour les labels dorsal ou ventral, et dans pINS pour le postérieur. Les labels aINS proviennent du classeur ou de l’export Jülich archivé. La méthode **julich_contact** prend la position du contact insulaire avec la règle du contact mixte activée. Les trois méthodes lisent les mêmes TFR pour les bipôles communs. Un nouveau bipôle complète le cache du run concerné.

## Organisation des dérivés

~~~text
DATA/PBLT_BIDS/derivatives/pblt-insula/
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
    trials.tsv.gz
    sites.tsv
    counts.tsv
    metadata.json
  group/
    tfr/
    analysis/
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

La conversion des TRC et des événements est la phase amont de **pblt_to_bids**. [Préparation du BIDS](../pblt_to_bids/README.md)
