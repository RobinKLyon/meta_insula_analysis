# Mesures apériodiques avec SEEGMA

Le [YAML commun](../../config.yaml) contient les réglages partagés et les profils. Pour une autre tâche, modifier `task`, `task_config` et `paths.bids`. `paths.seegma` pointe vers la copie locale dans `src/seegma-main`. Avec un paquet SEEGMA déjà installé dans le Python des TFR, utiliser `paths.seegma: null`.

## Examiner quelques ajustements

Depuis `meta_insula_analysis`, avec `specparam` disponible dans le Python des TFR.

```powershell
$python = 'C:/Users/Robin/anaconda3/python.exe'
& $python -B -m bids_to_analysis_tfr.fit_examples
```

La commande reprend les sites et les essais retenus dans les dérivés PBLT. Pour chaque bipôle et condition, elle prend le premier essai retenu dans l’ordre des échantillons, puis applique la même extraction et les réglages `intermediate.specparam`. La figure superpose la composante apériodique à la PSD de Welch. `paths.fit_examples` désigne le dossier de sortie. Modifier `fit_examples.sites` et `fit_examples.outcomes` pour inspecter d’autres cas.

## Calculer les mesures et les analyser

Depuis `meta_insula_analysis`, avec le même Python que pour les TFR. Ce profil utilise `specparam`, le moteur appelé par `seegma.spectral.spectral_parameters`. La version ci-dessous est celle du verrou Windows de l’archive et a été utilisée pour la vérification.

```powershell
$python = 'C:/Users/Robin/anaconda3/python.exe'
& $python -m pip install 'specparam==2.0.0rc7'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

& $python -B -m bids_to_analysis_tfr.run --profile tfr_integration --through intermediate
& $python -B -m intermediate_to_analysis.run --profile tfr_integration
```

Le premier appel avec SEEGMA ouvre les époques de signal pour ajuster les spectres. Les TFR compatibles sont réutilisées. Une fois les mesures enregistrées, `--from-derivatives --through intermediate` vérifie les HDF5 et réutilise la table intermédiaire lorsqu’elle est valide. Pour produire aussi les statistiques temps-fréquence de groupe, utiliser `--through analysis`. La commande `python -B -m scripts.run_pipeline --profile tfr_integration` enchaîne les deux étapes. [Cycle de vie des données](../../README_DONNEES.md)

Le profil `aperiodic_analysis` lance les barplots, les LMM et les cartes insulaires pour l’exposant et l’offset seuls à partir des mesures enregistrées. Il écrit dans `outputs/seegma_aperiodic_analysis/`.

```powershell
& $python -B -m intermediate_to_analysis.run --profile aperiodic_analysis
```

## Colonnes et réglages

- `band_power` exporte les bandes de `integration.bands`. Avec `intermediate.band_power_source: tfr`, la valeur est l’intégrale TFR habituelle.
- `aperiodic_exponent` et `aperiodic_offset` exportent les paramètres ajustés par essai et bipôle. Le profil utilise les deux premières secondes après l’événement, une PSD de Welch en `V²/Hz` et un ajustement sur 3–150 Hz.
- Pour exporter les pics d’une bande, par exemple `periodic_alpha`, définir d’abord `alpha: [8, 12]` dans `intermediate.specparam.bands`, puis ajouter `periodic_alpha` à `intermediate.measures`.
- `specparam_fit_ok` et `specparam_r_squared` accompagnent les mesures spectrales. Un ajustement en échec, au-dessous du seuil `min_r_squared` s’il est renseigné, ou hors de la bande passante du signal, laisse les mesures correspondantes à `n/a`. `metadata.json` indique les réglages, versions et effectifs d’ajustement.

Avec `barplots.measures: all` et `models.measures: all`, les mesures déclarées dans `intermediate_data/metadata.json` entrent automatiquement dans les tests par site, les barplots et les modèles. On peut remplacer `all` par une liste. La correction BH des réponses d’un site porte sur les mesures sélectionnées pour les barplots. Les sorties historiques d’analyse gardent le nom de colonne `band` pour identifier chaque mesure, y compris l’exposant et l’offset.

### Utiliser les pics SEEGMA comme valeurs par bande

Le profil `seegma_integration` règle `intermediate.band_power_source` sur `seegma`. Les colonnes `Theta`, `Alpha`, `Beta`, `Gamma` et `HFA` contiennent alors les valeurs `periodic_<bande>` renvoyées par SEEGMA. Chaque valeur est la somme des hauteurs des pics ajustés au-dessus de la composante apériodique dont le centre tombe dans la bande. Elle vaut zéro pour un fit valide sans pic dans la bande. `specparam.fmin` et `specparam.fmax` doivent couvrir toutes les bandes choisies dans `integration.bands`.

Relancer `bids_to_analysis_tfr.run` avec le profil SEEGMA et `--through intermediate` pour ajouter les champs de pics aux dérivés. Les cartes et traces temps-fréquence s’appuient sur les TFR conservées. Les statistiques par essai, les barplots et les LMM utilisent les colonnes intermédiaires produites avec la source choisie.

## Comparer les deux intégrations sur PBLT

Les profils `tfr_integration` et `seegma_integration` écrivent chacun leur tableau sous `derivatives/pblt-insula/intermediate_data/` et leurs figures et statistiques sous `derivatives/pblt-insula/group/analysis/`. Les deux utilisent les mêmes essais, réglages d’ajustement et sélections de sites. Les HDF5 par run contiennent la puissance TFR, l’exposant, l’offset et les champs de pics. `cache_band_peaks: true` demande ces champs dans les deux profils, ce qui donne aux fits la même signature.

Les intégrales TFR suivent la fenêtre `integration` de 0 à 1 s après le feedback. Les valeurs par bande SEEGMA proviennent du spectre ajusté entre 0 et 2 s après le feedback, comme l’exposant et l’offset des deux profils.

```powershell
& $python -B -m bids_to_analysis_tfr.run --profile tfr_integration --through intermediate
& $python -B -m bids_to_analysis_tfr.run --profile seegma_integration --from-derivatives --through intermediate

& $python -B -m intermediate_to_analysis.run --profile tfr_integration
& $python -B -m intermediate_to_analysis.run --profile seegma_integration
```

Une fois le cache commun en place, le premier appel peut lui aussi utiliser `--from-derivatives`. Une nouvelle configuration d’ajustement nécessite de le relancer sans cette option pour comparer les signatures avec les dérivés existants.
