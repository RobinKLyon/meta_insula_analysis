# Exposant apériodique sur l’ensemble de la tâche PBLT

Depuis `meta_insula_analysis`, avec le Python des TFR et `specparam==2.0.0rc7`.

```powershell
$python = 'C:/Users/Robin/anaconda3/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $python -B -m supp_analyses.whole_task_aperiodic
```

La section `analysis` du [YAML commun](../config.yaml) contient les réglages de cette annexe. `analysis.response_variant` sélectionne la table des réponses produite par une variante sous `group/analysis/`.

Les fits et les rapports disposent de signatures distinctes. Un changement de la table des réponses invalide les cartes et les corrélations qui l’accompagnent. Les fits compatibles sont alors repris depuis `fits_sites.tsv` et `spectres.tsv.gz`. [Signatures et fichiers de cache](../README_DONNEES.md)

Pour chaque run, le signal bipolaire est lu de la première fixation jusqu’à deux secondes après le dernier feedback, dans les limites de l’enregistrement. SEEGMA calcule la PSD de Welch à la fréquence native avec des segments de deux secondes et 50 % de recouvrement. Pour chaque bipôle Jülich, les PSD des runs sont moyennées avec une pondération par leur nombre de segments. Le modèle specparam `fixed` est ajusté une fois sur cette PSD moyenne, sur 3–150 Hz. Le journal des runs indique les fenêtres et les exclusions, dont celles où 150 Hz dépasse la fréquence de Nyquist native.

Le test relie l’exposant global au t de Welch signé +1 moins −1 dans chacune des cinq bandes TFR du tableau `site_responses.tsv`. Le coefficient `pearson_r` décrit l’association entre sites. Les p-values et les intervalles de confiance de la pente proviennent de la régression linéaire avec covariance groupée par patient. Les p-values sont corrigées par Benjamini–Hochberg sur les bandes testées.

## Sorties dans `outputs/supp_analyses/aperiodic_task/`

- `fits_sites.tsv` et `fenetres_runs.tsv` donnent les ajustements par bipôle et les portions de signal utilisées.
- `spectres.tsv.gz` contient les PSD et les courbes ajustées par fréquence. `fits_spectraux.png` en montre jusqu’à deux patients par région, sélectionnés dans l’ordre des identifiants.
- `carte_exposant_insula.png` et `carte_exposant_sites.tsv` donnent la carte produite avec `insula_mni152_plotter_v13` et les positions projetées.
- `correlations.png`, `correlations.tsv` et `correlations_sites.tsv` donnent les nuages de points, les tests et les valeurs appariées.
