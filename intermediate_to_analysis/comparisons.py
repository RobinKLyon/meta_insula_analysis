"""Compare anatomy assignments and write an audit with the shared site responses."""

from itertools import combinations

import numpy as np
import pandas as pd

from bids_to_analysis_tfr.common import write_csv, write_json


METHOD_LABELS = {"julich": "Jülich", "excel": "Excel aINS + pINS", "julich_contact": "Jülich · contact insulaire"}
DISAGREEMENTS = "desaccords_bipoles_julich_roi_excel.csv"


def comparisons(target, selected, responses, record):
    """Export one row per bipole, band and pair of anatomical methods."""
    root = target / "comparisons"
    folder = root / "desaccords"
    settings = record["analysis"]
    options = settings["comparisons"]
    scope = selected.loc[selected["position"].isin(options["regions"])]
    columns = ["site_id", "position", "X", "Y", "Z", "coordinate_source", "anchor_contact", "label_source"]
    records, summaries = [], []
    for left, right in combinations(settings["methods"], 2):
        a, b = (scope.loc[scope["method"].eq(method), columns] for method in (left, right))
        joined = a.merge(b, on="site_id", how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
        common = joined["_merge"].eq("both")
        same = joined["position_a"].eq(joined["position_b"])
        distance = np.linalg.norm(
            joined[["X_a", "Y_a", "Z_a"]].to_numpy() - joined[["X_b", "Y_b", "Z_b"]].to_numpy(), axis=1
        )
        joined["distance_mm"] = distance
        joined["disagreement"] = np.select(
            [joined["_merge"].eq("left_only"), joined["_merge"].eq("right_only"), ~same, distance > 1e-6],
            ["only_a", "only_b", "region", "position"], default="agreement",
        )
        joined["method_a"], joined["method_b"] = left, right
        counts = joined["disagreement"].value_counts()
        summaries.append(dict(method_a=left, method_b=right, sites_a=len(a), sites_b=len(b),
                              common=int(common.sum()), **{key: int(counts.get(key, 0)) for key in
                              ("agreement", "only_a", "only_b", "region", "position")}))
        records.append(joined.drop(columns="_merge"))
    if not records:
        return
    identity = selected[["site_id", "patient", "positive", "negative", "roi_excel_region", "bipole_label",
                         "bids_localization_source"]].drop_duplicates("site_id")
    data = pd.concat(records, ignore_index=True).merge(identity, on="site_id", validate="many_to_one")
    data = data.merge(responses, on="site_id", how="left", validate="many_to_many")
    write_csv(folder / "sites_et_reponses.csv", data, separator=";", encoding="utf-8-sig")
    write_csv(folder / DISAGREEMENTS, data.loc[data["disagreement"].ne("agreement")],
              separator=";", encoding="utf-8-sig")
    write_csv(folder / "overlap.csv", pd.DataFrame(summaries))
    write_json(root / "config.json", record)
    lines = [
        f"# Désaccords anatomiques {settings['task']}", "",
        "Régions de l’audit — " + ", ".join(options["regions"]) + ".", "",
        "| Méthodes | Sites A | Sites B | Communs | Accords | A seuls | B seuls | Région | Position |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        title = f"{METHOD_LABELS[row['method_a']]} / {METHOD_LABELS[row['method_b']]}"
        numbers = [row[key] for key in ("sites_a", "sites_b", "common", "agreement", "only_a", "only_b", "region", "position")]
        lines.append("| " + " | ".join([title, *map(str, numbers)]) + " |")
    lines.extend(["", "Les effectifs comptent des bipôles uniques par paire de méthodes. Les CSV détaillés les "
                  "déclinent par bande. Un changement de région prime sur un changement de position.",
                  "", "Les panneaux comparaison montrent les sélections complètes. Les panneaux de ce dossier "
                  "montrent, pour chaque méthode, les sites impliqués dans au moins un désaccord.",
                  "", "Les champs et le calcul sont décrits dans le README_DESACCORDS.md du projet.", ""])
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8")


def compare_figures(target, config):
    from .models import PER_BAND
    from .views import montage
    from src.lmm_joint import RESULT_FOLDER

    methods = config["methods"]
    task = config["task_definition"]
    definitions = task["contrasts"]
    output = target / "comparisons" / "fig" / "summary"
    if config["barplots"]["enabled"]:
        for contrast in config["barplots"]["contrasts"]:
            calculation = definitions[contrast]["figure"]
            name = f"{calculation}_by_band_and_region.png"
            images = [(METHOD_LABELS[method], target / method / "fig/summary" / calculation / name)
                      for method in methods]
            montage([(label, path) for label, path in images if path.is_file()], output / name)
        for sign in (("positive", "negative") if task.get("response_categories") else ()):
            name = f"merged_gain_loss_site_responses_{sign}_by_region.png"
            images = []
            for method in methods:
                base = target / method / "fig/summary/plus1_vs_zero_and_zero_vs_minus1"
                choices = sorted(base.glob(f"bands_*/regions_*/categories_*/{sign}/{name}"))
                if len(choices) == 1:
                    images.append((METHOD_LABELS[method], choices[0]))
            montage(images, output / name)
    model = config["models"]
    for short in model["contrasts"]:
        contrast = definitions[short]["model_name"]
        for scale in ("raw", "scaled"):
            images = []
            for enabled, folder, label in ((model["per_band"], PER_BAND, "par bande"),
                                           (model["all_bands"], RESULT_FOLDER, "conjoint")):
                if enabled:
                    for method in methods:
                        path = (target / method / "fig/summary" / folder / "regional_model" / scale /
                                f"{contrast}_regional_delta_forest.png")
                        if path.is_file():
                            images.append((f"{METHOD_LABELS[method]} · {label}", path))
            montage(images, output / "mixed_models" / scale / f"forest_{short}.png")
