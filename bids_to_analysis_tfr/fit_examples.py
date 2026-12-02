"""Inspect SEEGMA fits on a few previously accepted BIDS trials."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .bids_inputs import open_raw
from .cache import analysis_signature, bids_inputs, cached_analysis
from .common import DEFAULT_CONFIG, derivative_root, load_config, read_table, write_json, write_table
from .spectral_features import fit_epochs, model_window, seegma_backend, spectral_model
from .tfr import bipolar_blocks, epoch_samples
from .tfr_analysis import plt, save_png
from src.bids_geometry import channel_table, entities, run_paths, seeg_contacts
from src.task_config import outcome_labels


def examples(config):
    settings = config["fit_examples"]
    choices, outcomes = settings["sites"], settings["outcomes"]
    model = spectral_model(config)
    if not model or not choices or not outcomes:
        raise ValueError("Configure a SEEGMA measure, at least one example site and at least one outcome")
    labels = outcome_labels(config["task_definition"])
    if missing := set(outcomes) - labels.keys():
        raise ValueError(f"Unknown example outcomes: {sorted(missing)}")
    fit, backend = seegma_backend(config["paths"].get("seegma"))
    bids = config["paths"]["bids"]
    root = derivative_root(bids, config["task"])
    selection = root / "selected_sites.tsv"
    subjects = {choice["site_id"].split(":", 1)[0] for choice in choices}
    inputs = bids_inputs(bids, config["task"], subjects)
    for subject in subjects:
        inputs.update((root / subject).glob("**/*_desc-pbltepochs_events.tsv"))
    signature = analysis_signature({"stage": "fit_examples", "examples": settings, "epoch": config["epoch"],
                                    "labels": labels, "model": model, "backend": backend,
                                    "selection": selection.read_text(encoding="utf-8-sig")},
                                   inputs, "bids_to_analysis_tfr")
    output = config["paths"]["fit_examples"]
    with cached_analysis(output, "fit_examples", signature,
                         outputs=("fits_aperiodiques.png", "fits_aperiodiques.tsv", "metadata.json")) as pending:
        if pending:
            _examples(config, model, fit, backend, labels, root, selection, signature)


def _examples(config, model, fit, backend, labels, root, selection, signature):
    from seegma.spectral import welch_psd

    settings = config["fit_examples"]
    choices, outcomes = settings["sites"], settings["outcomes"]
    bids = config["paths"]["bids"]
    selected = read_table(selection)
    selected = selected.loc[selected["method"].eq(settings["method"])].set_index("site_id")
    recordings = run_paths(bids, config["task"])
    epoch = config["epoch"]
    fs = epoch["sfreq"]
    output = config["paths"]["fit_examples"]
    figure, axes = plt.subplots(len(choices), len(outcomes), squeeze=False,
                                figsize=(5 * len(outcomes), 3 * len(choices) + 1), layout="constrained")
    rows = []
    try:
        for index, choice in enumerate(choices):
            site_id = choice["site_id"]
            if site_id not in selected.index:
                raise ValueError(f"{site_id} is absent from the selected sites for {settings['method']}")
            site = selected.loc[site_id]
            files = [path for path in recordings.get(site["participant_id"], ())
                     if int(entities(path).get("run", "1")) == choice["run"]]
            if len(files) != 1:
                raise ValueError(f"Expected a single recording for {site_id}, run {choice['run']}")
            recording = files[0]
            stem = recording.stem.removesuffix("_ieeg")
            event_path = root / recording.parent.relative_to(bids) / f"{stem}_desc-pbltepochs_events.tsv"
            events = read_table(event_path).sort_values("sample")
            events = events.loc[events["included"] & events["outcome"].isin(outcomes)].drop_duplicates("outcome")
            if missing := set(outcomes) - set(events["outcome"]):
                raise ValueError(f"No retained trials for {sorted(missing)} in {recording.name}")
            trials = events.set_index("outcome").loc[outcomes]
            contacts = seeg_contacts(channel_table(recording))
            pair = (contacts[site["positive"]], contacts[site["negative"]])
            with open_raw(recording) as raw:
                native = int(raw.info["sfreq"])
                if model["fmax"] > native / 2:
                    raise ValueError(f"Specparam band exceeds the Nyquist frequency of {recording.name}")
                first_time = epoch_samples(epoch, native)[0] / native
                _, data = next(bipolar_blocks(raw, native, epoch, trials["sample"].to_numpy(int), [pair], len(trials)))
            fitted = fit_epochs(data, first_time, fs, native, model, fit)
            # The SEEGMA fit returns coefficients. Use its Welch function again for the displayed PSD.
            windows = model_window(data, first_time, fs, model)
            spectra, frequencies = welch_psd(windows[:, 0] * 1e-6, fs, fmin=model["fmin"], fmax=model["fmax"],
                                             n_per_seg=round(fs * model["segment_seconds"]))
            for col, code in enumerate(outcomes):
                values = {name: matrix[col, 0].item() for name, matrix in fitted.items()}
                trial = trials.loc[code]
                rows.append(dict(site_id=site_id, region=site["region"], run=choice["run"], outcome=labels[code],
                                 trial_id=trial["trial_id"], sample=trial["sample"], **values))
                ax = axes[index, col]
                psd = spectra[col]
                ax.semilogx(frequencies, np.log10(np.where(psd > 0, psd, np.nan)), color="#243746", label="PSD de Welch")
                if values["specparam_fit_ok"]:
                    exponent, offset = values["aperiodic_exponent"], values["aperiodic_offset"]
                    ax.semilogx(frequencies, offset - exponent * np.log10(frequencies), color="#b3502c",
                                linestyle="--", linewidth=2, label="Composante apériodique")
                    quality = f"Exposant {exponent:.2f} · R² global {values['specparam_r_squared']:.2f}"
                else:
                    quality = "Ajustement indisponible"
                patient = site["participant_id"].removeprefix("sub-")
                ax.set(title=f"{patient} · {site['positive']}–{site['negative']} · {labels[code]}\n{quality}",
                       xlabel="Fréquence (Hz)", ylabel="log₁₀ PSD (V²/Hz)")
                ax.grid(alpha=0.2)
                if index == 0 and col == 0:
                    ax.legend(frameon=False, loc="best")
        start, stop = model["window"]
        figure.suptitle(f"{config['task']} · Ajustements SEEGMA sur des essais retenus\n"
                        f"Fenêtre {start:g}–{stop:g} s après l’événement · {model['fmin']:g}–{model['fmax']:g} Hz")
        save_png(figure, output / "fits_aperiodiques.png")
    finally:
        plt.close(figure)
    write_table(output / "fits_aperiodiques.tsv", pd.DataFrame(rows))
    write_json(output / "metadata.json", {
        "signature": signature,
        "task": config["task"], "bids": bids, "model": model, "backend": backend, "method": settings["method"],
        "trial_selection": "first retained trial in sample order for each configured outcome",
    })
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    examples(load_config(parser.parse_args().config, use_profiles=False))


if __name__ == "__main__":
    main()
