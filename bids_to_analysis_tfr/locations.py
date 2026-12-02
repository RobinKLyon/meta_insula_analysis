"""2. Resolve MNI locations for bipoles and each of their monopolar contacts."""

import csv
import json
import re
import sys

import numpy as np
import pandas as pd

from .common import PROJECT, REGIONS, read_table
from src.bids_geometry import (
    MISSING, contact_key, entities, excel_bipole, excel_dv_labels, exported_region, has_point, mni_table, patient_key,
    native_positions, point, workbook_points, workbook_rows,
)


def extra_native_rows(paths, subject):
    """Read named bipoles and supplement BIDS TSVs with native CSV contacts."""
    records, contacts = {}, {}
    directories = {path.parent for path in paths} | {path.parent.parent for path in paths}
    run_entities = [entities(path) for path in paths]
    for folder in sorted(directories):
        for path in sorted(folder.glob("*_electrodes.*")):
            if path.suffix not in {".tsv", ".csv"}:
                continue
            if not any(all(fields.get(key) == value for key, value in entities(path).items()
                           if key != "space") for fields in run_entities):
                continue
            sidecar = path.with_name(path.stem.replace("_electrodes", "_coordsystem") + ".json")
            if not sidecar.is_file():
                continue
            meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            reference = " ".join(str(meta.get(key, "")) for key in (
                "iEEGCoordinateSystem", "iEEGCoordinateSystemDescription"
            ))
            millimetres = {"mm": 1, "cm": 10, "m": 1000}.get(meta.get("iEEGCoordinateUnits"))
            if "mni" not in reference.casefold() or millimetres is None:
                continue
            delimiter = "\t"
            if path.suffix == ".csv":
                with path.open(encoding="utf-8-sig") as stream:
                    delimiter = csv.Sniffer().sniff(stream.readline(), delimiters=",;").delimiter
            rows = pd.read_csv(path, sep=delimiter, dtype=str).fillna("")
            for row in rows.to_dict("records"):
                name = str(row.get("name", ""))
                poles = re.fullmatch(r"([A-Za-z]+'?\d+)\s*[-–−]\s*([A-Za-z]+'?\d+)", name.strip())
                xyz = point(row, millimetres)
                if not poles:
                    if path.suffix == ".csv" and has_point(xyz) and re.fullmatch(r"[A-Za-z]+'?\d+", name):
                        key = contact_key(name)
                        bipolar = point(row, millimetres, "bipolar_")
                        positions = {**dict(zip("xyz", xyz)), **dict(zip(("bipolar_x", "bipolar_y", "bipolar_z"), bipolar))}
                        if key in contacts and not np.allclose(point(contacts[key], 1), xyz):
                            raise ValueError(f"Conflicting native CSV positions for {subject}: {name}")
                        contacts[key] = {**row, **positions}
                    continue
                key = frozenset(map(contact_key, poles.groups()))
                if has_point(xyz):
                    if key in records and not np.allclose(records[key][0], xyz):
                        raise ValueError(f"Conflicting native MNI bipole positions for {subject}: {sorted(key)}")
                    records[key] = (xyz, row.get("mni_julich", ""))
    return records, contacts


def coordinates(runs, config):
    paths = config["paths"]
    participants_path = paths["bids"] / "participants.tsv"
    source_by_subject = {}
    if participants_path.is_file():
        participants = read_table(participants_path)
        if "localization_source" in participants:
            source_by_subject = participants.set_index("participant_id")["localization_source"].to_dict()
    rows = workbook_rows(paths["roi_file"])
    excel = workbook_points(rows)
    sheet = rows["sheet"].str.strip().str.casefold()
    ains = rows.loc[sheet.eq("ains")]
    pins = set(rows.loc[sheet.eq("pins"), ["PAT", "CHAN"]].itertuples(index=False, name=None))
    excel_labels = {}
    for index, group in ains.groupby(["PAT", "CHAN"]):
        unique = {str(value).strip() for value in group["Insula_DV"] if str(value).strip()}
        if len(unique) > 1:
            raise ValueError(f"Conflicting aINS labels for {index}")
        excel_labels[index] = next(iter(unique), "")
    options = config["coordinates"]
    prepared = paths.get("prepared_localizations")
    if prepared:
        sys.path.insert(0, str(PROJECT.parent))
        from prepare_pblt_data_to_bidification.localizations import prepared_localization

    result = []
    for subject in sorted({run.subject for run in runs}):
        patient = patient_key(subject)
        localization_source = source_by_subject.get(subject, "")
        intranat = localization_source == "intranat_csv"
        patient_runs = [run for run in runs if run.subject == subject]
        pairs = {key: pair for run in patient_runs for key, pair in run.pairs.items()}
        paths_for_subject = [run.path for run in patient_runs]
        if prepared:
            (native, factor), localization_source = prepared_localization(prepared, subject, contact_key)
            intranat = localization_source == "intranat_csv"
            explicit, csv_contacts = {}, {}
        else:
            native, factor = mni_table(paths_for_subject, intranat=intranat)
            explicit, csv_contacts = ({}, {}) if intranat else extra_native_rows(paths_for_subject, subject)
        contact_source = f"{localization_source}_contact" if prepared else "bids_contact"
        for contact, row in csv_contacts.items():
            if contact not in native or not has_point(point(native[contact], factor)):
                scaled = {f"{prefix}{axis}": row[f"{prefix}{axis}"] / factor
                          for prefix in ("", "bipolar_") for axis in "xyz"}
                native[contact] = {**row, **scaled}
        for key, (positive, negative) in sorted(pairs.items()):
            a, midpoint, direct = native_positions(native, factor, positive, negative)
            b = point(native.get(negative, {}), factor)
            exported = exported_region(native, positive, negative)
            ea, eb = (excel.get((patient, contact), MISSING) for contact in (positive, negative))
            extra = explicit.get(frozenset((positive, negative)))
            if extra and has_point(direct) and not np.allclose(direct, extra[0]):
                raise ValueError(f"Conflicting native bipolar coordinates for {key}")
            if has_point(direct):
                xyz = direct
                source = f"{localization_source}_bipole" if prepared else "bids_bipolar_columns"
            elif extra:
                xyz, exported = extra
                source = "bids_bipolar_row"
            elif not intranat and has_point(midpoint):
                xyz = midpoint
                source = f"{localization_source}_midpoint" if prepared else "bids_monopole_midpoint"
                exported = ""
            elif not intranat and options["excel_fallback"]:
                xyz, source = excel_bipole(ea, eb)
                if "proxy" in source and not options["allow_single_excel_contact"]:
                    xyz, source = MISSING, "unavailable"
                exported = ""
            else:
                xyz, source, exported = MISSING, "unavailable", ""
            a_source = contact_source if has_point(a) else "unavailable"
            b_source = contact_source if has_point(b) else "unavailable"
            if options["excel_fallback"] and a_source == "unavailable" and has_point(ea):
                a, a_source = ea, "roi_excel_contact"
            if options["excel_fallback"] and b_source == "unavailable" and has_point(eb):
                b, b_source = eb, "roi_excel_contact"
            member = (patient, positive)
            result.append({
                "site_id": key, "participant_id": subject, "PAT": patient,
                "positive": positive, "negative": negative,
                "coordinate_source": source, "bids_localization_source": localization_source,
                "positive_coordinate_source": a_source, "negative_coordinate_source": b_source,
                **dict(zip("XYZ", xyz)),
                **dict(zip(("positive_X", "positive_Y", "positive_Z"), a)),
                **dict(zip(("negative_X", "negative_Y", "negative_Z"), b)),
                "bipole_exported_region": exported,
                "positive_exported_region": exported_region(native, positive, "") if a_source == contact_source else "",
                "negative_exported_region": exported_region(native, negative, "") if b_source == contact_source else "",
                "roi_excel_region": "aINS" if member in excel_labels else "pINS" if member in pins else "",
                "roi_excel_Insula_DV": excel_labels.get(member, ""),
            })
    if not result:
        raise ValueError("No adjacent, usable SEEG pairs")
    sites = pd.DataFrame(result)
    normalized = {value.casefold(): key for key, value in REGIONS.items()} | {key: key for key in REGIONS}
    sites["roi_excel_original_dv"] = sites["roi_excel_Insula_DV"]
    valid_excel_labels = sites["roi_excel_Insula_DV"].str.strip().str.casefold().isin(normalized)
    sites.loc[~valid_excel_labels, "roi_excel_Insula_DV"] = ""
    sites.loc[sites["roi_excel_region"].eq("pINS"), "roi_excel_Insula_DV"] = REGIONS["posterior"]
    excel_dv_labels(sites, paths)
    sites["excel_region"] = sites["roi_excel_Insula_DV"].str.strip().str.casefold().map(normalized).fillna("")
    return sites
