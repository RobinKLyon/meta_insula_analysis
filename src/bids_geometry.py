"""PBLT contact names, BIDS MNI tables and Excel localization fallback."""

import csv
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def patient_key(value):
    """Match a BIDS participant ID to its original PBLT label."""
    return re.sub(r"[^A-Z0-9]", "", str(value).upper().removeprefix("SUB-").removesuffix("_PBLT"))


def contact_key(value):
    """Match apostrophes, BIDS prime markers and zero padding in contact names."""
    compact = re.sub(r"[_\s]+", "", str(value).strip()).replace("’", "'").replace("′", "'")
    # Bipolar ROI classification uses the first contact, as in the legacy pipeline.
    match = re.match(r"^([A-Za-z]+(?:'|p)?)(\d+)", compact)
    if match is None:
        return compact.upper()
    shaft, number = match.groups()
    if shaft.endswith("p") and len(shaft) > 1:
        shaft = shaft[:-1] + "'"
    return f"{shaft.upper()}{int(number)}"


def parse_mni_coordinate(value):
    """Parse a CSV value such as '-29,877' into a real Python float."""
    if pd.isna(value):
        return np.nan
    value = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if not value:
        return np.nan
    return pd.to_numeric(value.replace(",", "."), errors="coerce")


CONTACT = r"[A-Za-z]+['’‘′]?\d+"


FILE_TYPES = {".vhdr", ".edf", ".bdf", ".set", ".fif"}


AXES = ["X", "Y", "Z"]


MISSING = np.full(3, np.nan)
INTRANAT_COLUMNS = {"x", "y", "z", "mni_julich", "bipolar_reference", "bipolar_x", "bipolar_y", "bipolar_z",
                   "bipolar_mni_julich"}


def read_tsv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def entities(path):
    return dict(part.split("-", 1) for part in path.stem.split("_") if "-" in part)


def run_paths(root, task):
    by_subject = {}
    for path in Path(root).glob("sub-*/**/ieeg/*_ieeg.*"):
        fields = entities(path)
        if path.suffix.lower() in FILE_TYPES and fields.get("task", "").casefold() == task.casefold():
            by_subject.setdefault(f"sub-{fields['sub']}", []).append(path)
    for subject, paths in by_subject.items():
        by_subject[subject] = sorted(paths, key=lambda path: (
            entities(path).get("ses", ""), entities(path).get("acq", ""),
            int(entities(path).get("run", "1")), path.name,
        ))
    return by_subject


def channel_table(recording):
    return read_tsv(recording.with_name(recording.name.split("_ieeg.")[0] + "_channels.tsv"))


def seeg_contacts(rows):
    """Return only unambiguous, usable BIDS SEEG channels by canonical contact."""
    eligible = {}
    for row in rows:
        name = row["name"]
        if (row["type"].strip().upper() == "SEEG" and row.get("status", "").strip().lower() != "bad"
                and re.fullmatch(CONTACT, name) and not name.upper().startswith(("MKR", "TRIG"))):
            eligible.setdefault(contact_key(name), []).append(name)
    return {key: names[0] for key, names in eligible.items() if len(names) == 1}


def previous_contact(contact):
    match = re.fullmatch(r"([A-Z]+'?)(\d+)", contact)
    if match and int(match[2]) > 1:
        return f"{match[1]}{int(match[2]) - 1}"
    return None


def mni_table(recordings, *, intranat=False):
    """Find the applicable MNI electrodes sidecar, in millimetres."""
    found = {}
    for recording in recordings:
        fields = entities(recording)
        candidates = [path for folder in (recording.parent, recording.parent.parent)
                      for path in sorted(folder.glob("*_electrodes.tsv"))
                      if all(fields.get(key) == value for key, value in entities(path).items() if key != "space")]
        for path in candidates:
            if path not in found:
                sidecar = path.with_name(path.name.replace("_electrodes.tsv", "_coordsystem.json"))
                meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                space = str(meta.get("iEEGCoordinateSystem", "")) + str(meta.get("iEEGCoordinateSystemDescription", ""))
                factor = {"m": 1000, "cm": 10, "mm": 1}.get(meta.get("iEEGCoordinateUnits"))
                found[path] = None
                if "mni" in space.lower() and factor is not None:
                    rows = read_tsv(path)
                    if not intranat or (rows and INTRANAT_COLUMNS <= rows[0].keys()):
                        found[path] = {contact_key(row["name"]): row for row in rows}, factor
            if found[path] is not None:
                break
    tables = [table for table in found.values() if table is not None]
    if not tables:
        if intranat:
            raise ValueError(f"Missing MNI electrodes table with IntrAnat bipolar and Jülich columns for {recordings[0]}")
        return {}, 1
    if any(table != tables[0] for table in tables[1:]):
        raise ValueError(f"Conflicting per-run MNI electrode tables: {list(found)}")
    return tables[0]


def workbook_rows(path):
    if path is None:
        return pd.DataFrame(columns=["PAT", "CHAN", *AXES, "sheet", "Insula_DV"])
    frames = pd.read_excel(path, sheet_name=None)
    rows = []
    for sheet, frame in frames.items():
        if frame.empty:
            continue
        frame = frame.copy()
        frame.columns = frame.columns.astype(str).str.strip().str.upper()
        frame = frame.dropna(subset=["PAT", "CHAN"]).copy()
        frame["sheet"] = frame["SOURCE_SHEET"].fillna(sheet) if "SOURCE_SHEET" in frame else sheet
        frame["Insula_DV"] = frame["INSULA_DV"].fillna("") if "INSULA_DV" in frame else ""
        rows.append(frame[["PAT", "CHAN", *AXES, "sheet", "Insula_DV"]])
    result = pd.concat(rows, ignore_index=True)
    result["PAT"] = result["PAT"].map(patient_key)
    result["CHAN"] = result["CHAN"].map(contact_key)
    for axis in AXES:
        result[axis] = result[axis].map(parse_mni_coordinate)
    return result


def workbook_points(rows):
    points = {}
    for (patient, contact), group in rows.groupby(["PAT", "CHAN"]):
        xyz = group[AXES].dropna().drop_duplicates().to_numpy(float)
        # Conflicting spreadsheet rows are usable for membership only.
        if len(xyz) == 1:
            points[patient, contact] = xyz[0]
    return points


def has_point(xyz):
    return np.isfinite(xyz).all()


def excel_bipole(positive, negative):
    """The Excel XYZ values locate monopolar contacts."""
    if has_point(positive) and has_point(negative):
        return (positive + negative) / 2, "roi_excel_midpoint"
    if has_point(positive):
        return positive, "roi_excel_positive_proxy"
    if has_point(negative):
        return negative, "roi_excel_negative_proxy"
    return MISSING, "unavailable"


def point(row, scale, prefix=""):
    return np.array([parse_mni_coordinate(row.get(f"{prefix}{axis}")) for axis in "xyz"]) * scale


def bipolar_rows(table, a, b):
    if b:
        for contact, reference in ((a, b), (b, a)):
            row = table.get(contact, {})
            if contact_key(row.get("bipolar_reference", "")) == reference:
                yield row


def native_positions(table, scale, a, b):
    x1, x2 = (point(table.get(contact, {}), scale) for contact in (a, b))
    for row in bipolar_rows(table, a, b):
        direct = point(row, scale, "bipolar_")
        if has_point(direct):
            return x1, (x1 + x2) / 2, direct
    return x1, (x1 + x2) / 2, MISSING


def exported_region(table, a, b):
    """Read the Jülich label for the actual contact or bipolar reference."""
    if b:
        regions = (row.get("bipolar_mni_julich") for row in bipolar_rows(table, a, b))
    else:
        regions = (table.get(a, {}).get("mni_julich"),)
    for region in regions:
        if region and region.strip().casefold() not in {"", "n/a", "na", "none", "nan", "unknown"}:
            return region.strip()
    return ""


EXPORTED_INSULA_GROUPS = {
    **dict.fromkeys(("id4", "id6", "id7"), "Dorsale"),
    **dict.fromkeys(("ia2", "ia3", "id8", "id9", "id10"), "Ventrale"),
    **dict.fromkeys(("id1", "id2", "id3", "ig1", "ig2", "ig3", "ia1"), "Postérieure"),
}


AUDITED_JULICH_GROUPS = {"Dorsale", "Ventrale"}


def excel_dv_labels(candidates, paths):
    """Use the workbook's aINS labels, with a documented prior Jülich export as fallback."""
    candidates["roi_excel_dv_source"] = ""
    recorded = candidates["roi_excel_Insula_DV"].ne("")
    if recorded.any():
        candidates.loc[recorded, "roi_excel_dv_source"] = Path(paths["roi_file"]).name
    if not (fallback := paths.get("roi_julich_fallback")):
        return
    prior = pd.read_excel(fallback, usecols=["PAT", "CHAN", "Julich_insula_regions"])
    first = prior["Julich_insula_regions"].str.split(" | ", n=1, regex=False).str[0]
    areas = first.str.extract(r"\b(i[adg]\d+)\b", flags=re.IGNORECASE, expand=False)
    label = areas.str.lower().map(EXPORTED_INSULA_GROUPS)
    prior = prior.assign(PAT=prior["PAT"].map(patient_key), CHAN=prior["CHAN"].map(contact_key), group=label)
    prior = prior.loc[prior["group"].isin(AUDITED_JULICH_GROUPS), ["PAT", "CHAN", "group"]].drop_duplicates()
    index = prior.set_index(["PAT", "CHAN"])["group"]
    if not index.index.is_unique:
        raise ValueError(f"Conflicting Jülich labels in {fallback}")
    use = candidates["roi_excel_region"].eq("aINS") & ~recorded
    keys = list(zip(candidates.loc[use, "PAT"].map(patient_key), candidates.loc[use, "positive"]))
    matched = index.reindex(keys).fillna("").to_numpy()
    candidates.loc[use, "roi_excel_Insula_DV"] = matched
    candidates.loc[use, "roi_excel_dv_source"] = np.where(matched != "", Path(fallback).name, "")
