"""config.py — one TOML file per subject; defaults, validation, and site templates."""

from __future__ import annotations

import copy
import os

try:                                    # Python >= 3.11
    import tomllib
except ModuleNotFoundError:             # pragma: no cover
    import tomli as tomllib

DEFAULTS = {
    "subject": None,
    "output_dir": None,
    "images": {"ct": None, "t1": None},
    "coregistration": {"method": "mri_coreg", "brainvisa_dir": "", "matrix": ""},
    "freesurfer": {"home": "", "subjects_dir": "", "subject": "",     # home "": $FREESURFER_HOME
                   "threads": 6, "hcp_mmp1_annot_dir": ""},
    "naming": {"reference": "none", "path": "", "workbook_subject": "", "frame": "auto", "channels": "",
               "reverse": [], "manual": "", "warning": ""},   # warning: repeated at the top of the QC report
    "counts": {"source": "reference", "external_max": -1},
    "detection": {"mask_margin_mm": 6.0, "sigma_mm": 0.5, "min_sep_mm": 1.5, "frac": 0.5},
    "shafts": {"min_depth_mm": 5.0, "pitch_tol_mm": -1.0, "models": "", "pitch_range": [2.5, 6.0]},
    "tubes": {"implantation": "", "catalogue": "", "models": {}},     # models: lead -> model name, over the file
    "surface": {"grids": True, "leads": [], "gate": 0.45, "project": True},   # grids and strips, placed on the CT's metal
    "atlases": {"nilearn_data": "", "aal3": "", "hcp_mmp1_volume": "", "julich_brain": ""},
    "segmentations": {},                       # column name -> {volume, lut}, see validate()
    "benchmark": {"reference": ""},
}

FS_DIR = "{fs_dir}"                 # in a segmentation's volume: the subject's FreeSurfer folder

METHODS = ("shared-grid", "brainvisa", "mri_coreg", "matrix")
REFERENCES = ("none", "intranat", "brno-workbook", "uab-mapping", "table", "preproc-anat", "rosa")
COUNTS = ("reference", "channels", "none")
# references that number every contact, so that `counts.source = "reference"` can read each lead's count from them
# (a ROSA plan gives trajectories: `config.validate` refuses "reference" with it)
COUNTING_REFERENCES = ("intranat", "brno-workbook", "uab-mapping", "table", "preproc-anat")
FRAMES = ("auto", "native", "other")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path):
    with open(path, "rb") as f:
        cfg = _merge(DEFAULTS, tomllib.load(f))
    base = os.path.dirname(os.path.abspath(path))
    cfg["_config_path"] = os.path.abspath(path)
    # relative paths are relative to the config file
    for sec, keys in {"images": ["ct", "t1"], "coregistration": ["brainvisa_dir", "matrix"],
                      "naming": ["path", "channels", "manual"], "shafts": ["models"],
                      "tubes": ["implantation", "catalogue"],
                      "freesurfer": ["subjects_dir", "hcp_mmp1_annot_dir"],
                      "atlases": ["nilearn_data", "aal3", "hcp_mmp1_volume", "julich_brain"], "benchmark": ["reference"]}.items():
        for k in keys:
            v = cfg[sec].get(k)
            if v and not os.path.isabs(v):
                cfg[sec][k] = os.path.normpath(os.path.join(base, v))
    for spec in cfg["segmentations"].values():
        for k in ("volume", "lut"):
            v = spec.get(k) if isinstance(spec, dict) else None
            if v and not os.path.isabs(v) and not v.startswith(FS_DIR):
                spec[k] = os.path.normpath(os.path.join(base, v))
    if cfg["output_dir"] and not os.path.isabs(cfg["output_dir"]):
        cfg["output_dir"] = os.path.normpath(os.path.join(base, cfg["output_dir"]))
    cfg["freesurfer"]["subject"] = cfg["freesurfer"]["subject"] or cfg["subject"]
    # read when the config is loaded, so that a home left empty follows the shell it runs in
    cfg["freesurfer"]["home"] = cfg["freesurfer"]["home"] or os.environ.get("FREESURFER_HOME", "")
    if cfg["naming"]["frame"] == "auto":
        cfg["naming"]["frame"] = "native" if cfg["naming"]["reference"] in ("intranat", "table", "preproc-anat") else "other"
    return cfg


def external_max(cfg):
    """How many `external` candidate contacts a lead may get PAST its last known one.

    `counts.external_max = -1` (the default) decides it from the rest of the configuration: **2 with
    an electrode model catalogue**, 4 without one.

    With a catalogue, the fitted model says how long the lead is, and the contacts up to that length
    are placed as `extrapolated` - the ones inside the anchor bolt. The two candidates go BEYOND the
    model, and they are there for one failure: a model fitted one size too short. The catalogues step
    by two contacts (6, 8, 10, 12, 14, 16 of the same family and pitch), so a lead one size longer is
    exactly the lead that was fitted plus two contacts at the same spacing - which is what these
    candidates are. Four would cover an error of two sizes, i.e. four contacts in a row invisible in
    the CT, which is no longer an extrapolation.

    Without a catalogue nothing says where a lead ends, so the 4 candidates stand for the contacts in
    the bolt themselves. Whether they are worth proposing depends on the centre: at Grenoble the
    contacts outside the brain are not plugged into the headboxes, so they are never recorded.
    """
    ext = cfg["counts"]["external_max"]
    if not isinstance(ext, int) or isinstance(ext, bool) or ext < 0:
        return 2 if cfg["shafts"]["models"] else 4
    return ext


def unknown_settings(cfg):
    """Errors for the sections and keys of a loaded configuration that nothing reads: a key mistyped in
    a subject's TOML (`[shaft]`, `detection.sigma`) was merged beside the defaults and left the default
    in force without a word. `[segmentations]` holds tables named by the user, checked in `validate`.

    >>> cfg = _merge(DEFAULTS, {"shaft": {"min_depth_mm": 2}, "detection": {"sigma": 0.8}, "counts": "none"})
    >>> for error in unknown_settings(cfg):
    ...     print(error[:44])
    [counts] must be a table (`[counts]` then it
    unknown section or key [shaft]: the sections
    unknown key detection.sigma: [detection] has
    """
    errors = []
    sections = [k for k, v in DEFAULTS.items() if isinstance(v, dict)]
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        if key not in DEFAULTS:
            errors.append(f"unknown section or key [{key}]: the sections are {sections}, the keys outside "
                          f"them {[k for k in DEFAULTS if k not in sections]}")
        elif isinstance(DEFAULTS[key], dict) and not isinstance(value, dict):
            errors.append(f"[{key}] must be a table (`[{key}]` then its keys), got {value!r}")
    for section in sections:
        if section == "segmentations" or not isinstance(cfg.get(section), dict):
            continue
        for key in cfg[section]:
            if key not in DEFAULTS[section]:
                errors.append(f"unknown key {section}.{key}: [{section}] has {list(DEFAULTS[section])}")
    return errors


def validate(cfg):
    """(errors, notes): errors stop a run; notes say what will be skipped."""
    errors, notes = [], []
    errors += unknown_settings(cfg)
    if errors:                          # a section that is no table would break the checks below
        return errors, notes
    if cfg["counts"]["source"] not in COUNTS:
        errors.append(f"counts.source must be one of {COUNTS}, got {cfg['counts']['source']!r}")
    if cfg["naming"]["frame"] not in FRAMES:
        errors.append(f"naming.frame must be one of {FRAMES}, got {cfg['naming']['frame']!r}")
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
    for key, ok, what in (("mask_margin_mm", lambda v: v >= 0, "a number >= 0"),
                          ("sigma_mm", lambda v: v >= 0, "a number >= 0"),
                          ("min_sep_mm", lambda v: v > 0, "a number > 0"),
                          ("frac", lambda v: 0 < v <= 1, "between 0 (excluded) and 1")):
        v = cfg["detection"][key]
        if not number(v) or not ok(v):
            errors.append(f"detection.{key} must be {what}, got {v!r}")
    if not cfg.get("subject"):
        errors.append("`subject` is missing")
    if not cfg.get("output_dir"):
        errors.append("`output_dir` is missing")
    for k in ("ct", "t1"):
        p = cfg["images"].get(k)
        if not p:
            errors.append(f"images.{k} is missing")
        elif not os.path.exists(p):
            errors.append(f"images.{k} not found: {p}")
    m = cfg["coregistration"]["method"]
    if m not in METHODS:
        errors.append(f"coregistration.method must be one of {METHODS}, got {m!r}")
    if m == "brainvisa" and not os.path.isdir(cfg["coregistration"]["brainvisa_dir"] or ""):
        errors.append("coregistration.brainvisa_dir must be a folder with the BrainVISA .minf/.trm files")
    if m == "matrix" and not os.path.exists(cfg["coregistration"]["matrix"] or ""):
        errors.append("coregistration.matrix must be a text file with a 4x4 CT-voxel -> T1-scanner matrix")
    fs = cfg["freesurfer"]
    if not fs["home"] or not os.path.isdir(fs["home"]):
        errors.append("freesurfer.home (or $FREESURFER_HOME) must point to a FreeSurfer 8 install")
    if not fs["subjects_dir"]:
        errors.append("freesurfer.subjects_dir is missing")
    r = cfg["naming"]["reference"]
    if r not in REFERENCES:
        errors.append(f"naming.reference must be one of {REFERENCES}, got {r!r}")
    elif r != "none" and not os.path.exists(cfg["naming"]["path"] or ""):
        errors.append(f"naming.path not found for reference {r!r}: {cfg['naming']['path']!r}")
    if r == "rosa" and os.path.exists(cfg["naming"]["path"] or ""):
        from .naming import rosa_files
        missing = [p for p in rosa_files(cfg["naming"]["path"]) if not os.path.isfile(p)]
        if missing:
            errors.append(f"naming.reference 'rosa' needs Trajectory.xml and ElectrodeDefinition.xml side "
                          f"by side (VERA's Import_ROSA_File/Data); missing: {missing}")
    if r == "rosa" and cfg["counts"]["source"] == "reference":
        errors.append("counts.source = 'reference' is not possible with a ROSA plan, which gives trajectories, "
                      "not contact counts: use 'channels' (with naming.channels) or 'none'")
    if r == "brno-workbook" and not cfg["naming"]["workbook_subject"]:
        errors.append("naming.workbook_subject is required for the Brno workbook (e.g. '101')")
    if r == "none":
        notes.append("no naming reference: shafts stay unnamed and no contacts are placed inside bolts")
    if cfg["counts"]["source"] == "channels" and not cfg["naming"]["channels"]:
        errors.append("counts.source = 'channels' needs naming.channels")
    if cfg["counts"]["source"] == "none" and r in COUNTING_REFERENCES:
        # typically left from a configuration first named from a ROSA plan, which needs "none": each lead then
        # ends where the CT alone says - too long into the bolt, too short past a missed contact, or numbered
        # from a contact the reference does not count (UAB relocalisation of 2026-11-08: six configurations)
        notes.append(f"counts.source = 'none' although the naming reference ({r!r}) numbers every contact: "
                     "each lead's length then comes from the CT alone; counts.source = 'reference' takes each "
                     "lead's count from the reference")
    rev = cfg["naming"]["reverse"]
    if not isinstance(rev, list) or not all(isinstance(x, str) and x for x in rev):
        errors.append(f"naming.reverse must be a list of lead names, got {rev!r}")
    elif rev and r == "none":
        errors.append("naming.reverse names leads of the reference, and naming.reference is 'none'")
    elif rev:
        notes.append(f"naming.reverse: {rev} numbered from the other end than the CT suggests, as the "
                     "reference does - check them in the lead figure")
    manual = cfg["naming"]["manual"]
    if manual and not os.path.isfile(manual):
        errors.append(f"naming.manual not found: {manual!r} (the leads placed by hand, written by the viewer)")
    elif manual:
        notes.append("naming.manual: leads placed by hand from the clicks of the viewer, whatever the CT detection "
                     "made of them - check them in the lead figure")
    sf = cfg["surface"]
    if not isinstance(sf["grids"], bool):
        errors.append(f"surface.grids must be true or false, got {sf['grids']!r}")
    if not isinstance(sf["leads"], list) or not all(isinstance(x, str) and x for x in sf["leads"]):
        errors.append(f"surface.leads must be a list of lead names, e.g. [\"LBT\"], got {sf['leads']!r}")
    elif sf["leads"] and r == "none":
        errors.append("surface.leads names leads of the reference, and naming.reference is 'none': place a grid "
                      "or strip by hand in the viewer instead")
    elif sf["leads"]:
        notes.append(f"surface.leads: {sf['leads']} placed on the CT's metal from the reference, as grids or "
                     "strips - check them in the lead figure")
    if not isinstance(sf["project"], bool):
        errors.append(f"surface.project must be true or false, got {sf['project']!r}")
    if not isinstance(sf["gate"], (int, float)) or not 0 < sf["gate"] < 1:
        errors.append(f"surface.gate must lie between 0 and 1 (a share of the lead's spacing), got {sf['gate']!r}")
    s = cfg["shafts"]
    if s["models"]:
        if not os.path.isfile(s["models"]):
            errors.append(f"shafts.models not found: {s['models']!r}")
        else:
            try:
                from .models import describe, load_catalogue
                catalogue = load_catalogue(s["models"])
                notes.append(f"{len(catalogue)} electrode model(s): " + "; ".join(describe(catalogue)))
            except (ValueError, FileNotFoundError) as e:                       # noqa: PERF203
                errors.append(f"shafts.models: {e}")
    else:
        notes.append("no electrode model catalogue (shafts.models): the pitch of each lead is estimated "
                     f"within {s['pitch_range']} mm, and a lead outside that range, or not evenly spaced, "
                     f"will be wrong")
    tb = cfg["tubes"]
    given = tb["models"]
    if not isinstance(given, dict) or not all(isinstance(v, str) and v.strip() for v in given.values()):
        errors.append(f'tubes.models must be a table of lead = "model name", e.g. {{K = "Alcis-2069-EPC-18E-20"}}, '
                      f'got {given!r}')
    elif (tb["implantation"] or given) and not tb["catalogue"]:
        errors.append("tubes.catalogue is needed with tubes.implantation or tubes.models: they say which model "
                      "each lead is, the catalogue what that model looks like")
    elif tb["catalogue"] and not (tb["implantation"] or given):
        errors.append("tubes.catalogue alone names no lead's model: add tubes.implantation (an IntrAnat "
                      ".elecimplant) or tubes.models (lead = model)")
    elif tb["catalogue"]:
        for k in ("implantation", "catalogue"):
            if tb[k] and not os.path.isfile(tb[k]):
                errors.append(f"tubes.{k} not found: {tb[k]!r}")
        if not errors and r == "none":
            errors.append("tubes need a naming reference: a tube is assigned to a lead the way a shaft is named")
        if not errors:
            try:
                from .models import load_catalogue
                from .tubes import catalogue_model, lead_model_names, lead_models, unresolved_leads
                imp = lead_model_names(tb["implantation"], given)
                both = load_catalogue(tb["catalogue"])
                if s["models"] and os.path.isfile(s["models"]):
                    names = {m["name"] for m in both}
                    both += [m for m in load_catalogue(s["models"]) if m["name"] not in names]
                typo = {lead: m for lead, m in given.items() if catalogue_model(m, both) is None}
                if typo:
                    errors.append(f"tubes.models: models in neither tubes.catalogue nor shafts.models: {typo}")
                by_lead, missing = lead_models(imp, both, list(imp))
                unres = unresolved_leads(by_lead, s["pitch_range"][0])
                notes.append(f"electrode models{' (tubes.models: ' + str(sorted(given)) + ')' if given else ''}: "
                             f"{len(by_lead)}/{len(imp)} leads have a catalogue model, laid out on it where the CT "
                             f"fit chose another; "
                             + (f"{sorted(unres)} space their contacts under {s['pitch_range'][0]} mm and are "
                                f"localised from their metal tube" if unres else "none is unresolvable"))
                if missing:
                    notes.append(f"implantation: models in no catalogue, left to the CT fit: {missing}")
            except (ValueError, FileNotFoundError, KeyError) as e:              # noqa: PERF203
                errors.append(f"tubes: {e}")
    pr = s["pitch_range"]
    if not (isinstance(pr, (list, tuple)) and len(pr) == 2 and 0 < pr[0] < pr[1]):
        errors.append(f"shafts.pitch_range must be [low, high] with 0 < low < high, got {pr!r}")
    ext = cfg["counts"]["external_max"]
    if not isinstance(ext, int) or isinstance(ext, bool) or ext < -1:
        errors.append(f"counts.external_max must be a whole number >= 0, or -1 for automatic, got {ext!r}")
    elif external_max(cfg) and cfg["counts"]["source"] != "channels":
        notes.append(f"every named lead gets {external_max(cfg)} 'external' candidate contact(s) past its "
                     f"end - past its known contact count when there is one, past the last contact seen "
                     f"in the CT otherwise (counts.external_max{' = -1, automatic' if ext < 0 else ''})")
    from .anat_table import INTRANAT_COLUMNS
    for col, spec in cfg["segmentations"].items():
        if not isinstance(spec, dict):
            errors.append(f"segmentations.{col} must be a table with `volume` (and optionally `lut`)")
            continue
        if set(spec) - {"volume", "lut"}:
            errors.append(f"segmentations.{col}: unknown key(s) {sorted(set(spec) - {'volume', 'lut'})}; "
                          "only `volume` and `lut` are read")
        if col in INTRANAT_COLUMNS or not col.strip() or any(c in col for c in "\t\n"):
            errors.append(f"segmentations.{col!r}: not usable as a column name of the anatomy file "
                          f"(taken, or empty, or with a tab)")
        v, lut = spec.get("volume"), spec.get("lut")
        if not v:
            errors.append(f"segmentations.{col}.volume is missing")
        elif FS_DIR in v:
            notes.append(f"segmentations.{col}: {v} is looked for when `anat` runs, so it has to exist "
                         "by then (a segmentation made on the recon-all subject)")
        elif not os.path.isfile(v):
            errors.append(f"segmentations.{col}.volume not found: {v}")
        if lut and not os.path.isfile(lut):
            errors.append(f"segmentations.{col}.lut not found: {lut}")
        if not lut:
            notes.append(f"segmentations.{col}: no lut, so the volume's values are named by FreeSurferColorLUT.txt")
    if not fs["hcp_mmp1_annot_dir"]:
        notes.append("no HCP-MMP1 fsaverage annotation: the native HCP-MMP1 column will be N/A")
    if not cfg["atlases"]["julich_brain"]:
        notes.append("no Julich-Brain: its native and MNI columns are not written")
    elif not os.path.isdir(cfg["atlases"]["julich_brain"]):
        errors.append(f"atlases.julich_brain not found: {cfg['atlases']['julich_brain']}")
    if not cfg["atlases"]["aal3"]:
        notes.append("no AAL3: the MNI-AAL3 column will be N/A")
    return errors, notes


_COMMON_TAIL = '''
[freesurfer]
home = ""                                         # FreeSurfer 8 (license.txt inside); empty: $FREESURFER_HOME
subjects_dir = "/path/to/freesurfer_subjects"     # recon-all output; shared across subjects
threads = 6
hcp_mmp1_annot_dir = "/path/to/HCPMMP1_fsaverage" # lh/rh.HCPMMP1.annot (figshare 3498446); optional

[atlases]                                          # all optional
nilearn_data = "/path/to/nilearn_data"             # Brodmann, Juelich, Harvard-Oxford (downloaded once)
aal3 = "/path/to/AAL3/AAL3v1_1mm.nii.gz"           # AAL3v2_for_SPM12.tar.gz, downloaded by hand
hcp_mmp1_volume = "/path/to/MNI_Glasser_HCP_v1.0.nii.gz"
julich_brain = "/path/to/JulichBrain_3.1"          # the EBRAINS data package, unzipped (native and MNI columns)

# [segmentations.THOMAS]                           # optional: one column of the anatomy file per table.
# volume = "/path/to/thomas/thomas_LR.nii.gz"      # label volume made on this patient's T1 (scanner space); for
# lut = "/path/to/thomas/thomas_LR_lut.txt"        # THOMAS, the two files labels.combine_thomas writes, not its
#                                                  # sthomas_LR_labels. `value name` per line; empty: FreeSurferColorLUT.txt
# [segmentations.FS-thalamus]                      # FreeSurfer's, after segment_subregions thalamus --cross <subject>
# volume = "{fs_dir}/mri/ThalamicNuclei.mgz"
'''

TEMPLATES = {
    "brno": '''# Brno: CT and MRI already on one voxel grid; names from the Brno contacts workbook.
subject = "sub-101"
output_dir = "/path/to/localisation"

[images]
ct = "/path/to/sub-101/anat/native/native_ct_cropped.nii"
t1 = "/path/to/sub-101/anat/native/native_mri_cropped.nii"

[coregistration]
method = "shared-grid"            # checked: CT and MRI must share shape and affine

[naming]
reference = "brno-workbook"
path = "/path/to/SEEG - kontakty - sab.xls"
workbook_subject = "101"          # the workbook's code ("seeg-101" or "101"); sub-105a's is "105"
channels = "/path/to/sub-101_..._channels.tsv"   # optional: which contacts were recorded

[counts]
source = "reference"              # the workbook lists whole leads
''' + _COMMON_TAIL,
    "grenoble-intranat": '''# Grenoble, archived patient with an IntrAnat/BrainVISA project: trusted CT->T1 transform,
# names (and a benchmark) from IntrAnat's own export.
subject = "sub-gre01"
output_dir = "/path/to/localisation"

[images]
ct = "/path/to/sub-gre01/anat/native/gre01_ct.nii"   # header is a placeholder: do NOT use mri_coreg on it as is
t1 = "/path/to/sub-gre01/anat/native/gre01_t1.nii"

[coregistration]
method = "brainvisa"
brainvisa_dir = "/path/to/sub-gre01/anat/native/brainvisa"   # the .nii.minf, .trm and .trm.minf files

[naming]
reference = "intranat"            # native frame: matched without registration
path = "/path/to/sub-gre01/anat/orig/sub-gre01_anat.csv"

[counts]
source = "reference"

[benchmark]
reference = "/path/to/sub-gre01/anat/orig/sub-gre01_anat.csv"

[tubes]                           # optional: the electrode model of each lead; leads spaced under 2.5 mm
implantation = ""                 # (Alcis 18E-20) are placed from their metal tube, the others laid out on
catalogue = ""                    # their model: /path/to/Gre_YYYY_NAMEn/implantation/Gre_YYYY_NAMEn.elecimplant
                                  # and /path/to/seegma/localisation/electrode_models/Alcis_models.toml
models = {}                       # lead = "model" without an .elecimplant or over it: {K = "Alcis-2069-EPC-18E-20"}
''' + _COMMON_TAIL,
    "grenoble": '''# Grenoble, new patient (no IntrAnat): raw CT and T1 NIfTI converted from DICOM (dcm2niix),
# FreeSurfer coregistration, names from a small hand-made table.
subject = "sub-new01"
output_dir = "/path/to/localisation"

[images]
ct = "/path/to/sub-new01_ct.nii.gz"
t1 = "/path/to/sub-new01_t1.nii.gz"

[coregistration]
method = "mri_coreg"              # FreeSurfer rigid; median 0.04-0.24 mm vs BrainVISA (7 subjects)

[naming]
reference = "table"               # CSV: contact,x,y,z in T1 scanner mm; two contacts per lead suffice
path = "/path/to/sub-new01_leads.csv"
channels = "/path/to/sub-new01_channels.tsv"

[counts]
source = "channels"               # highest recorded contact number per lead (a lower bound)
''' + _COMMON_TAIL,
    "uab": '''# UAB: raw CT and T1 (dcm2niix), FreeSurfer coregistration; names from UAB's existing
# electrode mapping table (MNI coordinates), which is registered to the detected shafts.
subject = "sub-01"
output_dir = "/path/to/localisation"

[images]
ct = "/path/to/sub-01_ct.nii.gz"
t1 = "/path/to/sub-01_t1.nii.gz"

[coregistration]
method = "mri_coreg"

[naming]
reference = "uab-mapping"         # 03_electrode_mapping_MNI_with_region.csv; frame "other" -> registered
path = "/path/to/sub-01/anat/03_electrode_mapping_MNI_with_region.csv"
channels = ""                     # optional

[counts]
source = "reference"              # highest contact number per lead in the mapping table
''' + _COMMON_TAIL,
    "rosa": '''# Names from the ROSA implantation plan (VERA's Import_ROSA_File/Data): planned trajectories
# and lead names, registered to the shafts detected in the CT. No other VERA output is used.
subject = "sub-01"
output_dir = "/path/to/localisation"

[images]
ct = "/path/to/sub-01_ct.nii"     # e.g. VERA_<name>/CT_Loader/Data/CT.nii
t1 = "/path/to/sub-01_t1.nii"     # e.g. VERA_<name>/MRI_Loader/Data/MRI.nii

[coregistration]
method = "mri_coreg"

[naming]
reference = "rosa"                # frame "other": the plan is registered to the detected shafts
path = "/path/to/sub-01/rosa"     # the folder holding Trajectory.xml and ElectrodeDefinition.xml
channels = ""                     # a channel list, when the recording already exists

[counts]
source = "none"                   # a plan gives no contact count; "channels" when a channel list exists
external_max = -1                 # candidate contacts past the last one seen in the CT (kind "external"):
                                  # -1 = 2 with a [shafts] models catalogue, 4 without one; 0 = none
''' + _COMMON_TAIL,
}
