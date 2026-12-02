"""seegma.intake: the pseudonymised copy of a study's raw data, made before step01 and before any AI
assistant, shared server or colleague outside the clinical team sees the data.

DRAFT (2026-11-17). See docs/preprocessing/intake.md. Dates are never changed: the recordings keep
their date and time, as the steps and the clinical notes of the stay use them. The patient's birth date,
read in the headers, is the one exception: it is overwritten wherever it is found.

    seegma-intake recordings SRC DST --private DIR [--names FILE]
    seegma-intake images     SRC DST --private DIR [--names FILE] [--deface]
    seegma-intake scan       DST     --private DIR [--names FILE]

SRC is laid out as `data_path` (docs/preprocessing/README.md, "Data organization"): one folder per
subject, named after its original identifier, and the preproc table beside them. For `images`, SRC
holds one folder per subject too (Imagerie/<site>/ on the vault). DST receives the same layout with
each subject under a random pseudonym (`ps` and six hexadecimal digits), and becomes the
`data_path` of the study. The private folder holds what links the two and must stay where no AI
assistant works:

    key.csv     original identifier, pseudonym: reused by every later run, so a subject keeps its
                pseudonym across the recordings, the images and new sessions
    names_found.csv   the patient names read in the headers of the raw files (EDF patient field,
                Micromed surname and name, DICOM PatientName), and the birth date they give in the
                forms a note may use (05-JUN-1980, 05/06/1980, 1980-06-05...), hunted for like those
                of --names; the birth date is the only date ever overwritten
    Each name is searched for with its accents composed or decomposed (NFC, NFD), in lower, upper
    and title case, and without accents.
    files.csv   original path -> staged path of every file
    intake_<time>.log   the detailed log, which names the original files

The console and DST's intake_report.tsv name only pseudonyms and staged paths, so that the output of
a run can be read by anyone, an AI assistant included.

What is changed, file by file:

  - EDF/EDF+ (.edf): the patient field becomes 'X X X X'; the recording field 'Startdate <date> X X X'
    (the hospital code, the technician and the equipment go; its date stays as written); the names (--names and
    names_found.csv) in the annotations are overwritten with X, byte for byte, so the records keep
    their layout. The signal bytes are compared with the source afterwards.
  - Micromed (.trc, header type 4): surname and name become 'X', the birth date zero; the names in
    the notes are overwritten with X. The signal bytes are compared with the source afterwards.
  - Every recording is renamed rec-01, rec-02... in its folder (the original name can hold the
    patient's name), and the preproc table's file columns follow.
  - The preproc table (a .csv or .tsv at the top of SRC with a CHU_ID column): CHU_ID becomes the
    pseudonym, the file columns follow the renamed files, columns named like an identity (name, nom,
    prenom, birth, naissance, ipp, nip, ssn, address, phone, email...) are dropped.
  - Text files (.csv .tsv .txt .json .toml .mrk .log .xml .md): the original identifier becomes the
    pseudonym and the names become X.
  - NIfTI (.nii, .nii.gz): aux_file and db_name are cleared and the names taken out of descrip; with
    --deface (off by default), the T1 (a name holding t1, mprage or mri) loses its face, and only its
    face, to FreeSurfer's mideface (DEFACE_COMMAND); before that, with one CT and one T1, the CT
    voxel -> T1 scanner mm matrix is computed on the T1 as it was and staged as ct_vox_to_t1.txt.
  - DICOM folders: converted with dcm2niix -ba o (identity stripped, dates kept: -ba y would strip the
    dates too), then as NIfTI above; secondary captures (screen
    shots, possibly with burned-in text) are left out.
  - JSON sidecars: the keys of DICOM_DENY (PatientName, PatientID, PatientBirthDate, the physicians,
    the accession number...) go; the dates stay.
  - Anything else (.xlsx, .mat, .pdf, .docx, other recording formats) is not copied, and is listed;
    --allow-ext copies the extensions it names unchanged, marked as not checked.

What it cannot see: a name glued to other letters ('DupontJ'), a name in a binary file copied with
--allow-ext, burned-in text in the pixels of an image, the face on a CT (not defaced).
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from struct import unpack

import numpy as np

__all__ = ["Key", "Scrubber", "read_names", "pseudonymise_edf", "pseudonymise_trc", "clean_nifti",
           "clean_json", "intake_recordings", "intake_images", "scan", "main"]

# named, not __name__: run as a file (python intake.py), the module is __main__, whose messages
# would not reach the private log
logger = logging.getLogger("seegma.intake")

PSEUDONYM_RE = re.compile(r"^ps[0-9a-f]{6}$")
MIN_STRING = 3                    # shorter strings cannot be searched without hitting everything
TEXT_EXT = {".csv", ".tsv", ".txt", ".json", ".toml", ".mrk", ".log", ".xml", ".md"}
NIFTI_EXT = (".nii", ".nii.gz")
OTHER_RECORDINGS = {".vhdr", ".vmrk", ".eeg", ".fif", ".ncs", ".nev", ".nse", ".ntt", ".dat", ".bdf"}
T1_RE = re.compile(r"t1|mprage|mri", re.IGNORECASE)
IDENTITY_COLUMN_RE = re.compile(
    r"(^|[_ ])(nom|name|names|surname|prenom|prénom|firstname|first_name|lastname|last_name|birth|"
    r"birthdate|naissance|dob|ddn|ipp|nip|ssn|secu|insee|address|adresse|phone|tel|email|mail)($|[_ ])",
    re.IGNORECASE)
FILE_COLUMNS = ("ieeg_file", "anat_file", "recording_anat_file", "channel_map_file", "behav_file")
DICOM_DENY = {
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge", "PatientWeight",
    "PatientSize", "OtherPatientIDs", "PatientAddress", "PatientTelephoneNumbers", "AccessionNumber",
    "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName", "InstitutionAddress",
    "InstitutionalDepartmentName", "StationName", "DeviceSerialNumber", "StudyInstanceUID",
    "SeriesInstanceUID", "StudyID", "RequestingPhysician", "PatientBirthName", "PatientMotherBirthName",
}
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
# the least defacing mideface does: the face, not the ears (--no-ears), the forehead (--forehead) or
# the back of the head (--back-of-head); no head surface afterwards (--no-post). Tried on one T1
# (docs/preprocessing/intake.md): no voxel of the brain changed
DEFACE_COMMAND = "mideface --i {in} --o {out} --odir {tmp} --no-ears --no-post --threads 4"


# ----------------------------------------------------------------------------------------- the key

class Key:
    """key.csv of the private folder: {original identifier: pseudonym}, and names_found.csv beside it:
    {original identifier: [names read in its raw headers]}."""

    def __init__(self, private_dir):
        self.path = Path(private_dir) / "key.csv"
        self.names_path = Path(private_dir) / "names_found.csv"
        self.rows, self.found = {}, {}
        if self.path.is_file():
            with open(self.path, newline="", encoding="utf-8") as f:
                self.rows = {row["original"]: row["pseudonym"] for row in csv.DictReader(f)}
        if self.names_path.is_file():
            with open(self.names_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.found.setdefault(row["original"], []).append(row["name"])

    def get(self, original):
        """The pseudonym of `original`, drawn the first time it is seen."""
        if original not in self.rows:
            taken = set(self.rows.values())
            pseudonym = "ps" + secrets.token_hex(3)
            while pseudonym in taken:
                pseudonym = "ps" + secrets.token_hex(3)
            self.rows[original] = pseudonym
            self.save()
        return self.rows[original]

    def add_names(self, original, names):
        """Keep the names read in the headers of `original`'s files; returns how many were new."""
        known = self.found.setdefault(original, [])
        new = [n for n in dict.fromkeys(names) if n.casefold() not in {k.casefold() for k in known}]
        known.extend(new)
        if new:
            self.save()
        return len(new)

    def names(self, original):
        return list(self.found.get(original, []))

    def originals(self):
        return list(self.rows)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("original", "pseudonym"))
            for original, pseudonym in sorted(self.rows.items(), key=lambda r: r[1]):
                writer.writerow([original, pseudonym])
        with open(self.names_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("original", "name"))
            for original, names in sorted(self.found.items()):
                writer.writerows([original, n] for n in names)


def read_names(path):
    """The strings to hunt for (surnames, first names, hospital numbers), one per line, '#' comments.
    Each comes with its form without accents ('Rivière' -> 'Riviere'), and a compound name with each
    of its parts long enough to be searched ('Dupont-Durand' -> 'Dupont', 'Durand'), since a note
    may give only one."""
    if not path:
        return []
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if len(line) < MIN_STRING:
            raise ValueError(f"--names: {line!r} is shorter than {MIN_STRING} characters and cannot be "
                             "searched without hitting ordinary text; give the whole name")
        parts = [p for p in re.split(r"[\s\-']+", line) if len(p) >= MIN_STRING]
        for name in [line] + (parts if len(parts) > 1 or parts[:1] != [line] else []):
            names.append(name)
            if _fold(name) != name:
                names.append(_fold(name))
    return list(dict.fromkeys(names))


def _fold(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _norm(text):
    """The form a match is looked up by: composed accents (NFC), case folded."""
    return unicodedata.normalize("NFC", text).casefold()


def _spellings(text):
    """The ways `text` can be written in a file: accents composed (NFC) or decomposed (NFD, as macOS
    and some copies write them), and in lower, upper and title case (a bytes pattern ignores the case
    of ASCII letters only, so 'HÉLÈNE' must be searched for as such)."""
    forms = set()
    for form in {unicodedata.normalize("NFC", text), unicodedata.normalize("NFD", text)}:
        forms |= {form, form.lower(), form.upper(), form.title()}
    return forms


def birth_date_strings(year, month, day):
    """The ways a birth date read in a header can be written again in a note: 05-JUN-1980,
    05/06/1980, 06/05/1980, 05.06.1980, 05-06-1980, 1980-06-05, 05/06/80. Only these, and only the
    patient's own birth date: no other date is ever changed."""
    try:
        datetime(year, month, day)
    except (TypeError, ValueError):
        return []
    d, m, y = f"{day:02d}", f"{month:02d}", f"{year:04d}"
    return [f"{d}-{MONTHS[month - 1]}-{y}", f"{d}/{m}/{y}", f"{m}/{d}/{y}", f"{d}.{m}.{y}", f"{d}-{m}-{y}",
            f"{y}-{m}-{d}", f"{d}/{m}/{y[2:]}"]


# ------------------------------------------------------------------------------------ the scrubber

def _bounded(alternatives, as_bytes=False):
    """A case-insensitive pattern matching any of `alternatives` as a whole word: no letter or digit
    on either side (an underscore, a dash, a dot or a space bounds it)."""
    alternatives = sorted(set(alternatives), key=len, reverse=True)
    if as_bytes:
        body = b"|".join(re.escape(a) for a in alternatives)
        return re.compile(rb"(?<![A-Za-z0-9])(" + body + rb")(?![A-Za-z0-9])", re.IGNORECASE)
    body = "|".join(re.escape(a) for a in alternatives)
    return re.compile(r"(?<![A-Za-z0-9])(" + body + r")(?![A-Za-z0-9])", re.IGNORECASE)


class Scrubber:
    """Replaces, in text and in file names, each key of `replacements` by its value (an original
    identifier by its pseudonym) and each of `names` by as many X; in binary fields, both by as many
    X, so that the bytes keep their places."""

    def __init__(self, replacements=None, names=()):
        self.table = {_norm(k): v for k, v in (replacements or {}).items() if k}
        spelled = {}
        for k, v in (replacements or {}).items():
            if k:
                spelled.update(dict.fromkeys(_spellings(k)))
        for name in names:
            self.table.setdefault(_norm(name), "X" * len(name))
            spelled.update(dict.fromkeys(_spellings(name)))
        self.pattern = _bounded(spelled) if spelled else None
        variants = set()
        for k in spelled:
            for encoding in ("latin-1", "utf-8"):
                try:
                    variants.add(k.encode(encoding))
                except UnicodeEncodeError:
                    pass
        self.bytes_pattern = _bounded(variants, as_bytes=True) if variants else None

    def text(self, text):
        """(text with the replacements, number of replacements)."""
        if self.pattern is None:
            return text, 0
        def replace(m):
            value = self.table.get(_norm(m.group(1)))
            # a name becomes as many X as the match has characters (a decomposed accent counts two)
            return value if value and value.strip("X") else "X" * len(m.group(1))
        return self.pattern.subn(replace, text)

    def blank(self, data):
        """(bytes with every match overwritten by X, same length, number of matches)."""
        if self.bytes_pattern is None:
            return data, 0
        return self.bytes_pattern.subn(lambda m: b"X" * len(m.group(1)), data)

    def find(self, text):
        """The matches in `text` (str or bytes), for the final scan."""
        if isinstance(text, bytes):
            return [m.group(1) for m in self.bytes_pattern.finditer(text)] if self.bytes_pattern else []
        return [m.group(1) for m in self.pattern.finditer(text)] if self.pattern else []


# --------------------------------------------------------------------------------------- copying

def _copy_hashing(src, dst, skip):
    """Copy `src` to `dst`, returning the SHA-256 of the bytes after the first `skip`."""
    digest = hashlib.sha256()
    done = 0
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while chunk := fin.read(8 << 20):
            fout.write(chunk)
            if done + len(chunk) > skip:
                digest.update(chunk[max(0, skip - done):])
            done += len(chunk)
    return digest.hexdigest()


def _hash_from(path, skip):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(skip)
        while chunk := f.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------- EDF

def _edf_fields(path):
    """The fixed fields of an EDF/EDF+ header (EDF+D included: the intake copies records, whatever
    their dates), read here rather than by seegma.io.edf so that it does not depend on what the
    pipeline's reader accepts."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(256)
        if head[0:8].strip() != b"0":
            raise ValueError("not an EDF file (BDF and the others are not handled)")
        n_header, n_records, ns = int(head[184:192]), int(head[236:244]), int(head[252:256])
        signals = f.read(256 * ns)
    labels = [signals[16 * i:16 * (i + 1)].decode("latin-1").strip() for i in range(ns)]
    at = (16 + 80 + 8 * 5 + 80) * ns       # label, transducer, dimension, 4 ranges, prefiltering
    spr = np.array([int(signals[at + 8 * i:at + 8 * (i + 1)]) for i in range(ns)], dtype=np.int64)
    bytes_per_record = int(spr.sum()) * 2
    if n_records < 0:                      # -1: unknown, as written while recording
        n_records = (size - n_header) // bytes_per_record
    if n_header != 256 * (ns + 1) or n_header + n_records * bytes_per_record != size:
        raise ValueError("EDF header and file size disagree")
    day, month, year = (int(x) for x in head[168:176].decode("ascii").split("."))
    hour, minute, second = (int(x) for x in head[176:184].decode("ascii").split("."))
    return dict(labels=labels, n_samples_per_record=spr, n_records=n_records, n_header_bytes=n_header,
                bytes_per_record=bytes_per_record,
                is_annotation=np.array([lab.lower().replace(" ", "") == "edfannotations" for lab in labels]),
                meas_date=datetime(year + (2000 if year < 85 else 1900), month, day, hour, minute, second))


def _edf_signal_digest(path, fields):
    """SHA-256 of the data records without the annotation channels: what must not change."""
    spr = fields["n_samples_per_record"]
    keep = np.concatenate([np.arange(o, o + n) for o, n, a in
                           zip(np.concatenate([[0], np.cumsum(spr)[:-1]]), spr, fields["is_annotation"])
                           if not a] or [np.array([], dtype=int)])
    total = int(spr.sum())
    batch = max(1, int(8e6 // fields["bytes_per_record"]))
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(fields["n_header_bytes"])
        for start in range(0, fields["n_records"], batch):
            n = min(batch, fields["n_records"] - start)
            block = np.frombuffer(f.read(n * fields["bytes_per_record"]), dtype="<i2").reshape(n, total)
            digest.update(np.ascontiguousarray(block[:, keep]).tobytes())
    return digest.hexdigest()


def _blank_edf_annotations(f, fields, scrubber):
    """Overwrite the matches of `scrubber` in the annotation channels, in place; returns their count."""
    annot = np.where(fields["is_annotation"])[0]
    if not len(annot) or scrubber.bytes_pattern is None:
        return 0
    spr = fields["n_samples_per_record"]
    offsets = np.concatenate([[0], np.cumsum(spr)]) * 2   # in bytes, within a record
    record = fields["bytes_per_record"]
    batch = max(1, int(8e6 // record))
    count = 0
    for start in range(0, fields["n_records"], batch):
        n = min(batch, fields["n_records"] - start)
        position = fields["n_header_bytes"] + start * record
        f.seek(position)
        block = bytearray(f.read(n * record))
        changed = False
        for r in range(n):
            for ch in annot:
                a, b = r * record + offsets[ch], r * record + offsets[ch + 1]
                blanked, k = scrubber.blank(bytes(block[a:b]))
                if k:
                    block[a:b] = blanked
                    count += k
                    changed = True
        if changed:
            f.seek(position)
            f.write(block)
    return count


def pseudonymise_edf(src, dst, scrubber):
    """The EDF `src` copied to `dst` without identity (module docstring). Returns a dict of what was
    done; raises if the copy's signal differs from the source's."""
    fields = _edf_fields(src)
    date = fields["meas_date"]
    with open(src, "rb") as f:
        f.seek(88)
        recording = f.read(80).decode("latin-1").split()
    # the date of the recording field as the source writes it ('X' when unknown): dates stay
    startdate = recording[1] if recording[:1] == ["Startdate"] and len(recording) > 1 else "X"
    _copy_hashing(src, dst, fields["n_header_bytes"])
    with open(dst, "r+b") as f:
        f.seek(8)
        f.write("X X X X".ljust(80).encode("ascii"))
        f.write(f"Startdate {startdate} X X X".ljust(80).encode("latin-1"))
        blanked = _blank_edf_annotations(f, fields, scrubber)
    # the check: the header reads back with the new date, the signal is the source's
    after = _edf_fields(dst)
    if after["meas_date"] != date or after["labels"] != fields["labels"]:
        raise RuntimeError("the staged EDF header does not read back as written")
    if _edf_signal_digest(src, fields) != _edf_signal_digest(dst, after):
        raise RuntimeError("the signal of the staged EDF differs from the source")
    return dict(kind="edf", annotations_blanked=blanked, signal="identical")


# ---------------------------------------------------------------------------------------- Micromed

TRC_SURNAME, TRC_NAME, TRC_BIRTH, TRC_DATE = (64, 22), (86, 20), (106, 3), (128, 3)
TRC_DATA_ADDRESS, TRC_HEADER_TYPE, TRC_ZONES, TRC_N_ZONES = 138, 175, 176, 15
TRC_NOTE = np.dtype([("sample", "<u4"), ("text", "S40")])


def _trc_layout(head):
    """(data address, {zone name: (position, length)}) of a Micromed header type 4."""
    header_type = head[TRC_HEADER_TYPE]
    if header_type != 4:
        raise ValueError(f"Micromed header type {header_type}: only type 4 is handled")
    data_address = unpack("<I", head[TRC_DATA_ADDRESS:TRC_DATA_ADDRESS + 4])[0]
    zones = {}
    for i in range(TRC_N_ZONES):
        name, position, length = unpack("<8sII", head[TRC_ZONES + 16 * i:TRC_ZONES + 16 * (i + 1)])
        zones[name.decode("latin-1").strip()] = (position, length)
    return data_address, zones


def _trc_date(head):
    day, month, year = unpack("bbb", head[TRC_DATE[0]:TRC_DATE[0] + 3])
    return datetime(year + 1900, month, day)


def pseudonymise_trc(src, dst, scrubber):
    """The Micromed `src` copied to `dst` without identity (module docstring)."""
    with open(src, "rb") as f:
        head = f.read(TRC_ZONES + 16 * TRC_N_ZONES)
        data_address, zones = _trc_layout(head)
        f.seek(0)
        head = f.read(data_address)
    date = _trc_date(head)
    source_digest = _copy_hashing(src, dst, data_address)
    blanked = 0
    with open(dst, "r+b") as f:
        for (position, width), value in ((TRC_SURNAME, b"X"), (TRC_NAME, b"X")):
            f.seek(position)
            f.write(value.ljust(width, b" "))
        f.seek(TRC_BIRTH[0])
        f.write(b"\x00\x00\x00")
        if "NOTE" in zones:
            position, length = zones["NOTE"]
            f.seek(position)
            notes = bytearray(f.read(length))
            for i in range(length // TRC_NOTE.itemsize):
                a = i * TRC_NOTE.itemsize + 4
                text, k = scrubber.blank(bytes(notes[a:a + 40]))
                if k:
                    notes[a:a + 40] = text
                    blanked += k
            f.seek(position)
            f.write(notes)
    with open(dst, "rb") as f:
        head = f.read(data_address)
    if _trc_date(head) != date or head[TRC_SURNAME[0]:TRC_SURNAME[0] + 22].strip() != b"X":
        raise RuntimeError("the staged Micromed header does not read back as written")
    if _hash_from(dst, data_address) != source_digest:
        raise RuntimeError("the signal of the staged Micromed file differs from the source")
    return dict(kind="trc", notes_blanked=blanked, signal="identical")


# ------------------------------------------------------------------------------- text, JSON, NIfTI

def _read_text(path):
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _drop_keys(obj):
    if isinstance(obj, dict):
        return {k: _drop_keys(v) for k, v in obj.items() if k not in DICOM_DENY}
    if isinstance(obj, list):
        return [_drop_keys(v) for v in obj]
    return obj


def clean_json(src, dst, scrubber):
    """A JSON sidecar without the keys of DICOM_DENY, its strings scrubbed."""
    text, encoding = _read_text(src)
    try:
        content = json.loads(text)
        dropped = len(_keys_of(content) & DICOM_DENY)
        text = json.dumps(_drop_keys(content), indent=4, ensure_ascii=False)
    except json.JSONDecodeError:
        dropped = 0
    text, n = scrubber.text(text)
    Path(dst).write_text(text, encoding=encoding)
    return dict(kind="json", keys_dropped=dropped, replaced=n, check="dates")


def _keys_of(obj):
    if isinstance(obj, dict):
        return set(obj) | set().union(*(_keys_of(v) for v in obj.values()))
    if isinstance(obj, list):
        return set().union(*(_keys_of(v) for v in obj)) if obj else set()
    return set()


def clean_text(src, dst, scrubber):
    text, encoding = _read_text(src)
    text, n = scrubber.text(text)
    Path(dst).write_text(text, encoding=encoding)
    return dict(kind="text", replaced=n, check="dates")


def clean_nifti(src, dst, scrubber):
    """A NIfTI without aux_file and db_name, the names taken out of descrip. Only the header block
    is rewritten (its layout from nibabel); every byte after it - extensions, voxels - is copied as
    it is, and compared with the source afterwards."""
    import gzip

    import nibabel as nib
    header = nib.load(str(src)).header.copy()
    size = int(header["sizeof_hdr"])
    descrip = header["descrip"].item().decode("latin-1").rstrip("\x00")
    descrip, _ = scrubber.text(descrip)
    # the file's own header bytes, with only these fields overwritten (nibabel's binaryblock of a
    # loaded header is not the file's: vox_offset comes back 0)
    fields = type(header).template_dtype.fields
    opener = gzip.open if str(src).lower().endswith(".gz") else open
    with opener(src, "rb") as fin, opener(dst, "wb") as fout:
        block = bytearray(fin.read(size))
        for name, value in (("descrip", descrip.encode("latin-1")), ("aux_file", b""), ("db_name", b"")):
            if name in fields:
                width, offset = fields[name][0].itemsize, fields[name][1]
                block[offset:offset + width] = value[:width].ljust(width, b"\x00")
        fout.write(block)
        shutil.copyfileobj(fin, fout, 8 << 20)

    def rest(path):
        digest = hashlib.sha256()
        with opener(path, "rb") as f:
            f.read(size)
            while chunk := f.read(8 << 20):
                digest.update(chunk)
        return digest.hexdigest()

    if rest(src) != rest(dst):
        raise RuntimeError("the voxels of the staged NIfTI differ from the source")
    return dict(kind="nifti", header="cleared", voxels="identical")


def _is_nifti(name):
    return name.lower().endswith(NIFTI_EXT)


def _is_dicom(path):
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


# ----------------------------------------------------------------------------------------- runs

@dataclass
class Run:
    """One intake: where things go, what is logged, what the report says."""
    src: Path
    dst: Path
    private: Path
    names: list
    overwrite: bool = False
    allow_ext: tuple = ()
    report: list = field(default_factory=list)
    files: list = field(default_factory=list)
    failures: int = 0

    def __post_init__(self):
        self.src, self.dst, self.private = (Path(p).resolve() for p in (self.src, self.dst, self.private))
        if self.private == self.dst or self.dst in self.private.parents:
            raise ValueError("the private folder must not be inside the staging folder")
        if self.src == self.dst or self.src in self.dst.parents:
            raise ValueError("the staging folder must not be inside the source folder")
        self.key = Key(self.private)

    def staged(self, path, kind, action, **notes):
        rel = Path(path).relative_to(self.dst).as_posix()
        self.report.append(dict(staged=rel, kind=kind, action=action,
                                notes="; ".join(f"{k}={v}" for k, v in notes.items())))
        return rel

    def amend(self, path, **notes):
        """Add notes to the report row of a staged file."""
        rel = Path(path).relative_to(self.dst).as_posix()
        for row in self.report:
            if row["staged"] == rel:
                kept = dict(n.split("=", 1) for n in row["notes"].split("; ") if "=" in n)
                kept.update({k: str(v) for k, v in notes.items()})
                row["notes"] = "; ".join(f"{k}={v}" for k, v in kept.items())

    def record(self, original, staged_rel, kind, action):
        self.files.append(dict(original=str(original), staged=staged_rel or "", kind=kind, action=action))

    def target(self, path):
        if path.exists() and not self.overwrite:
            raise FileExistsError("staged file exists (use --overwrite)")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_outputs(self):
        report = self.dst / "intake_report.tsv"
        rows = []
        if report.is_file():
            with open(report, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f, delimiter="\t")]
        done = {r["staged"] for r in self.report}
        rows = [r for r in rows if r["staged"] not in done] + self.report
        self.dst.mkdir(parents=True, exist_ok=True)
        with open(report, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["staged", "kind", "action", "notes"], delimiter="\t")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["staged"]))
        files = self.private / "files.csv"
        old = []
        if files.is_file():
            with open(files, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
        seen = {r["original"] for r in self.files}
        with open(files, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["original", "staged", "kind", "action"])
            writer.writeheader()
            writer.writerows([r for r in old if r["original"] not in seen] + self.files)


def _subjects(src):
    return sorted(p for p in Path(src).iterdir() if p.is_dir() and not p.name.startswith("."))


def _walk(folder):
    for root, dirs, files in os.walk(folder, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if not name.startswith("."):
                yield Path(root) / name


def _ext(path):
    name = path.name.lower()
    return ".nii.gz" if name.endswith(".nii.gz") else path.suffix.lower()


def _staged_dir(run, subject_dst, rel_dir, scrubber):
    parts = [scrubber.text(part)[0] for part in rel_dir.parts]
    return subject_dst.joinpath(*parts)


def _subject_names(run, original):
    """--names, and the names read in the headers of this subject's raw files."""
    names = list(run.names)
    for name in run.key.names(original):
        names += [name] + ([_fold(name)] if _fold(name) != name else [])
    return names


def _subject_scrubber(run, original, pseudonym, extra=None):
    return Scrubber({original: pseudonym, **(extra or {})}, _subject_names(run, original))


def _blanker(run, original):
    """The scrubber of binary fields (annotations, notes): the original identifier and the names."""
    return Scrubber({}, [s for s in [original] + _subject_names(run, original) if len(s) >= MIN_STRING])


# --------------------------------------------------------------------- names read in raw headers

STOPWORDS = {"patient", "male", "female", "unknown", "anonymous", "anon", "none", "startdate", "x"} | \
    {m.lower() for m in MONTHS}


def _name_tokens(text):
    """The parts of a name field that can be hunted for: at least MIN_STRING characters, no digit (a
    date, a code: see _code), not a word of the field's own syntax; a compound name also whole
    ('Dupont-Durand')."""
    tokens = []
    for whole in re.split(r"[\s_,;^/|()\[\]]+", text):
        whole = whole.strip(".'-")
        for token in [whole] + (whole.split("-") if "-" in whole else []):
            if len(token) >= MIN_STRING and not re.search(r"[\d_]", token) and token.casefold() not in STOPWORDS:
                tokens.append(token)
    return tokens


def _code(text):
    """A hospital code worth hunting for: long enough not to hit ordinary numbers."""
    text = text.strip()
    return [text] if len(text) >= 6 and text.upper() != "X" else []


def _edf_birth_date(text):
    """The birth date written dd-MMM-yyyy in an EDF patient field, as birth_date_strings."""
    m = re.search(r"\b(\d{2})-([A-Za-z]{3})-(\d{4})\b", text)
    if not m or m.group(2).upper() not in MONTHS:
        return []
    return birth_date_strings(int(m.group(3)), MONTHS.index(m.group(2).upper()) + 1, int(m.group(1)))


def edf_header_names(path):
    """The names in an EDF's patient field ('code sex birthdate name' in EDF+, free text in EDF), its
    birth date and its hospital code (recording field of EDF+)."""
    with open(path, "rb") as f:
        head = f.read(256)
    patient = head[8:88].decode("latin-1").strip()
    recording = head[88:168].decode("latin-1").split()
    fields = patient.split()
    if head[192:196] == b"EDF+" and len(fields) >= 4:
        names = _code(fields[0]) + _name_tokens(" ".join(fields[3:]).replace("_", " "))
    else:
        names = _name_tokens(patient)
    names += _edf_birth_date(patient)
    if recording[:1] == ["Startdate"] and len(recording) >= 3:
        names += _code(recording[2])
    return names


def trc_header_names(path):
    """The surname, name and birth date of a Micromed header."""
    with open(path, "rb") as f:
        head = f.read(TRC_BIRTH[0] + TRC_BIRTH[1])
    surname = head[TRC_SURNAME[0]:TRC_SURNAME[0] + TRC_SURNAME[1]].decode("latin-1").strip(" \x00")
    name = head[TRC_NAME[0]:TRC_NAME[0] + TRC_NAME[1]].decode("latin-1").strip(" \x00")
    day, month, year = unpack("bbb", head[TRC_BIRTH[0]:TRC_BIRTH[0] + 3])
    return _name_tokens(surname) + _name_tokens(name) + birth_date_strings(year + 1900, month, day)


def dicom_header_names(folder):
    """PatientName and PatientID of one DICOM folder, read by dcm2niix from one of its files."""
    from seegma.localisation.prepare import find_dcm2niix
    exe = find_dcm2niix(why="a DICOM folder is staged")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([exe, "-ba", "n", "-b", "o", "-s", "y", "-d", "0", "-f", "meta", "-o", tmp,
                        str(next(p for p in sorted(Path(folder).iterdir()) if _is_dicom(p)))],
                       capture_output=True, text=True)
        names = []
        for sidecar in Path(tmp).glob("*.json"):
            meta = json.loads(sidecar.read_text())
            names += _name_tokens(str(meta.get("PatientName", "")))
            names += _code(str(meta.get("PatientID", "")))
            names += _dicom_birth_date(meta.get("PatientBirthDate", ""))
    return names


def _dicom_birth_date(value):
    """PatientBirthDate as dcm2niix writes it in a sidecar (1980-06-05) or as DICOM stores it
    (19800605), as birth_date_strings."""
    digits = re.sub(r"\D", "", str(value))
    if len(digits) != 8:
        return []
    return birth_date_strings(int(digits[:4]), int(digits[4:6]), int(digits[6:]))


def _harvest(run, original, paths, reader):
    """Read the names of `paths` with `reader` into the key; returns the number of new ones."""
    found = []
    for path in paths:
        try:
            found += reader(path)
        except Exception:
            logger.exception(f"{path}: its header names could not be read")
    return run.key.add_names(original, found)


def _note_skipped(run, path, pseudonym, staged_dir, why):
    run.record(path, "", _ext(path) or "none", why)
    where = staged_dir.relative_to(run.dst).as_posix() if staged_dir != run.dst else ""
    run.report.append(dict(staged=f"{where}/<{_ext(path) or 'no extension'} file>".lstrip("/"),
                           kind=_ext(path) or "none", action=why, notes=""))


def _say(message):
    print(message, flush=True)


# --------------------------------------------------------------------------------- recordings

def intake_recordings(src, dst, private, names=(), overwrite=False, allow_ext=()):
    """Stage every subject folder of `src` (and the preproc table beside them) into `dst`."""
    run = Run(src, dst, private, list(names), overwrite, tuple(e.lower() for e in allow_ext))
    renamed = {}   # original subject id -> {(folder relative to the subject, original name): staged name}
    for subject in _subjects(run.src):
        pseudonym = run.key.get(subject.name)
        subject_dst = run.dst / pseudonym
        files = list(_walk(subject))
        recordings = [p for p in files if _ext(p) in (".edf", ".trc")]
        found = _harvest(run, subject.name, [p for p in recordings if _ext(p) == ".edf"], edf_header_names) + \
            _harvest(run, subject.name, [p for p in recordings if _ext(p) == ".trc"], trc_header_names)
        mapping, stems = {}, {}
        for folder in sorted({p.parent for p in recordings}):
            for i, path in enumerate(sorted(p for p in recordings if p.parent == folder), 1):
                mapping[path] = f"rec-{i:02d}{path.suffix}"
                if len(path.stem) >= MIN_STRING:
                    stems[path.stem] = Path(mapping[path]).stem
        renamed[subject.name] = {(p.parent.relative_to(subject).as_posix(), p.name): new
                                 for p, new in mapping.items()}
        # contents: the identifier and the names; file names: the recordings' old stems as well
        # (a hypnogram named after its recording follows it), never in contents, where a stem such
        # as 'night' or 'task' would rewrite ordinary words
        text = _subject_scrubber(run, subject.name, pseudonym)
        naming = _subject_scrubber(run, subject.name, pseudonym, stems)
        blank = _blanker(run, subject.name)
        counts = {}
        for path in files:
            ext = _ext(path)
            folder = _staged_dir(run, subject_dst, path.parent.relative_to(subject), naming)
            try:
                if path in mapping:
                    out = run.target(folder / mapping[path])
                    done = (pseudonymise_edf if ext == ".edf" else pseudonymise_trc)(path, out, blank)
                elif ext in TEXT_EXT:
                    out = run.target(folder / naming.text(path.name)[0])
                    done = (clean_json if ext == ".json" else clean_text)(path, out, text)
                elif ext in run.allow_ext:
                    out = run.target(folder / naming.text(path.name)[0])
                    shutil.copyfile(path, out)
                    done = dict(kind="copied", check="contents not checked")
                else:
                    why = "recording format not handled yet" if ext in OTHER_RECORDINGS else "not copied"
                    _note_skipped(run, path, pseudonym, folder, why)
                    counts[why] = counts.get(why, 0) + 1
                    continue
                kind = done.pop("kind")
                run.record(path, run.staged(out, kind, "staged", **done), kind, "staged")
                counts[kind] = counts.get(kind, 0) + 1
            except Exception:
                run.failures += 1
                logger.exception(f"{path}: failed")
                run.record(path, "", ext, "FAILED")
                counts["FAILED"] = counts.get("FAILED", 0) + 1
        _say(f"{pseudonym}: " + (", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no file")
             + f"; {found} new name(s) read in the headers, {len(run.key.names(subject.name))} in all")

    for path in sorted(p for p in run.src.iterdir() if p.is_file() and not p.name.startswith(".")):
        try:
            _stage_top_file(run, path, renamed)
        except Exception:
            run.failures += 1
            logger.exception(f"{path}: failed")
            run.record(path, "", _ext(path), "FAILED")
            _say(f"a top-level {_ext(path)} file: FAILED (see the private log)")
    run.write_outputs()
    return run


def _stage_top_file(run, path, renamed):
    """A file beside the subject folders: the preproc table, or text scrubbed with every subject."""
    ext = _ext(path)
    every = Scrubber(dict(run.key.rows), run.names + [n for o in run.key.rows for n in run.key.names(o)])
    if ext not in (".csv", ".tsv", ".txt", ".json", ".md", ".toml"):
        _note_skipped(run, path, None, run.dst, "not copied")
        _say(f"a top-level {ext or 'extensionless'} file: not copied")
        return
    out = run.target(run.dst / every.text(path.name)[0])
    if ext in (".csv", ".tsv"):
        done = _stage_table(run, path, out, renamed, every)
    else:
        done = (clean_json if ext == ".json" else clean_text)(path, out, every)
    kind = done.pop("kind")
    rel = run.staged(out, kind, "staged", **done)
    run.record(path, rel, kind, "staged")
    if kind == "table":
        _say(f"{rel}: preproc table, {done['rows']} row(s), {done['rows_without_subject']} left out "
             f"(subject not staged), {done['columns_dropped']} identity column(s) dropped")
    else:
        _say(f"{rel}: {kind}")


def _stage_table(run, path, out, renamed, every):
    import pandas as pd
    sep = "\t" if path.suffix.lower() == ".tsv" else _sniff(path)
    table = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    if "CHU_ID" not in table.columns:
        return clean_text(path, out, every)
    dropped = [c for c in table.columns if IDENTITY_COLUMN_RE.search(str(c))]
    table = table.drop(columns=dropped)
    keep, unknown = [], 0
    for i, row in table.iterrows():
        original = row["CHU_ID"]
        if original not in renamed:
            unknown += 1
            continue
        pseudonym = run.key.rows[original]
        scrubber = _subject_scrubber(run, original, pseudonym)
        session = f"ses-{int(row['session']):02d}" if row.get("session", "").strip().isdigit() else None
        for column in table.columns:
            value = row[column]
            if column == "CHU_ID":
                table.at[i, column] = pseudonym
            elif column in FILE_COLUMNS and value:
                table.at[i, column] = _rename_file_cell(value, renamed[original], session, scrubber)
            elif value:
                table.at[i, column] = scrubber.text(value)[0]
        keep.append(i)
    table = table.loc[keep]
    table.to_csv(out, sep=sep, index=False)
    return dict(kind="table", rows=len(table), rows_without_subject=unknown, columns_dropped=len(dropped))


def _rename_file_cell(value, files, session, scrubber):
    """A file named in the preproc table, as staged: a recording by its new name (and a run of an
    EDF+D, <stem>_seg-NN.EDF, by the new stem), the one of the row's session when two sessions hold
    files of the same name; anything else through the scrubber."""
    base = os.path.basename(value)
    prefix = value[: len(value) - len(base)]

    def pick(test):
        found = {new for (folder, old), new in files.items() if test(old)
                 and (session is None or folder.split("/")[0] == session)}
        if not found and session is not None:
            found = {new for (folder, old), new in files.items() if test(old)}
        return found.pop() if len(found) == 1 else None

    new = pick(lambda old: old == base)
    if new:
        return prefix + new
    match = re.match(r"^(?P<stem>.+)(?P<run>_seg-\d+)(?P<ext>\.[^.]+)$", base, re.IGNORECASE)
    if match:
        new = pick(lambda old: Path(old).stem == match["stem"]
                   and Path(old).suffix.lower() == match["ext"].lower())
        if new:
            return prefix + Path(new).stem + match["run"] + match["ext"]
    return scrubber.text(value)[0]


def _sniff(path):
    head = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    return ";" if head.count(";") > head.count(",") else ","


# ------------------------------------------------------------------------------------- images

def intake_images(src, dst, private, names=(), deface=False, overwrite=False, allow_ext=(),
                  deface_command=DEFACE_COMMAND, coregister=None):
    """Stage the images of every subject folder of `src` into `dst` (module docstring).

    `deface`: the T1s go through `deface_command` ('{in}', '{out}' and '{tmp}', a working folder,
    replaced). Before that, when the subject has one CT and one T1, the CT voxel -> T1 scanner mm
    matrix is computed on the T1 as it was (`coregister(ct, t1, workdir)`: the localisation's own
    mri_coreg by default) and written beside the T1 as ct_vox_to_t1.txt, for the localisation's
    `matrix` method: the face removed then cannot move the contacts (on the one T1 tried, mri_coreg
    run on the defaced T1 moved the brain by up to 0.49 mm)."""
    run = Run(src, dst, private, list(names), overwrite, tuple(e.lower() for e in allow_ext))
    if deface:
        if not shutil.which(shlex.split(deface_command)[0]):
            raise RuntimeError(f"--deface needs {shlex.split(deface_command)[0]} (FreeSurfer): source "
                               "$FREESURFER_HOME/SetUpFreeSurfer.sh first")
        if coregister is None and not os.environ.get("FREESURFER_HOME"):
            raise RuntimeError("--deface needs FreeSurfer's mri_coreg: set FREESURFER_HOME")
        coregister = coregister or _mri_coreg
    for subject in _subjects(run.src):
        pseudonym = run.key.get(subject.name)
        subject_dst = run.dst / pseudonym
        files = list(_walk(subject))
        dicom = {p for p in files if _is_dicom(p)}
        dicom_dirs = sorted({p.parent for p in dicom})
        found = _harvest(run, subject.name, dicom_dirs, dicom_header_names)
        scrubber = _subject_scrubber(run, subject.name, pseudonym)
        counts, niftis = {}, []
        for path in files:
            if path in dicom:
                continue
            ext = _ext(path)
            rel_dir = path.parent.relative_to(subject)
            try:
                folder = _staged_dir(run, subject_dst, rel_dir, scrubber)
                name = scrubber.text(path.name)[0]
                if ext in NIFTI_EXT:
                    out = run.target(folder / name)
                    done = clean_nifti(path, out, scrubber)
                    niftis.append(out)
                elif ext in TEXT_EXT:
                    out = run.target(folder / name)
                    done = (clean_json if ext == ".json" else clean_text)(path, out, scrubber)
                elif ext in run.allow_ext:
                    out = run.target(folder / name)
                    shutil.copyfile(path, out)
                    done = dict(kind="copied", check="contents not checked")
                else:
                    run.record(path, "", ext or "none", "not copied")
                    counts["skipped"] = counts.get("skipped", 0) + 1
                    continue
                kind = done.pop("kind")
                run.record(path, run.staged(out, kind, "staged", **done), kind, "staged")
                counts[kind] = counts.get(kind, 0) + 1
            except Exception:
                run.failures += 1
                logger.exception(f"{path}: failed")
                run.record(path, "", ext, "FAILED")
                counts["failed"] = counts.get("failed", 0) + 1
        for folder in dicom_dirs:
            try:
                staged_dir = _staged_dir(run, subject_dst, folder.relative_to(subject), scrubber)
                for kind, out, done in _convert_dicom(run, folder, staged_dir, scrubber):
                    if out is None:
                        run.record(folder, "", kind, done)
                        counts["secondary capture left out"] = counts.get("secondary capture left out", 0) + 1
                        continue
                    run.record(folder, run.staged(out, kind, "staged", **done), kind, "converted")
                    counts[kind] = counts.get(kind, 0) + 1
                    if kind == "nifti":
                        niftis.append(out)
            except Exception:
                run.failures += 1
                logger.exception(f"{folder}: DICOM conversion failed")
                run.record(folder, "", "dicom", "FAILED")
                counts["failed"] = counts.get("failed", 0) + 1
        cts = [p for p in niftis if CT_RE.search(p.name)]
        t1s = [p for p in niftis if T1_RE.search(p.name) and p not in cts]
        notes = []
        if not deface:
            for t1 in t1s:
                run.amend(t1, defaced="no")
        else:
            notes.append(_stage_ct_matrix(run, cts, t1s, coregister))
            for t1 in t1s:
                try:
                    _deface(t1, deface_command)
                    run.amend(t1, defaced="yes", voxels="changed by the defacing only")
                    counts["defaced"] = counts.get("defaced", 0) + 1
                except Exception:
                    run.failures += 1
                    logger.exception(f"{t1}: defacing failed")
                    run.amend(t1, defaced="FAILED")
                    counts["failed"] = counts.get("failed", 0) + 1
        _say(f"{pseudonym}: " + (", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no file")
             + f"; {found} new name(s) read in the headers, {len(run.key.names(subject.name))} in all"
             + "".join(f"; {n}" for n in notes))
    run.write_outputs()
    return run


CT_RE = re.compile(r"(?<![a-z])ct(?![a-z])|scanner|tdm", re.IGNORECASE)


def _mri_coreg(ct, t1, workdir):
    """The localisation's coregistration (seegma.localisation.coreg.with_mri_coreg): CT voxel -> T1
    scanner mm."""
    from seegma.localisation.coreg import with_mri_coreg
    return with_mri_coreg(str(ct), str(t1), str(workdir), os.environ["FREESURFER_HOME"], threads=4)


def _stage_ct_matrix(run, cts, t1s, coregister):
    """ct_vox_to_t1.txt beside the T1, computed before it is defaced; what to say on the console."""
    if len(cts) != 1 or len(t1s) != 1:
        return (f"no CT matrix ({len(cts)} CT, {len(t1s)} T1 by their names): the localisation will "
                "register the CT to the defaced T1")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            matrix = np.asarray(coregister(cts[0], t1s[0], Path(tmp)), dtype=float)
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError(f"not a 4x4 affine matrix: {matrix}")
        matrix[3] = [0, 0, 0, 1]
        out = run.target(t1s[0].parent / "ct_vox_to_t1.txt")
        np.savetxt(out, matrix, fmt="%.8f")
        rel = run.staged(out, "matrix", "computed", ct=cts[0].name, t1=t1s[0].name,
                         use="localisation coregistration.method = 'matrix'")
        run.record(f"mri_coreg {cts[0].name} -> {t1s[0].name}", rel, "matrix", "computed before defacing")
        return f"CT matrix computed on the T1 before defacing ({rel})"
    except Exception:
        run.failures += 1
        logger.exception("CT -> T1 matrix failed")
        return "CT matrix FAILED (see the private log)"


def _deface(path, command):
    """Run the defacing command on a T1, in place; the grid (shape, affine) must not change."""
    import nibabel as nib
    path = Path(path)
    before = nib.load(str(path))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / path.name
        work = Path(tmp) / "work"
        work.mkdir()
        argv = [a.replace("{in}", str(path)).replace("{out}", str(out)).replace("{tmp}", str(work))
                for a in shlex.split(command)]
        result = subprocess.run(argv, capture_output=True, text=True)
        logger.info(f"deface {path.name}: {result.stdout}\n{result.stderr}")
        if result.returncode != 0 or not out.is_file():
            raise RuntimeError(f"the defacing command failed ({result.returncode})")
        after = nib.load(str(out))
        if after.shape != before.shape or not np.allclose(after.affine, before.affine, atol=1e-4):
            raise RuntimeError("the defaced T1 is not on the grid of the T1: the CT matrix would not fit it")
        shutil.move(str(out), path)


def _convert_dicom(run, folder, staged_dir, scrubber):
    """dcm2niix -ba o of one DICOM folder (the identity stripped, the dates kept; -ba y, its default,
    strips the dates too), then each output cleaned as a staged NIfTI and JSON."""
    from seegma.localisation.prepare import find_dcm2niix
    exe = find_dcm2niix(why="a DICOM folder is staged")
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([exe, "-ba", "o", "-b", "y", "-z", "y", "-d", "0", "-f", "%s_%d", "-o",
                                 tmp, str(folder)], capture_output=True, text=True)
        logger.info(f"dcm2niix {folder}:\n{result.stdout}\n{result.stderr}")
        if result.returncode != 0:
            raise RuntimeError(f"dcm2niix failed ({result.returncode})")
        for nifti in sorted(p for p in Path(tmp).iterdir() if _is_nifti(p.name)):
            base = nifti.name[:-7] if nifti.name.endswith(".nii.gz") else nifti.name[:-4]
            sidecar = Path(tmp) / f"{base}.json"
            meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
            if any(t.upper() in ("SECONDARY", "SCREEN SAVE") for t in meta.get("ImageType", [])) or \
                    meta.get("Modality") in ("OT", "SC"):
                yield "dicom", None, "secondary capture left out"
                continue
            name = scrubber.text(nifti.name)[0]
            out = run.target(staged_dir / name)
            done = clean_nifti(nifti, out, scrubber)
            yield done.pop("kind"), out, done
            if sidecar.is_file():
                json_out = run.target(staged_dir / scrubber.text(sidecar.name)[0])
                done = clean_json(sidecar, json_out, scrubber)
                yield done.pop("kind"), json_out, done


# --------------------------------------------------------------------------------------- scan

def scan(dst, private, names=()):
    """Every original identifier of the key and every string of `names` searched for in the staged
    folder: path components, text files, EDF headers and annotations, Micromed headers, NIfTI
    headers. Returns [(staged path, where, count)]; the matches themselves go to the private log."""
    dst = Path(dst).resolve()
    key = Key(private)
    found = [n for o in key.originals() for n in key.names(o)]
    finder = Scrubber({o: "" for o in key.originals() if len(o) >= MIN_STRING},
                      list(names) + found + [_fold(n) for n in found if _fold(n) != n])
    short = [o for o in key.originals() if len(o) < MIN_STRING]
    if short:
        _say(f"{len(short)} original identifier(s) shorter than {MIN_STRING} characters cannot be searched")
    hits = []

    def found(path, where, matches):
        if matches:
            rel = path.relative_to(dst).as_posix()
            logger.warning(f"scan: {rel} ({where}): {sorted(set(map(str, matches)))}")
            hits.append((rel, where, len(matches)))

    for path in _walk(dst):
        if path.name == "intake_report.tsv":
            continue
        found(path, "path", finder.find(path.relative_to(dst).as_posix()))
        ext = _ext(path)
        try:
            if ext in TEXT_EXT:
                found(path, "text", finder.find(_read_text(path)[0]))
            elif ext == ".edf":
                fields = _edf_fields(path)
                with open(path, "rb") as f:
                    found(path, "header", finder.find(f.read(fields["n_header_bytes"])))
                found(path, "annotations", _edf_annotation_matches(path, fields, finder))
            elif ext == ".trc":
                with open(path, "rb") as f:
                    head = f.read(TRC_ZONES + 16 * TRC_N_ZONES)
                    data_address, _ = _trc_layout(head)
                    f.seek(0)
                    found(path, "header", finder.find(f.read(data_address)))
            elif ext in NIFTI_EXT:
                import nibabel as nib
                header = nib.load(str(path)).header
                found(path, "header", finder.find(header.binaryblock))
        except Exception:
            logger.exception(f"scan: {path.relative_to(dst)} could not be read")
            hits.append((path.relative_to(dst).as_posix(), "unreadable", 1))
    return hits


def _edf_annotation_matches(path, fields, finder):
    matches = []

    class Collect:
        bytes_pattern = finder.bytes_pattern

        @staticmethod
        def blank(data):
            matches.extend(finder.find(data))
            return data, 0

    with open(path, "rb") as f:
        _blank_edf_annotations(f, fields, Collect)
    return matches


# ---------------------------------------------------------------------------------------- CLI

def _private_log(private):
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    path = private / f"intake_{datetime.now():%Y%m%d-%H%M%S}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    # everything logged, by any module, and every warning goes to the private log only: the
    # messages of the readers name the original files. The root logger holds that handler alone, so
    # that neither another handler nor logging's last resort (stderr) prints them
    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for name in list(logging.root.manager.loggerDict):
        other = logging.getLogger(name)
        for old in list(other.handlers):
            other.removeHandler(old)
        other.propagate = True
    logging.captureWarnings(True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="seegma-intake", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Make a pseudonymised copy of a study's raw data before step01.\n"
                    "Example: seegma-intake recordings SRC DST --private DIR --names names.txt\n"
                    "The console names only pseudonyms; the private folder holds the key and the log.\n"
                    "Details: docs/preprocessing/intake.md.")
    sub = parser.add_subparsers(dest="command", required=True)
    private = "private folder for key.csv, files.csv and the log; keep it where no AI assistant works"
    names = "text file of names to search for, one per line"
    for name, text in (("recordings", "copy the recordings, the preproc table and text files under pseudonyms"),
                       ("images", "copy NIfTI files, DICOM folders (converted to NIfTI) and JSON sidecars "
                                  "under pseudonyms")):
        p = sub.add_parser(name, help=text, description=text[0].upper() + text[1:] + ", then scan the copy.")
        p.add_argument("src", help="source folder: one folder per subject, named by its original identifier")
        p.add_argument("dst", help="staged folder to write: the study's new data_path")
        p.add_argument("--private", required=True, help=private)
        p.add_argument("--names", help=names)
        p.add_argument("--overwrite", action="store_true", help="replace staged files that already exist")
        p.add_argument("--allow-ext", nargs="*", default=[],
                       help="extensions to copy unchanged and unchecked, e.g. .mat")
        if name == "images":
            p.add_argument("--deface", action="store_true",
                           help="remove the face of each T1 with FreeSurfer's mideface "
                                "(the face only; ears, forehead and back of the head kept)")
    text = "search the staged folder for original identifiers and names"
    p = sub.add_parser("scan", help=text, description=text[0].upper() + text[1:] + ".")
    p.add_argument("dst", help="staged folder to search")
    p.add_argument("--private", required=True, help="private folder of the copy: its key.csv and names_found.csv say what to search for")
    p.add_argument("--names", help=names)
    args = parser.parse_args(argv)

    log = _private_log(args.private)
    failures = 0
    try:
        names = read_names(args.names)
        if args.command == "recordings":
            failures = intake_recordings(args.src, args.dst, args.private, names,
                                         overwrite=args.overwrite, allow_ext=args.allow_ext).failures
        elif args.command == "images":
            failures = intake_images(args.src, args.dst, args.private, names, deface=args.deface,
                                     overwrite=args.overwrite, allow_ext=args.allow_ext).failures
        if failures:
            _say(f"{failures} file(s) FAILED: see {log}")
        hits = scan(args.dst, args.private, names)
    except Exception:
        logging.getLogger("seegma").exception("intake stopped")
        _say(f"intake stopped: see {log}")
        return 2
    for rel, where, count in hits:
        _say(f"FOUND {count} match(es) in {rel} ({where}): see the private log")
    _say("scan: " + (f"{len(hits)} place(s) to fix" if hits else "no original identifier or name found")
         + " in the staged folder")
    return 1 if hits or failures else 0


if __name__ == "__main__":
    sys.exit(main())
