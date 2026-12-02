"""seegma.intake: a synthetic study with a patient's name in its folder and file names, its EDF and
Micromed headers, an annotation, a note, its preproc table and a text file comes out under a
pseudonym, with the names gone (those of the names file and those read in the headers), the dates
unchanged, the signal byte for byte the source's, and a console that names no original identifier."""
import csv
import json
import sys
from datetime import datetime, timezone
from struct import pack

import numpy as np
import pytest

pytest.importorskip("pandas")

from seegma import intake  # noqa: E402
from seegma.io.edf import (DIG_MAX, DIG_MIN, parse_edf_header, read_edf_annotations,  # noqa: E402
                           read_edf_chunk, tal_records, write_edf_header)

SFREQ, N_SEC = 64, 6
NAMES = ["A01", "A02"]
START = datetime(2025, 3, 14, 22, 10, 0, tzinfo=timezone.utc)
ORIGINAL = "DUPj"
SECRETS = ("Dupont", "Jeanne", ORIGINAL)


def _edf(path):
    """An EDF+C whose header and annotations name the patient, as a clinical export does."""
    rng = np.random.default_rng(0)
    digital = rng.integers(DIG_MIN, DIG_MAX, (len(NAMES), SFREQ * N_SEC)).astype("<i2")
    blocks, n_annot = tal_records(([1.5, 3.0], [0, 0], ["stim", "Jeanne awake"]), N_SEC)
    with open(path, "wb") as f:
        write_edf_header(f, NAMES, SFREQ, [-500] * 2, [500] * 2, START, N_SEC, ["uV"] * 2,
                         annot_samples_per_record=n_annot)
        for r in range(N_SEC):
            f.write(digital[:, r * SFREQ:(r + 1) * SFREQ].tobytes())
            f.write(blocks[r].tobytes())
    with open(path, "r+b") as f:
        f.seek(8)
        f.write(b"123456 F 05-JUN-1980 Dupont_Jeanne".ljust(80))
        f.write(b"Startdate 14-MAR-2025 IPP998877 DrMartin Natus".ljust(80))


def _trc(path):
    """The parts of a Micromed header type 4 the intake reads and writes, a NOTE zone, samples."""
    data_address, note_at = 1024, 512
    head = bytearray(data_address)
    head[0:32] = b"MICROMED  Brain-Quick file".ljust(32)
    head[64:86] = b"DUPONT".ljust(22)
    head[86:106] = b"Jeanne".ljust(20)
    head[106:109] = pack("bbb", 6, 5, 80)
    head[128:134] = pack("bbbbbb", 14, 3, 125, 22, 10, 0)
    head[138:142] = pack("<I", data_address)
    head[175] = 4
    head[176:192] = pack("<8sII", b"NOTE    ", note_at, 44 * 3)
    for i, (sample, text) in enumerate([(100, b"Jeanne asleep"), (200, b"seizure"), (0, b"")]):
        head[note_at + 44 * i:note_at + 44 * (i + 1)] = pack("<I", sample) + text.ljust(40, b"\x00")
    samples = np.random.default_rng(1).integers(0, 255, 4000, dtype=np.uint8).tobytes()
    path.write_bytes(bytes(head) + samples)
    return data_address


@pytest.fixture
def study(tmp_path):
    src = tmp_path / "raw"
    ses1, ses2 = src / ORIGINAL / "ses-01", src / ORIGINAL / "ses-02"
    ses1.mkdir(parents=True)
    ses2.mkdir(parents=True)
    _edf(ses1 / "Dupont-Jeanne-night.EDF")
    (ses1 / "Dupont-Jeanne-night_hypnogram.txt").write_text(f"{ORIGINAL} night, Jeanne slept\n")
    (ses1 / "consent.pdf").write_bytes(b"%PDF Dupont")
    _trc(ses2 / "EEG_1.TRC")
    (src / ORIGINAL / f"anat_{ORIGINAL}.csv").write_text("contact,x\nA01,1.0\n")
    (src / "preproc_table.csv").write_text(
        "CHU_ID,patient_number,session,ieeg_file,anat_file,nom,age\n"
        f"{ORIGINAL},sub-01,1,Dupont-Jeanne-night.EDF,anat_{ORIGINAL}.csv,Dupont,41\n"
        f"{ORIGINAL},sub-01,2,EEG_1.TRC,anat_{ORIGINAL}.csv,Dupont,41\n")
    names = tmp_path / "names.txt"
    names.write_text("Dupont\nJeanne  # first name\n")
    return src, tmp_path / "staged", tmp_path / "private", names


def _run(study, capsys, with_names=True):
    src, dst, private, names = study
    code = intake.main(["recordings", str(src), str(dst), "--private", str(private)]
                       + (["--names", str(names)] if with_names else []))
    out = capsys.readouterr().out
    with open(private / "key.csv", newline="") as f:
        (row,) = list(csv.DictReader(f))
    return code, out, row["pseudonym"]


def test_the_console_names_no_patient_and_the_scan_finds_nothing(study, capsys):
    code, out, pseudonym = _run(study, capsys)
    assert code == 0, out
    assert intake.PSEUDONYM_RE.match(pseudonym)
    assert pseudonym in out and "no original identifier or name found" in out
    for secret in SECRETS:
        assert secret.lower() not in out.lower()
    report = (study[1] / "intake_report.tsv").read_text()
    for secret in SECRETS:
        assert secret.lower() not in report.lower()


def test_the_edf_loses_its_identity_and_keeps_its_signal(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    src = study[0] / ORIGINAL / "ses-01" / "Dupont-Jeanne-night.EDF"
    dst = study[1] / pseudonym / "ses-01" / "rec-01.EDF"
    head = dst.read_bytes()[:256]
    assert head[8:88].strip() == b"X X X X"
    assert head[88:168].strip() == b"Startdate 14-MAR-2025 X X X"
    assert head[168:192] == src.read_bytes()[168:192]                   # date and time unchanged
    a, b = parse_edf_header(str(src)), parse_edf_header(str(dst))
    assert b["meas_date"] == a["meas_date"]
    np.testing.assert_array_equal(read_edf_chunk(str(src), a, [0, 1], 0, SFREQ * N_SEC),
                                  read_edf_chunk(str(dst), b, [0, 1], 0, SFREQ * N_SEC))
    onsets, _, texts = read_edf_annotations(str(dst), b)
    assert texts == ["stim", "XXXXXX awake"] and list(onsets) == [1.5, 3.0]


def test_the_micromed_file_loses_its_identity_and_keeps_its_samples(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    src = (study[0] / ORIGINAL / "ses-02" / "EEG_1.TRC").read_bytes()
    dst = (study[1] / pseudonym / "ses-02" / "rec-01.TRC").read_bytes()
    assert dst[64:86].strip() == b"X" and dst[86:106].strip() == b"X" and dst[106:109] == b"\0\0\0"
    assert dst[128:134] == src[128:134]                                       # date and time unchanged
    assert dst[512 + 4:512 + 44].rstrip(b"\0") == b"XXXXXX asleep"
    assert dst[1024:] == src[1024:]


def test_the_preproc_table_follows_the_renamed_files(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    with open(study[1] / "preproc_table.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["CHU_ID"] for r in rows] == [pseudonym] * 2
    assert [r["ieeg_file"] for r in rows] == ["rec-01.EDF", "rec-01.TRC"]
    assert rows[0]["anat_file"] == f"anat_{pseudonym}.csv"
    assert "nom" not in rows[0] and rows[0]["age"] == "41"
    assert (study[1] / pseudonym / f"anat_{pseudonym}.csv").is_file()


def test_text_is_scrubbed_and_files_not_handled_are_left_out(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    staged = study[1] / pseudonym / "ses-01"
    assert (staged / "rec-01_hypnogram.txt").read_text() == f"{pseudonym} night, XXXXXX slept\n"
    assert not list(staged.glob("*.pdf"))
    with open(study[2] / "files.csv", newline="") as f:
        actions = {r["original"].rsplit("/", 1)[-1]: r["action"] for r in csv.DictReader(f)}
    assert actions["consent.pdf"] == "not copied"


def test_a_second_run_keeps_the_pseudonym_and_refuses_to_overwrite(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    code, out, again = _run(study, capsys)
    assert again == pseudonym
    assert code == 1 and "FAILED" in out


def test_the_scan_finds_a_name_left_in_the_staged_folder(study, capsys):
    _, _, pseudonym = _run(study, capsys)
    (study[1] / pseudonym / "ses-01" / "notes.txt").write_text("call Mme Dupont")
    hits = intake.scan(study[1], study[2], intake.read_names(study[3]))
    assert hits == [(f"{pseudonym}/ses-01/notes.txt", "text", 1)]


def test_the_names_of_the_headers_are_found_without_a_names_file(study, capsys):
    code, out, pseudonym = _run(study, capsys, with_names=False)
    assert code == 0, out
    births = set(intake.birth_date_strings(1980, 6, 5)) | set(intake.birth_date_strings(1980, 5, 6))
    assert f"{4 + len(births)} new name(s) read in the headers, {4 + len(births)} in all" in out
    found = intake.Key(study[2]).names(ORIGINAL)
    # DUPONT of the .TRC: the same name; its birth date (6 May 80) differs from the EDF's (5 June 1980)
    assert set(found) == {"Dupont", "Jeanne", "123456", "IPP998877"} | births
    staged = study[1] / pseudonym
    _, _, texts = read_edf_annotations(str(staged / "ses-01" / "rec-01.EDF"),
                                       parse_edf_header(str(staged / "ses-01" / "rec-01.EDF")))
    assert texts == ["stim", "XXXXXX awake"]
    assert (staged / "ses-01" / "rec-01_hypnogram.txt").read_text() == f"{pseudonym} night, XXXXXX slept\n"
    for secret in SECRETS:
        assert secret.lower() not in out.lower()


def test_header_names_skip_the_syntax_of_the_field():
    assert intake._name_tokens("Dupont-Durand^Marie X") == ["Dupont-Durand", "Dupont", "Durand", "Marie"]
    assert intake._name_tokens("Male 01-JAN-1970 Ng") == []


def test_names_match_whole_words_only():
    scrubber = intake.Scrubber({"DUPj": "ps000001"}, ["Dupont", "Rivière"])
    assert scrubber.text("dupj_task Dupontel DUPONT riviere")[0] == "ps000001_task Dupontel XXXXXX riviere"

    scrubber = intake.Scrubber({}, ["Rivière", "Riviere"])     # what read_names gives for 'Rivière'
    assert scrubber.text("Riviere")[0] == "XXXXXXX"
    assert scrubber.blank("Rivière".encode("latin-1"))[0] == b"XXXXXXX"


def test_a_name_too_short_to_search_is_refused(tmp_path):
    (tmp_path / "names.txt").write_text("Li\n")
    with pytest.raises(ValueError, match="shorter than 3"):
        intake.read_names(tmp_path / "names.txt")


def test_images_lose_time_and_identity_and_the_t1_is_defaced(tmp_path, capsys):
    nib = pytest.importorskip("nibabel")
    src = tmp_path / "imaging" / ORIGINAL
    src.mkdir(parents=True)
    img = nib.Nifti1Image(np.arange(24, dtype=np.int16).reshape(2, 3, 4), np.eye(4))
    img.header["descrip"] = b"TE=3;time=20250722092722.750;Dupont"
    img.header["aux_file"] = b"Dupont"
    nib.save(img, src / "t1_mprage.nii.gz")
    (src / "t1_mprage.json").write_text(json.dumps(
        {"PatientName": "Dupont^Jeanne", "AcquisitionDateTime": "2025-07-22T09:27:22",
         "EchoTime": 0.003, "SeriesDescription": "T1 Dupont"}))
    copy = f'{sys.executable} -c "import shutil,sys; shutil.copy(sys.argv[1], sys.argv[2])" {{in}} {{out}}'
    run = intake.intake_images(tmp_path / "imaging", tmp_path / "staged", tmp_path / "private",
                               intake.read_names(None) + ["Dupont", "Jeanne"], deface=True,
                               deface_command=copy, coregister=lambda ct, t1, work: np.eye(4))
    assert run.failures == 0
    pseudonym = intake.Key(tmp_path / "private").rows[ORIGINAL]
    staged = nib.load(tmp_path / "staged" / pseudonym / "t1_mprage.nii.gz")
    assert staged.header["descrip"].item() == b"TE=3;time=20250722092722.750;XXXXXX"
    assert staged.header["aux_file"].item() == b""
    np.testing.assert_array_equal(np.asanyarray(staged.dataobj), np.asanyarray(img.dataobj))
    sidecar = json.loads((tmp_path / "staged" / pseudonym / "t1_mprage.json").read_text())
    assert sidecar == {"AcquisitionDateTime": "2025-07-22T09:27:22", "EchoTime": 0.003,
                       "SeriesDescription": "T1 XXXXXX"}
    report = (tmp_path / "staged" / "intake_report.tsv").read_text()
    assert "defaced=yes" in report
    assert intake.scan(tmp_path / "staged", tmp_path / "private", ["Dupont", "Jeanne"]) == []


def test_a_failure_names_no_file_on_the_console_even_run_as_a_script(study, capsys, tmp_path):
    """The first run on a real recording printed a traceback with the original file name: run as a
    file, the module's logger was __main__, outside the private log."""
    import subprocess
    src, dst, private, _ = study
    (src / ORIGINAL / "ses-01" / "Dupont-Jeanne-night.EDF").write_bytes(b"0" + b" " * 300)   # broken
    result = subprocess.run([sys.executable, intake.__file__, "recordings", str(src), str(dst),
                             "--private", str(private)], capture_output=True, text=True)
    assert result.returncode == 1 and "FAILED" in result.stdout
    for secret in SECRETS:
        assert secret.lower() not in (result.stdout + result.stderr).lower()
    (log,) = private.glob("intake_*.log")
    assert "Dupont-Jeanne-night.EDF: failed" in log.read_text()


def test_defacing_is_off_by_default_and_the_least_mideface_does(tmp_path):
    nib = pytest.importorskip("nibabel")
    src = tmp_path / "imaging" / ORIGINAL
    src.mkdir(parents=True)
    img = nib.Nifti1Image(np.arange(24, dtype=np.int16).reshape(2, 3, 4), np.eye(4))
    nib.save(img, src / "t1.nii.gz")
    run = intake.intake_images(tmp_path / "imaging", tmp_path / "staged", tmp_path / "private")
    assert run.failures == 0
    assert "defaced=no" in (tmp_path / "staged" / "intake_report.tsv").read_text()
    pseudonym = intake.Key(tmp_path / "private").rows[ORIGINAL]
    np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / "staged" / pseudonym / "t1.nii.gz").dataobj),
                                  np.asanyarray(img.dataobj))
    command = intake.DEFACE_COMMAND.split()
    assert command[0] == "mideface" and "--no-ears" in command
    assert "--forehead" not in command and "--back-of-head" not in command


def test_the_ct_matrix_is_computed_on_the_t1_before_it_is_defaced(tmp_path, capsys):
    nib = pytest.importorskip("nibabel")
    from seegma.localisation.coreg import from_matrix
    src = tmp_path / "imaging" / ORIGINAL
    src.mkdir(parents=True)
    t1 = nib.Nifti1Image(np.arange(1, 25, dtype=np.int16).reshape(2, 3, 4), np.diag([1.0, 1.0, 1.0, 1.0]))
    nib.save(t1, src / "t1.nii.gz")
    nib.save(nib.Nifti1Image(np.full((4, 4, 4), 1000, dtype=np.int16), np.diag([0.5, 0.5, 0.5, 1.0])),
             src / "ct.nii.gz")
    seen = []

    def coregister(ct, t1_path, work):
        seen.append((ct.name, t1_path.name, int(np.asanyarray(nib.load(t1_path).dataobj).sum())))
        m = np.diag([0.5, 0.5, 0.5, 1.0])
        m[:3, 3] = [1, 2, 3]
        return m

    zero = (f'{sys.executable} -c "import nibabel as n, numpy as np, sys; i = n.load(sys.argv[1]); '
            f'n.save(n.Nifti1Image(np.zeros(i.shape, np.int16), i.affine), sys.argv[2])" {{in}} {{out}}')
    run = intake.intake_images(tmp_path / "imaging", tmp_path / "staged", tmp_path / "private", deface=True,
                               deface_command=zero, coregister=coregister)
    assert run.failures == 0
    assert seen == [("ct.nii.gz", "t1.nii.gz", 300)]            # the T1 as it was: 1 + ... + 24
    staged = tmp_path / "staged" / intake.Key(tmp_path / "private").rows[ORIGINAL]
    assert np.asanyarray(nib.load(staged / "t1.nii.gz").dataobj).sum() == 0              # then defaced
    assert np.asanyarray(nib.load(staged / "ct.nii.gz").dataobj).sum() == 64000          # the CT never
    np.testing.assert_allclose(from_matrix(staged / "ct_vox_to_t1.txt")[:3, 3], [1, 2, 3])
    report = (tmp_path / "staged" / "intake_report.tsv").read_text()
    assert "ct_vox_to_t1.txt\tmatrix\tcomputed" in report and "defaced=yes" in report
    assert "CT matrix computed on the T1 before defacing" in capsys.readouterr().out


def test_without_one_ct_and_one_t1_no_matrix_is_guessed(tmp_path, capsys):
    nib = pytest.importorskip("nibabel")
    src = tmp_path / "imaging" / ORIGINAL
    src.mkdir(parents=True)
    for name in ("t1.nii.gz", "t1_post.nii.gz"):
        nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.int16), np.eye(4)), src / name)
    copy = f'{sys.executable} -c "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])" {{in}} {{out}}'
    run = intake.intake_images(tmp_path / "imaging", tmp_path / "staged", tmp_path / "private", deface=True,
                               deface_command=copy, coregister=lambda *a: pytest.fail("no CT, no matrix"))
    assert run.failures == 0
    assert "no CT matrix (0 CT, 2 T1 by their names)" in capsys.readouterr().out


def test_the_private_folder_cannot_sit_in_the_staging_folder(tmp_path):
    with pytest.raises(ValueError, match="private folder"):
        intake.intake_recordings(tmp_path / "raw", tmp_path / "staged", tmp_path / "staged" / "key")


def test_names_are_found_in_capitals_and_with_decomposed_accents():
    import unicodedata
    scrubber = intake.Scrubber({}, ["Hélène"])
    for spelling in ["HÉLÈNE", "Hélène", unicodedata.normalize("NFD", "Hélène"),
                     unicodedata.normalize("NFD", "HÉLÈNE")]:
        assert scrubber.text(f"vue par {spelling}.")[0] == f"vue par {'X' * len(spelling)}.", spelling
        for encoding in ("utf-8", "latin-1"):
            try:
                data = f"vue par {spelling}.".encode(encoding)
            except UnicodeEncodeError:
                continue
            blanked, n = scrubber.blank(data)
            assert n == 1 and len(blanked) == len(data) and spelling.encode(encoding) not in blanked
    # an identifier written decomposed still becomes its pseudonym
    assert intake.Scrubber({"Bérj": "ps000001"}).text(unicodedata.normalize("NFD", "Bérj_anat"))[0] \
        == "ps000001_anat"


def test_a_compound_name_of_the_names_file_is_also_searched_by_its_parts(tmp_path):
    (tmp_path / "names.txt").write_text("Dupont-Durand\nLe Goff\nJean-Rémi\n")
    names = intake.read_names(tmp_path / "names.txt")
    assert {"Dupont-Durand", "Dupont", "Durand", "Le Goff", "Goff", "Jean-Rémi", "Rémi", "Remi",
            "Jean-Remi", "Jean"} <= set(names)
    assert "Le" not in names


def test_the_birth_date_of_the_headers_is_overwritten_and_no_other_date(study, capsys):
    src = study[0]
    (src / ORIGINAL / "ses-01" / "notes.txt").write_text(
        "née le 05-JUN-1980 (05/06/1980), enregistrée le 14-MAR-2025 22:10\n")
    code, out, pseudonym = _run(study, capsys, with_names=False)
    assert code == 0, out
    text = (study[1] / pseudonym / "ses-01" / "notes.txt").read_text()
    assert text == "née le XXXXXXXXXXX (XXXXXXXXXX), enregistrée le 14-MAR-2025 22:10\n"
    staged = study[1] / pseudonym / "ses-01" / "rec-01.EDF"
    assert parse_edf_header(str(staged))["meas_date"] == parse_edf_header(
        str(src / ORIGINAL / "ses-01" / "Dupont-Jeanne-night.EDF"))["meas_date"]
    assert intake.birth_date_strings(1980, 2, 30) == []


def test_the_micromed_birth_date_is_read():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "EEG_1.TRC"
        _trc(path)
        names = intake.trc_header_names(path)
    assert {"DUPONT", "Jeanne", "06-MAY-1980", "1980-05-06"} <= set(names)


def test_the_dicom_birth_date_is_read_as_dcm2niix_writes_it():
    # dcm2niix writes the sidecar's PatientBirthDate with dashes (seen on a real series, 2026-11-19)
    assert intake._dicom_birth_date("1980-06-05") == intake._dicom_birth_date("19800605") \
        == intake.birth_date_strings(1980, 6, 5)
    assert intake._dicom_birth_date("") == intake._dicom_birth_date("1980") == []
