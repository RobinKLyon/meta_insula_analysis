"""recon_all_done: a failed recon-all leaves a recon-all.done too, which must not count as done."""

import os

from seegma.localisation import freesurfer


def _scripts(tmp_path):
    scripts = tmp_path / "sub-01" / "scripts"
    scripts.mkdir(parents=True)
    return scripts


def test_finished_run_is_done(tmp_path):
    scripts = _scripts(tmp_path)
    (scripts / "recon-all.done").write_text("------------------------------\nSUBJECT sub-01\n"
                                            "START_TIME x\nEND_TIME y\nRUNTIME_HOURS 2.1\n")
    assert freesurfer.recon_all_done(str(tmp_path), "sub-01")


def test_failed_run_is_not_done(tmp_path):
    # what FreeSurfer 8.2.0 leaves when a step exits with an error
    scripts = _scripts(tmp_path)
    (scripts / "recon-all.done").write_text("1\n")
    (scripts / "recon-all.error").write_text("CMD mri_nu_correct.mni ...\n")
    assert not freesurfer.recon_all_done(str(tmp_path), "sub-01")


def test_error_file_alone_wins(tmp_path):
    scripts = _scripts(tmp_path)
    (scripts / "recon-all.done").write_text("END_TIME y\n")
    (scripts / "recon-all.error").write_text("")
    assert not freesurfer.recon_all_done(str(tmp_path), "sub-01")


def test_missing_subject_is_not_done(tmp_path):
    assert not freesurfer.recon_all_done(str(tmp_path), "sub-01")
    assert not os.path.exists(tmp_path / "sub-01")
