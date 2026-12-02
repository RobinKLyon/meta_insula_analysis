"""seegma.localisation.view: what the page is sent, and the naming table it writes (no browser here)."""
import gzip
import json
import struct
import threading
import urllib.error
import urllib.request

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from seegma.localisation import naming, view


@pytest.fixture
def subject(tmp_path):
    """A subject as it stands after `inputs brainmask coregister`: a T1, a CT holding two leads of metal
    beads 3.5 mm apart on a 1 mm grid, the identity as coregistration."""
    rng = np.random.default_rng(0)
    ct = rng.normal(40, 10, (60, 60, 60)).astype(np.float32)
    beads = {"A": [np.array([10 + 3.5 * k, 20.0, 30.0]) for k in range(8)],
             "B'": [np.array([15.0, 40.0, 12 + 3.5 * k]) for k in range(6)]}
    grid = np.stack(np.meshgrid(*[np.arange(60.0)] * 3, indexing="ij"), -1)
    for lead in beads.values():
        for p in lead:
            ct[np.linalg.norm(grid - p, axis=-1) <= 1.0] = 3000
    nib.save(nib.Nifti1Image(ct, np.eye(4)), tmp_path / "ct.nii.gz")
    nib.save(nib.Nifti1Image(rng.normal(100, 10, (60, 60, 60)).astype(np.float32), np.eye(4)), tmp_path / "t1.nii.gz")
    out = tmp_path / "out" / "sub_x"
    out.mkdir(parents=True)
    np.savetxt(out / "ct_vox_to_t1.txt", np.eye(4))
    (out / "detection.json").write_text(json.dumps({"threshold": 1500.0}))
    toml = tmp_path / "sub_x_localisation.toml"
    toml.write_text(f'subject = "sub_x"\noutput_dir = "{tmp_path / "out"}"\n[images]\nct = "{tmp_path / "ct.nii.gz"}"\n'
                    f't1 = "{tmp_path / "t1.nii.gz"}"\n')
    return view.Viewer(str(toml)), beads


def test_no_contacts_yet(subject):
    v, _ = subject
    d = v.describe()
    assert d["contacts"] == [] and d["leads"] == [] and d["ct"] and d["ct_threshold"] == 1500.0
    assert d["atlases"] == [] and d["surfaces"] == []


def test_snap_moves_a_click_onto_the_bead(subject):
    v, beads = subject
    for p in (beads["A"][0], beads["A"][3], beads["B'"][-1]):
        s = v.snap(p + [0.6, -0.5, 0.4])
        assert s["snapped"] and np.linalg.norm(np.array(s["xyz"]) - p) < 0.3
    away = v.snap([50.0, 50.0, 50.0])
    assert not away["snapped"] and away["xyz"] == [50.0, 50.0, 50.0]


def test_table_is_read_by_the_pipeline_and_by_the_page(subject):
    v, beads = subject
    electrodes = [dict(name=k, n=len(p), deep=list(p[0]), outer=list(p[-1])) for k, p in beads.items()]
    done = v.write_leads(electrodes)
    assert done["electrodes"] == 2 and done["kept"] is None
    ref = naming.read_reference(v.leads_path(), "table")          # what `[naming] reference = "table"` reads
    assert list(ref["contact"]) == ["A1", "A8", "B'1", "B'6"]
    assert list(zip(ref["shaft"], ref["num"])) == [("A", 1), ("A", 8), ("B'", 1), ("B'", 6)]
    assert np.allclose(ref[["x", "y", "z"]].to_numpy(), [beads["A"][0], beads["A"][-1], beads["B'"][0], beads["B'"][-1]])
    assert v.read_leads() == electrodes


def test_table_refused_or_kept(subject, tmp_path):
    v, beads = subject
    ok = dict(name="A", n=8, deep=[1.0, 2, 3], outer=[4.0, 5, 6])
    for bad, word in ((dict(ok, name="L1"), "digit"), (dict(ok, name=""), "no name"), (dict(ok, outer=None), "outermost"),
                      (dict(ok, n=None), "number"), (dict(ok, name="a,b"), "comma")):
        with pytest.raises(ValueError, match=word):
            v.write_leads([bad])
    with pytest.raises(ValueError, match="two electrodes"):
        v.write_leads([ok, dict(ok)])
    assert not (tmp_path / "out" / "sub_x" / "sub_x_leads.csv").exists()
    # a table made before this server wrote one is kept beside it, once
    (tmp_path / "out" / "sub_x" / "sub_x_leads.csv").write_text("contact,x,y,z\nZ1,0,0,0\nZ5,9,9,9\n")
    fresh = view.Viewer(v.cfg["_config_path"])
    assert fresh.read_leads() == [dict(name="Z", n=5, deep=[0.0, 0.0, 0.0], outer=[9.0, 9.0, 9.0])]
    kept = fresh.write_leads([ok])["kept"]
    assert kept and open(kept).read().startswith("contact,x,y,z\nZ1")
    assert fresh.write_leads([ok])["kept"] is None


def test_volumes_and_meshes(subject):
    v, beads = subject
    ct = nib.Nifti1Image.from_bytes(gzip.decompress(v.ct()))
    assert ct.shape == (60, 60, 60) and int(ct.header["sform_code"]) == 1
    labels = nib.Nifti1Image.from_bytes(gzip.decompress(view.nifti_bytes(np.arange(8, dtype=">i4").reshape(2, 2, 2), np.eye(4),
                                                                         labels=True)))
    assert int(labels.header["intent_code"]) == 1002 and labels.get_data_dtype() == np.int16
    mesh = gzip.decompress(view.marker_mesh([("#ff0000", list(beads["A"][0]), list(beads["A"][-1])), ("#00ff00", [1, 2, 3], None)]))
    magic, attr, n_face, n_vert, skip = struct.unpack("<HHIII", mesh[:16])
    assert (magic, attr, skip) == (23117, 7, 0) and len(mesh) == 16 + 12 * n_face + 12 * n_vert + 4 * n_vert
    assert view.marker_mesh([]) is None
    assert v.shaft_png(beads["A"][0], beads["A"][-1], 8, "A")[:8] == b"\x89PNG\r\n\x1a\n"


def test_only_this_page_can_write(subject):
    v, _ = subject
    handler = type("H", (view.Handler,), {"viewer": v})
    server = view.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/leads"
    body = json.dumps({"electrodes": [dict(name="A", n=8, deep=[1, 2, 3], outer=[4, 5, 6])]}).encode()
    try:
        with pytest.raises(urllib.error.HTTPError) as refused:      # what a form on another site can send
            urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "text/plain"}))
        assert refused.value.code == 403
        ok = json.load(urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"})))
        assert ok["electrodes"] == 1 and json.load(urllib.request.urlopen(url))["exists"]
    finally:
        server.shutdown()
        server.server_close()


def test_mni_mode(subject, tmp_path):
    """The template and its segmentation come from FreeSurfer's folder, the contacts from the MNI column."""
    v, beads = subject
    assert not v.describe()["mni"]["available"]                     # no contacts, no template
    home = tmp_path / "fs"
    (home / view.MNI_DIR).mkdir(parents=True)
    (home / "FreeSurferColorLUT.txt").write_text("0 Unknown 0 0 0 0\n17 Left-Hippocampus 220 216 20 0\n")
    seg = np.zeros((20, 20, 20), ">i4")
    seg[5:10, 5:10, 5:10] = 17
    seg[12:15, 12:15, 12:15] = 99                                   # a value the lookup table does not hold
    nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.float32), np.eye(4)), home / view.MNI_DIR / view.MNI_T1)
    nib.save(nib.Nifti1Image(seg, np.eye(4)), home / view.MNI_DIR / "synthseg.t1.nii.gz")
    out = tmp_path / "out" / "sub_x"
    (out / "contacts.tsv").write_text("shaft_name\tnumber\tname\tx\ty\tz\nA\t1\tA1\t10\t20\t30\nA\t2\tA2\t13.5\t20\t30\n")
    (out / "sub_x_anat.csv").write_text("Contacts Positions\nSource\tseegma.localisation\n"
                                        "contact\tMNI\tT1pre Scanner Based\tDKT\nA1\t[6.000, 7.000, 8.000]\t[10, 20, 30]\tctx-lh-x\n"
                                        "A2\tN/A\t[13.5, 20, 30]\tN/A\n")
    open(v.cfg["_config_path"], "a").write(f'[freesurfer]\nhome = "{home}"\n')
    v = view.Viewer(v.cfg["_config_path"])
    d = v.describe()
    assert d["mni"] == dict(available=True, atlases=[view.MNI_ASEG])
    assert [c["mni"] for c in d["contacts"]] == [[6.0, 7.0, 8.0], None] and d["label_columns"] == ["DKT"]
    assert nib.Nifti1Image.from_bytes(gzip.decompress(v.mni_t1())).shape == (20, 20, 20)
    vol, lut = v.mni_atlas(view.MNI_ASEG)
    lut = json.loads(lut)
    assert int(nib.Nifti1Image.from_bytes(gzip.decompress(vol)).header["intent_code"]) == 1002
    assert lut["I"] == [0, 17, 99] and lut["labels"] == ["", "Left-Hippocampus", "label 99"] and lut["A"] == [0, 255, 255]
    assert (lut["R"][1], lut["G"][1], lut["B"][1]) == (220, 216, 20)

    def n_vertices(mesh):
        return struct.unpack("<HHIII", gzip.decompress(mesh)[:16])[3]
    assert n_vertices(v.contact_mesh(space="mni")) == 42 and n_vertices(v.contact_mesh()) == 84     # A2 has no MNI


def _localised(tmp_path, sid, mni, home):
    """A subject with two contacts, their MNI coordinates (None: no MNI), and a segmentation of its own."""
    out = tmp_path / "out" / sid
    out.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.float32), np.eye(4)), tmp_path / f"{sid}_t1.nii.gz")
    seg = np.zeros((20, 20, 20), np.int16)
    seg[2:5, 2:5, 2:5] = 7
    nib.save(nib.Nifti1Image(seg, np.eye(4)), tmp_path / f"{sid}_nuclei.nii.gz")
    (tmp_path / f"{sid}_nuclei.txt").write_text("7 Left-CM\n")
    (out / "contacts.tsv").write_text("shaft_name\tnumber\tname\tx\ty\tz\nA\t1\tA1\t3\t3\t3\nA\t2\tA2\t6.5\t3\t3\n")
    cell = lambda p: "N/A" if p is None else "[%.3f, %.3f, %.3f]" % tuple(p)       # noqa: E731
    (out / f"{sid}_anat.csv").write_text("Contacts Positions\nSource\tseegma.localisation\ncontact\tMNI\tT1pre Scanner Based\tDKT\n"
                                         f"A1\t{cell(mni and mni[0])}\t[3, 3, 3]\tctx-lh-x\nA2\t{cell(mni and mni[1])}\t[6.5, 3, 3]\tN/A\n")
    toml = tmp_path / f"{sid}.toml"
    toml.write_text(f'subject = "{sid}"\noutput_dir = "{tmp_path / "out"}"\n[images]\nt1 = "{tmp_path / f"{sid}_t1.nii.gz"}"\n'
                    f'[freesurfer]\nhome = "{home}"\n[segmentations.Nuclei]\nvolume = "{tmp_path / f"{sid}_nuclei.nii.gz"}"\n'
                    f'lut = "{tmp_path / f"{sid}_nuclei.txt"}"\n')
    return str(toml)


def test_density_is_the_count_within_the_radius():
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    affine = np.array([[0.9, 0.1, 0, -20], [0, 1.1, 0.05, -30], [0, 0, 1.2, -10], [0, 0, 0, 1.0]])      # oblique, anisotropic
    pts = {k: rng.uniform(-5, 20, (15, 3)) for k in "abc"}
    pts["d"] = np.array([[np.nan, 0, 0], [500.0, 500, 500]])                                           # nothing to count
    ijk = np.argwhere(np.ones((30, 30, 28), bool))
    mm = ijk @ affine[:3, :3].T + affine[:3, 3]
    for measure in ("subjects", "contacts"):
        ref = np.zeros(len(ijk), int)
        for p in list(pts.values())[:3]:
            n = np.array([len(x) for x in cKDTree(p).query_ball_point(mm, 4.0)])
            ref += (n > 0) if measure == "subjects" else n
        assert (view.density_volume(pts, affine, (30, 30, 28), 4.0, measure).ravel() == ref).all()


def test_cohort_segmentation_and_extra_atlas(tmp_path):
    home = tmp_path / "fs"
    (home / view.MNI_DIR).mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.float32), np.eye(4)), home / view.MNI_DIR / view.MNI_T1)
    atlas = np.zeros((20, 20, 20), np.int16)
    atlas[8:12, 8:12, 8:12] = 3
    nib.save(nib.Nifti1Image(atlas, np.eye(4)), tmp_path / "areas.nii.gz")
    (tmp_path / "areas.txt").write_text("3 Area_three 10 20 30\n")
    extra = {"Areas": (str(tmp_path / "areas.nii.gz"), str(tmp_path / "areas.txt"))}
    each = [view.Viewer(_localised(tmp_path, sid, mni, home), extra)
            for sid, mni in (("s1", [[10, 10, 10], [12, 10, 10]]), ("s2", [[10, 10, 11], None]), ("s3", None))]
    # one subject: its segmentation is an overlay of its own space, the extra atlas one of MNI
    d = each[0].describe()
    assert d["atlases"] == ["Nuclei"] and d["mni"]["atlases"] == ["Areas"] and d["native"]
    assert json.loads(each[0].atlas_lut("Nuclei"))["labels"] == ["", "Left-CM"]
    lut = json.loads(each[0].mni_atlas("Areas")[1])
    assert lut["labels"] == ["", "Area_three"] and (lut["R"][1], lut["G"][1], lut["B"][1]) == (10, 20, 30)
    # the cohort: the contacts that have MNI coordinates, folded by subject
    cohort = view.Cohort(each)
    d = cohort.describe()
    assert d["cohort"] and not d["native"] and d["without_mni"] == ["s3"] and d["atlases"] == [] and not d["ct"]
    assert [(g["name"], g["n"]) for g in d["groups"]] == [("s1", 2), ("s2", 1)]
    assert [c["name"] for c in d["contacts"]] == ["s1 A1", "s1 A2", "s2 A1"] and d["colour_by"][0] == "subject"
    assert len(set(cohort.colours("subject")[0])) == 2
    density = nib.Nifti1Image.from_bytes(gzip.decompress(cohort.mni_density("subjects", 2.0)))
    vol = np.asanyarray(density.dataobj)
    assert vol[10, 10, 10] == 2 and vol[13, 10, 10] == 1 and vol[10, 10, 14] == 0 and vol.max() == 2
    assert np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(cohort.mni_density("contacts", 2.0))).dataobj)[11, 10, 10] == 3
    # the pages of a server holding several subjects: the cohort at the root, each subject under /s/
    handler = type("H", (view.Handler,), {"viewer": cohort, "viewers": {v.id: v for v in each}})
    server = view.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(root + "/api/subject"))["subject"] == "3 subjects"
        assert json.load(urllib.request.urlopen(root + "/s/s2/api/subject"))["subject"] == "s2"
        assert b'<select id="who"' in urllib.request.urlopen(root + "/s/s2/").read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(root + "/s/nobody/api/subject")
        body = json.dumps({"electrodes": [dict(name="A", n=8, deep=[1, 2, 3], outer=[4, 5, 6])]}).encode()
        with pytest.raises(urllib.error.HTTPError):                 # a cohort has no table to write
            urllib.request.urlopen(urllib.request.Request(root + "/api/leads", body, {"Content-Type": "application/json"}))
        ok = json.load(urllib.request.urlopen(urllib.request.Request(root + "/s/s1/api/leads", body, {"Content-Type": "application/json"})))
        assert ok["path"].endswith("s1_leads.csv")
    finally:
        server.shutdown()
        server.server_close()


def test_annotation_without_palette_gets_colours(tmp_path):
    """Julich-Brain's annotation numbers its areas as grey levels: the overlay must not come out near black."""
    fs = tmp_path / "subjects" / "s"
    (fs / "mri").mkdir(parents=True)
    (fs / "label").mkdir()
    vol = np.zeros((6, 6, 6), np.int32)
    vol[1, 1, 1], vol[2, 2, 2], vol[3, 3, 3] = 1001, 1002, 2001
    for name, greys in (("JulichBrain31", True), ("HCPMMP1", False)):
        nib.save(nib.MGHImage(vol, np.eye(4)), fs / "mri" / f"{name}+aseg.mgz")
        ctab = np.zeros((3, 5), int)
        ctab[:, :3] = [[1, 1, 1], [2, 2, 2], [3, 3, 3]] if greys else [[255, 255, 255], [200, 30, 40], [10, 120, 250]]
        for hemi in ("lh", "rh"):
            nib.freesurfer.write_annot(str(fs / "label" / f"{hemi}.{name}.annot"), np.array([0, 1, 2]), ctab,
                                       [f"{hemi[0].upper()}_none", f"{hemi[0].upper()}_Area 44", f"{hemi[0].upper()}_Area 45"], fill_ctab=True)
    out = tmp_path / "out" / "s"
    out.mkdir(parents=True)
    (tmp_path / "s.toml").write_text(f'subject = "s"\noutput_dir = "{tmp_path / "out"}"\n[freesurfer]\nsubjects_dir = "{tmp_path / "subjects"}"\n')
    v = view.Viewer(str(tmp_path / "s.toml"))
    julich, hcp = (json.loads(v.atlas_lut(n)) for n in ("Julich-Brain", "HCP-MMP1"))
    rgb = lambda lut, k: (lut["R"][k], lut["G"][k], lut["B"][k])       # noqa: E731
    assert julich["labels"] == ["", "L_Area 44", "L_Area 45", "R_Area 44"]
    assert all(max(rgb(julich, k)) - min(rgb(julich, k)) > 30 for k in (1, 2, 3))      # a hue, not a grey
    assert rgb(julich, 1) == rgb(julich, 3) != rgb(julich, 2)                          # left and right of one area alike
    assert rgb(hcp, 1) == (200, 30, 40) and rgb(hcp, 2) == (10, 120, 250)              # a real palette is kept


def test_niivue_is_fetched_once_and_checked(tmp_path, monkeypatch):
    import hashlib
    import urllib.request
    good, calls = b"export const Niivue = 1;\n", []

    def fake(url, target):
        calls.append(url)
        open(target, "wb").write(served[0])
    served = [good]
    monkeypatch.setenv("SEEGMA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(view, "_niivue_folders", lambda: [str(tmp_path / "by_hand")])
    monkeypatch.setattr(view, "NIIVUE_SHA256", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(urllib.request, "urlretrieve", fake)
    path = view.niivue_path()
    assert path == str(tmp_path / "cache" / f"niivue-{view.NIIVUE_VERSION}.js") and open(path, "rb").read() == good
    assert view.niivue_path() == path and calls == [view.NIIVUE_URL]            # the second time, from the cache
    open(path, "wb").write(b"damaged")                                          # a damaged copy is fetched again
    assert open(view.niivue_path(), "rb").read() == good and len(calls) == 2
    # another file than the pinned one never enters the cache
    served[0] = b"something else"
    open(path, "wb").write(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        view.niivue_path()
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == [f"niivue-{view.NIIVUE_VERSION}.js"]
    assert open(path, "rb").read() == b"damaged"
    # a copy put by hand is used without the network, and refused when it is not the pinned file
    (tmp_path / "by_hand").mkdir()
    by_hand = tmp_path / "by_hand" / f"niivue-{view.NIIVUE_VERSION}.js"
    by_hand.write_bytes(good)
    assert view.niivue_path() == str(by_hand) and len(calls) == 3
    by_hand.write_bytes(b"edited")
    with pytest.raises(ValueError, match="is not NiiVue"):
        view.niivue_path()

    def offline(url, target):
        raise OSError("no route to host")
    by_hand.unlink()
    monkeypatch.setattr(urllib.request, "urlretrieve", offline)
    with pytest.raises(RuntimeError, match="without Internet"):
        view.niivue_path()


def test_seegma_localise_view(tmp_path, monkeypatch):
    """`seegma-localise view` hands its arguments to the viewer."""
    from seegma.localisation import cli
    seen = {}
    monkeypatch.setattr(view, "serve", lambda configs, **k: seen.update(configs=configs, **k))
    atlas, table = tmp_path / "areas.nii.gz", tmp_path / "areas.txt"
    atlas.write_bytes(b"")
    table.write_text("1 one\n")
    cli.main(["view", "a.toml", "b.toml", "--port", "0", "--no-browser", "--mni-atlas", f"Areas={atlas}:{table}",
              "--mni-atlas", f"Bare={atlas}"])
    assert seen == dict(configs=["a.toml", "b.toml"], port=0, open_browser=False,
                        extra_mni={"Areas": (str(atlas), str(table)), "Bare": (str(atlas), None)})
    cli.main(["view", "a.toml"])
    assert seen == dict(configs=["a.toml"], port=8766, open_browser=True, extra_mni={})
    with pytest.raises(SystemExit, match="--mni-atlas"):
        cli.main(["view", "a.toml", "--mni-atlas", f"Areas={tmp_path / 'absent.nii.gz'}"])
    seen.clear()
    view.main(["a.toml", "--port", "1"])                             # python -m seegma.localisation.view: the same
    assert seen["configs"] == ["a.toml"] and seen["port"] == 1


def test_a_lead_placed_by_hand_round_trips(subject):
    """`place by hand`: every click is written, in order along the lead, for `[naming] manual`, and read back."""
    v, beads = subject
    bend = [24.0, 25.0, 30.0]
    electrodes = [dict(name="A", n=8, deep=list(beads["A"][0]), outer=list(beads["A"][-1])),
                  dict(name="C", n=6, deep=[5.0, 5.0, 5.0], outer=[30.0, 30.0, 5.0], manual=True,
                       bends=[[22.0, 10.0, 5.0], [12.0, 6.0, 5.0]])]          # clicked out of order
    done = v.write_leads(electrodes)
    assert done["manual"] == 1 and done["manual_path"] == v.manual_path()
    manual = naming.read_manual_leads(v.manual_path())
    assert list(manual) == ["C"] and manual["C"][0] == 6
    assert manual["C"][1].tolist() == [[5, 5, 5], [12, 6, 5], [22, 10, 5], [30, 30, 5]]   # ordered along the lead
    back = {e["name"]: e for e in v.read_leads()}
    assert "manual" not in back["A"] and back["C"]["manual"] and back["C"]["bends"] == [[12, 6, 5], [22, 10, 5]]
    assert 'manual = "' in v.then()
    assert v.shaft_png(beads["A"][0], beads["A"][-1], 8, "A", [bend])[:8] == b"\x89PNG\r\n\x1a\n"
    mesh = view.marker_mesh([("#ff0000", [5, 5, 5], [30, 30, 5], [[12, 6, 5]])])
    assert mesh and len(mesh) > len(view.marker_mesh([("#ff0000", [5, 5, 5], [30, 30, 5])]))
    with pytest.raises(ValueError, match="only used for a lead placed by hand"):
        v.write_leads([dict(electrodes[1], manual=False)])
    v.write_leads(electrodes[:1])                          # unticked: the file stays, without the lead
    assert naming.read_manual_leads(v.manual_path()) == {}


def test_place_by_hand_replaces_what_the_detection_made():
    def lead(sid, name, pts, kind="detected"):
        return pd.DataFrame(dict(detected_shaft=sid, number=range(1, len(pts) + 1), x=[p[0] for p in pts],
                                 y=[p[1] for p in pts], z=[p[2] for p in pts], kind=kind, shaft_name=name,
                                 name=[f"{name}{k}" if name else f"unnamed{sid}_{k}" for k in range(1, len(pts) + 1)],
                                 pitch_mm=3.5))
    contacts = pd.concat([lead(1, "B", [[0, 50, 3.5 * k] for k in range(5)]),
                          lead(2, "A", [[3.5 * k, 0, 0] for k in range(3)]),             # A, half found
                          lead(2, "A", [[10.5, 0, 0]], kind="external"),
                          lead(3, None, [[14.0 + 3.5 * k, 0.4, 0] for k in range(3)])],  # the rest of A, unnamed
                         ignore_index=True)
    manual = {"A": (7, np.array([[0.0, 0, 0], [21.0, 0, 0]]))}
    out, placed, replaced = naming.place_by_hand(contacts, manual)
    a = out[out.shaft_name == "A"]
    assert placed == {"A": 7} and replaced == {"A": [3]}
    assert (a.kind == "manual").all() and a.name.tolist() == [f"A{k}" for k in range(1, 8)]
    assert np.allclose(a[["x", "y", "z"]].to_numpy(), [[3.5 * k, 0, 0] for k in range(7)])
    assert a.detected_shaft.nunique() == 1 and int(a.detected_shaft.iloc[0]) == 4 and np.isclose(a.pitch_mm.iloc[0], 3.5)
    assert out[out.shaft_name == "B"].equals(contacts[contacts.shaft_name == "B"])
    assert list(out.columns) == list(contacts.columns)
    # a curved lead: evenly spaced along the bends
    bent = naming.along_clicks(np.array([[0.0, 0, 0], [10, 0, 0], [10, 0, 0], [10, 10, 0]]), 3)
    assert bent.tolist() == [[0, 0, 0], [10, 0, 0], [10, 10, 0]]


def test_numbered_clicks_place_a_lead_with_a_gap(subject):
    """Two groups of contacts with a gap between them: numbering the clicks on both sides of the gap."""
    v, _ = subject
    e = dict(name="S", n=8, deep=[0.0, 0.0, 0.0], outer=[35.0, 0.0, 0.0], manual=True,
             bends=[[24.5, 0.0, 0.0, 5], [10.5, 0.0, 0.0, 4]])        # contacts 1-4 3.5 mm apart, 14 mm gap, 5-8
    v.write_leads([e])
    n, points, nums, *_ = naming.read_manual_leads(v.manual_path())["S"]
    assert n == 8 and nums == [1, 4, 5, 8] and points[:, 0].tolist() == [0, 10.5, 24.5, 35]
    assert naming.along_clicks(points, n, nums)[:, 0].round(2).tolist() == [0, 3.5, 7, 10.5, 24.5, 28, 31.5, 35]
    assert v.read_leads()[0]["bends"] == [[10.5, 0, 0, 4], [24.5, 0, 0, 5]]
    with pytest.raises(ValueError, match="increase from the deepest"):
        v.write_leads([dict(e, bends=[[10.5, 0.0, 0.0, 5], [24.5, 0.0, 0.0, 4]])])
    with pytest.raises(ValueError, match="run from 1 to 8"):
        naming.along_clicks(points, 8, [1, 5, 4, 8])


def test_a_strip_placed_by_hand_in_the_page(subject):
    """`grid or strip` ticked: the clicks carry contact numbers, the file says `surface`, the preview places the
    contacts onto the beads (`surface.place_surface_by_hand`), and a grid without a third corner is refused."""
    v, beads = subject
    b = beads["B'"]
    strip = dict(name="S", n=6, deep=list(b[0] + 0.6), outer=list(b[-1] - 0.5), manual=True, surface=True, rows=1,
                 bends=[list(b[2] + 0.4) + [3]])
    v.write_leads([strip])
    m = naming.read_manual_leads(v.manual_path())["S"]
    assert m.surface and m.rows == 1 and m.nums == [1, 3, 6]
    back = v.read_leads()[0]
    assert back["surface"] and back["rows"] == 1 and back["bends"][0][3] == 3
    pts, on = v.sheet_points("S", strip["deep"], strip["outer"], 6, strip["bends"])
    assert on == 6 and np.linalg.norm(pts - np.array(b), axis=1).max() < 0.3
    assert v.shaft_png(strip["deep"], strip["outer"], 6, "S", strip["bends"], sheet=True)[:8] == b"\x89PNG\r\n\x1a\n"
    grid = dict(strip, name="G", n=8, rows=2, bends=[])
    assert any("third corner" in p for p in v.leads_problems([grid]))
    assert any("every click" in p for p in v.leads_problems([dict(grid, bends=[list(b[2])])]))
    assert not v.leads_problems([dict(grid, bends=[list(b[2]) + [4]])])
