"""Localisation: shafts, naming, transforms, detection, labels, writers, config — synthetic data only.

Nothing here needs FreeSurfer or patient images. The failure modes pinned are the
ones real CTs produced: a missing contact, several maxima on one saturated contact,
clutter, a half-pitch harmonic, a bent lead, a neighbour converging on a lead,
contacts visible only in the CT cross-section, contacts inside the bolt, a naming
reference in a mirrored and scaled frame, and header conventions.
"""

import os

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")

from seegma.localisation import (anat_table, benchmark, brainvisa, config, coreg, detect,  # noqa: E402
                                     folders, labels, models, naming, qc, references, shafts, tubes)


def lead(deep, direction, n, pitch=3.5):
    u = np.asarray(direction, float)
    u /= np.linalg.norm(u)
    return np.asarray(deep, float) + np.outer(np.arange(n) * pitch, u)


def bent_lead(deep, direction, n, axis, deg, pitch=3.5):
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.deg2rad(deg)
    out = [np.asarray(deep, float)]
    for _ in range(n - 1):
        out.append(out[-1] + pitch * u)
        u = u * np.cos(th) + np.cross(k, u) * np.sin(th) + k * (k @ u) * (1 - np.cos(th))
    return np.array(out)


def best_shaft(df, xyz):
    best, err = None, np.inf
    for sid, g in df.groupby("shaft"):
        d = np.linalg.norm(xyz[:, None] - g[["x", "y", "z"]].to_numpy()[None], axis=2).min(1).mean()
        if d < err:
            best, err = sid, d
    return df[df.shaft == best].sort_values("slot"), err


# --------------------------------------------------------------------------- shafts

@pytest.fixture
def four_leads():
    rng = np.random.default_rng(1)
    truth = {"A": lead([10, 0, 0], [1, .1, 0], 15), "B": lead([0, 12, 5], [.1, 1, .2], 10),
             "C": lead([0, -10, 8], [.2, -1, .05], 12, pitch=4.3), "D": lead([4, 3, -20], [.3, .2, -1], 8)}
    peaks = []
    for name, xyz in truth.items():
        for i, p in enumerate(xyz):
            if name == "A" and i == 6:
                continue
            peaks.append(p + rng.normal(0, .25, 3))
            if name == "B" and i % 3 == 0:
                peaks.append(p + rng.normal(0, .4, 3))
    return truth, np.vstack(peaks + [rng.uniform(-60, 60, (60, 3))])


def test_seeds_recover_leads_pitch_and_deep_end(four_leads):
    truth, peaks = four_leads
    df = shafts.group_shafts(peaks, shafts.centre_depth(np.zeros(3)))
    assert df.shaft.nunique() == len(truth)
    for name, xyz in truth.items():
        g, err = best_shaft(df, xyz)
        assert len(g) == len(xyz) and err < 0.5
        assert abs(g.pitch_mm.iloc[0] - (4.3 if name == "C" else 3.5)) < 0.1
        assert np.linalg.norm(g[["x", "y", "z"]].to_numpy()[0] - xyz[0]) < 1.0
    assert (df.kind == "interpolated").sum() >= 1


def test_shafts_without_a_catalogue_survive_the_file(four_leads, tmp_path):
    """No catalogue leaves `model_fill` empty in every row of shafts.tsv; step_name reads the file
    back and hands it to the functions that rebuild the shafts."""
    _, peaks = four_leads
    df = shafts.group_shafts(peaks, shafts.centre_depth(np.zeros(3)))
    assert df.model_fill.isna().all()
    df.to_csv(tmp_path / "shafts.tsv", sep="\t", index=False)
    back = shafts.read_shafts(tmp_path / "shafts.tsv")
    assert back.model_fill.isna().all() and (back.model == "").all()
    grown = shafts.grow_shafts(back, peaks)
    assert grown.shaft.nunique() == df.shaft.nunique()


def test_depth_and_pitch_filters(four_leads):
    truth, peaks = four_leads
    depth = shafts.centre_depth(np.zeros(3))
    seeds = shafts.seed_shafts(np.vstack([peaks, lead([80, 80, 80], [1, 0, 0], 6)]))
    inside = lambda x: 40 + depth(x)                                          # noqa: E731
    assert shafts.filter_shafts(seeds, inside, min_depth_mm=5).shaft.nunique() == len(truth)
    assert shafts.filter_shafts(seeds, inside, min_depth_mm=5, pitch_tol_mm=.2).shaft.nunique() == len(truth) - 1


def test_bent_and_converging_leads_are_followed():
    rng = np.random.default_rng(2)
    # Kp converges on Cp's outer half and ends ~3 mm from it (P2's Cp/Kp were 2.5 mm apart);
    # real contacts of two leads are never within a millimetre of each other
    truth = {"bent": bent_lead([5, 0, 0], [1, 0, 0], 15, [0, 0, 1], 2.5),
             "Cp": lead([0, 20, 0], [1, 0, 0], 15), "Kp": lead([22, 30, 0], [1, -.22, 0], 10)}
    peaks = np.vstack([x + rng.normal(0, .2, x.shape) for x in truth.values()])
    full = shafts.localise_shafts(peaks, shafts.centre_depth(np.zeros(3)), min_depth_mm=-np.inf)
    assert full.shaft.nunique() == len(truth)
    for xyz in truth.values():
        g, _ = best_shaft(full, xyz)
        d = np.linalg.norm(xyz[:, None] - g[["x", "y", "z"]].to_numpy()[None], axis=2).min(1)
        assert len(g) == len(xyz) and (d < 1.0).all()


@pytest.fixture
def bone_and_bolt():
    rng = np.random.default_rng(3)
    xyz = lead([5, 0, 0], [1, 0, 0], 12)
    peaks = xyz[:6] + rng.normal(0, .2, (6, 3))
    bone_end = xyz[8, 0] + 1.75

    def area(x, d):
        x = np.asarray(x, float)
        if np.linalg.norm(x[1:]) > 1.5:
            return 0.0
        if bone_end < x[0] <= bone_end + 25:
            return 6.0
        if x[0] > bone_end + 25 or x[0] < xyz[0, 0] - 1.0:
            return 0.0
        return 1.5 if np.mod(x[0] - xyz[0, 0] + 1.0, 3.5) <= 2.0 else 0.3
    return xyz, peaks, area


def test_ct_tracking_stops_at_the_bolt(bone_and_bolt):
    xyz, peaks, area = bone_and_bolt
    t = shafts.localise_shafts(peaks, shafts.centre_depth(np.zeros(3)), area=area, min_depth_mm=-np.inf)
    assert len(t) == 9 and (t.kind == "tracked").sum() == 3
    # detected contacts carry the 0.2 mm/axis noise of the synthetic peaks
    assert np.linalg.norm(t[["x", "y", "z"]].to_numpy() - xyz[:9], axis=1).max() < 1.0


def test_counts_extend_into_the_bolt_and_cut_overlong_shafts(bone_and_bolt):
    xyz, peaks, area = bone_and_bolt
    depth = shafts.centre_depth(np.zeros(3))
    full = shafts.localise_shafts(peaks, depth, area=area, counts={1: 12}, min_depth_mm=-np.inf)
    assert len(full) == 12 and (full.kind == "extrapolated").sum() == 3
    assert np.linalg.norm(full[["x", "y", "z"]].to_numpy() - xyz, axis=1).max() < 1.0
    cut = shafts.localise_shafts(peaks, depth, area=area, counts={1: 7}, min_depth_mm=-np.inf)
    assert len(cut) == 7 and np.linalg.norm(cut[["x", "y", "z"]].to_numpy()[0] - xyz[0]) < 1.0
    rule = shafts.localise_shafts(peaks, depth, area=area, counts=shafts.next_lead_length([10, 12, 15, 18]),
                                  min_depth_mm=-np.inf)
    assert len(rule) == 10


def test_a_bolt_maximum_off_the_lead_is_trimmed_before_the_count(bone_and_bolt):
    """gonl M': the seed took a maximum inside the bolt, 9.6 mm past contact 6 of a 3.5 mm lead,
    as contact 7; the dip test sampled contact 7 itself and kept it, and the count extended the
    lead from there. It goes, and the count lays contacts 7-10 on the lead's own pitch."""
    xyz, _, area = bone_and_bolt
    bolt = xyz[5] + [9.6, 0, 0]
    det = shafts.trim_outer(_det(np.vstack([xyz[:6], bolt])), area)
    assert len(det) == 6
    full = shafts.extend_to_count(det, {1: 10})
    assert np.linalg.norm(full.sort_values("slot")[["x", "y", "z"]].to_numpy() - xyz[:10], axis=1).max() < 0.1
    # a slot one pitch out keeps going through the dip test, as before
    assert len(shafts.trim_outer(_det(xyz[:7]), area)) == 7


def test_candidates_go_past_a_known_count_too(bone_and_bolt):
    """The count can be one size short - a 12-contact lead fitted as the 10-contact model of its
    family - so the candidates continue past it, at the lead's own pitch."""
    xyz, peaks, area = bone_and_bolt
    det = shafts.localise_shafts(peaks, shafts.centre_depth(np.zeros(3)), area=area, counts={1: 10},
                                 min_depth_mm=-np.inf)
    matches = pd.DataFrame([dict(shaft=1, ref_shaft="A", mean_mm=0.1, same_direction=True)])
    named = naming.apply_names(det, matches, counts={"A": 10}, external_max=2)
    assert len(named) == 12 and list(named.kind[-2:]) == ["external"] * 2
    # they continue the lead: 3.5 mm beyond its tenth contact, on its own axis
    step = np.linalg.norm(named[["x", "y", "z"]].to_numpy()[-1] - named[["x", "y", "z"]].to_numpy()[-2])
    assert abs(step - 3.5) < 0.2
    assert np.linalg.norm(named[["x", "y", "z"]].to_numpy()[11] - xyz[11]) < 1.0


# --------------------------------------------------------------------------- naming

def _reference_frame(truth, M):
    rows = []
    for name, xyz in truth.items():
        for k, p in enumerate(xyz, start=1):
            q = M[:3, :3] @ p + M[:3, 3]
            rows.append(dict(contact=f"{name}{k}", shaft=name, num=k, x=q[0], y=q[1], z=q[2]))
    return pd.DataFrame(rows)


def test_naming_through_a_mirrored_scaled_reference(four_leads):
    truth, peaks = four_leads
    det = shafts.group_shafts(peaks, shafts.centre_depth(np.zeros(3)))
    th = np.deg2rad(20)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]) @ np.diag([1, -1, 1])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = 1.1 * R, [5, -8, 3]
    ref = _reference_frame(truth, M)
    matches, _, score = naming.name_shafts(det, ref)
    got = {matches.set_index("shaft").ref_shaft[sid]: best_shaft(det, xyz)[0].shaft.iloc[0] == sid
           for name, xyz in truth.items() for sid in matches.shaft if matches.set_index("shaft").ref_shaft[sid] == name}
    assert len(matches) == len(truth) and all(got.values())
    assert matches.same_direction.all()


def test_the_direction_flag_follows_the_numbering_the_contacts_end_with(four_leads):
    """`naming.directions_from_contacts`: the flag of each lead is measured on its final contacts, in the
    reference's own frame, whatever the matching said: a seed rescued and oriented again after it was
    matched (Brno sub-141 H) or a lead reversed by `naming.reverse` keeps no stale flag."""
    truth, peaks = four_leads
    det = shafts.group_shafts(peaks, shafts.centre_depth(np.zeros(3)))
    th = np.deg2rad(20)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]) @ np.diag([1, -1, 1])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = 1.1 * R, [5, -8, 3]
    ref = _reference_frame(truth, M)
    matches, M_fit, _ = naming.name_shafts(det, ref)
    contacts = naming.apply_names(det, matches, counts={k: len(v) for k, v in truth.items()}, external_max=2)
    stale = matches.assign(same_direction=False)
    assert naming.directions_from_contacts(contacts, ref, M_fit, stale).same_direction.all()
    # A numbered from its other end, as a wrong `naming.reverse` would: flagged, and only A
    a = contacts.shaft_name == "A"
    flipped = contacts.copy()
    flipped.loc[a, "number"] = flipped.loc[a, "number"].max() + 1 - flipped.loc[a, "number"]
    got = naming.directions_from_contacts(flipped, ref, M_fit, matches).set_index("ref_shaft").same_direction
    assert not got["A"] and got.drop("A").all()
    # a lead the reference gives one contact of keeps the matching's flag
    one = ref[(ref.shaft != "B") | (ref.num == 1)]
    assert not naming.directions_from_contacts(contacts, one, M_fit, stale).set_index("ref_shaft").same_direction["B"]


def test_the_qc_says_nothing_of_what_the_detection_made_of_a_lead_placed_by_hand():
    """`qc.naming_warnings`: a lead placed by hand loses the warnings of the detection's own lead (Gre_2023_MILe Q:
    its implantation model refused), the other leads keep theirs."""
    refused = {"status": "refused: contacts seen beyond the model, the fitted model kept", "model": "12C-35",
               "fitted": "15E-20", "source": "implantation"}
    info = {"implantation_models": {"Q": refused, "R": dict(refused, model="10C-35")},
            "reversed_by_configuration": ["Q", "S"], "placed_by_hand": {"Q": 12}}
    matches = pd.DataFrame(dict(shaft=[1, 2], ref_shaft=["R", "S"], same_direction=[True, False]))
    got = qc.naming_warnings(info, matches)
    assert len(got) == 3 and all("Q" not in w.replace("QC", "") for w in got)
    assert "['S']" in got[0] and "R (10C-35 in the file" in got[1] and got[2].endswith("['S']")
    assert len(qc.naming_warnings(dict(info, placed_by_hand={}), matches)) == 3
    assert "Q (12C-35" in qc.naming_warnings(dict(info, placed_by_hand={}), matches)[1]
    assert qc.naming_warnings(info, None) == got[1:]


def test_naming_in_the_native_frame_skips_registration(four_leads):
    truth, peaks = four_leads
    det = shafts.group_shafts(peaks, shafts.centre_depth(np.zeros(3)))
    matches, M, _ = naming.name_shafts(det, _reference_frame(truth, np.eye(4)), register=False)
    assert np.allclose(M, np.eye(4)) and len(matches) == len(truth)
    named = naming.apply_names(det, matches, counts={"A": 15, "B": 12})
    assert len(named[named.shaft_name == "B"]) == 12                      # extended to the count
    assert set(named[named.shaft_name == "A"].name) == {f"A{k}" for k in range(1, 16)}


@pytest.mark.parametrize("name,expected", [("B'12", ("B'", 12)), ("LBT1", ("LBT", 1)), ("Bm'10", ("Bm'", 10)),
                                           ("Bp01", ("Bp", 1)), ("BmG", None)])
def test_split_contact(name, expected):
    assert naming.split_contact(name) == expected


def test_reference_readers(tmp_path):
    ia = tmp_path / "sub_anat.csv"
    ia.write_text("Contacts Positions\nx\tx\ncontact\tMNI\tT1pre Scanner Based\n"
                  "A01\t[1, 2, 3]\t[4, 5, 6]\nA02\t[1, 2, 4]\t[4, 5, 9.5]\nA01-A02\t[0, 0, 0]\t[0, 0, 0]\n")
    r = naming.read_intranat(str(ia))
    assert list(r.contact) == ["A01", "A02"] and r.num.tolist() == [1, 2] and r.z.tolist() == [6, 9.5]
    # leads named L1, L2 (Gre_2025_QZAi): IntrAnat writes their contacts L101..., L201..., two digits for the
    # contact, which split_contact read as one lead L with contacts 101 to 215
    ia2 = tmp_path / "sub2_anat.csv"
    ia2.write_text("Contacts Positions\nx\tx\ncontact\tMNI\tT1pre Scanner Based\n"
                   "L101\t[0, 0, 0]\t[0, 0, 0]\nL115\t[0, 0, 0]\t[0, 0, 49]\nL201\t[0, 0, 0]\t[20, 0, 0]\n"
                   "B'01\t[0, 0, 0]\t[40, 0, 0]\nL101-L102\t[0, 0, 0]\t[0, 0, 1.7]\n")
    r2 = naming.read_intranat(str(ia2))
    assert r2.shaft.tolist() == ["L1", "L1", "L2", "B'"] and r2.num.tolist() == [1, 15, 1, 1]
    assert naming.reference_counts(r2) == {"B'": 1, "L1": 15, "L2": 1}
    uab = tmp_path / "map.csv"
    uab.write_text('contact,MNI,Region\nLBT1,"[-47.9, 10.1, 4.6]",Temporal\nLBT2,"[-47.4, 1.4, 9.1]",Temporal\n')
    u = naming.read_uab_mapping(str(uab))
    assert u.shaft.tolist() == ["LBT", "LBT"] and np.isclose(u.x.iloc[0], -47.9)
    tab = tmp_path / "leads.tsv"
    pd.DataFrame(dict(contact=["H1", "H10"], x=[0, 30], y=[0, 0], z=[0, 0])).to_csv(tab, sep="\t", index=False)
    assert naming.read_contact_table(str(tab)).num.tolist() == [1, 10]
    # VERA's electrodes named with a final digit: lead and num columns keep STRIP1 and STRIP2 apart
    vera = tmp_path / "vera"
    vera.mkdir()
    (vera / "STRIP1.dat").write_text("\n1 0 0\n2 0 0\ninfo\nnumpoints 2\n")
    (vera / "STRIP2.dat").write_text("\n1 5 0\n2 5 0\n3 5 0\ninfo\nnumpoints 3\n")
    import logging
    from seegma.localisation import references
    out = references.vera_naming_table(str(vera), str(tmp_path / "vera.csv"), logging.getLogger("t"))
    v = naming.read_contact_table(out)
    assert v.groupby("shaft").num.max().to_dict() == {"STRIP1": 2, "STRIP2": 3}
    anat = tmp_path / "ansXXX_anat.csv"
    anat.write_text('Contact,MNI,ElectrodeName,ROI\n'
                    'lamy1,"[-24.0, -6.0, -20.0]",lamy,Amygdala\n'
                    'lamy2,"[-27.5, -6.0, -20.0]",lamy,Amygdala\n'
                    'lamy3,,lamy,\n')
    a = naming.read_preproc_anat(str(anat))
    assert a.shaft.tolist() == ["lamy", "lamy"] and np.isclose(a.x.iloc[1], -27.5)   # no coordinates: dropped
    # a file made from an IntrAnat export keeps its names: L101 is lead L1 (metachange sub-qzai)
    anat_l = tmp_path / "sub-rivb_anat_ref.csv"
    anat_l.write_text('Contact,MNI\nL101,"[0, 0, 0]"\nL115,"[49, 0, 0]"\nL201,"[0, 20, 0]"\nB01,"[0, 40, 0]"\n'
                      'B01-B02,"[0, 41, 0]"\n')                       # a bipolar midpoint row is not a lead
    assert naming.read_preproc_anat(str(anat_l)).shaft.tolist() == ["L1", "L1", "L2", "B"]
    # a file made from VERA says where the lead's name ends: lead M1 (contacts M11, M12) beside lead M (UAB ans906)
    anat_v = tmp_path / "ans017_anat.csv"
    anat_v.write_text('Contact,MRI,ElectrodeName\nM11,"[0, 0, 0]",M1\nM12,"[5, 0, 0]",M1\nM112,"[55, 0, 0]",M1\n'
                      'M11,"[0, 20, 0]",M\nM2,"[5, 20, 0]",M\n')
    v = naming.read_preproc_anat(str(anat_v))
    assert v.shaft.tolist() == ["M1", "M1", "M1", "M", "M"] and v.num.tolist() == [1, 2, 12, 11, 2]
    assert references.reference_type(str(anat)) == "preproc-anat"       # and not the UAB mapping above
    assert references.reference_type(str(uab)) == "uab-mapping"
    # a UAB mapping whose header was capitalised is still the mapping: the anatomy file has ElectrodeName
    uab2 = tmp_path / "Map.csv"
    uab2.write_text('Contact,MNI,Region\nLBT1,"[-47.9, 10.1, 4.6]",Temporal\nLBT2,"[-47.4, 1.4, 9.1]",Temporal\n')
    assert references.reference_type(str(uab2)) == "uab-mapping"
    assert naming.read_uab_mapping(str(uab2)).equals(u)
    assert naming.read_reference(str(anat), "preproc-anat").equals(a)
    # the file the script writes since 2026-10-23 names the column MRI: read alike
    anat_mri = tmp_path / "ansYYY_anat.csv"
    anat_mri.write_text(anat.read_text().replace("Contact,MNI,", "Contact,MRI,"))
    assert references.reference_type(str(anat_mri)) == "preproc-anat"
    assert naming.read_preproc_anat(str(anat_mri)).equals(a)

    ch = tmp_path / "channels.tsv"
    pd.DataFrame(dict(name=["A1-A2", "B'3", "ECG"], type=["SEEG", "SEEG", "ECG"])).to_csv(ch, sep="\t", index=False)
    assert naming.recorded_from_channels(str(ch)) == {"A": {1, 2}, "B'": {3}}


# --------------------------------------------------------------------------- transforms

def test_a_float32_corner_does_not_stop_the_brain_mask():
    """A CT-to-T1 matrix with 0.99999994 in its corner (metachange sub-qzab) is resampled all the same;
    a matrix whose last row is not an affine's is refused."""
    mask = np.zeros((8, 8, 8), np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    aff = np.diag([1.0, 1.0, 1.0, 0.99999994])
    m = detect.ct_brain_mask(mask, np.eye(4), (8, 8, 8), aff, (1.0, 1.0, 1.0), margin_mm=0)
    assert m[3, 3, 3] and not m[0, 0, 0]
    assert coreg.homogeneous(aff)[3, 3] == 1.0
    with pytest.raises(ValueError, match="not an affine"):
        coreg.homogeneous(np.diag([1.0, 1.0, 1.0, 0.9]))


def test_read_lta_and_header_checks(tmp_path):
    lta = tmp_path / "r.lta"
    lta.write_text("# transform\ntype      = 0 # LINEAR_VOX_TO_VOX\nnxforms   = 1\nmean      = 0 0 0\n"
                   "sigma     = 1\n1 4 4\n1 0 0 2\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")
    typ, M = coreg.read_lta(str(lta))
    assert typ == 0 and M[0, 3] == 2
    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    assert any("origin is exactly 0" in w for w in coreg.check_header(img, "CT"))
    other = nib.Nifti1Image(np.zeros((5, 4, 4), np.int16), np.eye(4))
    with pytest.raises(ValueError, match="grids differ"):
        coreg.shared_grid(img, other)


def test_brainvisa_chain(tmp_path):
    d = tmp_path / "bv"
    d.mkdir()
    ct_to_sb = [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]
    (d / "X-CTpost.nii.minf").write_text(
        "attributes = {'referential': 'ct-native', 'voxel_size': [0.5, 0.5, 1.0], "
        "'storage_to_memory': [1, 0, 0, 0, 0, -1, 0, 9, 0, 0, -1, 9, 0, 0, 0, 1], "
        f"'transformations': [{ct_to_sb}]}}")
    (d / "CT-X_TO_Scanner_Based.trm").write_text("0 0 0\n-1 0 0\n0 -1 0\n0 0 -1\n")
    (d / "CT-X_TO_Scanner_Based.trm.minf").write_text(
        "attributes = {'source_referential': 'ct-native', 'destination_referential': 'ct-sb'}")
    (d / "CT-X_TO_t1mri_T1pre.trm").write_text("10 20 30\n1 0 0\n0 1 0\n0 0 1\n")
    (d / "CT-X_TO_t1mri_T1pre.trm.minf").write_text(
        "attributes = {'source_referential': 'ct-sb', 'destination_referential': 't1-sb'}")
    M = brainvisa.ct_voxel_to_t1_scanner(str(d))
    vox = np.array([2, 3, 4, 1.0])
    aims = np.array([2 * 0.5, (9 - 3) * 0.5, (9 - 4) * 1.0])
    assert np.allclose((M @ vox)[:3], -aims + [10, 20, 30])


# --------------------------------------------------------------------------- detection and labels

def test_detect_peaks_on_a_synthetic_ct():
    shape, zooms = (80, 60, 60), np.array([0.5, 0.5, 0.5])
    ct = np.zeros(shape, np.float32)
    centres = [(10 + 7 * k, 30, 30) for k in range(8)]                 # 3.5 mm pitch at 0.5 mm voxels
    for c in centres:
        ct[c[0] - 2:c[0] + 2, c[1] - 1:c[1] + 1, c[2] - 1:c[2] + 1] = 3000
    mask = np.ones(shape, bool)
    peaks, _, thr = detect.detect_peaks(ct, mask, zooms)
    d = np.linalg.norm(np.array(centres, float)[:, None] - peaks[None], axis=2).min(1) * 0.5
    assert len(peaks) >= 8 and (d < 1.0).all()


def test_nearest_grey_and_grey_white():
    lab = np.full((20, 20, 20), 2, np.int16)                           # 2 = white matter
    lab[:, :, 10:] = 1024                                              # cortex from z = 10
    img = nib.Nifti1Image(lab, np.eye(4))
    names = {2: "Left-Cerebral-White-Matter", 1024: "ctx-lh-precentral"}
    vals = labels.nearest_grey_labels(img, np.array([[5, 5, 7], [5, 5, 2]]), names, max_mm=5)
    assert vals.tolist() == [1024, 2]
    assert labels.grey_white("ctx_lh_G_front_middle") == "GreyMatter"
    assert labels.grey_white("Left-Hippocampus") == "GreyMatter"
    assert labels.grey_white("Right-Cerebral-White-Matter") == "WhiteMatter"
    assert labels.grey_white("CSF") == "N/A"


def test_dkt_reads_the_nearest_grey_as_destrieux_and_dkt_voxel_the_voxel(tmp_path, monkeypatch):
    # issue #24: a contact in the white matter beside the cortex read white matter in DKT and the cortex in
    # Destrieux; both atlases now take the nearest grey within max_grey_mm, the voxel's label in *-voxel
    (tmp_path / "mri").mkdir()
    for f, ctx in [("aparc.a2009s+aseg.mgz", 11124), ("aparc.DKTatlas+aseg.mgz", 1024),
                   ("aseg.mgz", 3), ("aparc+aseg.mgz", 1024)]:
        lab = np.full((20, 20, 20), 2, np.int32)                       # 2 = white matter
        lab[:, :, 10:] = ctx                                           # cortex from z = 10
        nib.save(nib.MGHImage(lab, np.eye(4)), tmp_path / "mri" / f)
    lut = {2: "Left-Cerebral-White-Matter", 3: "Left-Cerebral-Cortex", 1024: "ctx-lh-precentral",
           11124: "ctx_lh_G_precentral"}
    monkeypatch.setattr(anat_table.mni, "native_to_mni", lambda xyz, fs: np.asarray(xyz, float))
    contacts = pd.DataFrame({"name": ["A1", "A2"], "x": [5, 5], "y": [5, 5], "z": [7, 2]})
    t = anat_table.anatomy_table(contacts, str(tmp_path), lut, max_grey_mm=5)
    assert t.Destrieux.tolist() == ["ctx_lh_G_precentral", "Left-Cerebral-White-Matter"]
    assert t.DKT.tolist() == ["ctx-lh-precentral", "Left-Cerebral-White-Matter"]
    assert t["DKT-voxel"].tolist() == t["Destrieux-voxel"].tolist() == ["Left-Cerebral-White-Matter"] * 2
    assert list(t.columns[:len(anat_table.INTRANAT_COLUMNS)]) == anat_table.INTRANAT_COLUMNS
    # a grid contact projected onto the brain's envelope sits in CSF: grey matter when grey lies within reach
    lab = np.full((20, 20, 20), 24, np.int32)                          # 24 = CSF
    lab[:, :, :8] = 1024
    for f in ("aparc.a2009s+aseg.mgz", "aparc.DKTatlas+aseg.mgz", "aseg.mgz", "aparc+aseg.mgz"):
        nib.save(nib.MGHImage(lab, np.eye(4)), tmp_path / "mri" / f)
    lut[24] = "CSF"
    grid = pd.DataFrame({"name": ["G1", "G2", "D1"], "x": [5, 5, 5], "y": [5, 5, 5], "z": [10, 18, 10],
                         "projected_mm": [3.0, 4.0, np.nan]})
    t = anat_table.anatomy_table(grid, str(tmp_path), lut, max_grey_mm=5)
    assert t.GreyWhite.tolist() == ["GreyMatter", "N/A", "N/A"] and t.projected_mm.tolist() == ["3.00", "4.00", "N/A"]



def test_fov_edge_mm_is_the_distance_to_the_t1s_field_of_view(tmp_path, monkeypatch):
    # issue #24: the inputs QC flags a cropped T1, this column says which contacts lie near the cut
    (tmp_path / "mri" / "orig").mkdir(parents=True)
    for f in ("aparc.a2009s+aseg.mgz", "aparc.DKTatlas+aseg.mgz", "aseg.mgz", "aparc+aseg.mgz"):
        nib.save(nib.MGHImage(np.full((20, 20, 20), 2, np.int32), np.eye(4)), tmp_path / "mri" / f)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = -20                                                   # voxel i is at 2 i - 20 mm, i = 0..19
    nib.save(nib.MGHImage(np.zeros((20, 20, 20), np.uint8), aff), tmp_path / "mri" / "orig" / "001.mgz")
    monkeypatch.setattr(anat_table.mni, "native_to_mni", lambda xyz, fs: np.asarray(xyz, float))
    contacts = pd.DataFrame({"name": ["A1", "A2", "A3", "A4"], "x": [0, 0, 16, 0], "y": [0, 0, 0, 0],
                             "z": [0, -16, 0, 30]})
    t = anat_table.anatomy_table(contacts, str(tmp_path), {2: "Left-Cerebral-White-Matter"})
    # centre: 9 voxels to the + faces; 4 mm above z-; 1 voxel from x+; 6 voxels past z+, outside
    assert t.fov_edge_mm.tolist() == [18.0, 4.0, 2.0, -12.0]
    assert t.columns[len(anat_table.INTRANAT_COLUMNS)] == "fov_edge_mm"
    (tmp_path / "mri" / "orig" / "001.mgz").unlink()
    assert (anat_table.anatomy_table(contacts, str(tmp_path), {}).fov_edge_mm == "N/A").all()

def test_load_aal3_text_lookup(tmp_path):
    data = np.zeros((4, 4, 4), np.uint8)
    data[0, 0, 0], data[1, 1, 1] = 1, 41
    nii = tmp_path / "AAL3v1_1mm.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), nii)
    (tmp_path / "AAL3v1_1mm.nii.txt").write_text("1 Precentral_L 1\n41 Hippocampus_L 41\n")
    img, lab = labels.load_aal3(str(nii))
    assert lab == {1: "Precentral_L", 41: "Hippocampus_L"}


def test_a_native_segmentation_labels_contacts_with_the_voxels_own_name(tmp_path):
    """HIPS-THOMAS / FreeSurfer thalamic nuclei: any grid, read through its own affine."""
    data = np.zeros((10, 10, 10), np.int16)
    data[2:5, 2:5, 2:5], data[5:8, 2:5, 2:5] = 7, 9
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [-10, -10, -10]                                     # voxel (i, j, k) is at 2*(i, j, k) - 10 mm
    nii = tmp_path / "labels.nii.gz"
    nib.save(nib.Nifti1Image(data, aff), nii)
    lut = tmp_path / "lut.txt"
    lut.write_text("# value name\n7 CM 255 0 0 0\n9 MD-Pf 0 255 0 0\n")
    img, names = labels.load_segmentation(str(nii), labels.read_lut_file(str(lut)))
    pts = [[-4, -4, -4], [2, -4, -4], [-9, -9, -9], [100, 0, 0], [np.nan, 0, 0]]
    assert labels.label_segmentations({"THOMAS": (img, names)}, pts)["THOMAS"] == [
        "CM", "MD-Pf", "N/A", "N/A", "N/A"]                          # background and outside are N/A
    with pytest.raises(ValueError, match="no name for label value"):
        labels.load_segmentation(str(nii), {7: "CM"})                # 9 has no name: never a silent N/A


def test_thomas_sides_become_one_volume_with_hemisphere_names(tmp_path):
    for side in ("left", "right"):
        (tmp_path / side / "EXTRAS").mkdir(parents=True)
    shape = (6, 6, 6)
    L, R = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    L[1, 1, 1], L[1, 2, 1] = 11, 12                                    # Left-CM, Left-MD-Pf
    R[4, 1, 1] = 11                                                    # Right-CM
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(L, aff), tmp_path / "left" / "EXTRAS" / "thomas_L.nii.gz")
    nib.save(nib.Nifti1Image(R, aff), tmp_path / "right" / "EXTRAS" / "thomas_R.nii.gz")
    nii, lut_path = labels.combine_thomas(str(tmp_path), str(tmp_path / "t.nii.gz"), str(tmp_path / "t.txt"))
    img, names = labels.load_segmentation(nii, labels.read_lut_file(lut_path))
    assert labels.label_segmentations({"T": (img, names)}, [[1, 1, 1], [1, 2, 1], [4, 1, 1], [3, 3, 3]])["T"] == [
        "Left-CM", "Left-MD-Pf", "Right-CM", "N/A"]
    R[1, 1, 1] = 12                                                    # a voxel on both sides is an error
    nib.save(nib.Nifti1Image(R, aff), tmp_path / "right" / "EXTRAS" / "thomas_R.nii.gz")
    with pytest.raises(ValueError, match="both sides"):
        labels.combine_thomas(str(tmp_path), str(tmp_path / "t.nii.gz"), str(tmp_path / "t.txt"))
    R[1, 1, 1] = 99                                                    # a value outside the README table
    nib.save(nib.Nifti1Image(R, aff), tmp_path / "right" / "EXTRAS" / "thomas_R.nii.gz")
    with pytest.raises(ValueError, match="not in THOMAS_NAMES"):
        labels.combine_thomas(str(tmp_path), str(tmp_path / "t.nii.gz"), str(tmp_path / "t.txt"))


def test_segmentations_in_the_configuration(tmp_path):
    (tmp_path / "t1.nii").write_text("x")
    (tmp_path / "ct.nii").write_text("x")
    (tmp_path / "thomas.nii.gz").write_text("x")
    toml = ("subject='s'\noutput_dir='out'\n[images]\nct='ct.nii'\nt1='t1.nii'\n"
            "[segmentations.THOMAS]\nvolume='thomas.nii.gz'\n"
            "[segmentations.FS-thalamus]\nvolume='{fs_dir}/mri/ThalamicNuclei.mgz'\n")
    p = tmp_path / "s.toml"
    p.write_text(toml)
    cfg = config.load(str(p))
    seg = cfg["segmentations"]
    assert seg["THOMAS"]["volume"] == str(tmp_path / "thomas.nii.gz")      # relative to the config file
    assert seg["FS-thalamus"]["volume"].startswith("{fs_dir}/")            # filled in when anat runs
    errors, notes = config.validate(cfg)
    assert not any("segmentations" in e for e in errors)
    assert any("FS-thalamus" in n for n in notes)
    for bad, msg in [("[segmentations.DKT]\nvolume='thomas.nii.gz'\n", "not usable as a column"),
                     ("[segmentations.X]\nvolum='thomas.nii.gz'\n", "unknown key"),
                     ("[segmentations.X]\nvolume='absent.nii.gz'\n", "not found")]:
        p.write_text(toml.split("[segmentations")[0] + bad)
        assert any(msg in e for e in config.validate(config.load(str(p)))[0]), bad


def test_a_configured_segmentation_that_is_missing_stops_anat(tmp_path):
    from seegma.localisation.pipeline import Subject
    fs = tmp_path / "fs" / "s"
    (fs / "mri").mkdir(parents=True)
    cfg = config._merge(config.DEFAULTS, dict(
        subject="s", output_dir=str(tmp_path / "out"),
        freesurfer=dict(subjects_dir=str(tmp_path / "fs"), subject="s"),
        segmentations={"FS-thalamus": dict(volume="{fs_dir}/mri/ThalamicNuclei.mgz")}))
    sub = Subject(cfg)
    with pytest.raises(FileNotFoundError, match="then run the anat step again"):
        sub.segmentations({})
    data = np.zeros((4, 4, 4), np.int16)
    data[1, 1, 1] = 8103
    nib.save(nib.Nifti1Image(data, np.eye(4)), fs / "mri" / "ThalamicNuclei.mgz")
    _, names = sub.segmentations({8103: "AV"})["FS-thalamus"]          # no lut: the FreeSurfer one is used
    assert names[8103] == "AV"


def test_segmentation_columns_follow_the_intranat_ones_in_the_bids_table(tmp_path):
    table = pd.DataFrame({c: ["N/A"] for c in anat_table.INTRANAT_COLUMNS})
    table["contact"], table["MNI"], table["T1pre Scanner Based"] = ["A1"], ["[1, 2, 3]"], ["[4.0, 5.0, 6.0]"]
    table["THOMAS"] = ["CM"]
    e = tmp_path / "e.tsv"
    anat_table.write_bids_electrodes(table, str(e), "native")
    assert pd.read_csv(e, sep="\t").thomas.tolist() == ["CM"]


def test_writers_round_trip(tmp_path):
    table = pd.DataFrame({c: ["N/A"] for c in anat_table.INTRANAT_COLUMNS})
    table["contact"], table["MNI"], table["T1pre Scanner Based"] = ["A1"], ["[1.000, 2.000, 3.000]"], ["[4.0, 5.0, 6.0]"]
    p = tmp_path / "sub_anat.csv"
    anat_table.write_intranat_csv(table, str(p))
    back = pd.read_csv(p, sep="\t", header=2, keep_default_na=False)
    assert back.contact.tolist() == ["A1"] and back.MNI.iloc[0] == "[1.000, 2.000, 3.000]"
    e = tmp_path / "e.tsv"
    anat_table.write_bids_electrodes(back, str(e), "native")
    assert pd.read_csv(e, sep="\t").x.tolist() == [4.0]


def test_benchmark_perfect_match():
    ref = pd.DataFrame(dict(shaft=["A"] * 4, num=[1, 2, 3, 4], x=np.arange(4) * 3.5, y=0.0, z=0.0))
    contacts = pd.DataFrame(dict(detected_shaft=1, number=[1, 2, 3, 4], x=ref.x + .2, y=0.0, z=0.0,
                                 kind="detected", pitch_mm=3.5))
    res, _ = benchmark.score_contacts(contacts, ref)
    assert res["recall"] == 1 and res["precision"] == 1 and res["numbering_exact"] == 1
    assert res["shafts_recovered"] == 1 and res["shafts_spurious"] == 0


def test_a_ready_made_anatomy_file_becomes_the_benchmark(tmp_path):
    """The leads are named by the ROSA plan; the anatomy file made earlier scores them."""
    from seegma.localisation import prepare
    import logging
    subject = tmp_path / "sub-x"
    (subject / "Import_ROSA_File").mkdir(parents=True)
    for name in folders.ROSA_FILES:                       # recognised by their names alone
        (subject / "Import_ROSA_File" / name).write_text("<x/>")
    for name in ("CT.nii", "MRI.nii"):
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(subject / name))
    anat = subject / "sub-x_anat.csv"
    anat.write_text('Contact,MNI,ElectrodeName\nlamy1,"[1, 2, 3]",lamy\nlamy2,"[1, 2, 6.5]",lamy\n')

    logger = logging.getLogger("t")
    logger.addHandler(logging.NullHandler())
    inputs = prepare.find_inputs(str(subject), "sub-x", {}, logger)
    assert inputs["naming"]["reference"] == "rosa"        # the plan names the leads
    assert inputs["benchmark"] == str(anat)               # the anatomy file scores them
    os.remove(anat)
    assert prepare.find_inputs(str(subject), "sub-x", {}, logger)["benchmark"] == ""


def test_a_t1_set_alone_replaces_the_folders(tmp_path):
    """The UAB planning scan is a spin echo: another T1 is set for the subject, the CT is still found."""
    from seegma.localisation import prepare
    import logging
    subject, other = tmp_path / "sub-x", tmp_path / "mprage"
    subject.mkdir()
    other.mkdir()
    for path in (subject / "CT.nii", subject / "MRI.nii", other / "anything.nii"):
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(path))
    logger = logging.getLogger("t")
    logger.addHandler(logging.NullHandler())
    inputs = prepare.find_inputs(str(subject), "sub-x", {"t1": str(other / "anything.nii")}, logger)
    assert inputs["ct"] == str(subject / "CT.nii") and inputs["t1"] == str(other / "anything.nii")
    assert ("T1 (pre-implant)", str(other / "anything.nii")) in inputs["files"]
    os.remove(subject / "MRI.nii")                        # no T1 left in the folder: not needed any more
    assert prepare.find_inputs(str(subject), "sub-x", {"t1": str(other / "anything.nii")}, logger)["ct"]
    with pytest.raises(ValueError, match="t1 alone"):
        prepare.find_inputs(str(subject), "sub-x", {"ct": str(subject / "CT.nii")}, logger)


def test_copies_of_an_intranat_export_take_the_most_recent(tmp_path):
    """Grenoble keeps an export at the subject's root and one in implantation/: the most recent is used,
    silently when both place the contacts alike, with a warning for the QC report when a lead moved."""
    from seegma.localisation import prepare
    import logging
    subject = tmp_path / "sub-x"
    (subject / "implantation").mkdir(parents=True)
    for name in ("CT.nii", "MRI.nii"):
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(subject / name))

    def export(path, z_a02, date):
        path.write_text("Contacts Positions\nx\tx\ncontact\tMNI\tT1pre Scanner Based\n"
                        f"A01\t[1, 2, 3]\t[4, 5, 6]\nA02\t[1, 2, 4]\t[4, 5, {z_a02}]\nB01\t[0, 0, 0]\t[9, 9, 9]\n")
        os.utime(path, (date, date))

    root, old = subject / "sub-x.csv", subject / "implantation" / "sub-x.csv"
    export(root, 9.5, 2_000_000_000)
    export(old, 9.5, 1_900_000_000)
    logger = logging.getLogger("t")
    logger.addHandler(logging.NullHandler())
    inputs = prepare.find_inputs(str(subject), "sub-x", {}, logger)
    assert inputs["naming"]["reference"] == "intranat" and inputs["naming"]["path"] == str(root)
    assert inputs["naming"]["warning"] == ""                    # the same contacts: which copy does not matter
    assert inputs["benchmark"] == str(root)

    export(old, 12.5, 2_100_000_000)                            # now the more recent, with A02 3 mm further
    naming_cfg = prepare.find_inputs(str(subject), "sub-x", {}, logger)["naming"]
    assert naming_cfg["path"] == str(old)
    assert "A moved by up to 3.0 mm" in naming_cfg["warning"] and "reference_path" in naming_cfg["warning"]
    assert "B moved" not in naming_cfg["warning"]
    toml = tmp_path / "sub-x.toml"                              # what the qc step reads it from
    prepare.write_localisation_config(str(toml), {"": dict(subject="sub-x", output_dir="out"),
                                                  "naming": naming_cfg})
    assert config.load(str(toml))["naming"]["warning"] == naming_cfg["warning"]

    (subject / "leads.tsv").write_text("contact\tx\ty\tz\nA1\t0\t0\t0\nA10\t30\t0\t0\n")   # another kind: no rule
    with pytest.raises(ValueError, match="Several naming references"):
        prepare.find_inputs(str(subject), "sub-x", {}, logger)


# --------------------------------------------------------------------------- qc, config, cli

def test_t1_sequence_finds_a_spin_echo(tmp_path):
    import json
    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    img.header["descrip"] = b"phase=x;TE=19;time=20250722092722.750;"        # dcm2niix, no JSON kept
    nib.save(img, str(tmp_path / "MRI.nii"))
    seq = qc.t1_sequence(str(tmp_path / "MRI.nii"))
    assert seq["te_ms"] == 19 and "descrip" in seq["source"]
    assert "spin echo" in qc.t1_sequence_check(seq)[0]
    (tmp_path / "MRI.json").write_text(json.dumps(dict(EchoTime=0.00226, RepetitionTime=1.73,
                                                       ScanningSequence=["GR", "IR"])))
    seq = qc.t1_sequence(str(tmp_path / "MRI.nii"))          # the JSON wins: an MPRAGE
    assert seq["te_ms"] == 2.26 and seq["scanning_sequence"] == "GR\\IR" and qc.t1_sequence_check(seq) == []
    (tmp_path / "MRI.json").write_text(json.dumps(dict(ScanningSequence="SE")))
    assert qc.t1_sequence_check(qc.t1_sequence(str(tmp_path / "MRI.nii")))       # TE from the header again
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(tmp_path / "plain.nii.gz"))
    seq = qc.t1_sequence(str(tmp_path / "plain.nii.gz"))
    assert seq["te_ms"] is None and qc.t1_sequence_check(seq) == []             # unknown: no warning
    report, warnings = qc.input_checks(img, img, t1_seq=qc.t1_sequence(str(tmp_path / "plain.nii.gz")))
    assert "t1_sequence" in report


def test_t1_series_verdict():
    """The series of UAB examinations, as dcm2niix's JSON gives them (find_t1.py)."""
    from seegma.localisation import prepare
    gr = dict(Modality="MR", MRAcquisitionType="3D", ScanningSequence="GR", SliceThickness=1.0)
    assert prepare.t1_series_verdict(dict(gr, SeriesDescription="SAG MPRAGE_MPR_Sag", EchoTime=0.00226), 180) == \
        ("yes", "3D gradient echo, MPRAGE")
    assert prepare.t1_series_verdict(dict(gr, SeriesDescription="AX 3D T1 HR 1.4 PRE", ScanningSequence="SE",
                                          EchoTime=0.019), 144)[1] == "spin echo"       # ans905's planning scan
    for name in ("AX 3D T1 HR 1.4 +C", "SAG 3D T1 MP2RAGE PRE_UNI_Images", "SAG 3D T1 MP2RAGE PRE_INV2",
                 "SAG FGATIR", "SmartBrain"):
        assert prepare.t1_series_verdict(dict(gr, SeriesDescription=name, EchoTime=0.003), 192)[0] == "no", name
    assert prepare.t1_series_verdict(dict(gr, SeriesDescription="SAG T1 PETRA", EchoTime=0.00007), 320)[0] == "no"
    assert prepare.t1_series_verdict(dict(gr, SeriesDescription="3D T1", EchoTime=0.003), 40) == ("no", "40 images")
    assert prepare.t1_series_verdict(dict(gr, SeriesDescription="3D T1", EchoTime=0.003, SliceThickness=2.2),
                                     150)[0] == "no"
    assert prepare.t1_series_verdict(dict(Modality="MR", SeriesDescription="AX 3D T1"), 145)[0] == "maybe"
    assert prepare.t1_series_verdict(dict(Modality="CT"), 300) == ("no", "CT, not MR")


def test_subject_folders_and_t1_status(tmp_path):
    """find_t1.py: the subject's folders on Box, by number and letters; the T1 of its folder, by its TE."""
    from seegma.localisation import prepare
    for d in ("Neural Data/Whole day recording/S905/IMAGING/AnS905", "Neural Data/Clipped/G905", "Patients/ans905",
              "Patients/ans0130", "Neural Data/2013 papers", "a/b/c/d/e/S013"):
        (tmp_path / d).mkdir(parents=True)
    found = [os.path.relpath(p, tmp_path).replace(os.sep, "/") for p in prepare.subject_folders(str(tmp_path), "ans905")]
    assert found == ["Neural Data/Whole day recording/S905", "Patients/ans905"]   # not below S905, nor 5 deep
    (tmp_path / "Patients" / "sub-garj").mkdir()
    assert prepare.subject_folders(str(tmp_path), "sub-garj") == [str(tmp_path / "Patients" / "sub-garj")]
    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    for te, verdict in (("19", "no"), ("4.586", "yes")):
        img.header["descrip"] = f"phase=x;TE={te};".encode()
        nib.save(img, str(tmp_path / "MRI.nii"))
        assert prepare.t1_status(str(tmp_path / "MRI.nii"))[0] == verdict
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(tmp_path / "plain.nii"))
    assert prepare.t1_status(str(tmp_path / "plain.nii"))[0] == "maybe"           # pixdim[4] = 1: no TR
    short = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    short.header["pixdim"][4] = 0.010                                             # ans902: TR 10 ms, no TE
    nib.save(short, str(tmp_path / "short.nii"))
    assert prepare.t1_status(str(tmp_path / "short.nii")) == ("yes", "gradient echo (TR 10 ms; TE not recorded)")


def test_freesurfer_stats_check(tmp_path):
    stats = tmp_path / "stats"
    stats.mkdir()

    def write(cortex_mm3, thickness):
        (stats / "aseg.stats").write_text(
            f"# Measure Cortex, CortexVol, Total cortical gray matter volume, {cortex_mm3}, mm^3\n")
        for h, t in zip(("lh", "rh"), thickness):
            (stats / f"{h}.aparc.stats").write_text(f"# Measure Cortex, MeanThickness, Mean Thickness, {t}, mm\n")
    write(218629.58, (1.57265, 1.67257))                  # ans905, its spin-echo planning scan
    report, warnings = qc.freesurfer_stats_check(str(tmp_path))
    assert report == dict(cortex_ml=218.6, mean_thickness_mm=[1.57, 1.67])
    assert "219 ml" in warnings[0] and "1.57 / 1.67 mm" in warnings[0]
    write(455000.0, (2.58, 2.58))
    assert qc.freesurfer_stats_check(str(tmp_path))[1] == []
    assert qc.freesurfer_stats_check(str(tmp_path / "none")) == (dict(cortex_ml=None, mean_thickness_mm=[]), [])


def test_fov_truncation():
    m = np.zeros((30, 30, 30), np.uint8)
    m[5:25, 5:25, 20:30] = 1                                           # brain reaches the top face
    faces, cut = qc.fov_truncation(nib.Nifti1Image(m, np.eye(4)))
    assert cut == ["z+"] and faces["z-"] == 0


def test_templates_load_and_validate(tmp_path):
    for site, text in config.TEMPLATES.items():
        p = tmp_path / f"{site}.toml"
        p.write_text(text)
        cfg = config.load(str(p))
        errors, _ = config.validate(cfg)
        assert any("not found" in e for e in errors), site          # template paths are placeholders
        assert cfg["freesurfer"]["subject"] == cfg["subject"]
    cfg = config.load(str(tmp_path / "brno.toml"))
    assert cfg["naming"]["frame"] == "other"
    cfg = config.load(str(tmp_path / "grenoble-intranat.toml"))
    assert cfg["naming"]["frame"] == "native"


def test_freesurfer_home_left_empty_follows_the_environment(tmp_path, monkeypatch):
    # the templates leave home empty: a path written there (it held one user's install) would
    # override everyone's $FREESURFER_HOME
    p = tmp_path / "c.toml"
    for site, text in config.TEMPLATES.items():
        p.write_text(text)
        monkeypatch.setenv("FREESURFER_HOME", "/somewhere/freesurfer")
        assert config.load(str(p))["freesurfer"]["home"] == "/somewhere/freesurfer", site
    p.write_text('subject = "s"\n[freesurfer]\nhome = "/given/fs"\n')
    assert config.load(str(p))["freesurfer"]["home"] == "/given/fs"
    monkeypatch.delenv("FREESURFER_HOME")
    p.write_text('subject = "s"\n')
    assert config.load(str(p))["freesurfer"]["home"] == ""


def test_relative_paths_resolve_against_the_config(tmp_path):
    (tmp_path / "ct.nii").write_text("")
    p = tmp_path / "c.toml"
    p.write_text('subject = "s"\noutput_dir = "out"\n[images]\nct = "ct.nii"\nt1 = "t1.nii"\n')
    cfg = config.load(str(p))
    assert cfg["images"]["ct"] == str(tmp_path / "ct.nii") and cfg["output_dir"] == str(tmp_path / "out")


def test_cli_init(tmp_path):
    from seegma.localisation.cli import main
    out = tmp_path / "x.toml"
    main(["init", "--site", "uab", "-o", str(out)])
    assert "uab-mapping" in out.read_text()
    with pytest.raises(SystemExit):
        main(["init", "--site", "uab", "-o", str(out)])


def test_cli_jobs_counts_the_cores_of_recon_all_and_refuses_too_many(monkeypatch):
    from seegma.localisation import cli, config
    cfgs = [{"freesurfer": {"threads": 6}}, {"freesurfer": {"threads": 4}}]
    assert cli._cores_wanted(cfgs, 3, None, ()) == 18                  # every step, recon_all included
    assert cli._cores_wanted(cfgs, 3, ["detect"], ()) == 3             # one core each without it
    assert cli._cores_wanted(cfgs, 3, None, ("recon_all",)) == 3
    monkeypatch.setattr(config, "load", lambda path: {"freesurfer": {"threads": 6}})
    monkeypatch.setattr(config, "validate", lambda cfg: ([], []))
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    with pytest.raises(SystemExit, match="12 cores wanted but 8 exist"):
        cli.main(["run", "a.toml", "b.toml", "--steps", "recon_all", "--jobs", "2"])


# --------------------------------------------------------------------------- electrode models

def test_build_offsets_one_distance_or_a_list():
    assert np.allclose(models.build_offsets(4, 3.5), [0, 3.5, 7, 10.5])
    assert np.allclose(models.build_offsets(6, [3.5, 3.5, 10, 3.5, 3.5]), [0, 3.5, 7, 17, 20.5, 24])
    for nb, distance in ((1, 3.5), (4, [3.5, 3.5]), (4, 0), (4, "3.5")):
        with pytest.raises(ValueError):
            models.build_offsets(nb, distance)


def test_catalogue_file(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text('[[model]]\nname = "a"\nnb_contacts = 3\ncontact_distance = 5\n'
                    '[[model]]\nname = "b"\nnb_contacts = 4\ncontact_distance = [4, 4, 6]\n')
    catalogue = models.load_catalogue(str(path))
    assert [m["name"] for m in catalogue] == ["a", "b"]
    assert [m["n"] for m in catalogue] == [3, 4]
    assert np.allclose(catalogue[1]["offsets"], [0, 4, 8, 14])
    assert models.load_catalogue("") == []
    incomplete = tmp_path / "incomplete.toml"
    incomplete.write_text('[[model]]\nname = "a"\ncontact_distance = 5\n')
    with pytest.raises(ValueError, match="nb_contacts"):
        models.load_catalogue(str(incomplete))


def test_catalogue_checks_the_declared_lengths(tmp_path):
    """A model typed from the wrong row of a data sheet is caught at load time, not in a patient."""
    model = ('[[model]]\nname = "dixi-10"\nnb_contacts = 10\ncontact_distance = 3.5\n'
             'contact_length = 2\n')
    ok = tmp_path / "ok.toml"
    ok.write_text(model + "active_length = 33.5\n")             # 9 x 3.5 + 2
    loaded = models.load_catalogue(str(ok))[0]
    assert loaded["contact_length"] == 2 and loaded["active_length"] == 33.5
    bad = tmp_path / "bad.toml"
    bad.write_text(model + "active_length = 40\n")
    with pytest.raises(ValueError, match="does not add up"):
        models.load_catalogue(str(bad))


def test_external_max_follows_the_catalogue(tmp_path):
    """A fitted model says how long a lead is, so two candidates past it are enough: the catalogues
    step by two contacts, and a model one size short is the error they cover. Without a catalogue
    nothing says where a lead ends, and the four candidates stand for the contacts in the bolt."""
    catalogue = tmp_path / "models.toml"
    catalogue.write_text('[[model]]\nname = "a"\nnb_contacts = 10\ncontact_distance = 3.5\n')
    without = config._merge(config.DEFAULTS, {})
    with_models = config._merge(config.DEFAULTS, dict(shafts=dict(models=str(catalogue))))
    forced = config._merge(config.DEFAULTS, dict(shafts=dict(models=str(catalogue)),
                                                 counts=dict(external_max=3)))
    assert config.external_max(without) == 4
    assert config.external_max(with_models) == 2
    assert config.external_max(forced) == 3
    bad = config._merge(config.DEFAULTS, dict(counts=dict(external_max=-3)))
    assert any("external_max" in e for e in config.validate(bad)[0])


def test_model_fit_refuses_a_half_spacing_model():
    """The failure this catalogue exists for: 2.5 mm explains every peak of a 5 mm lead, and only
    its empty contacts tell them apart."""
    catalogue = [{"name": "5mm", "offsets": models.build_offsets(10, 5), "n": 10},
                 {"name": "2.5mm", "offsets": models.build_offsets(20, 2.5), "n": 20}]
    (matched, fill), _, chosen = shafts.fit_model(np.arange(10) * 5.0, catalogue, 0.7)
    assert chosen["name"] == "5mm" and matched == 10 and fill == 1.0


def test_catalogue_recovers_a_10mm_and_a_clustered_lead():
    rng = np.random.default_rng(3)
    clusters = models.build_offsets(6, [3.5, 3.5, 10, 3.5, 3.5])
    truth = {"wide": lead([0, 0, 0], [1, 0, 0], 8, pitch=10.0),
             "clustered": np.asarray([0, 30.0, 0]) + np.outer(clusters, [0, 0, 1.0])}
    peaks = np.vstack([x + rng.normal(0, .2, x.shape) for x in truth.values()])
    catalogue = [{"name": "wide", "offsets": models.build_offsets(8, 10), "n": 8},
                 {"name": "clustered", "offsets": clusters, "n": 6},
                 {"name": "even", "offsets": models.build_offsets(10, 3.5), "n": 10}]
    fitted = shafts.seed_shafts(peaks, models=catalogue)
    for name, xyz in truth.items():
        g, err = best_shaft(fitted, xyz)
        assert len(g) == len(xyz) and err < 0.5 and g.model.iloc[0] == name and g.model_n.iloc[0] == len(xyz)
    free = shafts.seed_shafts(peaks)          # a single estimated pitch describes neither lead
    g, _ = best_shaft(free, truth["wide"])
    assert len(g) != len(truth["wide"])


def test_model_fit_allows_a_lead_a_few_percent_longer_than_its_data_sheet():
    """UAB ans906 LPOF: 16 contacts 5.13 mm apart. Unstretched, a 5 mm model reaches 10 of them and a
    model with a 3 mm section wins with 11, placing a contact where none is; stretched 2.5 % the 5 mm model
    takes all 16. A lead with the 3 mm section keeps it; an even model that wins is not stretched; a model
    11 % off (3.5 against 3.9 mm) is still told apart."""
    sp05 = {"name": "SP05X", "offsets": models.build_offsets(16, 5.0), "n": 16}
    sp47 = {"name": "SP47X", "offsets": models.build_offsets(16, [3, 3, 3] + [5] * 12), "n": 16}
    t = np.arange(16) * 5.13
    score, pos, chosen = shafts.fit_model(t, [sp05, sp47], 0.7, 16, stretch=shafts.STRETCH)
    assert chosen["name"] == "SP05X" and score == (16, 1.0)
    assert np.abs(pos - t).max() < 0.7
    assert shafts.fit_model(t, [sp05, sp47], 0.7, 16)[2]["name"] == "SP47X"        # no stretch asked
    # a lead that really has the 3 mm section keeps its model: the stretched even one leaves contacts empty
    gapped = np.r_[0, 3, 6, 9, 9 + np.arange(1, 13) * 5.0]
    assert shafts.fit_model(gapped, [sp05, sp47], 0.7, 16, stretch=shafts.STRETCH)[2]["name"] == "SP47X"
    # an even model that wins is never stretched: a longer one cannot reach bolt peaks past the lead
    d15 = {"name": "D08-15AM", "offsets": models.build_offsets(15, 3.5), "n": 15}
    d18 = {"name": "D08-18AM", "offsets": models.build_offsets(18, 3.5), "n": 18}
    lead_and_bolt = np.r_[np.arange(15) * 3.5, 49 + 3.7, 49 + 7.3]
    assert shafts.fit_model(lead_and_bolt, [d15, d18], 0.7, stretch=shafts.STRETCH)[2]["name"] == shafts.fit_model(lead_and_bolt, [d15, d18], 0.7)[2]["name"]
    a35 = {"name": "D08-10AM", "offsets": models.build_offsets(10, 3.5), "n": 10}
    a39 = {"name": "MM08-09A33D08", "offsets": models.build_offsets(9, 3.9), "n": 9}
    assert shafts.fit_model(np.arange(9) * 3.9, [a35, a39], 0.7)[2]["name"] == "MM08-09A33D08"
    assert shafts.fit_model(np.arange(10) * 3.5, [a35, a39], 0.7)[2]["name"] == "D08-10AM"


def test_refit_finds_a_cluster_below_the_threshold_on_the_axis():
    """UAB ans906 LSTG-PI: an RD16R-SP48X whose 3 mm cluster left no peak but contact 1. The peaks
    alone (contact 1, then 10 contacts 5 mm apart from 20 mm on) fit a 14-contact 5 mm lead as well,
    and its interpolated slots, counted as contacts, made it fill 14/14. The axis profile shows the
    cluster, and the shaft is laid out again on the clustered model."""
    clustered = models.build_offsets(16, [3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5])
    catalogue = [{"name": "SP48X", "offsets": clustered, "n": 16},
                 {"name": "SP05X", "offsets": models.build_offsets(14, 5), "n": 14}]
    ct = np.zeros((200, 20, 20), np.float32)
    for x in 10 + clustered:                             # contacts 2.3 mm long along x, at y = z = 5 mm
        _paint(ct, x - 1.15, x + 1.15, 5, 5, value=3000.0 if x - 10 not in clustered[1:6] else 2000.0)
    t_seen = np.r_[clustered[0], clustered[6:]]
    seeded = shafts.fit_model(t_seen, catalogue, 0.7)[1]  # the 14-contact model wins on peaks alone
    det = pd.DataFrame([dict(shaft=1, slot=k, x=10 + t, y=5.0, z=5.0,
                             kind="detected" if np.isclose(t_seen, t).any() else "interpolated",
                             interpolated=not np.isclose(t_seen, t).any(), n_peaks=1, pitch_mm=5.0,
                             peak_ids="", model="SP05X", model_n=14, model_fill=1.0)
                        for k, t in enumerate(seeded, start=1)], columns=shafts.COLUMNS)
    assert shafts.refit_models(det, catalogue).model.iloc[0] == "SP05X"
    profile = shafts.ct_axis_sampler(ct, np.linalg.inv(VOX))
    out = shafts.refit_models(det, catalogue, profile=profile)
    assert out.model.iloc[0] == "SP48X" and len(out) == 16 and (out.kind != "interpolated").all()
    assert set(out.kind) == {"detected", "axial"}
    assert np.allclose(out.sort_values("slot").x.to_numpy(), 10 + clustered, atol=0.3)


def test_qc_names_an_unnamed_shaft_left_out_of_the_anatomy_file():
    """A shaft along a reference lead is the rest of that lead; one far from every lead is left out of
    the anatomy file, and the QC says so."""
    ref = pd.DataFrame([dict(shaft="A", num=k, x=3.5 * k, y=0.0, z=0.0) for k in range(1, 9)])
    rows = [dict(detected_shaft=1, shaft_name="A", x=3.5 * k, y=0.0, z=0.0, pitch_mm=3.5) for k in range(1, 9)]
    rows += [dict(detected_shaft=2, shaft_name="", x=3.5 * k + 1.7, y=0.5, z=0.0, pitch_mm=3.5) for k in range(5, 8)]
    rows += [dict(detected_shaft=3, shaft_name="", x=0.0, y=40.0, z=3.5 * k, pitch_mm=3.5) for k in range(4)]
    warnings = qc.lead_checks(pd.DataFrame(rows), ref)
    assert any(w.startswith("unnamed2 (3 contacts) lies along A") for w in warnings)
    assert any(w.startswith("unnamed3 (4 contacts) matches no lead") for w in warnings)


def test_a_reference_count_beyond_any_lead_stops_the_run():
    """Read as one lead L with contacts 101-415, a reference would have 404 contacts extrapolated on it."""
    ref = pd.DataFrame(dict(shaft=["L", "L", "A"], num=[101, 415, 12]))
    with pytest.raises(ValueError, match="L has 415 contacts"):
        naming.reference_counts(ref)
    assert naming.reference_counts(ref, source="none") == {}
    # a lead named with a digit gets its contacts on two digits, as IntrAnat writes them
    det = pd.DataFrame([dict(shaft=1, slot=k, x=3.5 * k, y=0.0, z=0.0, kind="detected", interpolated=False,
                             n_peaks=1, pitch_mm=3.5, peak_ids="", model="", model_n=0, model_fill=np.nan)
                        for k in range(1, 4)])
    matches = pd.DataFrame(dict(shaft=[1], ref_shaft=["L1"], mean_mm=[0.1], cos=[1.0], same_direction=[True],
                                match_pass=[1]))
    assert naming.apply_names(det, matches).name.tolist() == ["L101", "L102", "L103"]


def _b_lead_profile(tip=0.0, body=(12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0), far=(40.0, 44.0, 48.0),
                    contact=3000.0, blob=1500.0, width=1.0):
    """The CT along a Dixi MM08-06B51D12 lying along x from `tip`: three contacts, a body of weaker blobs,
    three contacts 32 mm on; `profile(c, u, t)` as `shafts.ct_axis_sampler` gives it."""
    nodes = [(tip + o, contact) for o in (0.0, 4.0, 8.0)] + [(tip + b, blob) for b in body] + \
            [(tip + o, contact) for o in far]

    def profile(c, u, t):
        x = np.asarray(c)[0] + np.asarray(t, float) * np.asarray(u)[0]
        v = np.zeros(len(x))
        for pos, a in nodes:
            v += a * np.exp(-0.5 * ((x - pos) / width) ** 2)
        return v
    return profile


def test_a_known_model_is_laid_out_over_the_blobs_of_a_lead_body():
    """A Dixi MM08-06B (3 contacts, a 32 mm gap, 3 contacts) shows blobs along its body at the contact
    spacing; fitted freely it is a 9-contact lead with contacts 4-6 on the body. Laid out on its known
    model, 4-6 go to the second triplet, and the body blobs are dropped."""
    b51 = {"name": "MM08-06B51D12", "offsets": models.build_offsets(6, [4, 4, 32, 4, 4]), "n": 6}
    # the shaft as the free fit left it: contacts 1-3 and the first three body blobs, at 4 mm
    xs = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    g = pd.DataFrame([dict(shaft=1, slot=k, x=x + 0.05 * k, y=0.0, z=0.0, kind="detected", interpolated=False,
                           n_peaks=1, pitch_mm=4.0, peak_ids=str(k), model="MM08-09A33D08", model_n=9, model_fill=0.67)
                      for k, x in enumerate(xs, start=1)])
    g.loc[g.slot == 3, "x"] = 9.0                               # a contact seen 1 mm off the data sheet stays put
    laid, dropped, note = shafts.lay_out_model(g, b51, profile=_b_lead_profile(), t_ref1=0.0)
    assert len(laid) == 6 and dropped == 3 and laid.model.tolist() == ["MM08-06B51D12"] * 6
    assert np.allclose(laid.x.to_numpy(), [0.05, 4.1, 9.0, 40, 44, 48], atol=0.3)
    assert laid.kind.tolist() == ["detected"] * 3 + ["axial"] * 3 and "3 seen between its contacts dropped" in note
    # the same lead with no reference contact 1: the deepest candidate explaining as much
    laid2, _, _ = shafts.lay_out_model(g, b51, profile=_b_lead_profile())
    assert np.allclose(laid2.x.to_numpy(), laid.x.to_numpy())
    # without a profile the second triplet is unseen: placed by the model, not on the body
    laid3, dropped3, _ = shafts.lay_out_model(g, b51)
    assert laid3.kind.tolist() == ["detected"] * 3 + ["interpolated"] * 3 and dropped3 == 3
    assert np.allclose(laid3.x.to_numpy()[3:], [40, 44, 48], atol=0.3)
    # Gre_2025_QZAd V': the naming matched the lead to the shaft of body blobs that starts at its contact 3,
    # the tip contacts and the second triplet being another, unnamed shaft; the reference's contact 1 and
    # the profile's maxima put contact 1 back at the tip, 8 mm deeper than the shaft began
    body = pd.DataFrame([dict(shaft=7, slot=k, x=x, y=0.0, z=0.0, kind="detected", interpolated=False, n_peaks=1,
                              pitch_mm=4.0, peak_ids=str(k), model="MM08-09A33D08", model_n=9, model_fill=0.67)
                         for k, x in enumerate([8.0, 12.0, 16.0, 20.0, 24.0, 28.0], start=1)])
    laid4, dropped4, _ = shafts.lay_out_model(body, b51, profile=_b_lead_profile(), t_ref1=-8.0)
    assert np.allclose(laid4.x.to_numpy(), [0, 4, 8, 40, 44, 48], atol=0.3) and dropped4 == 5
    assert laid4.kind.tolist() == ["axial", "axial", "detected", "axial", "axial", "axial"]
    # a model the CT contradicts (contacts seen beyond its last): refused, the caller keeps the free fit
    short = {"name": "D08-05AM", "offsets": models.build_offsets(5, 3.5), "n": 5}
    g15 = pd.DataFrame([dict(shaft=1, slot=k, x=3.5 * k, y=0.0, z=0.0, kind="detected", interpolated=False,
                             n_peaks=1, pitch_mm=3.5, peak_ids=str(k), model="D08-15AM", model_n=15, model_fill=1.0)
                        for k in range(1, 16)])
    assert shafts.lay_out_model(g15, short) is None


def test_one_contact_seen_past_the_last_is_the_leads_end_not_a_contradiction():
    """Gre_2026_QZAe F' and Gre_2025_QZAd B, B' (MM08-06B40D12) show one blob 1-5 mm past contact 6, the
    lead's end or its bolt: laid out with that blob dropped. Two past the last still refuse the model."""
    b40 = {"name": "MM08-06B40D12", "offsets": models.build_offsets(6, [4, 4, 24, 4, 4]), "n": 6}

    def shaft(xs):
        return pd.DataFrame([dict(shaft=1, slot=k, x=x, y=0.0, z=0.0, kind="detected", interpolated=False,
                                  n_peaks=1, pitch_mm=4.0, peak_ids=str(k), model="MM08-09A33D08", model_n=9,
                                  model_fill=0.67) for k, x in enumerate(xs, start=1)])
    body = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 32.0, 36.0, 40.0]
    laid, dropped, note = shafts.lay_out_model(shaft(body + [43.0]), b40)
    assert np.allclose(laid.x.to_numpy(), [0, 4, 8, 32, 36, 40]) and dropped == 4
    assert "3 seen between its contacts dropped" in note and "1 seen past its last contact dropped" in note
    assert shafts.lay_out_model(shaft(body + [43.0, 47.0]), b40) is None
    assert shafts.lay_out_model(shaft([-4.0] + body), b40) is None              # deeper than contact 1


def test_the_model_comes_from_the_reference_when_the_file_contradicts_it():
    """Gre_2025_QZAd V: a D08-15AM in the implantation file, six contacts in the export placed on an
    MM08-06B51D12. The export's own spacing names the model; the reference's count no longer leaves the
    lead on the free fit's nine contacts."""
    cat = [{"name": "MM08-09A33D08", "offsets": models.build_offsets(9, 3.9), "n": 9},
           {"name": "MM08-06B51D12", "offsets": models.build_offsets(6, [4, 4, 32, 4, 4]), "n": 6},
           {"name": "D08-15AM", "offsets": models.build_offsets(15, 3.5), "n": 15}]
    assert shafts.model_from_reference([5.0, 9.0, 13.0, 45.0, 49.0, 53.0], cat)["name"] == "MM08-06B51D12"
    assert shafts.model_from_reference([53.0, 49.0, 45.0, 13.0, 9.0, 5.0], cat)["name"] == "MM08-06B51D12"
    assert shafts.model_from_reference(np.arange(9) * 4.0, cat) is None       # 0.8 mm off MM08-09A33D08 at the end
    assert shafts.model_from_reference(np.arange(5) * 3.5, cat) is None       # no 5-contact model


def test_the_name_step_lays_leads_out_on_the_implantations_models(tmp_path, monkeypatch):
    """`pipeline.implantation_models`: the lead whose implantation model a catalogue holds and differs from
    the fitted one is laid out; one whose models agree, and one the CT contradicts, are left as they are."""
    import json
    from seegma.localisation import pipeline
    cat = tmp_path / "models.toml"
    cat.write_text('[[model]]\nname = "MM08-09A33D08"\nnb_contacts = 9\ncontact_distance = 3.9\n\n'
                   '[[model]]\nname = "MM08-06B51D12"\nnb_contacts = 6\ncontact_distance = [4, 4, 32, 4, 4]\n\n'
                   '[[model]]\nname = "D08-05AM"\nnb_contacts = 5\ncontact_distance = 3.5\n\n'
                   '[[model]]\nname = "GAP-05"\nnb_contacts = 5\ncontact_distance = [3.5, 3.5, 10, 3.5]\n\n'
                   '[[model]]\nname = "D08-15AM"\nnb_contacts = 15\ncontact_distance = 3.5\n')
    imp = tmp_path / "x.elecimplant"
    imp.write_text(json.dumps({"electrodes": [{"name": "B", "model": "Dixi-MM08-06B51D12"},
                                              {"name": "F'", "model": "Dixi_D08-15AM"},
                                              {"name": "Q", "model": "Dixi-GAP-05"},
                                              {"name": "R", "model": "Dixi-D08-15AM"},
                                              {"name": "S", "model": "Dixi-MM08-06B51D12"},
                                              {"name": "V", "model": "Dixi-D08-15AM"}]}))
    cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1=""),
                                              naming=dict(reference="intranat", frame="native"),
                                              shafts=dict(models=str(cat)),
                                              tubes=dict(implantation=str(imp), catalogue=str(cat))))
    subj = pipeline.Subject(cfg)
    monkeypatch.setattr(subj, "axis_sampler", lambda: _b_lead_profile())
    def shaft(sid, xs, y, model, n):
        return [dict(shaft=sid, slot=k, x=x, y=y, z=0.0, kind="detected", interpolated=False, n_peaks=1,
                     pitch_mm=4.0, peak_ids=str(k), model=model, model_n=n, model_fill=1.0)
                for k, x in enumerate(xs, start=1)]
    det = pd.DataFrame(shaft(1, [0, 4, 8, 12, 16, 20], 0.0, "MM08-09A33D08", 9)
                       + shaft(2, [3.5 * k for k in range(1, 16)], 30.0, "D08-15AM", 15)
                       + shaft(3, [3.5 * k for k in range(1, 16)], 60.0, "D08-15AM", 15)
                       + shaft(4, [3.5 * k for k in range(1, 6)], 90.0, "D08-05AM", 5)
                       + shaft(5, [0, 4, 8, 12, 16, 20], 120.0, "MM08-09A33D08", 9)
                       + shaft(7, [0, 4, 8, 12, 16, 20], 0.0, "MM08-09A33D08", 9))
    det.loc[det.shaft == 7, "z"] = 30.0
    matches = pd.DataFrame(dict(shaft=[1, 2, 3, 4, 5, 7], ref_shaft=["B", "Fp", "Q", "R", "S", "V"], mean_mm=[0.2] * 6,
                                cos=[1.0] * 6, same_direction=[True] * 6, match_pass=[1] * 6))
    ref = pd.DataFrame([dict(shaft="B", num=k, x=x, y=0.0, z=0.0) for k, x in enumerate([0, 4, 8, 40, 44, 48], 1)]
                       + [dict(shaft="Fp", num=k, x=3.5 * k, y=30.0, z=0.0) for k in range(1, 16)]
                       + [dict(shaft="Q", num=k, x=3.5 * k, y=60.0, z=0.0) for k in range(1, 6)]
                       + [dict(shaft="R", num=k, x=3.5 * k, y=90.0, z=0.0) for k in range(1, 16)]
                       + [dict(shaft="S", num=k, x=4.0 * k, y=120.0, z=0.0) for k in range(1, 10)]
                       + [dict(shaft="V", num=k, x=x, y=0.0, z=30.0) for k, x in enumerate([0, 4, 8, 40, 44, 48], 1)])
    counts = naming.reference_counts(ref)
    out, info = subj.implantation_models(det, matches, ref, np.eye(4), models.load_catalogue(str(cat)), counts)
    assert info["B"]["status"] == "laid out" and info["B"]["dropped"] == 3 and info["B"]["source"] == "implantation"
    # the file's 15 contacts against the export's 6: the export's spacing gives the model
    assert info["V"]["status"] == "laid out" and info["V"]["source"] == "reference"
    assert info["V"]["model"] == "MM08-06B51D12" and info["V"]["file_model"] == "D08-15AM"
    v = out[out.shaft == 7].sort_values("slot")
    assert np.allclose(v.x.to_numpy(), [0, 4, 8, 40, 44, 48], atol=0.3)
    assert "Fp" not in info                                     # the fitted model is the implantation's
    assert info["Q"]["status"].startswith("refused")            # 15 contacts seen, a gapped 5-contact model
    assert info["R"]["status"].startswith("not laid out: the same spacing")    # 05AM seen, 15AM in the file
    assert info["S"]["status"].startswith("not laid out: the reference has 9")  # the export says 9, the file 6
    b = out[out.shaft == 1].sort_values("slot")
    assert np.allclose(b.x.to_numpy(), [0, 4, 8, 40, 44, 48], atol=0.3) and b.model.tolist() == ["MM08-06B51D12"] * 6
    assert np.isnan(b.model_fill).all()                           # given, not fitted: no fit to judge
    for sid, n in ((2, 15), (3, 15), (4, 5), (5, 6)):
        assert len(out[out.shaft == sid]) == n and out[out.shaft == sid].model.iloc[0] == det[det.shaft == sid].model.iloc[0]
    # the duplicate check that follows in step_name drops an unnamed shaft the layout now explains
    extra = pd.DataFrame(shaft(6, [40.1, 44.1, 48.1], 0.0, "", 0))
    _, dropped = shafts.drop_duplicate_shafts(pd.concat([out, extra], ignore_index=True), named={1, 2, 3, 4, 5, 7})
    assert dropped == [6]


def test_the_reference_names_the_variant_of_a_clustered_lead_the_ct_cannot_tell(tmp_path, monkeypatch):
    """`pipeline.reference_models`: an Ad-Tech thalamic lead whose 3 mm group the CT does not resolve, fitted
    to the wrong variant (UAB ans028 04_RAI: SP48X with a contact interpolated where none is, VERA's spacing
    being SP47X's), is laid out on the model the reference's own contacts describe, the reference registered
    at a slightly different size. An evenly spaced lead, a reference that fits no model, and a native-frame
    reference off its model's scale are left alone."""
    from seegma.localisation import pipeline
    cat = tmp_path / "models.toml"
    cat.write_text('[[model]]\nname = "SP47X"\nnb_contacts = 16\ncontact_distance = [3, 3, 3' + ', 5' * 12 + ']\n\n'
                   '[[model]]\nname = "SP48X"\nnb_contacts = 16\ncontact_distance = [3, 3, 3, 3, 3' + ', 5' * 10 + ']\n\n'
                   '[[model]]\nname = "E16"\nnb_contacts = 16\ncontact_distance = 5\n')
    catalogue = models.load_catalogue(str(cat))
    sp47x, sp48x = catalogue[0]["offsets"], catalogue[1]["offsets"]

    def shaft(sid, xs, y, model, kinds=None):
        return [dict(shaft=sid, slot=k, x=x, y=y, z=0.0, kind=(kinds or ["detected"] * len(xs))[k - 1],
                     interpolated=False, n_peaks=1, pitch_mm=5.0, peak_ids=str(k), model=model, model_n=16,
                     model_fill=0.94) for k, x in enumerate(xs, start=1)]
    # A: an SP47X lead whose contacts 2 and 3 the CT does not separate, laid out as SP48X
    a_xs = list(sp48x[:5]) + list(sp47x[4:15])                        # the fit's slots: 0 3 6 9 12 | 14 19 ...
    a_kinds = ["detected", "interpolated", "interpolated", "detected", "interpolated"] + ["detected"] * 11
    det = pd.DataFrame(shaft(1, a_xs, 0.0, "SP48X", a_kinds) + shaft(2, list(np.arange(16) * 5.0), 30.0, "E16")
                       + shaft(3, list(sp47x), 60.0, "SP47X"))
    matches = pd.DataFrame(dict(shaft=[1, 2, 3], ref_shaft=["A", "B", "C"], mean_mm=0.3, cos=1.0,
                                same_direction=True, match_pass=1))
    M = np.diag([1.03, 1.03, 1.03, 1.0])                              # the reference's frame, 3 % larger
    M[:3, 3] = [5.0, -2.0, 1.0]
    jitter = np.random.default_rng(0).normal(0, 1.5, 16)
    ref_pts = ([dict(shaft="A", num=k, x=x, y=0.0, z=0.0) for k, x in enumerate(sp47x, 1)]
               + [dict(shaft="B", num=k, x=5.0 * (k - 1), y=30.0, z=0.0) for k in range(1, 17)]
               + [dict(shaft="C", num=k, x=x + j, y=60.0, z=0.0) for k, (x, j) in enumerate(zip(sp47x, jitter), 1)])
    ref = pd.DataFrame(ref_pts)
    ref[["x", "y", "z"]] = naming._apply(M, ref[["x", "y", "z"]].to_numpy(float))
    counts = {"A": 16, "B": 16, "C": 16}

    def run(frame):
        cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1=""),
                                                  naming=dict(reference="table", frame=frame),
                                                  shafts=dict(models=str(cat))))
        subj = pipeline.Subject(cfg)
        monkeypatch.setattr(subj, "axis_sampler", lambda: None)
        return subj.reference_models(det, matches, ref, M, catalogue, counts)

    out, info = run("other")
    assert set(info) == {"A"} and info["A"]["model"] == "SP47X" and info["A"]["status"] == "laid out"
    assert abs(info["A"]["scale"] - 1.0) < 0.02                       # M carries the 3 %, the scale the rest
    a = out[out.shaft == 1].sort_values("slot")
    assert np.allclose(a.x.to_numpy(), sp47x, atol=0.01) and (a.model == "SP47X").all()
    assert a.kind.tolist()[:4] == ["detected", "interpolated", "interpolated", "detected"]
    for sid in (2, 3):
        assert out[out.shaft == sid].reset_index(drop=True).equals(det[det.shaft == sid].reset_index(drop=True))
    # in the native frame the reference is held to its model at scale 1: 3 % off over 69 mm is no match
    _, info = run("native")
    assert info == {}
    # the QC names the lead, and leaves it out of the two-spacing warning
    got = qc.naming_warnings({"reference_models": {"A": {"model": "SP47X", "fitted": "SP48X", "status": "laid out",
                                                         "source": "reference"}}})
    assert len(got) == 1 and "A (SP47X; fitted SP48X)" in got[0]
    c = naming.apply_names(out, matches)
    assert "A" in qc.two_spacings(c, {"SP47X": sp47x, "SP48X": sp48x})
    assert "A" not in qc.two_spacings(c, {"SP47X": sp47x, "SP48X": sp48x}, skip={"A"})


def test_the_references_contacts_inside_the_bolt_do_not_decide_the_model(tmp_path, monkeypatch):
    """`pipeline.reference_models`: a reference that places a lead's last contact off its model, inside the bolt
    where the CT shows no contact (UAB ans028 07_RpMFG: VERA's contact 16 1.9 mm off SP48X, 3.4 mm past the
    lead's last metal; the whole lead 1.27 mm from the model, past the 1 mm the rule allows) still names the
    model from its other contacts. The same contact inside the lead's metal counts, and the lead is left alone."""
    from seegma.localisation import pipeline
    cat = tmp_path / "models.toml"
    cat.write_text('[[model]]\nname = "SP47X"\nnb_contacts = 16\ncontact_distance = [3, 3, 3' + ', 5' * 12 + ']\n\n'
                   '[[model]]\nname = "SP48X"\nnb_contacts = 16\ncontact_distance = [3, 3, 3, 3, 3' + ', 5' * 10 + ']\n\n'
                   '[[model]]\nname = "SP49X"\nnb_contacts = 16\ncontact_distance = [3, 3, 3, 3, 3, 3, 3' + ', 5' * 8 + ']\n')
    catalogue = models.load_catalogue(str(cat))
    sp48x, sp49x = catalogue[1]["offsets"], catalogue[2]["offsets"]
    # an SP48X lead fitted as SP49X, its 5 mm part on the true one: the cluster's slots interpolated, the deep end
    # filled one contact too deep; the CT's metal ends at contact 15
    xs = list(sp49x - 1.0)
    kinds = ["tracked"] + ["interpolated"] * 6 + ["detected"] * 9

    def run(xs, kinds):
        det = pd.DataFrame([dict(shaft=1, slot=k, x=x, y=0.0, z=0.0, kind=kd, interpolated=kd == "interpolated",
                                 n_peaks=1, pitch_mm=5.0, peak_ids="", model="SP49X", model_n=16, model_fill=0.73)
                            for k, (x, kd) in enumerate(zip(xs, kinds), start=1)])
        matches = pd.DataFrame(dict(shaft=[1], ref_shaft=["A"], mean_mm=0.3, cos=1.0, same_direction=True, match_pass=1))
        ref = pd.DataFrame([dict(shaft="A", num=k, x=x, y=0.0, z=0.0) for k, x in enumerate(sp48x, 1)])
        ref.loc[15, "x"] = 62.0                                         # contact 16, 3 mm short of the model's
        assert shafts.reference_model_fit(ref.x.to_numpy(), catalogue, np.arange(0.94, 1.0601, 0.005))[0][0] > 1.0
        cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1=""),
                                                  naming=dict(reference="table", frame="other"),
                                                  shafts=dict(models=str(cat))))
        subj = pipeline.Subject(cfg)
        monkeypatch.setattr(subj, "axis_sampler", lambda: None)
        return subj.reference_models(det, matches, ref, np.eye(4), catalogue, {"A": 16})

    out, info = run(xs, kinds)
    assert info["A"]["model"] == "SP48X" and info["A"]["status"] == "laid out"
    assert info["A"]["reference_contacts_fitted"] == "1-15 of 16" and info["A"]["err_mm"] < 0.1
    a = out.sort_values("slot")
    assert np.abs(a.x.to_numpy() - sp48x).max() <= 1.0 and (a.model == "SP48X").all()
    # the CT showing metal past that contact, it is evidence like the others: no model within 1 mm, nothing done
    out, info = run(xs + [66.0], kinds + ["detected"])
    assert info == {} and (out.model == "SP49X").all()


def test_a_lead_numbered_off_the_model_the_reference_and_the_ct_fit_agree_on_is_laid_out_on_it(tmp_path, monkeypatch):
    """`pipeline.reference_models`: a Behnke-Fried lead (3 mm, then 5.5) whose contacts 1 and 2 the CT shows as one
    blob, with a fainter peak past its contact 8 counted as a contact (UAB ans024 RAH-BF): the fit chose the model
    the reference describes, but the deep end was filled one 5.5 mm step in, onto contact 2, and the lead numbered
    one off. It is laid out on that model from the reference's contact 1, the peak past the lead dropped; a lead of
    the same model numbered as the model puts it is left alone, even with its last peak 1.4 mm off the model (the
    layout would only let go of it, renumbering no contact the CT shows), and the QC names the first."""
    from seegma.localisation import pipeline
    cat = tmp_path / "models.toml"
    cat.write_text('[[model]]\nname = "BF08"\nnb_contacts = 8\ncontact_distance = [3' + ', 5.5' * 6 + ']\n\n'
                   '[[model]]\nname = "E08"\nnb_contacts = 8\ncontact_distance = 5\n')
    catalogue = models.load_catalogue(str(cat))
    bf = catalogue[0]["offsets"]                                       # 0 3 8.5 14 ... 36

    def shaft(sid, xs, y, kinds):
        return [dict(shaft=sid, slot=k, x=x, y=y, z=0.0, kind=kd, interpolated=False, n_peaks=1, pitch_mm=5.5,
                     peak_ids="", model="BF08", model_n=8, model_fill=0.875)
                for k, (x, kd) in enumerate(zip(xs, kinds), start=1)]
    # A: slot 1 filled on contact 2, contacts 3-8 detected, a faint peak 5 mm past contact 8, the bolt 6 mm on
    a_xs = [3.0] + list(bf[2:]) + [41.0, 47.0]
    a_kinds = ["tracked"] + ["detected"] * 7 + ["tracked"]
    c_xs = list(bf[:7]) + [bf[7] + 1.4]
    det = pd.DataFrame(shaft(1, a_xs, 0.0, a_kinds) + shaft(2, list(bf), 30.0, ["detected"] * 8)
                       + shaft(3, c_xs, 60.0, ["detected"] * 8))
    matches = pd.DataFrame(dict(shaft=[1, 2, 3], ref_shaft=["A", "B", "C"], mean_mm=0.3, cos=1.0, same_direction=True,
                                match_pass=1))
    ref = pd.DataFrame([dict(shaft=s, num=k, x=x, y=y, z=0.0) for s, y in (("A", 0.0), ("B", 30.0), ("C", 60.0))
                        for k, x in enumerate(bf, 1)])
    cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1=""),
                                              naming=dict(reference="table", frame="other"),
                                              shafts=dict(models=str(cat))))
    subj = pipeline.Subject(cfg)
    monkeypatch.setattr(subj, "axis_sampler", lambda: None)
    out, info = subj.reference_models(det, matches, ref, np.eye(4), catalogue, {"A": 8, "B": 8, "C": 8})
    assert set(info) == {"A"} and info["A"]["status"] == "laid out"
    assert info["A"]["model"] == info["A"]["fitted"] == "BF08"
    a = out[out.shaft == 1].sort_values("slot")
    assert len(a) == 8 and np.abs(a.x.to_numpy() - bf).max() <= 0.01
    assert a.kind.tolist()[:3] == ["interpolated", "tracked", "detected"]
    for sid in (2, 3):
        assert out[out.shaft == sid].reset_index(drop=True).equals(det[det.shaft == sid].reset_index(drop=True))
    got = qc.naming_warnings({"reference_models": info})
    assert len(got) == 1 and "A (BF08)" in got[0] and "laid out again" in got[0]


def test_a_model_is_laid_out_from_the_references_contact_1_when_the_ct_shows_no_peak_there():
    """`shafts.lay_out_model(starts=...)`: the group of a clustered lead seen in part, its contacts 1 and 2 not
    peaks (UAB ans028 06_LOpMegI, its contact 1 3.4 mm deeper than its deepest peak): anchored on the
    deepest peak, the model is laid out two contacts off; tried from the reference's contact 1 too, it
    explains more peaks from there."""
    sp48x = models.build_offsets(16, [3, 3, 3, 3, 3] + [5] * 10)
    model = {"name": "SP48X", "offsets": sp48x, "n": 16}
    seen = [3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15]                   # the contacts the CT shows as peaks
    g = pd.DataFrame([dict(shaft=1, slot=k, x=sp48x[c - 1] + 10.0, y=0.0, z=0.0, kind="detected", interpolated=False,
                           n_peaks=1, pitch_mm=5.0, peak_ids="", model="SP49X", model_n=16, model_fill=0.7)
                      for k, c in enumerate(seen, start=1)])
    t_ref1 = 10.0 - g.x.mean()                                         # along the axis through the peaks
    off, _, _ = shafts.lay_out_model(g, model, t_ref1=t_ref1)
    assert off.x.iloc[0] == 16.0                                       # contact 3 taken for contact 1
    laid, _, _ = shafts.lay_out_model(g, model, t_ref1=t_ref1, starts=[t_ref1 + 0.3])
    assert np.allclose(laid.x.to_numpy(), sp48x + 10.0, atol=0.35)
    assert laid.kind.tolist()[:3] == ["interpolated", "interpolated", "detected"]


def test_a_model_laid_out_at_a_scale_the_ct_does_not_follow_keeps_the_beads_it_falls_near():
    """`shafts.lay_out_model`: a Behnke-Fried lead (3 mm, then 5.5) whose beads run at the data sheet's spacing, its
    contacts 1 and 2 seen 2.2 mm apart (two contacts in one blob), laid out at a reference's scale of 1.03 (UAB ans024
    RAI-ANT): hung from contact 1, contacts 7 and 8 fell 1.3 and 1.5 mm off their beads and were interpolated; moved and
    scaled to the beads it falls on, every contact keeps its bead."""
    bf = models.build_offsets(8, [3] + [5.5] * 6)
    beads = [0.0, 2.2] + list(bf[2:] - 0.3)
    g = pd.DataFrame([dict(shaft=1, slot=k, x=x, y=0.0, z=0.0, kind="detected", interpolated=False, n_peaks=1,
                           pitch_mm=5.5, peak_ids="", model="BF12", model_n=12, model_fill=0.7)
                      for k, x in enumerate(beads, start=1)])
    model = {"name": "BF08", "offsets": bf * 1.03, "n": 8}
    t_ref1 = 0.0 - g.x.mean()                                        # the reference's contact 1 on the deepest bead
    laid, dropped, _ = shafts.lay_out_model(g, model, t_ref1=t_ref1, starts=[t_ref1])
    assert (laid.kind == "detected").all() and dropped == 0
    assert np.allclose(laid.x.to_numpy(), beads)


def test_each_step_records_the_seegma_that_made_it(tmp_path, monkeypatch):
    """steps.json: a step that runs records the seegma that ran it; a step whose output is there with no
    record (made before steps.json) is reported as such, and two versions among the steps are warned of."""
    import json
    from seegma.localisation import pipeline
    from seegma.version import code_version
    cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1="")))
    subj = pipeline.Subject(cfg)
    os.makedirs(subj.path(), exist_ok=True)
    monkeypatch.setattr(subj, "step_inputs", lambda: open(subj.path("inputs.json"), "w").write("{}"))
    subj.run(["inputs"])
    steps = json.load(open(subj.path("steps.json")))
    assert list(steps) == ["inputs"] and steps["inputs"]["seegma"] == code_version()
    open(subj.path("peaks.tsv"), "w").write("x\ty\tz\n")                # detect, made before steps.json
    versions = subj.step_versions()
    assert versions["inputs"]["seegma"] == code_version() and versions["detect"] is None
    assert any("no record of the seegma that made detect" in w for w in qc.step_version_warnings(versions))
    subj.run(["inputs"])                                                   # done: skipped, its entry kept
    assert json.load(open(subj.path("steps.json")))["inputs"] == steps["inputs"]
    versions["detect"] = dict(seegma="seegma 0.2.0 @ 0000000", finished="2026-10-01 10:00:00")
    assert qc.step_version_warnings(versions)[0].startswith("the steps were made by different seegma versions")


def test_implantation_model_names_match_with_or_without_the_maker():
    cat = [{"name": "D08-15AM", "offsets": models.build_offsets(15, 3.5), "n": 15},
           {"name": "MM08-06B51D12", "offsets": models.build_offsets(6, [4, 4, 32, 4, 4]), "n": 6}]
    by_lead, missing = tubes.lead_models({"B": "Dixi-MM08-06B51D12", "F'": "Dixi_D08-15AM", "X": "D08-15AM",
                                          "Q": "Dixi-D08-10AM"}, cat, ["B", "Fp", "X", "Q"])
    assert {k: m["name"] for k, m in by_lead.items()} == {"B": "MM08-06B51D12", "Fp": "D08-15AM", "X": "D08-15AM"}
    assert missing == ["Dixi-D08-10AM"]
    assert tubes.catalogue_model("MM08-15AM", cat) is None       # not `...-D08-15AM`: another model


def test_qc_names_a_lead_in_two_spacings_numbered_across_contacts_the_ct_does_not_show():
    """`qc.two_spacings`: Ad-Tech thalamic leads whose 3 mm group the CT does not resolve (UAB ans028 04_RAI,
    06_LOpMegI, 07_RpMFG) were numbered 1 or 2 off the reference with no warning when the model filled well."""
    def lead_rows(name, xs, kinds, model=""):
        return pd.DataFrame(dict(shaft_name=name, number=range(1, len(xs) + 1), x=xs, y=0.0, z=0.0, kind=kinds,
                                 model=model, model_fill=1.0, pitch_mm=5.0, detected_shaft=1))
    group = [0, 3, 6, 9] + [14 + 5 * k for k in range(12)]           # RD16R-SP47X: 3 mm, then 5 mm
    phantom = [0, 3, 6, 9, 11.5] + [14 + 5 * k for k in range(11)]   # an even lattice's guess inserted at 11.5
    kinds = ["detected"] * 4 + ["interpolated"] + ["detected"] * 11
    even = [5.0 * k for k in range(12)]
    c = pd.concat([lead_rows("A", phantom, kinds, "RD16R-SP48X-000"),
                   lead_rows("B", group, ["detected"] * 16, "RD16R-SP47X-000"),           # every contact seen
                   lead_rows("C", even, ["detected"] * 5 + ["interpolated"] + ["detected"] * 6),   # a missed contact
                   lead_rows("D", even, ["tracked"] + ["detected"] * 11, "RD12R-GROUP"),  # cluster unresolved
                   lead_rows("E", phantom, ["manual"] * 16)], ignore_index=True)
    got = qc.two_spacings(c, uneven_models=["RD16R-SP48X-000", "RD16R-SP47X-000", "RD12R-GROUP"])
    assert set(got) == {"A", "D"}
    assert got["A"].startswith("about 3.0 mm, then 5.0 mm") and got["D"].startswith("model RD12R-GROUP")
    assert set(qc.two_spacings(c)) == {"A"}                       # without the catalogue, the beads alone
    w = [x for x in qc.lead_checks(c, uneven_models=["RD12R-GROUP"]) if x.startswith("contacts in two spacings")]
    assert len(w) == 1 and "A (" in w[0] and "D (" in w[0]


def test_qc_names_a_clustered_lead_whose_contacts_contradict_its_model_and_a_lead_seen_one_in_two():
    """`qc.two_spacings` with the catalogue's offsets: every contact seen, but two of them at the distance of
    the model's contacts one or more numbers on (ans019 RpostCG, ans026 LPI); a distance no shift explains is
    not reported (Behnke-Fried contacts 1-2 seen 2 mm apart, 3 in the catalogue). `qc.half_spacing`: a lead
    seen one contact in two, the others interpolated (ans030 RPIN, fitted at half its spacing)."""
    sp47x = models.build_offsets(16, [3, 3, 3] + [5] * 12)
    bf = models.build_offsets(10, [3] + [5.5] * 8)

    def lead_rows(name, xs, model, kinds=None):
        return pd.DataFrame(dict(shaft_name=name, number=range(1, len(xs) + 1), x=xs, y=0.0, z=0.0, model=model,
                                 kind=kinds or ["detected"] * len(xs), model_fill=1.0, pitch_mm=5.0, detected_shaft=1))
    shifted = list(np.r_[0.0, 2.0, 7.6 + 5.0 * np.arange(14)])     # RpostCG: 2.0, then 5.6, 5, 5, ...
    narrow = list(np.r_[0.0, 2.0, 7.5 + 5.5 * np.arange(8)])        # BF: 2.0 where 3, then 5.5, ...
    right = list(sp47x)
    c = pd.concat([lead_rows("R", shifted, "SP47X"), lead_rows("B", narrow, "BF10"), lead_rows("S", right, "SP47X")],
                  ignore_index=True)
    got = qc.two_spacings(c, {"SP47X": sp47x, "BF10": bf})
    assert set(got) == {"R"} and "contacts 2-3 seen 5.6 mm apart where it puts 3.0 mm" in got["R"]
    half = lead_rows("P", [3.3 * k for k in range(30)], "", ["detected", "interpolated"] * 14 + ["detected"] * 2)
    missed = lead_rows("Q", [3.5 * k for k in range(15)], "", ["detected"] * 7 + ["interpolated"] + ["detected"] * 7)
    assert set(qc.half_spacing(pd.concat([half, missed], ignore_index=True))) == {"P"}
    w = [x for x in qc.lead_checks(pd.concat([half, missed], ignore_index=True))
         if x.startswith("every other contact")]
    assert len(w) == 1 and "P (14 of 30 contacts interpolated between contacts seen 6.6 mm apart)" in w[0]


def test_qc_warns_of_reference_contacts_on_metal_we_did_not_cover():
    """Contacts 4-6 of a six-contact lead placed on the lead's body: the reference has them 32 mm on, on
    metal. A reference contact outside the head (no metal) raises nothing; a reference lead with metal
    under it and no shaft is detection's miss."""
    ref = pd.DataFrame([dict(shaft="B", num=k, x=x, y=0.0, z=0.0) for k, x in enumerate([0, 4, 8, 40, 44, 48], 1)]
                       + [dict(shaft="A", num=k, x=3.5 * k, y=30.0, z=0.0) for k in range(1, 11)]
                       + [dict(shaft="N", num=k, x=3.5 * k, y=60.0, z=0.0) for k in range(1, 9)])
    rows = [dict(detected_shaft=1, shaft_name="B", x=4.0 * k, y=0.0, z=0.0, kind="detected", pitch_mm=4.0)
            for k in range(6)]
    rows += [dict(detected_shaft=2, shaft_name="A", x=3.5 * k, y=30.0, z=0.0, kind="detected" if k < 7 else
                  "extrapolated", pitch_mm=3.5) for k in range(1, 11)]
    contacts = pd.DataFrame(rows)
    metal_pts = ref[ref.shaft == "B"][["x", "y", "z"]].to_numpy().tolist() + \
        [[3.5 * k, 30.0, 0.0] for k in range(1, 7)] + [[3.5 * k, 60.0, 0.0] for k in range(1, 9)]

    def metal(pts):                         # bright within 1 mm of a metal point: B whole, A 1-6, N whole
        pts = np.asarray(pts, float)
        d = np.linalg.norm(pts[:, None, :] - np.asarray(metal_pts)[None, :, :], axis=2).min(1)
        return np.where(d <= 1.0, 3000.0, 100.0)

    w = qc.lead_checks(contacts, ref, metal=metal, threshold=2000.0)
    assert any(s.startswith("B: 3 of its 6 reference contacts (4, 5, 6) lie on metal") for s in w)
    assert not any(s.startswith("A:") for s in w)                 # A 7-10: no metal (bone, air)
    assert any(s.startswith("N: a reference lead no shaft matched, with metal under 8") for s in w)
    assert qc.lead_checks(contacts, ref) == qc.lead_checks(contacts, ref, metal=None)   # without the CT: as before


def test_model_fit_refuses_a_double_spacing_model():
    """The other harmonic (UAB ans911 PUL): 7 mm fills every one of its contacts with one peak of a
    3.5 mm lead in two, and only the peaks it leaves between them tell them apart. A stray peak of
    another lead between two contacts does not change the choice."""
    catalogue = [{"name": "3.5mm", "offsets": models.build_offsets(16, 3.5), "n": 16},
                 {"name": "7mm", "offsets": models.build_offsets(10, 7), "n": 10}]
    peaks = np.arange(16) * 3.5
    (matched, fill), _, chosen = shafts.fit_model(peaks, catalogue, 0.7)
    assert chosen["name"] == "3.5mm" and matched == 16 and fill == 1.0
    assert shafts.fit_model(np.r_[peaks, 12.0], catalogue, 0.7)[2]["name"] == "3.5mm"
    # without the lead's own model, 7 mm no longer claims it with 8 contacts: seed_shafts keeps a line
    # only with min_contacts (4), so the lead is not split into two 7 mm halves
    fit = shafts.fit_model(peaks, catalogue[1:], 0.7)
    assert fit is None or fit[0][0] < 4


def test_the_plan_count_breaks_a_tie_between_models():
    """Ten 5 mm contacts fit a 10- and a 12-contact lead equally (the last two would be in the bolt):
    the shortest wins, unless the plan says 12."""
    catalogue = [{"name": f"{n}x5", "offsets": models.build_offsets(n, 5), "n": n} for n in (10, 12)]
    assert shafts.fit_model(np.arange(10) * 5.0, catalogue, 0.7)[2]["n"] == 10
    assert shafts.fit_model(np.arange(10) * 5.0, catalogue, 0.7, n_hint=12)[2]["n"] == 12


# --------------------------------------------------------------------------- folder layouts

def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


def test_flat_brainvisa_folder_is_recognised(tmp_path):
    """Grenoble's eight files copied side by side: the T1's name says nothing, so it is the image the
    CT's .minf does not name."""
    d = str(tmp_path / "sub-03")
    for name in ("Gre_2026_QZAn-CTpost_2000-01-01.nii", "Gre_2026_QZAn-CTpost_2000-01-01.nii.minf",
                 "Gre_2026_QZAn.nii", "CT-Gre_2026_XXXx_CTpost_2000-01-01_TO_Scanner_Based.trm",
                 "CT-Gre_2026_XXXx_CTpost_2000-01-01_TO_Scanner_Based.trm.minf",
                 "CT-Gre_2026_XXXx_CTpost_2000-01-01_TO_t1mri_T1pre_2000-1-02.trm",
                 "CT-Gre_2026_XXXx_CTpost_2000-01-01_TO_t1mri_T1pre_2000-1-02.trm.minf"):
        _touch(os.path.join(d, name))
    found = folders.find_brainvisa_flat(d)
    assert found["coregistration"] == "brainvisa"
    assert os.path.basename(found["ct"]) == "Gre_2026_QZAn-CTpost_2000-01-01.nii"
    assert os.path.basename(found["t1"]) == "Gre_2026_QZAn.nii"
    assert len(found["brainvisa_files"]) == 5
    # the same folder without the sidecars is not a BrainVISA project at all
    assert folders.find_brainvisa_flat(str(tmp_path)) is None


def test_deformation_fields_are_not_taken_for_the_t1(tmp_path):
    """A vector field is left out on its content, whatever its name (Grenoble's T1pre folder holds
    y_<T1>_inverse.nii, which no name rule caught); images of their own are kept."""
    image = lambda name, shape: nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)),  # noqa: E731
                                         str(tmp_path / name))
    image("T1.nii", (4, 4, 4))
    image("y_T1_inverse.nii", (4, 4, 4, 1, 3))          # SPM's deformation field
    image("field.nii", (4, 4, 4, 3))                    # a displacement field named after nothing
    image("wT1.nii", (4, 4, 4))                         # SPM's normalised T1: left out on its name
    image("postop_ct_cropped.nii", (4, 4, 4))
    image("ct.nii", (4, 4, 4))
    names = sorted(os.listdir(tmp_path))
    assert folders._spm_originals(str(tmp_path), names) == ["T1.nii", "ct.nii", "postop_ct_cropped.nii"]

# --------------------------------------------------------------------------- deep fill and tubes

VOX = np.diag([0.5, 0.5, 0.5, 1.0])                    # 0.5 mm voxels, scanner mm = 0.5 * index


def _paint(ct, x0, x1, y, z, half=1, value=3000.0):
    """A bar of metal along x from x0 to x1 mm, (2*half) voxels wide, at (y, z) mm."""
    i0, i1 = int(round(x0 / 0.5)), int(round(x1 / 0.5))
    j, k = int(round(y / 0.5)), int(round(z / 0.5))
    ct[i0:i1, j - half:j + half, k - half:k + half] = value


def _depth_along_x(x_out=60.0):
    return lambda xyz: x_out - np.atleast_2d(xyz)[:, 0]    # deeper as x falls; outside the brain past x_out


def _det(xyz, first_slot_kind="detected"):
    return pd.DataFrame([dict(shaft=1, slot=k, x=p[0], y=p[1], z=p[2], kind="detected", interpolated=False,
                              n_peaks=1, pitch_mm=3.5, peak_ids=str(k), model="", model_n=0)
                         for k, p in enumerate(xyz, start=1)], columns=shafts.COLUMNS)


def test_fill_deep_finds_missed_deep_contacts_and_not_a_neighbour():
    ct = np.zeros((200, 80, 80), np.float32)
    truth = lead([10, 20, 20], [1, 0, 0], 12)
    for p in truth:
        _paint(ct, p[0] - 1, p[0] + 1, p[1], p[2])
    _paint(ct, truth[1, 0] - 1, truth[1, 0] + 1, 20, 21.5, half=2)   # a crossing lead fattens contact 2
    inv = np.linalg.inv(VOX)
    area = shafts.ct_area_sampler(ct, inv, 1500)
    off = shafts.ct_offaxis_sampler(ct, inv, 1500)
    depth = _depth_along_x()
    det = _det(truth[3:9])                               # contacts 1-3 missed, 10-12 in the bolt
    out = shafts.fill_deep(det, {1: 12}, area, offaxis=off, depth=depth)
    assert len(out) == 9 and (out.kind == "tracked").sum() == 3
    got = out.sort_values("slot")[["x", "y", "z"]].to_numpy()
    assert np.linalg.norm(got - truth[:9], axis=1).max() < 0.8
    full = shafts.extend_to_count(out, {1: 12})
    assert np.linalg.norm(full.sort_values("slot")[["x", "y", "z"]].to_numpy() - truth, axis=1).max() < 0.8

    # a complete lead short of its count only because of the bolt, with a neighbour's contact
    # one pitch past its tip and 2 mm to the side: nothing may be added at the deep end
    ct2 = np.zeros_like(ct)
    for p in truth:
        _paint(ct2, p[0] - 1, p[0] + 1, p[1], p[2])
    _paint(ct2, truth[0, 0] - 4.5, truth[0, 0] - 2.5, 20, 22)
    area2, off2 = shafts.ct_area_sampler(ct2, inv, 1500), shafts.ct_offaxis_sampler(ct2, inv, 1500)
    out2 = shafts.fill_deep(_det(truth[:9]), {1: 12}, area2, offaxis=off2, depth=depth)
    assert len(out2) == 9 and (out2.kind == "detected").all()
    # a tracked slot in the bone past the last contact does not use up the budget: the three missing
    # deep contacts are still found, and the count then cuts the spurious outer slot
    spur = _det(np.vstack([truth[3:9], truth[9] + [3.5, 0, 0]]))
    spur.loc[spur.slot == 7, "kind"] = "tracked"
    out3 = shafts.extend_to_count(shafts.fill_deep(spur, {1: 9}, area, offaxis=off, depth=depth), {1: 9})
    assert np.linalg.norm(out3.sort_values("slot")[["x", "y", "z"]].to_numpy() - truth[:9], axis=1).max() < 0.8
    # a lead already at its count is left alone
    assert len(shafts.fill_deep(_det(truth[3:9]), {1: 6}, area, offaxis=off, depth=depth)) == 6


def test_a_faint_blob_past_the_tip_is_not_contact_1_and_is_not_filled_back():
    """`shafts.drop_faint_tips`: a peak of bone one pitch past a lead's tip, above the metal threshold but far
    below the lead's contacts (UAB ans023 ABT: 1540 against 3071, threshold 1251), is not contact 1, nor is
    the interpolated slot it leaves (ans026 LTP-MEG); a tip a little dimmer than the rest stays, and
    `fill_deep` does not put the blob back."""
    truth = lead([10, 20, 20], [1, 0, 0], 8)
    blob = truth[0] - [3.5, 0, 0]

    def ct_with(tip_value, blob_value):
        ct = np.zeros((200, 80, 80), np.float32)
        for k, p in enumerate(truth):
            _paint(ct, p[0] - 1, p[0] + 1, p[1], p[2], value=tip_value if k == 0 else 3071.0)
        _paint(ct, blob[0] - 1, blob[0] + 1, 20, 20, half=2, value=blob_value)      # bone: wider than a lead
        return ct

    inv = np.linalg.inv(VOX)
    ct = ct_with(3071.0, 1540.0)
    value = shafts.ct_peak_sampler(ct, inv)
    det = _det(np.vstack([blob, truth]))
    out, dropped = shafts.drop_faint_tips(det, value, 1251.0)
    assert dropped == {1: 1} and np.allclose(out.sort_values("slot")[["x", "y", "z"]].to_numpy(), truth)
    # with the interpolated slot between the blob and the tip, at twice the pitch
    far = _det(np.vstack([blob - [3.5, 0, 0], blob, truth]))
    far.loc[far.slot == 2, "kind"] = "interpolated"
    ct_far = ct_with(3071.0, 0.0)
    _paint(ct_far, blob[0] - 4.5, blob[0] - 2.5, 20, 20, half=2, value=1540.0)
    out, dropped = shafts.drop_faint_tips(far, shafts.ct_peak_sampler(ct_far, inv), 1251.0)
    assert dropped == {1: 2} and out.slot.tolist() == list(range(1, 9)) and (out.kind == "detected").all()
    # a tip somewhat dimmer than the rest (partial volume), or a blob as bright as the lead: kept
    for tip_value, blob_value in ((2400.0, 0.0), (3071.0, 3071.0)):
        seen = _det(truth) if not blob_value else det
        _, dropped = shafts.drop_faint_tips(seen, shafts.ct_peak_sampler(ct_with(tip_value, blob_value), inv), 1251.0)
        assert dropped == {}, (tip_value, blob_value)
    # fill_deep, told the lead has 9 contacts: the blob is in reach, on the axis, with metal over the threshold
    area, off = shafts.ct_area_sampler(ct, inv, 1251.0), shafts.ct_offaxis_sampler(ct, inv, 1251.0)
    assert len(shafts.fill_deep(_det(truth), {1: 9}, area, offaxis=off, depth=_depth_along_x())) == 9
    kept = shafts.fill_deep(_det(truth), {1: 9}, area, offaxis=off, depth=_depth_along_x(), value=value,
                            threshold=1251.0)
    assert len(kept) == 8
    # a missed deep contact as bright as the others is still filled
    bright = shafts.ct_peak_sampler(ct_with(3071.0, 3071.0), inv)
    area_b = shafts.ct_area_sampler(ct_with(3071.0, 3071.0), inv, 1251.0)
    off_b = shafts.ct_offaxis_sampler(ct_with(3071.0, 3071.0), inv, 1251.0)
    assert len(shafts.fill_deep(_det(truth), {1: 9}, area_b, offaxis=off_b, depth=_depth_along_x(), value=bright,
                                threshold=1251.0)) == 9


def test_fill_deep_does_not_take_the_tip_of_a_lead_aimed_at_it():
    """`fill_deep` with `naming.belongs_elsewhere`: two leads aimed at each other, the metal one pitch past one
    lead's tip is the other's contact 1 (UAB ans024 RMC took LMC1, 1.1 mm away); the reference, which places
    no contact of the lead there and one of the other, refuses it. A contact the reference does give the
    lead is still filled, crossing or not."""
    a = lead([50, 20, 20], [1, 0, 0], 6)                     # A's tip at x = 50, its body going +x
    b = lead([46.5, 20, 20], [-1, 0, 0], 6)                  # B's tip one pitch short of A's, its body going -x
    ct = np.zeros((200, 80, 80), np.float32)
    for p in np.vstack([a, b]):
        _paint(ct, p[0] - 1, p[0] + 1, p[1], p[2])
    inv = np.linalg.inv(VOX)
    area, off = shafts.ct_area_sampler(ct, inv, 1500), shafts.ct_offaxis_sampler(ct, inv, 1500)
    depth = _depth_along_x(x_out=90.0)
    det = pd.concat([_det(a), _det(b).assign(shaft=2)], ignore_index=True)
    matches = pd.DataFrame(dict(shaft=[1, 2], ref_shaft=["A", "B"]))
    ref = pd.DataFrame([dict(shaft="A", num=k, x=p[0], y=p[1], z=p[2]) for k, p in enumerate(a, 1)]
                       + [dict(shaft="B", num=k, x=p[0], y=p[1], z=p[2])
                          for k, p in enumerate(lead([46.5, 20, 20], [-1, 0, 0], 7), 1)])   # B's 7th in the bolt
    taken = shafts.fill_deep(det, {2: 7}, area, offaxis=off, depth=depth)
    assert len(taken[taken.shaft == 2]) == 7                 # without the reference: A's tip becomes B's contact 1
    kept = shafts.fill_deep(det, {2: 7}, area, offaxis=off, depth=depth,
                            elsewhere=naming.belongs_elsewhere(ref, np.eye(4), matches))
    assert len(kept[kept.shaft == 2]) == 6 and kept[kept.shaft == 1].equals(det[det.shaft == 1])
    # B missing its real contact 1 at x = 50 (the reference says so): filled
    ref_b = pd.concat([ref[ref.shaft == "A"].assign(y=26.0),
                       pd.DataFrame([dict(shaft="B", num=k, x=p[0], y=p[1], z=p[2])
                                     for k, p in enumerate(lead([50, 20, 20], [-1, 0, 0], 7), 1)])])
    filled = shafts.fill_deep(det, {2: 7}, area, offaxis=off, depth=depth,
                              elsewhere=naming.belongs_elsewhere(ref_b, np.eye(4), matches))
    assert len(filled[filled.shaft == 2]) == 7


def test_deep_contacts_filled_on_a_named_lead_are_not_kept_as_a_second_shaft():
    # the three deepest contacts of a lead, missed by its shaft, grouped into a short shaft of their
    # own; fill_deep then finds them on the named lead's axis: the short shaft is the same contacts
    ct = np.zeros((200, 80, 80), np.float32)
    truth = lead([10, 20, 20], [1, 0, 0], 12)
    for p in truth:
        _paint(ct, p[0] - 1, p[0] + 1, p[1], p[2])
    inv = np.linalg.inv(VOX)
    area, off = shafts.ct_area_sampler(ct, inv, 1500), shafts.ct_offaxis_sampler(ct, inv, 1500)
    named = _det(truth[3:9])
    piece = _det(truth[:3] + [0.0, 0.2, 0.1]).assign(shaft=2)
    other = _det(truth[:3] + [0.0, 15.0, 0.0]).assign(shaft=3)     # a lead of its own, 15 mm away
    det = pd.concat([named, piece, other], ignore_index=True)
    filled = shafts.fill_deep(det, {1: 12}, area, offaxis=off, depth=_depth_along_x())
    assert (filled[filled.shaft == 1].kind == "tracked").sum() == 3
    out, dropped = shafts.drop_duplicate_shafts(filled, {1})
    assert dropped == [2] and sorted(out.shaft.unique()) == [1, 3]


def _ref(**leads):
    rows = [dict(shaft=name, num=k, x=p[0], y=p[1], z=p[2]) for name, xyz in leads.items()
            for k, p in enumerate(xyz, start=1)]
    return pd.DataFrame(rows)


_NO_MATCH = pd.DataFrame(columns=["shaft", "ref_shaft", "mean_mm", "cos", "same_direction", "match_pass"])


def test_a_lead_detached_past_missed_contacts_is_joined_to_its_named_part():
    # 14 contacts: 7 detected, 2 missed, 5 detected as a shaft of their own; each part was then tracked
    # over the other, so the named part's outer slots are tracked positions beside the piece's peaks
    truth = lead([10, 20, 20], [1, 0, 0], 14)
    named = _det(np.vstack([truth[:7], truth[7:13] + [0, 0.6, 0]]))
    named.loc[named.slot > 7, "kind"] = "tracked"
    piece = _det(np.vstack([truth[9:14], truth[3:9] + [0, -0.6, 0]])[::-1]).assign(shaft=2)
    piece.loc[piece.slot <= 6, "kind"] = "tracked"
    matches = pd.DataFrame([dict(shaft=1, ref_shaft="L", mean_mm=0.3, cos=1.0, same_direction=True, match_pass=1)])
    det, m, info = naming.complete_from_reference(pd.concat([named, piece], ignore_index=True), _ref(L=truth),
                                                  np.eye(4), matches, depth=_depth_along_x(80.0))
    assert info["joined"] == {"L": {"pieces": [2], "contacts_added": 1}} and info["split"] == {}
    g = det[det.shaft == 1].sort_values("slot")
    assert len(g) == 14 and set(det.shaft) == {1}
    assert np.linalg.norm(g[["x", "y", "z"]].to_numpy() - truth, axis=1).max() < 0.7
    assert (g.kind.to_numpy()[9:] == "detected").all()          # the piece's peaks, not the tracked slots


def test_a_lead_seen_in_two_pieces_is_joined_and_numbered_from_its_deep_end():
    # 16 contacts in two pieces 29 mm apart; the outer piece was named, the deep one (contact 1 missed) not
    deep = lead([10, 20, 20], [1, 0, 0], 8)
    outer = lead(deep[-1] + [29.0, 0, 0], [1, 0, 0], 8)
    truth = np.vstack([deep, outer])
    named = _det(outer)
    piece = _det(deep[1:][::-1]).assign(shaft=2)
    matches = pd.DataFrame([dict(shaft=1, ref_shaft="L", mean_mm=0.3, cos=1.0, same_direction=True, match_pass=1)])
    det, _, info = naming.complete_from_reference(pd.concat([named, piece], ignore_index=True), _ref(L=truth),
                                                  np.eye(4), matches, depth=_depth_along_x(200.0))
    g = det[det.shaft == 1].sort_values("slot")
    assert info["joined"]["L"]["pieces"] == [2] and len(g) == 15
    assert np.linalg.norm(g[["x", "y", "z"]].to_numpy() - truth[1:], axis=1).max() < 0.01   # contacts 2-16


def test_a_joined_lead_keeps_the_named_leads_electrode_model():
    # the named part fitted as a 16-contact model, the piece as a 10-contact one: the lead's count, when no
    # reference gives one, comes from the model of the joined shaft, which must be the named lead's
    truth = lead([10, 20, 20], [1, 0, 0], 16, pitch=5.0)
    named = _det(truth[11:15]).assign(model="SIXTEEN", model_n=16, pitch_mm=5.0)
    piece = _det(truth[1:11]).assign(shaft=2, model="TEN", model_n=10, pitch_mm=5.0)
    matches = pd.DataFrame([dict(shaft=1, ref_shaft="L", mean_mm=0.3, cos=1.0, same_direction=True, match_pass=1)])
    det, _, _ = naming.complete_from_reference(pd.concat([named, piece], ignore_index=True), _ref(L=truth),
                                               np.eye(4), matches, depth=_depth_along_x(200.0))
    g = det[det.shaft == 1]
    assert len(g) == 14 and set(g.model) == {"SIXTEEN"} and set(g.model_n) == {16}


def test_two_leads_grown_as_one_shaft_are_split_and_a_named_lead_keeps_its_contacts():
    left = lead([-2.5, 0, 0], [-1, 0, 0], 8, pitch=5.0)
    right = lead([2.5, 0, 0], [1, 0, 0], 8, pitch=5.0)
    # the lattice fitted through both leads guessed a slot between the tips: no contact of either
    fused = _det(np.vstack([left[::-1], [[0.0, 0, 0]], right])).assign(pitch_mm=5.0)
    fused.loc[fused.slot == 9, "kind"] = "interpolated"
    macro = lead([0, 30, 0], [0, 1, 0], 10)
    b = _det(macro).assign(shaft=2)
    matches = pd.DataFrame([dict(shaft=2, ref_shaft="B", mean_mm=0.2, cos=1.0, same_direction=True, match_pass=1)])
    ref = _ref(L=left, R=right, B=macro, Bm=macro[2:8] + [0.3, 0, 0])   # a microwire bundle on the macro lead
    det, m, info = naming.complete_from_reference(pd.concat([fused, b], ignore_index=True), ref, np.eye(4),
                                                  matches, depth=lambda X: 60 - np.abs(np.atleast_2d(X)[:, 0]))
    assert sorted(info["split"]) == ["L", "R"] and info["joined"] == {}
    assert sorted(m.ref_shaft) == ["B", "L", "R"] and set(m.match_pass[m.ref_shaft.isin(["L", "R"])]) == {4}
    for name, truth in (("L", left), ("R", right)):
        g = det[det.shaft == m.shaft[m.ref_shaft == name].iloc[0]].sort_values("slot")
        assert np.linalg.norm(g[["x", "y", "z"]].to_numpy() - truth, axis=1).max() < 0.01   # slot 1 at the midline
    assert len(det[det.shaft == 2]) == 10                       # Bm's contacts stay on B, unnamed as before
    assert set(det.shaft) == set(m.shaft)                        # nothing left of the fused shaft


def test_a_collinear_shaft_the_reference_does_not_place_on_the_lead_is_not_joined():
    truth = lead([10, 20, 20], [1, 0, 0], 8)
    beyond = _det(lead(truth[-1] + [12.0, 0, 0], [1, 0, 0], 6)).assign(shaft=2)   # another lead on the same line
    matches = pd.DataFrame([dict(shaft=1, ref_shaft="L", mean_mm=0.3, cos=1.0, same_direction=True, match_pass=1)])
    det0 = pd.concat([_det(truth[:5]), beyond], ignore_index=True)
    det, m, info = naming.complete_from_reference(det0, _ref(L=truth), np.eye(4), matches, depth=_depth_along_x(200.0))
    assert info == {"split": {}, "joined": {}} and len(det) == len(det0) and len(m) == 1
    # and with no matches at all, a reference lead found on no shaft splits nothing
    _, m2, info2 = naming.complete_from_reference(_det(truth[:2]), _ref(L=truth), np.eye(4), _NO_MATCH)
    assert info2["split"] == {} and m2.empty


def _tube_ct(tip=10.0, n=18, pitch=2.0, contact=1.0, body_to=90.0):
    ct = np.zeros((200, 80, 80), np.float32)
    active_end = tip + (n - 1) * pitch + contact
    _paint(ct, tip, active_end, 20, 20)                 # contacts too close to separate: one tube
    _paint(ct, active_end, body_to, 20, 20, half=1, value=1700.0)   # the lead body, fainter
    return ct, tip


def test_tube_lead_is_placed_from_its_tip():
    ct, tip = _tube_ct()
    sampler = tubes.MetalSampler(ct, VOX, 1500)
    depth = _depth_along_x()
    model = {"name": "18x2", "offsets": models.build_offsets(18, 2.0), "n": 18, "contact_length": 1.0}
    rng = np.random.default_rng(0)
    seed = lead([14, 20, 20], [1, 0.05, 0], 3, pitch=6.0) + rng.normal(0, .3, (3, 3))   # three stray peaks
    pts, diag = tubes.localise_tube(sampler, depth, *shafts._line_fit(seed), model, 18, 0.5)
    truth = lead([tip + 0.5, 20, 20], [1, 0, 0], 18, pitch=2.0)
    assert np.linalg.norm(pts - truth, axis=1).max() < 0.5
    assert np.allclose(diag["direction"], [1, 0, 0], atol=0.05)
    # the same lead with no seed: found as a metal component and assigned by the reference
    comps = tubes.tube_components(sampler, depth, np.empty((0, 3)))
    ref = pd.DataFrame(dict(shaft="Y", num=np.arange(1, 19), x=truth[:, 0] + 0.8, y=truth[:, 1] + 1.0,
                            z=truth[:, 2]))
    seeds = tubes.assign_components(comps, ref, ["Y"])
    pts2, _ = tubes.localise_tube(sampler, depth, *seeds["Y"], model, 18, 0.5)
    assert np.linalg.norm(pts2 - truth, axis=1).max() < 0.5


def test_a_tube_is_numbered_from_the_references_contact_1_when_depth_says_otherwise():
    """`tubes.orient_and_tip` with `toward`: a reference that places every contact orients the tube, and
    says when depth disagreed (GRE_2023_VILj X, 44 mm of metal, numbered from its outer end by depth)."""
    ct, tip = _tube_ct()
    sampler = tubes.MetalSampler(ct, VOX, 1500)
    upside_down = lambda xyz: np.atleast_2d(xyz)[:, 0] - 5.0          # noqa: E731 - "deeper" toward the bolt
    model = {"name": "18x2", "offsets": models.build_offsets(18, 2.0), "n": 18, "contact_length": 1.0}
    truth = lead([tip + 0.5, 20, 20], [1, 0, 0], 18, pitch=2.0)
    seed = shafts._line_fit(truth[6:9] + [0.0, 0.3, -0.2])
    wrong, diag = tubes.localise_tube(sampler, upside_down, *seed, model, 18, 0.5)
    assert np.median(np.linalg.norm(wrong - truth, axis=1)) > 20 and diag["oriented_by"] == "depth"
    ref = truth + [0.8, 1.0, 0.0]                                    # the reference, a little off the metal
    pts, diag = tubes.localise_tube(sampler, upside_down, *seed, model, 18, 0.5, toward=(ref[0], ref[-1]))
    assert np.linalg.norm(pts - truth, axis=1).max() < 0.5
    assert diag["oriented_by"] == "reference" and diag["depth_agrees"] is False
    # depth right: the reference agrees; two reference contacts too close along the axis: depth alone
    _, diag = tubes.localise_tube(sampler, _depth_along_x(), *seed, model, 18, 0.5, toward=(ref[0], ref[-1]))
    assert diag["depth_agrees"] is True
    _, diag = tubes.localise_tube(sampler, upside_down, *seed, model, 18, 0.5, toward=(ref[0], ref[1]))
    assert diag["oriented_by"] == "depth"
    # the QC names such a tube
    got = qc.naming_warnings({"tubes": {"X": dict(diag, oriented_by="reference", depth_agrees=False),
                                        "Y": "no tube found"}})
    assert len(got) == 1 and "['X']" in got[0]


def test_implantation_models_and_unresolved_leads(tmp_path):
    import json
    p = tmp_path / "x.elecimplant"
    p.write_text(json.dumps({"electrodes": [{"name": "x", "model": "fine-18"}, {"name": "ap", "model": "dixi-15"},
                                            {"name": "q", "model": "unknown"}]}))
    catalogue = [{"name": "fine-18", "offsets": models.build_offsets(18, 2.0), "n": 18},
                 {"name": "dixi-15", "offsets": models.build_offsets(15, 3.5), "n": 15}]
    by_lead, missing = tubes.lead_models(tubes.read_implantation(p), catalogue, ["X", "A'", "Q"])
    assert set(by_lead) == {"X", "A'"} and missing == ["unknown"]
    assert set(tubes.unresolved_leads(by_lead, 2.5)) == {"X"}
    # IntrAnat's own files the other way round: F' in the .elecimplant, Fp in the CSV export (Gre_2026_QZAk)
    by_lead, _ = tubes.lead_models({"F'": "fine-18", "Et'": "dixi-15"}, catalogue, ["Fp", "ETp", "G"])
    assert {k: m["name"] for k, m in by_lead.items()} == {"Fp": "fine-18", "ETp": "dixi-15"}


def _separated_tube_ct(tip=10.0, n=18, pitch=2.0, contact=1.0):
    """A 2 mm lead whose contacts the CT separates in part: 1 mm of metal, 1 mm of gap (Gre_2026_QZAk)."""
    ct = np.zeros((200, 80, 80), np.float32)
    for k in range(n):
        _paint(ct, tip + k * pitch, tip + k * pitch + contact, 20, 20)
    _paint(ct, tip + (n - 1) * pitch + contact, 90.0, 20, 20, half=1, value=1700.0)   # the lead body
    return ct, lead([tip + contact / 2, 20, 20], [1, 0, 0], n, pitch=pitch)


def test_tube_lead_with_separated_contacts_keeps_its_tip():
    ct, truth = _separated_tube_ct()
    sampler = tubes.MetalSampler(ct, VOX, 1500)
    depth = _depth_along_x()
    model = {"name": "18x2", "offsets": models.build_offsets(18, 2.0), "n": 18, "contact_length": 1.0}
    seed = shafts._line_fit(truth[6:9] + [0.0, 0.3, -0.2])
    pts, diag = tubes.localise_tube(sampler, depth, *seed, model, 18, 0.5)
    assert np.linalg.norm(pts - truth, axis=1).max() < 0.5
    # without bridging the gaps, the run stops at the first gap and the tip lands contacts too far out
    c, u = tubes.refit_axis(sampler.xyz[depth(sampler.xyz) > -5.0], *seed)
    tip_unbridged = tubes.orient_and_tip(sampler, depth, c, u)[0]
    assert tip_unbridged[0] - diag["tip"][0] >= 2.0


def test_tube_lead_seeded_from_the_reference_line():
    # no matched shaft and no metal component: the reference lead's own line seeds the axis, which is
    # then refitted on the metal, so that a reference 1 mm off still gives the CT's positions
    ct, truth = _separated_tube_ct()
    sampler = tubes.MetalSampler(ct, VOX, 1500)
    depth = _depth_along_x()
    model = {"name": "18x2", "offsets": models.build_offsets(18, 2.0), "n": 18, "contact_length": 1.0}
    ref = pd.DataFrame(dict(shaft="Y", num=np.arange(1, 19), x=truth[:, 0] + 0.8, y=truth[:, 1] + 1.0,
                            z=truth[:, 2]))
    assert tubes.assign_components([], ref, ["Y"]) == {}
    seed = tubes.reference_seed(ref, "Y")
    pts, diag = tubes.localise_tube(sampler, depth, *seed, model, 18, 0.5)
    assert np.linalg.norm(pts - truth, axis=1).max() < 0.5
    R = ref[["x", "y", "z"]].to_numpy(float)
    mean_mm, cos = tubes.axis_to_reference(R, np.asarray(diag["tip"]), np.asarray(diag["direction"]))
    assert mean_mm < 1.5 and cos > 0.99
    # an axis on a lead 8 mm away fails the test the pipeline holds it to (mean <= 5 mm)
    assert tubes.axis_to_reference(R, np.asarray(diag["tip"]) + [0, 8, 0], np.asarray(diag["direction"]))[0] > 5
    assert tubes.reference_seed(ref, "Z") is None


def test_tubes_settings_picks_the_catalogue_of_the_fine_leads(tmp_path, caplog):
    import json
    import logging
    from seegma.localisation import prepare
    models_dir = tmp_path / "electrode_models"
    models_dir.mkdir()
    (models_dir / "A.toml").write_text('[[model]]\nname = "fine-18"\nnb_contacts = 18\ncontact_distance = 2.0\n\n'
                                       '[[model]]\nname = "coarse-15"\nnb_contacts = 15\ncontact_distance = 3.5\n')
    (models_dir / "B.toml").write_text('[[model]]\nname = "coarse-15"\nnb_contacts = 15\ncontact_distance = 3.5\n')

    def implantation(models_by_lead):
        p = tmp_path / "x.elecimplant"
        p.write_text(json.dumps({"electrodes": [{"name": k, "model": v} for k, v in models_by_lead.items()]}))
        return str(p)

    logger = logging.getLogger("tubes_settings")
    imp = implantation({"F'": "fine-18", "B'": "coarse-15", "C'": "odd-12", "D'": "Maker_coarse-15"})
    with caplog.at_level(logging.INFO, logger="tubes_settings"):
        got = prepare.tubes_settings(imp, "", logger, models_dir=str(models_dir))
    assert got == dict(implantation=imp, catalogue=str(models_dir / "A.toml"))
    assert "odd-12" in caplog.text and "[\"F'\"]" in caplog.text
    assert "Maker_coarse-15" not in caplog.text          # a manufacturer's prefix: known all the same
    # `extra` with both keys empty turns it off: no [tubes] in the TOML
    toml = tmp_path / "x.toml"
    sections = {"": dict(subject="x", output_dir="out"), "tubes": got}
    prepare.write_localisation_config(str(toml), prepare.merge_sections(sections, {}, "x"))
    assert config.load(str(toml))["tubes"] == dict(got, models={})
    off = prepare.merge_sections(sections, {"tubes": {"implantation": "", "catalogue": ""}}, "x")
    prepare.write_localisation_config(str(toml), off)
    assert "[tubes]" not in toml.read_text() and config.load(str(toml))["tubes"]["implantation"] == ""
    # nothing spaced under the range: [tubes] all the same, since the leads are laid out on their model
    # (the catalogue naming most of the models, the first of a tie)
    assert prepare.tubes_settings(implantation({"B'": "coarse-15"}), "", logger, models_dir=str(models_dir)) == \
        dict(implantation=imp, catalogue=str(models_dir / "A.toml"))
    assert prepare.tubes_settings(imp, [1.5, 6.0], logger, models_dir=str(models_dir))["catalogue"].endswith("A.toml")
    # no catalogue names any model: nothing to lay out, no [tubes]
    assert prepare.tubes_settings(implantation({"B'": "odd-12"}), "", logger, models_dir=str(models_dir)) == {}
    assert prepare.tubes_settings("", "", logger, models_dir=str(models_dir)) == {}


def test_tubes_models_of_the_toml_give_a_leads_model_without_an_implantation_file(tmp_path):
    """`[tubes] models`: the electrode model of a lead in the TOML, for a patient with no `.elecimplant`
    (GRE_2023_FERj, GRE_2023_VILj: 2 mm leads left unplaced) or over the file's; validated by `config`."""
    import json
    from seegma.localisation import prepare
    cat = tmp_path / "alcis.toml"
    cat.write_text('[[model]]\nname = "Alcis-2069-EPC-18E-20"\nnb_contacts = 18\ncontact_distance = 2.0\n\n'
                   '[[model]]\nname = "Alcis-2069-EPC-15C-35"\nnb_contacts = 15\ncontact_distance = 3.5\n')
    ref = tmp_path / "ref.csv"
    ref.write_text("contact,x,y,z\nK1,0,0,0\nK18,34,0,0\n")
    base = f'[naming]\nreference = "table"\npath = "{ref}"\n'
    more = base + (f'[tubes]\ncatalogue = "{cat}"\n'
                   'models = {K = "Alcis-2069-EPC-18E-20", "X\'" = "Alcis-2069-EPC-15C-35"}\n')
    cfg = config.load(_minimal_toml(tmp_path, more))
    errors, notes = config.validate(cfg)
    assert errors == [] and any("['K'] space their contacts under 2.5 mm" in n for n in notes)
    names = tubes.lead_model_names(cfg["tubes"]["implantation"], cfg["tubes"]["models"])
    by_lead, _ = tubes.lead_models(names, models.load_catalogue(str(cat)), ["K", "Xp", "Y"])
    assert {k: m["name"] for k, m in by_lead.items()} == {"K": "Alcis-2069-EPC-18E-20", "Xp": "Alcis-2069-EPC-15C-35"}
    # a model no catalogue holds, a table without its catalogue, a list, a catalogue naming no lead's model
    for tubes_toml, said in ((f'catalogue = "{cat}"\nmodels = {{K = "Alcis-18E-2"}}', "in neither tubes.catalogue"),
                             ('models = {K = "Alcis-2069-EPC-18E-20"}', "tubes.catalogue is needed"),
                             (f'catalogue = "{cat}"\nmodels = ["K"]', "tubes.models must be a table"),
                             (f'catalogue = "{cat}"', "tubes.catalogue alone")):
        errors, _ = config.validate(config.load(_minimal_toml(tmp_path, base + "[tubes]\n" + tubes_toml + "\n")))
        assert len(errors) == 1 and said in errors[0], tubes_toml
    # over an .elecimplant, the table's lead replaces the file's
    imp = tmp_path / "x.elecimplant"
    imp.write_text(json.dumps({"electrodes": [{"name": "K", "model": "Alcis-2069-EPC-15C-35"},
                                              {"name": "L", "model": "Alcis-2069-EPC-15C-35"}]}))
    assert tubes.lead_model_names(str(imp), {"k": "Alcis-2069-EPC-18E-20"}) == \
        {"L": "Alcis-2069-EPC-15C-35", "k": "Alcis-2069-EPC-18E-20"}
    # the script writes it as a TOML table (`extra`), and leaves an empty one out
    toml = tmp_path / "w.toml"
    given = {"K": "Alcis-2069-EPC-18E-20", "X'": "Alcis-2069-EPC-15C-35"}
    prepare.write_localisation_config(str(toml), {"": dict(subject="x", output_dir="out"),
                                                  "tubes": dict(catalogue=str(cat), models=given)})
    assert config.load(str(toml))["tubes"]["models"] == given
    prepare.write_localisation_config(str(toml), {"": dict(subject="x", output_dir="out"), "tubes": dict(models={})})
    assert "[tubes]" not in toml.read_text()


def test_the_implantation_of_an_intranat_project_is_found(tmp_path):
    import json
    import logging
    from seegma.localisation import prepare
    subject = tmp_path / "sub-x"
    (subject / "implantation").mkdir(parents=True)
    for name in ("CT.nii", "MRI.nii"):
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), str(subject / name))
    imp = subject / "implantation" / "sub-x.elecimplant"
    imp.write_text(json.dumps({"electrodes": [{"name": "A'", "model": "Alcis-2069-EPC-18E-20"}]}))
    logger = logging.getLogger("t")
    logger.addHandler(logging.NullHandler())
    assert prepare.find_inputs(str(subject), "sub-x", {}, logger)["implantation"] == ""   # no reference to name it
    (subject / "sub-x.csv").write_text("Contacts Positions\nx\tx\ncontact\tMNI\tT1pre Scanner Based\n"
                                       "Ap01\t[1, 2, 3]\t[4, 5, 6]\nAp02\t[1, 2, 4]\t[4, 5, 8]\n")
    inputs = prepare.find_inputs(str(subject), "sub-x", {}, logger)
    assert inputs["implantation"] == str(imp)
    assert ("implantation (IntrAnat, electrode models)", str(imp)) in inputs["files"]
    # with the repository's catalogues, its 18E-20 lead gives [tubes] the Alcis one
    assert prepare.tubes_settings(str(imp), "", logger)["catalogue"].endswith("Alcis_models.toml")


def _julich_package(tmp_path, overlap=False):
    """A miniature of the EBRAINS Julich-Brain package: fsaverage label.gii and the MNI152 MPMs."""
    surf = tmp_path / "fsaverage_surface"
    surf.mkdir()
    for hemi in ("lh", "rh"):
        table = nib.gifti.GiftiLabelTable()
        for key, name in ((0, "Unknown"), (1, "Area 45 (IFG)"), (2, "Area 3b (PostCG)")):
            lab = nib.gifti.GiftiLabel(key=key, red=0.1 * key, green=0.2, blue=0.3, alpha=1)
            lab.label = name
            table.labels.append(lab)
        gii = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.array([0, 1, 2, 2, 1], np.int32),
                                                                      intent="NIFTI_INTENT_LABEL")], labeltable=table)
        nib.save(gii, str(surf / f"{hemi}.JulichBrainAtlas_3.1.label.gii"))
    mpm = tmp_path / "maximum-probability-maps_MPMs_207-areas"
    mpm.mkdir()
    for hemi, sl in (("lh", slice(0, 3)), ("rh", slice(3 if not overlap else 2, 6))):
        a = np.zeros((6, 2, 2), np.uint8)
        a[sl, :, :] = 1
        a[sl.start, 0, 0] = 2
        nib.save(nib.Nifti1Image(a, np.eye(4)), str(mpm / f"JulichBrainAtlas_3.1_207areas_MPM_{hemi}_MNI152.nii.gz"))
        (mpm / f"JulichBrainAtlas_3.1_207areas_MPM_{hemi}_MNI152.xml").write_text(
            '<JulichBrainAtlas version="31.0"><Structures numStructures="2">'
            '<Structure num="0" id="1" grayvalue="1">Area 45 (IFG)</Structure>'
            '<Structure num="1" id="2" grayvalue="2">Amygdala (Astr)</Structure></Structures></JulichBrainAtlas>')
    return tmp_path


def test_julich_fsaverage_labels_become_an_annotation_in_vertex_order(tmp_path):
    pkg = _julich_package(tmp_path)
    out = labels.julich_fsaverage_to_annot(str(pkg), str(tmp_path / "annot"))
    for hemi, side in (("lh", "L"), ("rh", "R")):
        lab, ctab, names = nib.freesurfer.read_annot(os.path.join(out, f"{hemi}.JulichBrain31.annot"))
        names = [n.decode() for n in names]
        assert names == ["???", f"{side}_Area 45 (IFG)", f"{side}_Area 3b (PostCG)"]
        assert [names[i] for i in lab] == ["???", names[1], names[2], names[2], names[1]]


def test_julich_mpm_has_both_hemispheres_with_their_own_names(tmp_path):
    img, names = labels.load_julich_mpm(str(_julich_package(tmp_path)))
    assert names[1] == "L_Area 45 (IFG)" and names[1002] == "R_Amygdala (Astr)"
    got = labels.label_mni({"MNI-Julich-Brain": (img, names)}, [[1, 1, 1], [4, 1, 1], [3, 0, 0], [-5, 0, 0]])
    assert got["MNI-Julich-Brain"] == ["L_Area 45 (IFG)", "R_Area 45 (IFG)", "R_Amygdala (Astr)", "N/A"]


def test_julich_mpm_refuses_voxels_on_both_sides(tmp_path):
    with pytest.raises(ValueError, match="both sides"):
        labels.load_julich_mpm(str(_julich_package(tmp_path, overlap=True)))


def _julich_subject(tmp_path, shift_x=0.0):
    """A subject whose SynthMorph field (on a grid equal to the miniature MNI one) moves x by `shift_x` mm."""
    d = tmp_path / "subject" / "mri" / "transforms" / "synthmorph.1.0mm.1.0mm"
    d.mkdir(parents=True)
    field = np.zeros((6, 2, 2, 3), np.float32)
    field[..., 0] = shift_x
    nib.save(nib.Nifti1Image(field, np.eye(4)), str(d / "warp.to.mni152.1.0mm.1.0mm.inv.nii.gz"))
    return str(tmp_path / "subject")


def test_julich_deep_areas_in_native_keep_deep_and_hippocampal_areas_only(tmp_path):
    pkg = _julich_package(tmp_path)
    img, names = labels.julich_deep_in_native(str(pkg), _julich_subject(tmp_path), str(tmp_path / "deep.nii.gz"))
    data = np.asarray(img.dataobj)
    # value 1 (Area 45, on the surface) is cortex and is dropped; value 2 (Amygdala) is kept on both sides
    assert set(np.unique(data)) == {0, 2, 1002} and names == {2: "L_Amygdala (Astr)", 1002: "R_Amygdala (Astr)"}
    assert data[0, 0, 0] == 2 and data[3, 0, 0] == 1002 and data[1, 0, 0] == 0
    assert (tmp_path / "deep.lut.txt").read_text().splitlines()[0] == "2 L_Amygdala_(Astr)"


def test_julich_deep_areas_follow_the_warp(tmp_path):
    pkg = _julich_package(tmp_path)
    img, _ = labels.julich_deep_in_native(str(pkg), _julich_subject(tmp_path, shift_x=3.0), str(tmp_path / "deep.nii.gz"))
    # each native voxel reads the MNI map 3 mm further along x: the amygdala voxel at x=3 is now seen from x=0
    assert np.asarray(img.dataobj)[0, 0, 0] == 1002 and np.asarray(img.dataobj)[3, 0, 0] == 0


def test_extra_settings_of_the_script_reach_the_subjects_toml(tmp_path):
    from seegma.localisation import prepare
    sections = {"": dict(subject="s", output_dir="out"), "images": dict(ct="ct.nii", t1="t1.nii"),
                "naming": dict(reference="rosa", path="plan")}
    extra = {"atlases": {"julich_brain": "/atlases/julich"},
             "naming": {"reverse": ["LTP-Occ"]},
             "segmentations.FS-thalamus": {"volume": "{fs_dir}/mri/ThalamicNuclei.mgz"},
             "segmentations.THOMAS": {"volume": "/seg/{subject}.nii.gz"}}
    (tmp_path / "ct.nii").write_text("x")
    (tmp_path / "t1.nii").write_text("x")
    (tmp_path / "julich").mkdir()
    extra["atlases"]["julich_brain"] = str(tmp_path / "julich")
    toml = tmp_path / "s.toml"
    prepare.write_localisation_config(str(toml), prepare.merge_sections(sections, extra, "sub-01"))
    cfg = config.load(str(toml))
    assert cfg["naming"]["reference"] == "rosa" and cfg["naming"]["reverse"] == ["LTP-Occ"]
    assert cfg["atlases"]["julich_brain"] == str(tmp_path / "julich")
    assert cfg["segmentations"]["FS-thalamus"]["volume"].startswith("{fs_dir}/")
    assert cfg["segmentations"]["THOMAS"]["volume"] == "/seg/sub-01.nii.gz"
    assert sections["naming"] == dict(reference="rosa", path="plan")              # the argument is not modified
    for bad, msg in [({"atlas": {"julich_brain": "x"}}, "section 'atlas' unknown"),
                     ({"atlases": {"julich": "x"}}, "unknown key"),
                     ({"": {"subject": "x"}}, "unknown")]:
        with pytest.raises(ValueError, match=msg):
            prepare.merge_sections(sections, bad, "s")


# --------------------------------------------------------------------------- audit of 2026-11-10

ADTECH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "localisation",
                      "electrode_models", "adTech_models.toml")
DIXI = os.path.join(os.path.dirname(ADTECH), "DIXI_models.toml")


def _model_shaft(model, n_seen, pitch):
    return pd.DataFrame(dict(shaft=1, slot=np.arange(1, n_seen + 1), x=model["offsets"][:n_seen], y=0.0, z=0.0,
                             kind="detected", interpolated=False, n_peaks=1, pitch_mm=pitch, peak_ids="",
                             model=model["name"], model_n=int(model["n"]), model_fill=1.0))


@pytest.mark.parametrize("catalogue, name, n_seen, pitch", [(ADTECH, "RD16R-SP49X-000", 14, 3.0),
                                                            (ADTECH, "RD16R-SP49X-000", 10, 3.0),
                                                            (DIXI, "D08-15CM", 10, 3.5),
                                                            (DIXI, "MM08-06B40D12", 3, 4.0)])
def test_a_clustered_lead_is_extended_on_its_models_distances(catalogue, name, n_seen, pitch):
    """The contacts added to reach the count sit where the model has them, not `pitch_mm` apart: the
    median spacing of the contacts seen is the cluster's (3 mm on an SP49X seen up to contact 14, whose
    contacts 15 and 16 went 2 and 4 mm short). Without the catalogue, as before."""
    cat = models.load_catalogue(catalogue)
    model = next(m for m in cat if m["name"] == name)
    det = _model_shaft(model, n_seen, pitch)
    full = shafts.extend_to_count(det, {1: int(model["n"])}, models=cat)
    assert np.allclose(full.x, model["offsets"]) and set(full.kind[n_seen:]) == {"extrapolated"}
    old = shafts.extend_to_count(det, {1: int(model["n"])})
    assert np.allclose(old.x[n_seen:], model["offsets"][n_seen - 1] + pitch * np.arange(1, model["n"] - n_seen + 1))
    # past the model's last contact (the `external` candidates): its last distance again
    more = shafts.extend_to_count(full, {1: int(model["n"]) + 2}, kind="external", models=cat)
    last = float(np.diff(model["offsets"])[-1])
    assert np.allclose(more.x[-2:], model["offsets"][-1] + last * np.array([1, 2]))
    # a count that is not the model's says the model is not the lead's: the pitch, as before
    other = shafts.extend_to_count(det, {1: int(model["n"]) + 3}, models=cat)
    assert np.allclose(other.x[n_seen:], model["offsets"][n_seen - 1] + pitch * np.arange(1, model["n"] + 3 - n_seen + 1))


def test_a_lead_seen_only_where_it_is_evenly_spaced_keeps_its_cluster_at_the_tip():
    """An SP47X (3 contacts 3 mm apart at the tip, then 5 mm) seen from its contact 4 on fits its model
    both ways round; the contacts added past its outer end are 5 mm apart, not the tip's cluster."""
    cat = models.load_catalogue(ADTECH)
    model = next(m for m in cat if m["name"] == "RD16R-SP47X-000")
    det = _model_shaft(model, 16, 5.0).iloc[3:13].assign(slot=np.arange(1, 11))     # contacts 4 to 13, as slots 1 to 10
    assert shafts.model_steps(det[["x", "y", "z"]].to_numpy(), model, 3) == [5.0, 5.0, 5.0]


def test_an_even_lead_is_extended_by_its_own_pitch_with_or_without_the_catalogue():
    """An evenly spaced model changes nothing: the lead's spacing in the CT (3.55 mm here) is kept, not
    the data sheet's 3.5."""
    cat = models.load_catalogue(DIXI)
    model = next(m for m in cat if m["name"] == "D08-12AM")
    det = _model_shaft(model, 8, 3.55).assign(x=3.55 * np.arange(8))
    a, b = shafts.extend_to_count(det, {1: 12}, models=cat), shafts.extend_to_count(det, {1: 12})
    assert np.allclose(a.x, b.x) and np.allclose(a.x, 3.55 * np.arange(12))


def test_names_reach_a_clustered_lead_with_its_models_distances():
    cat = models.load_catalogue(ADTECH)
    model = next(m for m in cat if m["name"] == "RD16R-SP49X-000")
    det = _model_shaft(model, 14, 3.0)
    matches = pd.DataFrame(dict(shaft=[1], ref_shaft=["LPUL"], mean_mm=[0.5]))
    out = naming.apply_names(det, matches, counts={"LPUL": 16}, external_max=2, models=cat)
    assert out.name.tolist()[-4:] == ["LPUL15", "LPUL16", "LPUL17", "LPUL18"]
    assert np.allclose(out.x[:16], model["offsets"]) and np.allclose(out.x[16:], [66.0, 71.0])
    assert out.kind.tolist()[-4:] == ["extrapolated", "extrapolated", "external", "external"]


def _crossing_leads():
    """Lead o along x (5 contacts, nothing at x = 14), lead s along y, whose fifth contact (17.25, 0) lies
    on o's lattice by chance: the seed of o takes it, with an interpolated slot at x = 14 to reach it."""
    o = [[x, 0.0, 0.0] for x in (-3.5, 0.0, 3.5, 7.0, 10.5)]
    s = [[17.2, y, 0.0] for y in (-14.0, -10.5, -7.0, -3.5)]
    return np.array(o + [[17.25, 0.0, 0.0]] + s)


def test_a_lead_that_loses_its_end_peak_loses_the_gap_that_led_to_it():
    """The peak goes to the lead that predicts it better; the interpolated slot that bridged the gap to
    it must not stay as the other lead's end, where the deep end makes it contact 1."""
    peaks = _crossing_leads()
    seeds = shafts.seed_shafts(peaks)
    assert seeds[seeds.shaft == 1].kind.tolist() == ["detected"] * 5 + ["interpolated", "detected"]
    depth = lambda xyz: 3.0 * np.atleast_2d(xyz)[:, 0] + 30.0      # noqa: E731 - deeper towards +x
    grown = shafts.finalise(shafts.grow_shafts(seeds, peaks), peaks, depth)
    o = grown[np.isclose(grown.y, 0) & (grown.x < 16)].sort_values("slot")
    assert o.kind.tolist() == ["detected"] * 5 and o.x.tolist() == [10.5, 7.0, 3.5, 0.0, -3.5]
    s = grown[grown.shaft != o.shaft.iloc[0]]
    assert len(s) == 5 and (s.kind == "detected").all()
    # as it was: a slot where there is no contact, numbered 1
    before = shafts.finalise(shafts.grow_shafts(seeds, peaks, strip_gap=False), peaks, depth)
    ghost = before[before.shaft == 1].sort_values("slot").iloc[0]
    assert ghost.kind == "interpolated" and ghost.slot == 1


def test_benchmark_pairs_as_many_contacts_as_lie_within_tolerance():
    """A lead numbered one contact too far out has all its contacts but one on the reference's: they
    are paired, and the shift shows in the numbering, not as a lead scored empty."""
    n = 12
    ref = pd.DataFrame(dict(shaft="A", num=np.arange(1, n + 1), x=3.5 * np.arange(n), y=0.0, z=0.0))
    ours = pd.DataFrame(dict(detected_shaft=1, number=np.arange(1, n + 1), x=3.5 * np.arange(1, n + 1), y=0.3,
                             z=0.0, kind="detected"))
    res, matched = benchmark.score_contacts(ours, ref)
    assert len(matched) == n - 1 and res["recall"] == pytest.approx((n - 1) / n)
    assert res["shafts_recovered"] == 1 and res["numbering_exact"] == 0
    assert len(benchmark.match(ref[["x", "y", "z"]].to_numpy(), ours[["x", "y", "z"]].to_numpy(), 1.5,
                               most_pairs=False)[0]) == 0
    # and among the pairings with the most pairs, the closest one
    a = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    b = np.array([[1.1, 0, 0], [0.1, 0, 0]])
    ia, ib, d = benchmark.match(a, b, 1.5)
    assert dict(zip(ia, ib)) == {0: 1, 1: 0} and np.allclose(d, 0.1)


def test_channel_names_of_leads_ending_with_a_digit(tmp_path):
    """`L101` is contact 1 of `L1` once the reference says there is a lead `L1`; read as contact 101 of
    `L`, it stopped the run on the reference's contact count."""
    ch = tmp_path / "channels.tsv"
    names = [f"L1{k:02d}" for k in range(1, 11)] + [f"L2{k:02d}" for k in range(1, 9)] + ["A01", "A02", "A'1-A'2"]
    pd.DataFrame(dict(name=names, type="SEEG")).to_csv(ch, sep="\t", index=False)
    ref = pd.DataFrame(dict(shaft=["L1"] * 10 + ["L2"] * 8 + ["A"] * 2 + ["A'"] * 2,
                            num=list(range(1, 11)) + list(range(1, 9)) + [1, 2, 1, 2]))
    recorded = naming.recorded_from_channels(str(ch), leads=set(ref.shaft))
    assert recorded == {"L1": set(range(1, 11)), "L2": set(range(1, 9)), "A": {1, 2}, "A'": {1, 2}}
    assert naming.reference_counts(ref, recorded) == {"A": 2, "A'": 2, "L1": 10, "L2": 8}
    with pytest.raises(ValueError, match="lead L has 208 contacts"):          # as it was, without the leads
        naming.reference_counts(ref, naming.recorded_from_channels(str(ch)))
    assert naming.split_known_lead("L11", {"L", "L1"}) == ("L", 11)          # both leads: two digits for L1


def test_an_anatomy_file_of_ours_keeps_its_hyphenated_leads_as_a_reference(tmp_path):
    """Given as the benchmark, an anatomy file in IntrAnat's layout is read by `read_intranat`, which
    dropped every name holding a hyphen: UAB's `LTP-Occ` with the bipolar rows it was meant for."""
    p = tmp_path / "ans_anat.csv"
    names = ["LTP-Occ1", "LTP-Occ2", "LTP-Occ12", "LA1", "B01", "B02", "B01-B02", "L101-L102"]
    table = pd.DataFrame({"contact": names, "MNI": "[0.000, 0.000, 0.000]",
                          "T1pre Scanner Based": [f"[{k}.000, 2.000, 3.000]" for k in range(len(names))]})
    anat_table.write_intranat_csv(table, str(p))
    ref = naming.read_reference(str(p), references.reference_type(str(p)))
    assert ref.contact.tolist() == ["LTP-Occ1", "LTP-Occ2", "LTP-Occ12", "LA1", "B01", "B02"]
    assert ref.shaft.tolist() == ["LTP-Occ"] * 3 + ["LA", "B", "B"] and ref.num.tolist() == [1, 2, 12, 1, 1, 2]


def _minimal_toml(tmp_path, more=""):
    for name in ("ct.nii", "t1.nii"):
        (tmp_path / name).write_bytes(b"")
    p = tmp_path / "s.toml"
    p.write_text(f'subject = "s"\noutput_dir = "out"\n[images]\nct = "ct.nii"\nt1 = "t1.nii"\n'
                 f'[freesurfer]\nhome = "{tmp_path}"\nsubjects_dir = "fs"\n{more}')
    return str(p)


@pytest.mark.parametrize("more, said", [
    ('[shaft]\nmin_depth_mm = 2\n', "unknown section or key [shaft]"),
    ('[detection]\nsigma = 0.8\n', "unknown key detection.sigma"),
    ('[counts]\nsource = "recording"\n', "counts.source must be one of"),
    ('[naming]\nframe = "natve"\n', "naming.frame must be one of"),
    ('[detection]\nfrac = 5\n', "detection.frac must be"),
    ('[detection]\nmin_sep_mm = "1.5"\n', "detection.min_sep_mm must be"),
])
def test_a_setting_nothing_reads_stops_the_run(tmp_path, more, said):
    errors, _ = config.validate(config.load(_minimal_toml(tmp_path, more)))
    assert len(errors) == 1 and said in errors[0]


def test_every_setting_of_the_reference_page_is_accepted(tmp_path):
    more = ('[detection]\nmask_margin_mm = 6.0\nsigma_mm = 0.5\nmin_sep_mm = 1.5\nfrac = 0.5\n'
            '[counts]\nsource = "none"\nexternal_max = 0\n[naming]\nframe = "other"\nreverse = []\nwarning = ""\n'
            '[shafts]\npitch_range = [2.5, 6.0]\nmin_depth_mm = 5.0\npitch_tol_mm = -1\n'
            '[tubes]\nimplantation = ""\ncatalogue = ""\nmodels = {}\n[atlases]\nnilearn_data = ""\n[benchmark]\nreference = ""\n')
    assert config.validate(config.load(_minimal_toml(tmp_path, more)))[0] == []
    for site, text in config.TEMPLATES.items():                       # the templates of `seegma-localise init`
        p = tmp_path / f"{site}.toml"
        p.write_text(text)
        assert config.unknown_settings(config.load(str(p))) == [], site


def test_counts_none_with_a_reference_that_numbers_every_contact_is_noted(tmp_path):
    # left from a ROSA configuration switched to a table: every lead's length came from the CT alone
    ref = tmp_path / "ref.csv"
    ref.write_text("contact,x,y,z\nA1,0,0,0\nA2,3.5,0,0\n")
    for source, noted in (("none", True), ("reference", False)):
        more = f'[naming]\nreference = "table"\npath = "{ref}"\n[counts]\nsource = "{source}"\n'
        errors, notes = config.validate(config.load(_minimal_toml(tmp_path, more)))
        assert errors == []
        assert any("counts.source = 'none' although the naming reference" in n for n in notes) == noted, source


def test_leads_placed_by_hand_need_their_file(tmp_path):
    more = '[naming]\nmanual = "manual.csv"\n'
    errors, _ = config.validate(config.load(_minimal_toml(tmp_path, more)))
    assert len(errors) == 1 and "naming.manual not found" in errors[0]
    (tmp_path / "manual.csv").write_text("lead,n,point,x,y,z\n")
    errors, notes = config.validate(config.load(_minimal_toml(tmp_path, more)))
    assert errors == [] and any("placed by hand" in n for n in notes)


def test_the_corpus_callosum_is_white_matter():
    for name in ("CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior",
                 "Corpus_Callosum"):
        assert labels.grey_white(name) == "WhiteMatter"
    assert labels.grey_white("Left-Lateral-Ventricle") == "N/A" and labels.grey_white("Unknown") == "N/A"
