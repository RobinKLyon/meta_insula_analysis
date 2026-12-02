"""seegma.localisation.surface: grids and strips placed on the CT's metal, from a reference or from clicks."""
import numpy as np
import pandas as pd
import pytest

from seegma.localisation import config, naming, qc, surface

R_CYL, AXIS = 55.0, np.array([50.0, 0.0, -10.0])        # the cortex: a cylinder along y


def on_cylinder(theta, y, r=R_CYL):
    return np.column_stack([AXIS[0] + r * np.sin(theta), y, AXIS[2] + r * np.cos(theta)])


def grid_truth(rows=4, cols=8, pitch=10.0):
    """Contact k (1..rows*cols, row after row) of a grid wrapped on the cylinder, `pitch` apart both ways."""
    i, j = np.divmod(np.arange(rows * cols), cols)
    theta = (j - (cols - 1) / 2) * pitch / R_CYL
    return on_cylinder(theta, 50.0 + (i - (rows - 1) / 2) * pitch)


def strip_truth(n=6, pitch=10.0):
    theta = 0.35 + np.arange(n) * pitch / R_CYL           # down the side of the cylinder
    return on_cylinder(theta, np.full(n, 20.0))


@pytest.fixture(scope="module")
def ct():
    return make_ct()


def make_ct():
    """A 1 mm CT (voxel = mm): the grid's and the strip's contacts as blobs at 3000, two of the grid's left
    out (contacts 11 and 30, as a disc the CT does not show), bone 4 mm over the cortex as fainter blobs
    (1700, above the 1200 threshold), and a depth lead's contacts through the grid's corner."""
    rng = np.random.default_rng(4)
    shape = (110, 100, 70)
    vol = rng.normal(40, 10, shape).astype(np.float32)
    g = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij"), -1)
    blobs = [(p, 3000.0) for k, p in enumerate(grid_truth(), 1) if k not in (11, 30)]
    blobs += [(p, 3000.0) for p in strip_truth()]
    bone = on_cylinder(rng.uniform(-0.9, 1.4, 260), rng.uniform(5, 95, 260), r=R_CYL + 4.0)
    blobs += [(p, 1700.0) for p in bone]
    depth = np.array([[20.0 + 3.5 * k, 70.0, 30.0] for k in range(6)])
    blobs += [(p, 3000.0) for p in depth]
    for p, v in blobs:
        lo, hi = np.maximum(np.floor(p - 3).astype(int), 0), np.minimum(np.ceil(p + 4).astype(int), shape)
        sub = g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += v * np.exp(-np.sum((sub - p) ** 2, -1) / (2 * 0.8 ** 2))
    return vol, np.eye(4), 1200.0, depth


def vera_like(xyz, shift, inward=3.0, rng=None):
    """The reference VERA would give: each contact projected `inward` mm towards the cylinder's axis (the
    pial surface under the metal), shifted by `shift`, with 0.4 mm of scatter."""
    rng = rng or np.random.default_rng(5)
    radial = xyz - AXIS * [1, 0, 1]
    radial[:, 1] = 0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    return xyz - inward * radial + shift + rng.normal(0, 0.4, xyz.shape)


def reference(leads):
    return pd.DataFrame([dict(contact=f"{lead}{k}", shaft=lead, num=k, x=p[0], y=p[1], z=p[2])
                         for lead, xyz in leads.items() for k, p in enumerate(xyz, 1)])


def contacts_with_a_depth_lead(depth, grid):
    """contacts.tsv as `apply_names` leaves it: the depth lead D named, an unnamed shaft along a grid row."""
    rows = [dict(detected_shaft=1, number=k, x=p[0], y=p[1], z=p[2], kind="detected", shaft_name="D", name=f"D{k}")
            for k, p in enumerate(depth, 1)]
    rows += [dict(detected_shaft=2, number=k, x=p[0], y=p[1], z=p[2], kind="detected", shaft_name=np.nan,
                  name=f"unnamed2_{k}") for k, p in enumerate(grid[8:12], 1)]
    return pd.DataFrame(rows)


def test_shapes_and_aliases():
    ref = reference({"G": grid_truth(), "S": strip_truth(), "GRID": grid_truth(), "STRIPS": strip_truth()[:3],
                     "D": np.array([[0, 0, 3.5 * k] for k in range(8)], float)})
    kept, aliases = surface.drop_aliases(ref)
    assert sorted(kept.shaft.unique()) == ["D", "G", "S"] and aliases == {"GRID": ["G"], "STRIPS": ["S"]}
    assert surface.surface_leads(kept) == {"G": "grid"}
    assert surface.surface_leads(kept, leads=["S"]) == {"G": "grid", "S": "line"}
    assert surface.surface_leads(kept, grids=False) == {}


def test_a_grid_and_a_strip_are_placed_on_their_metal(ct):
    vol, vox2t1, thr, depth = ct
    grid, strip = grid_truth(), strip_truth()
    ref_native = reference({"G": vera_like(grid, [2.5, -3.0, 1.5]), "S": vera_like(strip, [0.0, 4.0, -2.0])})
    contacts = contacts_with_a_depth_lead(depth, grid)
    out, info = surface.place_surface(contacts, ref_native, {"G": "grid", "S": "line"}, vol, vox2t1, thr)
    for lead, truth, hidden in (("G", grid, {11, 30}), ("S", strip, set())):
        g = out[out.shaft_name == lead].sort_values("number")
        assert g.number.tolist() == list(range(1, len(truth) + 1))
        err = np.linalg.norm(g[["x", "y", "z"]].to_numpy() - truth, axis=1)
        seen = ~g.number.isin(hidden).to_numpy()
        assert (g.kind.to_numpy()[seen] == "surface").all() and err[seen].max() < 0.5
        assert (g.kind.to_numpy()[~seen] == "surface-interpolated").all() and err[~seen].max(initial=0) < 2.0
        assert info[lead]["on_metal"] == len(truth) - len(hidden)
    assert info["G"]["replaced"] == [2] and 2 not in set(out.detected_shaft)        # the grid row the shafts found
    assert (out[out.shaft_name == "D"][["x", "y", "z"]].to_numpy() == depth).all()  # the depth lead keeps its own


def test_a_grid_is_placed_by_hand_from_three_corners(ct):
    vol, vox2t1, thr, _ = ct
    grid, rng = grid_truth(), np.random.default_rng(6)
    clicks = {k: grid[k - 1] + rng.normal(0, 0.7, 3) for k in (1, 8, 32)}
    manual = {"G": naming.ManualLead(32, np.array([clicks[1], clicks[8], clicks[32]]), [1, 8, 32], 4, True)}
    empty = pd.DataFrame(columns=["detected_shaft", "number", "x", "y", "z", "kind", "shaft_name", "name"])
    out, info = surface.place_surface_by_hand(empty, manual, None, vol, vox2t1, thr)
    g = out[out.shaft_name == "G"].sort_values("number")
    err = np.linalg.norm(g[["x", "y", "z"]].to_numpy() - grid, axis=1)
    seen = ~g.number.isin([11, 30]).to_numpy()
    assert (g.kind == "manual").all() and info["G"]["on_metal"] == 30
    assert err[seen].max() < 0.5 and err[~seen].max() < 2.0
    without_ct, _ = surface.place_surface_by_hand(empty, manual, None)           # the clicks alone: a flat grid
    assert np.linalg.norm(without_ct[["x", "y", "z"]].to_numpy()[[0, 7, 31]] - np.array(list(clicks.values())),
                          axis=1).max() < 1e-6


def test_a_strip_placed_by_hand_takes_the_references_layout(ct):
    vol, vox2t1, thr, _ = ct
    strip = strip_truth()
    ref_native = reference({"S": vera_like(strip, [6.0, 0.0, 0.0])})
    manual = {"S": naming.ManualLead(6, strip[[0, -1]] + 0.5, [1, 6], 1, True)}
    empty = pd.DataFrame(columns=["detected_shaft", "number", "x", "y", "z", "kind", "shaft_name", "name"])
    out, info = surface.place_surface_by_hand(empty, manual, ref_native, vol, vox2t1, thr)
    assert info["S"]["on_metal"] == 6
    assert np.linalg.norm(out.sort_values("number")[["x", "y", "z"]].to_numpy() - strip, axis=1).max() < 0.5


def test_manual_file_with_a_grid(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("lead,n,point,x,y,z,num,rows,surface\nG,32,deepest,0,0,0,1,4,1\nG,32,bend,70,0,0,8,4,1\n"
                    "G,32,outermost,70,30,0,32,4,1\nL,5,deepest,0,0,0,1,1,0\nL,5,outermost,14,0,0,5,1,0\n")
    m = naming.read_manual_leads(path)
    assert m["G"].rows == 4 and m["G"].surface and m["G"].nums == [1, 8, 32]
    assert m["L"].rows == 1 and not m["L"].surface
    path.write_text("lead,n,point,x,y,z,num,rows,surface\nG,32,deepest,0,0,0,1,4,1\nG,32,bend,70,0,0,,4,1\n"
                    "G,32,outermost,70,30,0,32,4,1\n")
    with pytest.raises(ValueError, match="every click"):
        naming.read_manual_leads(path)
    path.write_text("lead,n,point,x,y,z,num,rows,surface\nG,30,deepest,0,0,0,1,4,1\nG,30,outermost,70,30,0,30,4,1\n")
    with pytest.raises(ValueError, match="rows of the same length"):
        naming.read_manual_leads(path)


def test_qc_reports_what_the_ct_does_not_show():
    rows = [dict(shaft_name="G", number=k, kind="surface" if k > 3 else "surface-interpolated", x=k * 10.0, y=0.0,
                 z=0.0, pitch_mm=10.0, detected_shaft=1) for k in range(1, 9)]
    got = qc.lead_checks(pd.DataFrame(rows))
    assert any("G (3 of 8)" in w for w in got)
    info = {"unmatched_wide": {"LBT": 9.9}, "reference_aliases": {"STRIP": ["InferiorStrip", "SuperiorStrip"]}}
    got = qc.naming_warnings(info)
    assert any("LBT (9.9 mm)" in w and "[surface] leads" in w for w in got)
    assert any("STRIP (= InferiorStrip + SuperiorStrip)" in w for w in got)


def test_surface_settings_are_checked(tmp_path):
    cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path), images=dict(ct="", t1=""),
                                              surface=dict(leads=["LBT"], gate=1.5)))
    errors = config.validate(cfg)[0] if isinstance(config.validate(cfg), tuple) else config.validate(cfg)
    text = " ".join(map(str, errors))
    assert "surface.leads" in text and "surface.gate" in text


def test_the_anat_step_takes_a_grid_at_the_brains_envelope(tmp_path):
    """`Subject.project_sheets`: the contacts of a grid (naming.json `surface`) sunk 3 mm into the brain, as a
    brain under a grid sinks, move back onto the brain's envelope; a depth lead's do not; contacts.tsv untouched."""
    import json
    import nibabel as nib
    from seegma.localisation import pipeline
    g = np.indices((60, 60, 60)).transpose(1, 2, 3, 0).astype(float)
    brain = (np.linalg.norm(g - 30, axis=-1) <= 20).astype(np.int16)
    (tmp_path / "fs" / "x" / "mri").mkdir(parents=True)
    nib.save(nib.MGHImage(brain, np.eye(4)), tmp_path / "fs" / "x" / "mri" / "aparc+aseg.mgz")
    cfg = config._merge(config.DEFAULTS, dict(subject="x", output_dir=str(tmp_path / "out"), images=dict(ct="", t1=""),
                                              freesurfer=dict(subjects_dir=str(tmp_path / "fs"), subject="x")))
    subj = pipeline.Subject(cfg)
    json.dump({"surface": {"G": {"shape": "grid"}}}, open(subj.path("naming.json"), "w"))
    theta = np.linspace(-0.3, 0.3, 4)
    grid = np.column_stack([30 + 17 * np.sin(theta), np.full(4, 30.0), 30 + 17 * np.cos(theta)])   # 3 mm inside
    depth = np.array([[30.0, 30, 30], [30, 30, 33]])
    c = pd.DataFrame(dict(shaft_name=["G"] * 4 + ["D"] * 2, x=np.r_[grid[:, 0], depth[:, 0]],
                          y=np.r_[grid[:, 1], depth[:, 1]], z=np.r_[grid[:, 2], depth[:, 2]]))
    out = subj.project_sheets(c)
    r = np.linalg.norm(out[["x", "y", "z"]].to_numpy(float) - 30, axis=1)
    # the voxel ball's surface lies 19.5-20.5 mm out, depending on the direction (voxel centres up to 20 mm)
    assert np.all(np.abs(r[:4] - 20) < 0.6) and np.allclose(out.projected_mm[:4], 3, atol=0.6)
    assert np.allclose(r[4:], [0, 3]) and out.projected_mm[4:].isna().all()
    assert np.allclose(c[["x", "y", "z"]].to_numpy(float)[:4], grid)
    cfg["surface"]["project"] = "yes"
    assert any("surface.project" in e for e in config.validate(cfg)[0])
