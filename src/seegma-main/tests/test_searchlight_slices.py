"""The searchlight over channel positions (stats.searchlight) and its maps on a slice (viz.slices)."""

import numpy as np
import pandas as pd
import pytest


def _effects(n_subjects=12, n_channels=25, focus=(50, -25), amplitude=1.0, noise=0.4, seed=0, both_sides=False):
    rng = np.random.default_rng(seed)
    rows = [dict(subject=f"P{s:02d}", channel=f"C{c}", x=rng.uniform(30, 60), y=rng.uniform(-40, 20),
                 z=rng.uniform(-5, 20)) for s in range(n_subjects) for c in range(n_channels)]
    E = pd.DataFrame(rows)
    if both_sides:
        E["x"] *= rng.choice([-1, 1], len(E))
    d2 = (np.abs(E.x) - focus[0]) ** 2 + (E.y - focus[1]) ** 2
    E["effect"] = amplitude * np.exp(-d2 / 200) + rng.normal(0, noise, len(E))
    return E


def _atlas():
    """A 2 mm MNI-like volume: 'A1' as a cube on each side (L_ 1, R_ 1001), 'MI' on the left only."""
    nib = pytest.importorskip("nibabel")
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = (-90, -126, -72)
    vol = np.zeros((91, 109, 91), np.int16)

    def ijk(x, y, z):
        return (int((x + 90) / 2), int((y + 126) / 2), int((z + 72) / 2))

    i0, j0, k0 = ijk(40, -34, 0)
    i1, j1, k1 = ijk(56, -14, 16)
    vol[i0:i1, j0:j1, k0:k1] = 1001
    i0, _, _ = ijk(-56, 0, 0)
    i1, _, _ = ijk(-40, 0, 0)
    vol[i0:i1, j0:j1, k0:k1] = 1
    a, b, c = ijk(-40, 0, 0)
    vol[a:a + 4, b:b + 4, c:c + 4] = 2
    return nib.Nifti1Image(vol, aff), {1: "L_A1", 1001: "R_A1", 2: "L_MI"}


# --------------------------------------------------------------------------- statistics

def test_centre_statistic_is_the_floored_t_of_the_patients_means():
    from seegma.stats import searchlight_signflip

    E = _effects()
    res = searchlight_signflip(E, radius=15, min_subjects=8, sd_floor=0.3, n_perms=0)
    c = res.centres.iloc[17]
    means = []
    for _, g in E.groupby("subject"):
        d = np.sqrt((g.x - c.x) ** 2 + (g.y - c.y) ** 2 + (g.z - c.z) ** 2)
        if (d <= 15).any():
            means.append(g.effect[d <= 15].mean())
    means = np.array(means)
    t = means.mean() / (np.sqrt(means.std(ddof=1) ** 2 + 0.3 ** 2) / np.sqrt(len(means)))
    assert c.n_subjects == len(means) and np.isclose(c.t, t) and np.isclose(c["mean"], means.mean())
    assert np.isnan(res.centres.p_fwe).all() and not np.isfinite(res.t_crit)


def test_the_grid_statistic_at_the_centres_is_the_centres_statistic():
    from seegma.stats import searchlight_signflip, searchlight_t

    E = _effects()
    res = searchlight_signflip(E, n_perms=50)
    t, n = searchlight_t(E, res.centres[["x", "y", "z"]].to_numpy(), res.radius, res.sd_floor, res.min_subjects)
    assert np.allclose(t, res.centres.t) and (n == res.centres.n_subjects).all()


def test_a_planted_effect_is_found_where_it_is_and_nowhere_else():
    from seegma.stats import searchlight_signflip

    res = searchlight_signflip(_effects(), n_perms=500, seed=1)
    C = res.centres
    dist = np.hypot(C.x - 50, C.y + 25)
    assert (C.p_fwe[dist < 10] < 0.05).mean() > 0.5
    assert (C.p_fwe[dist > 40] >= 0.05).all()
    assert np.isclose(res.t_crit, C.t[C.p_fwe < 0.05].abs().min())


def test_few_patients_enumerate_every_sign_pattern_and_respect_the_floor():
    from seegma.stats import searchlight_signflip, signflip_floor

    res = searchlight_signflip(_effects(n_subjects=6, amplitude=3), min_subjects=4, n_perms=5000)
    assert res.exact and len(res.null_max) == 2 ** 6
    assert res.centres.p_fwe.min() >= signflip_floor(6) - 1e-12


def test_patterns_follow_the_list_of_subjects_given():
    """A sub-table tested with the whole study's list of patients gets the same draws as the study."""
    from seegma.stats import searchlight_signflip

    E = _effects()
    sub = E[E.subject != "P03"]
    everyone = sorted(E.subject.unique())
    a = searchlight_signflip(sub, n_perms=200, seed=4, subjects=everyone)
    b = searchlight_signflip(sub, n_perms=200, seed=4)
    assert np.allclose(a.centres.t, b.centres.t)                 # same statistic
    assert a.null_max.shape == b.null_max.shape == (200,)
    assert not np.allclose(a.null_max, b.null_max)               # other patterns: P03's column is drawn too


def test_rows_without_position_or_effect_are_left_out_and_columns_are_checked():
    from seegma.stats import searchlight_signflip

    E = _effects()
    E.loc[[0, 5], "effect"] = np.nan
    E.loc[[9], "x"] = np.nan
    assert len(searchlight_signflip(E, n_perms=0).centres) == len(E) - 3
    with pytest.raises(ValueError, match="missing column"):
        searchlight_signflip(E.drop(columns="z"))
    with pytest.raises(ValueError, match="no centre"):
        searchlight_signflip(E, min_subjects=50, n_perms=0)


@pytest.mark.slow
def test_the_family_wise_error_holds_its_level_on_noise():
    from seegma.stats import searchlight_signflip

    hits = [searchlight_signflip(_effects(n_subjects=10, n_channels=15, amplitude=0, seed=s), n_perms=200,
                                 seed=s).centres.p_fwe.min() < 0.05 for s in range(300)]
    rate = np.mean(hits)
    assert 0.015 < rate < 0.09, rate


# --------------------------------------------------------------------------- maps

def test_slice_figure_renders_every_orientation(tmp_path):
    pytest.importorskip("nilearn")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from seegma.viz import slice_figure

    E = _effects(both_sides=True)
    atlas = _atlas()
    for axis, level in (("z", 8), ("coronal", -24), ("x", 48)):
        fig, res = slice_figure([("a", E, 4), ("b", E.assign(effect=-E.effect), 4)], axis, level, atlas=atlas,
                                regions={"auditory": ["A1"]}, n_perms=100)
        assert len(fig.axes) == 1 + 2 + 2                 # overview, two maps, two colour bars
        assert np.isclose(res[1].centres.t, -res[0].centres.t).all()
        fig.savefig(tmp_path / f"{axis}.png", dpi=60)
        plt.close(fig)
    with pytest.raises(ValueError, match="sagittal level"):
        slice_figure([("a", E, 4)], "x", -48, n_perms=0)


def test_the_regions_box_frames_them_and_fold_brings_the_left_over():
    pytest.importorskip("nibabel")
    from seegma.viz import region_box

    atlas = _atlas()
    h0, h1, v0, v1 = region_box(atlas, {"A1": ["A1"]}, "z", 8, fold="right", margin=0)
    assert (h0, v0) == (40.0, -34.0) and 54 <= h1 <= 56 and -16 <= v1 <= -14
    h0, h1, _, _ = region_box(atlas, {"A1": ["A1"]}, "z", 8, fold=None, margin=0)
    assert h0 == -56.0 and h1 >= 54                       # both cubes, on their own sides


def test_region_names_match_with_or_without_their_hemisphere():
    nib = pytest.importorskip("nibabel")
    from seegma.viz import region_masks

    vol = np.zeros((3, 3, 3), np.int16)
    vol[0, 0, 0], vol[1, 1, 1], vol[2, 2, 2] = 1, 2, 3
    atlas = (nib.Nifti1Image(vol, np.eye(4)), {1: "Insula_L", 2: "Insula_R", 3: "L_A1"})
    masks, _ = region_masks(atlas, {"insula": ["Insula"], "left insula": ["Insula_L"], "by value": [3]})
    assert [int(m.sum()) for m in masks.values()] == [2, 1, 1]
    with pytest.raises(ValueError, match="no label"):
        region_masks(atlas, {"x": ["Heschl"]})


def test_the_significance_outline_comes_only_with_a_test():
    pytest.importorskip("nilearn")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from seegma.stats import searchlight_signflip
    from seegma.viz import searchlight_slice

    E = _effects(amplitude=2)
    res = searchlight_signflip(E, n_perms=200)
    assert np.isfinite(res.t_crit)
    counts = []
    for r in (None, res):
        fig, ax = plt.subplots()
        searchlight_slice(ax, E, "z", 8, box=(20, 70, -50, 30), result=r, vlim=6)
        counts.append(len(ax.collections))                # the channels' dots, then the outline
        plt.close(fig)
    assert counts[1] == counts[0] + 1


def test_the_template_sits_on_voxel_centres():
    pytest.importorskip("nilearn")
    from seegma.viz import head_box, mni_template
    from seegma.viz.slices import _slice

    _, aff = mni_template()
    _, ext = _slice("z", 8)
    assert ext[0] == aff[0, 3] - 0.5 and ext[2] == aff[1, 3] - 0.5
    h0, h1, v0, v1 = head_box("z", 8, margin=0)
    assert abs(h0 + h1) <= 2 and v0 < -100 and v1 > 60    # the head, centred on the midline
