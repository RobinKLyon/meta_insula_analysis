"""
A statistic drawn as a continuous map on one slice of the MNI template, zoomed on any region.

A glass brain (:func:`seegma.viz.brain_values_2d`) puts one dot per channel: the dots read as
channels, hundreds of them hide the anatomy, and an effect that spans several patients' channels has
no shape. Here the statistic is computed on a grid in the plane of the slice and drawn over the
template, so the anatomy shows through:

- :func:`template_slice` draws the MNI152 template at any level of an axial (``"z"``), coronal
  (``"y"``) or sagittal (``"x"``) slice, right hemisphere on the right;
- :func:`searchlight_slice` draws the searchlight of :mod:`seegma.stats.searchlight` on a grid in
  that plane: each patient's channels within `radius` mm averaged, the t across patients, fading
  out below ``|t| = 1``, the family-wise significant area outlined in black and the recorded
  channels near the plane as grey dots;
- :func:`region_outlines` draws the outlines of any regions of any atlas in MNI space (HCP-MMP1,
  Julich-Brain, AAL3, ..., as :mod:`seegma.localisation.labels` loads them), projected over a slab
  around the slice, and :func:`region_box` gives the box that frames them;
- :func:`slice_figure` puts one or several maps side by side, zoomed on the box, beside the whole
  slice with the box drawn on it.

The template is the MNI152 2009 T1 that nilearn ships (no download). Channel positions and the atlas
must be in the same MNI space; a map on a template is a summary of where effects are, never a
localisation (report the labels in each patient's own space for that).

Provenance: ``pink_absence`` ``analysis/figures/searchlight_maps.py`` (Fig. 4d of the paper: an
axial slice at z = 8 mm zoomed on the insula, frontal operculum and auditory cortex), generalised to
any slice, box, atlas and regions. Two drawing details changed: the template and the map are placed
on voxel centres (they were 0.5 mm off), and atlas voxels outside the box are left out instead of
being piled on its edges.
"""

from __future__ import annotations

import re

import numpy as np

#: The axis normal to each orientation, and the in-plane axes (horizontal, vertical) it is drawn on.
PLANES = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}
ORIENTATION = {"x": "sagittal", "y": "coronal", "z": "axial"}
_INDEX = {"x": 0, "y": 1, "z": 2}

#: The regions of pink_absence's figure, as HCP-MMP1 areas (without the hemisphere prefix).
HCP_PERISYLVIAN = {"insula": ["AAIC", "AVI", "MI", "PoI1", "PoI2", "Ig"],
                   "early auditory": ["A1", "LBelt", "MBelt", "PBelt", "RI"],
                   "frontal operculum/IFG": ["FOP1", "FOP2", "FOP3", "FOP4", "FOP5", "44", "45"]}
HCP_PERISYLVIAN_COLORS = {"insula": "#d98cb3", "early auditory": "#9fb8d9",
                          "frontal operculum/IFG": "#f2c78c"}

MM = 1 / 25.4
_TEMPLATE = {}


def _axis(axis):
    names = {"sagittal": "x", "coronal": "y", "axial": "z"}
    a = names.get(axis, axis)
    if a not in PLANES:
        raise ValueError(f"axis: 'x', 'y', 'z' (or sagittal, coronal, axial), not {axis!r}")
    return a


def mni_template(template=None):
    """``(array, affine)`` of the template, NaN outside the head. `template` is None for nilearn's
    MNI152 T1 at 1 mm (cached), or any NIfTI image or path in MNI space."""
    import nibabel as nib
    if template is None and "mni152" in _TEMPLATE:
        return _TEMPLATE["mni152"]
    if template is None:
        from nilearn import datasets
        img = datasets.load_mni152_template(resolution=1)
    else:
        img = nib.load(template) if isinstance(template, (str, bytes)) or hasattr(template, "__fspath__") \
            else template
    A = np.asarray(img.dataobj, float)
    if not np.allclose(img.affine[:3, :3], np.diag(np.diag(img.affine[:3, :3]))) or (np.diag(img.affine)[:3] <= 0).any():
        raise ValueError("template: an affine with a positive diagonal (RAS, no rotation) is needed")
    out = (np.where(A > np.percentile(A[A > 0], 1), A, np.nan), img.affine)
    if template is None:
        _TEMPLATE["mni152"] = out
    return out


def _slice(axis, level, template=None):
    """(2-D slice, rows = vertical axis, extent on voxel edges) of the template at `level` mm."""
    T, aff = mni_template(template)
    ai, (h, v) = _INDEX[axis], PLANES[axis]
    k = int(round((level - aff[ai, 3]) / aff[ai, ai]))
    if not 0 <= k < T.shape[ai]:
        raise ValueError(f"{axis} = {level} mm is outside the template")
    sl = np.take(T, k, axis=ai)                             # (h, v) in the order of the remaining axes
    sl = sl.T
    ext = [aff[h, 3] - aff[h, h] / 2, aff[h, 3] + (T.shape[h] - 0.5) * aff[h, h],
           aff[v, 3] - aff[v, v] / 2, aff[v, 3] + (T.shape[v] - 0.5) * aff[v, v]]
    return sl, ext


def head_box(axis="z", level=0.0, template=None, margin=5.0):
    """``(h0, h1, v0, v1)``: the extent of the head in that slice, plus `margin` mm.

    >>> from seegma.viz import head_box
    >>> head_box("z", 8)
    (-77.0, 77.0, -111.0, 78.0)
    """
    axis = _axis(axis)
    sl, ext = _slice(axis, level, template)
    rows, cols = np.nonzero(np.isfinite(sl))
    _, aff = mni_template(template)
    h, v = PLANES[axis]
    hs = ext[0] + aff[h, h] / 2 + cols * aff[h, h]
    vs = ext[2] + aff[v, v] / 2 + rows * aff[v, v]
    return (float(np.floor(hs.min() - margin)), float(np.ceil(hs.max() + margin)),
            float(np.floor(vs.min() - margin)), float(np.ceil(vs.max() + margin)))


def template_slice(ax, axis="z", level=0.0, box=None, template=None, alpha=1.0):
    """Draw the template's slice at `level` mm on `ax`, framed on `box` ``(h0, h1, v0, v1)`` in mm
    (the in-plane axes: x and y for an axial slice, x and z coronal, y and z sagittal), or on the
    whole head. Right on the right, anterior on the right of a sagittal slice. Returns `ax`.

    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from seegma.viz import template_slice
    >>> fig, ax = plt.subplots()
    >>> _ = template_slice(ax, "coronal", 18, box=(18, 70, -28, 36))
    >>> [float(v) for v in ax.get_xlim() + ax.get_ylim()]
    [18.0, 70.0, -28.0, 36.0]
    >>> plt.close(fig)
    """
    import matplotlib
    axis = _axis(axis)
    sl, ext = _slice(axis, level, template)
    T, _ = mni_template(template)
    cmap = matplotlib.colormaps["Greys_r"].with_extremes(bad="white")
    ax.imshow(sl, origin="lower", cmap=cmap, extent=ext, vmin=np.nanpercentile(T, 0.5),
              vmax=np.nanpercentile(T, 99.8), alpha=alpha, interpolation="nearest")
    b = head_box(axis, level, template) if box is None else box
    ax.set_xlim(b[0], b[1])
    ax.set_ylim(b[2], b[3])
    ax.set_aspect("equal")
    return ax


def plane_grid(axis, level, box, step=1.0):
    """``(ga, gb, P)``: the grid of the box in the plane, every `step` mm; P holds the MNI points,
    ``(len(gb), len(ga), 3)``."""
    axis = _axis(axis)
    h0, h1, v0, v1 = box
    ga, gb = np.arange(h0, h1 + step / 2, step), np.arange(v0, v1 + step / 2, step)
    A, B = np.meshgrid(ga, gb)
    P = np.zeros(A.shape + (3,))
    h, v = PLANES[axis]
    P[..., h], P[..., v], P[..., _INDEX[axis]] = A, B, level
    return ga, gb, P


def _strip_hemisphere(name):
    return re.sub(r"^(L|R|lh|rh|Left|Right)[_\-. ]|[_\-. ](L|R|lh|rh|Left|Right|left|right)$", "", str(name))


def region_masks(atlas, regions):
    """``({region: boolean volume}, affine)`` from an atlas in MNI space.

    `atlas` is ``(image, labels)`` as the loaders of :mod:`seegma.localisation.labels` return them
    (``load_hcp_mmp1_volume``, ``load_julich_mpm``, ``load_aal3``: an image or a path, and
    ``{value: name}``), or an image alone when the regions are given by value. `regions` maps a name
    to a list of label names or values; a name matches with or without its hemisphere marker
    (``L_A1`` and ``R_A1`` for ``A1``, ``Insula_L`` for ``Insula``), so a region covers both
    hemispheres unless its names say otherwise.

    >>> import numpy as np, nibabel as nib
    >>> from seegma.viz import region_masks
    >>> vol = np.zeros((4, 4, 4), np.int16); vol[0, 0, 0], vol[3, 3, 3], vol[1, 1, 1] = 1, 1001, 2
    >>> atlas = (nib.Nifti1Image(vol, np.eye(4)), {1: "L_A1", 1001: "R_A1", 2: "L_MI"})
    >>> masks, _ = region_masks(atlas, {"auditory": ["A1"], "left MI": ["L_MI"]})
    >>> int(masks["auditory"].sum()), int(masks["left MI"].sum())
    (2, 1)
    """
    import nibabel as nib
    img, labels = atlas if isinstance(atlas, tuple) else (atlas, {})
    img = nib.load(img) if isinstance(img, (str, bytes)) or hasattr(img, "__fspath__") else img
    data = np.asarray(img.dataobj).astype(int)
    out = {}
    for region, names in regions.items():
        values = set()
        for n in names:
            if isinstance(n, (int, np.integer)):
                values.add(int(n))
                continue
            values |= {v for v, lab in labels.items() if lab == n or _strip_hemisphere(lab) == n}
        if not values:
            raise ValueError(f"region {region!r}: no label of the atlas matches {list(names)}")
        out[region] = np.isin(data, sorted(values))
    return out, img.affine


def _fold(x, fold):
    if fold is None:
        return x
    if fold not in ("right", "left"):
        raise ValueError(f"fold: 'right', 'left' or None, not {fold!r}")
    return np.abs(x) if fold == "right" else -np.abs(x)


def _projection(mask, affine, axis, level, slab, ga, gb, fold):
    """Max-projection of a mask over ``level ± slab`` mm onto the grid (ga, gb), filled and closed."""
    import nibabel as nib
    from scipy import ndimage
    xyz = nib.affines.apply_affine(affine, np.argwhere(mask))
    xyz[:, 0] = _fold(xyz[:, 0], fold)
    ai, (h, v) = _INDEX[axis], PLANES[axis]
    xyz = xyz[np.abs(xyz[:, ai] - level) <= slab]
    step = ga[1] - ga[0]
    ia = np.rint((xyz[:, h] - ga[0]) / step).astype(int)
    ib = np.rint((xyz[:, v] - gb[0]) / step).astype(int)
    keep = (ia >= 0) & (ia < len(ga)) & (ib >= 0) & (ib < len(gb))
    img = np.zeros((len(gb), len(ga)), bool)
    img[ib[keep], ia[keep]] = True
    return ndimage.binary_closing(ndimage.binary_fill_holes(img), iterations=2)


def region_box(atlas, regions, axis="z", level=0.0, slab=10.0, fold=None, margin=8.0):
    """``(h0, h1, v0, v1)``: the box around the regions' voxels within ``level ± slab`` mm, in the
    plane, plus `margin` mm: the zoom that frames them. `atlas` and `regions` as in
    :func:`region_masks`; `fold` puts both hemispheres on one side, as the data.

    >>> import numpy as np, nibabel as nib
    >>> from seegma.viz import region_box
    >>> vol = np.zeros((10, 10, 10), np.int16); vol[7:9, 2:5, 4:6] = 1          # x 7-8, y 2-4, z 4-5 mm
    >>> region_box((nib.Nifti1Image(vol, np.eye(4)), {1: "R_A1"}), {"auditory": ["A1"]}, "z", 5, margin=2)
    (5.0, 10.0, 0.0, 6.0)
    """
    axis = _axis(axis)
    masks, aff = region_masks(atlas, regions)
    import nibabel as nib
    ai, (h, v) = _INDEX[axis], PLANES[axis]
    pts = []
    for m in masks.values():
        xyz = nib.affines.apply_affine(aff, np.argwhere(m))
        xyz[:, 0] = _fold(xyz[:, 0], fold)
        pts.append(xyz[np.abs(xyz[:, ai] - level) <= slab])
    pts = np.concatenate(pts)
    if not len(pts):
        raise ValueError(f"no voxel of {list(regions)} within {slab} mm of {axis} = {level}")
    return (float(np.floor(pts[:, h].min() - margin)), float(np.ceil(pts[:, h].max() + margin)),
            float(np.floor(pts[:, v].min() - margin)), float(np.ceil(pts[:, v].max() + margin)))


def region_outlines(ax, atlas, regions, axis="z", level=0.0, slab=10.0, fold=None, colors=None, lw=1.1,
                    step=1.0, masks=None):
    """Draw each region's outline on `ax`: its voxels within ``level ± slab`` mm, projected onto the
    plane, holes filled. The outline covers the current limits of `ax` and runs off its edges where
    the region does. `colors` maps a region to a colour (default: :func:`seegma.viz.palette_for`);
    `masks` reuses the output of :func:`region_masks`. Returns ``{region: colour}`` for the regions
    present in the plane, to build a legend.

    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt, numpy as np, nibabel as nib
    >>> from seegma.viz import region_outlines
    >>> vol = np.zeros((10, 10, 10), np.int16); vol[2:8, 2:8, 3:7] = 1
    >>> fig, ax = plt.subplots(); _ = ax.set_xlim(0, 9), ax.set_ylim(0, 9)
    >>> region_outlines(ax, (nib.Nifti1Image(vol, np.eye(4)), {1: "L_X"}), {"X": ["X"]}, "z", 5, slab=2,
    ...                 colors={"X": "k"})
    {'X': 'k'}
    >>> plt.close(fig)
    """
    from .brain import palette_for
    axis = _axis(axis)
    masks, aff = region_masks(atlas, regions) if masks is None else masks
    colors = colors or palette_for(list(regions))
    (h0, h1), (v0, v1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    pad = 4 * step                                          # so that an outline runs off the edges
    box = (np.floor(h0) - pad, np.ceil(h1) + pad, np.floor(v0) - pad, np.ceil(v1) + pad)
    ga, gb, _ = plane_grid(axis, level, box, step)
    drawn = {}
    for r in regions:
        m2 = _projection(masks[r], aff, axis, level, slab, ga, gb, fold)
        if m2.any():
            ax.contour(ga, gb, m2.astype(float), levels=[0.5], colors=[colors[r]], linewidths=lw, zorder=4)
            drawn[r] = colors[r]
    ax.set_xlim(h0, h1)
    ax.set_ylim(v0, v1)
    return drawn


def _norm(vlim, t):
    import matplotlib
    if vlim is None:
        v = float(np.nanpercentile(np.abs(t), 99)) if np.isfinite(t).any() else 1.0
        vlim = (-v, v)
    elif np.isscalar(vlim):
        vlim = (-float(vlim), float(vlim))
    return matplotlib.colors.Normalize(*vlim)


def searchlight_slice(ax, effects, axis="z", level=0.0, box=None, result=None, radius=15.0, min_subjects=8,
                      sd_floor="median", vlim=None, cmap="RdBu_r", fade=(1.0, 1.5), max_alpha=0.85,
                      channels=None, channel_slab=10.0, step=1.0, template=True, template_alpha=0.9):
    """Draw the searchlight t of `effects` on the slice ``axis = level`` mm, within `box`.

    `effects` is the table of :func:`seegma.stats.searchlight_signflip` (one row per channel:
    subject, x, y, z, effect). `result` is that function's output on the same table: its
    ``sd_floor``, ``radius`` and ``min_subjects`` are used, and the points whose |t| reaches its
    ``t_crit`` are outlined in black (family-wise significant). Without `result`, the statistic is
    computed with `radius`, `min_subjects` and `sd_floor` and nothing is outlined: a map, no test.

    The map fades in from ``|t| = fade[0]`` to full colour ``fade[1]`` above it (at `max_alpha`),
    so that the template shows where nothing happens. `vlim` is a number (symmetric limits), a pair
    ``(lo, hi)`` (with ``lo >= 0``, only positive values are drawn: an above-chance map), or None
    (99th percentile of |t|). Grey dots are the channels within `channel_slab` mm of the plane
    (`channels`: a table with x, y, z; default the rows of `effects`). Returns ``(ax, mappable)``,
    the mappable for a colour bar.

    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt, numpy as np, pandas as pd
    >>> from seegma.stats import searchlight_signflip
    >>> from seegma.viz import searchlight_slice
    >>> rng = np.random.default_rng(0)
    >>> E = pd.DataFrame([dict(subject=f"P{s}", channel=f"C{c}", x=rng.uniform(30, 60),
    ...                        y=rng.uniform(-40, 20), z=rng.uniform(-5, 20))
    ...                   for s in range(12) for c in range(25)])
    >>> E["effect"] = np.exp(-((E.x - 50) ** 2 + (E.y + 25) ** 2) / 200) + rng.normal(0, 0.4, len(E))
    >>> res = searchlight_signflip(E, n_perms=500, seed=0)
    >>> fig, ax = plt.subplots()
    >>> ax, sm = searchlight_slice(ax, E, "z", 8, box=(20, 70, -50, 30), result=res, vlim=5)
    >>> _ = fig.colorbar(sm, ax=ax, label="t across patients")
    >>> plt.close(fig)
    """
    import matplotlib
    from ..stats.searchlight import searchlight_signflip, searchlight_t
    axis = _axis(axis)
    if result is None:
        result = searchlight_signflip(effects, radius, min_subjects, sd_floor, n_perms=0)
    box = head_box(axis, level) if box is None else tuple(float(b) for b in box)
    if template:
        template_slice(ax, axis, level, box, alpha=template_alpha)
    ga, gb, P = plane_grid(axis, level, box, step)
    t, _ = searchlight_t(effects, P, result.radius, result.sd_floor, result.min_subjects)
    norm = _norm(vlim, t)
    two_sided = norm.vmin < 0
    shown = np.nan_to_num(np.abs(t) if two_sided else np.clip(t, 0, None))
    rgba = matplotlib.colormaps[cmap](norm(np.nan_to_num(t)))
    rgba[..., 3] = np.where(np.isfinite(t), np.clip((shown - fade[0]) / fade[1], 0, 1) * max_alpha, 0)
    ax.imshow(rgba, origin="lower", extent=[ga[0] - step / 2, ga[-1] + step / 2, gb[0] - step / 2,
                                            gb[-1] + step / 2], interpolation="bilinear", zorder=2)
    ch = effects if channels is None else channels
    if "channel" in ch.columns and "subject" in ch.columns:
        ch = ch.drop_duplicates(["subject", "channel"])
    xyz = ch[["x", "y", "z"]].to_numpy(float)
    h, v = PLANES[axis]
    near = np.abs(xyz[:, _INDEX[axis]] - level) <= channel_slab
    ax.scatter(xyz[near, h], xyz[near, v], s=1.2, color="0.35", alpha=0.5, lw=0, zorder=3)
    if np.isfinite(result.t_crit):
        m = np.nan_to_num(np.abs(t)) >= result.t_crit
        if m.any():
            ax.contour(ga, gb, m.astype(float), levels=[0.5], colors="k", linewidths=1.0, zorder=5)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    return ax, matplotlib.cm.ScalarMappable(norm, cmap)


def zoom_box(fig, ax_from, ax_to, box):
    """Draw `box` dashed on `ax_from` (the whole slice) and join its right corners to the left
    corners of `ax_to` (the zoomed map, placed to its right)."""
    from matplotlib.patches import ConnectionPatch, Rectangle
    h0, h1, v0, v1 = box
    ax_from.add_patch(Rectangle((h0, v0), h1 - h0, v1 - v0, fill=False, ls="--", lw=0.8, color="k", zorder=6))
    for (xa, ya), (xb, yb) in (((h1, v1), (0, 1)), ((h1, v0), (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax_from.transData, xyB=(xb, yb),
                                       coordsB=ax_to.transAxes, ls="--", lw=0.6, color="k"))


def slice_figure(maps, axis="z", level=0.0, box=None, atlas=None, regions=None, colors=None, fold="right",
                 overview=True, results=None, channels=None, radius=15.0, min_subjects=8, sd_floor="median",
                 n_perms=5000, seed=0, slab=10.0, channel_slab=10.0, panel_height=56.0, margin=8.0,
                 cbar_label="t across patients", fontsize=6.2):
    """One or several searchlight maps side by side on one slice, zoomed on `box`, beside the whole
    slice with the box on it, a colour bar under each map and one legend.

    `maps` is a list of ``(title, effects, vlim)``, one table per map (see
    :func:`searchlight_slice`). `fold` (``"right"``, ``"left"`` or None) puts both hemispheres on
    one side, in the data and in the outlines; on a sagittal slice, `level` must then be on that
    side. `box` is ``(h0, h1, v0, v1)`` in mm, ``"head"`` for the whole slice, or None: the
    regions' box (:func:`region_box` with `margin`) when there are regions, else the whole head.
    `atlas` and `regions` (with `colors`) add the outlines of :func:`region_outlines`.
    Each map is tested with :func:`seegma.stats.searchlight_signflip` (`radius`, `min_subjects`,
    `sd_floor`, `n_perms`, `seed`, the patients of all the maps in one order) unless its `results`
    are given; ``n_perms=0`` draws the maps without a test. The figure is laid out in mm, each map
    `panel_height` high and as wide as the box. Returns ``(figure, results)``.

    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt, numpy as np, pandas as pd
    >>> from seegma.viz import slice_figure
    >>> rng = np.random.default_rng(0)
    >>> E = pd.DataFrame([dict(subject=f"P{s}", channel=f"C{c}", x=rng.choice([-1, 1]) * rng.uniform(30, 60),
    ...                        y=rng.uniform(-40, 20), z=rng.uniform(-5, 20))
    ...                   for s in range(12) for c in range(25)])
    >>> E["effect"] = np.exp(-((abs(E.x) - 50) ** 2 + (E.y + 25) ** 2) / 200) + rng.normal(0, 0.4, len(E))
    >>> fig, res = slice_figure([("simulated", E, 5)], "z", 8, box=(18, 70, -48, 40), n_perms=200)
    >>> len(fig.axes), int((res[0].centres.p_fwe < 0.05).sum()) > 0
    (3, True)
    >>> plt.close(fig)
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from ..stats.searchlight import searchlight_signflip
    axis = _axis(axis)
    if fold is not None and axis == "x" and np.sign(level) != (1 if fold == "right" else -1):
        raise ValueError(f"fold={fold!r}: a sagittal level on the {fold} (x = {level} mm is not)")
    tables = [e.assign(x=_fold(e.x.to_numpy(float), fold)) for _, e, _ in maps]
    ch = channels if channels is not None else pd.concat(tables)
    ch = ch.assign(x=_fold(ch.x.to_numpy(float), fold))
    masks = region_masks(atlas, regions) if atlas is not None and regions else None
    if box is None:
        box = region_box(atlas, regions, axis, level, slab, fold, margin) if masks else "head"
    if isinstance(box, str):
        if box != "head":
            raise ValueError(f"box: (h0, h1, v0, v1), 'head' or None, not {box!r}")
        box = head_box(axis, level)
    if results is None:
        subjects = sorted(set().union(*[set(e.subject) for e in tables]))
        results = [searchlight_signflip(e, radius, min_subjects, sd_floor, n_perms, seed, subjects=subjects)
                   for e in tables]

    n = len(maps)
    bw, bh = box[1] - box[0], box[3] - box[2]
    ph, pw = panel_height, panel_height * bw / bh
    ov = head_box(axis, level) if overview else None
    oh = 0.75 * ph if overview else 0.0
    ow = oh * (ov[1] - ov[0]) / (ov[3] - ov[2]) if overview else 0.0
    left, gap_ov, gap, right = 2.0, (12.0 if overview else 0.0), 6.0, 2.0
    top, cb_gap, cb_h, below_cb, legend_h = 11.0, 3.0, 2.4, 9.0, 10.0
    W = left + ow + gap_ov + n * pw + (n - 1) * gap + right
    H = legend_h + below_cb + cb_h + cb_gap + ph + top
    fig = plt.figure(figsize=(W * MM, H * MM))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    y_map = legend_h + below_cb + cb_h + cb_gap
    ax0 = None
    if overview:
        ax0 = fig.add_axes(rect(left, y_map + (ph - oh) / 2, ow, oh))
        template_slice(ax0, axis, level, ov)
        ax0.set_axis_off()
        ax0.set_title(f"{ORIENTATION[axis].capitalize()}, {axis} = {level:g}", fontsize=fontsize + 0.1)
    drawn = {}
    for j, ((title, _, vlim), E, res) in enumerate(zip(maps, tables, results)):
        x = left + ow + gap_ov + j * (pw + gap)
        ax = fig.add_axes(rect(x, y_map, pw, ph))
        _, sm = searchlight_slice(ax, E, axis, level, box, res, vlim=vlim, channels=ch,
                                  channel_slab=channel_slab)
        if masks:
            drawn.update(region_outlines(ax, atlas, regions, axis, level, slab, fold, colors, masks=masks))
        ax.set_title(title, fontsize=fontsize)
        if ax0 is not None and j == 0:
            zoom_box(fig, ax0, ax, box)
        cax = fig.add_axes(rect(x, legend_h + below_cb, pw, cb_h))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=fontsize - 1.2)
        cb.set_label(cbar_label, fontsize=fontsize - 0.9)
    handles = [Patch(facecolor="none", edgecolor=c, label=r) for r, c in drawn.items()]
    if any(np.isfinite(r.t_crit) or len(r.null_max) for r in results):
        handles.append(Line2D([], [], color="k", lw=1.0, label="family-wise significant (sign flip, max over centres)"))
    handles.append(Line2D([], [], marker="o", ls="", color="0.35", ms=2,
                          label=f"recorded channels ({axis} ± {channel_slab:g} mm)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=fontsize - 1,
               bbox_to_anchor=(0.5, 0.0))
    return fig, results
