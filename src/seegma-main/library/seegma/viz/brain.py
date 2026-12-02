"""
Brain renderings of per-channel results, in 2D and 3D.

Every plot comes in a matched pair, so switching between a fast 2D projection
and a 3D surface is a one-word change:

===========================  =============================  ==================
what                         2D (nilearn glass brain)       3D (MNE + PyVista)
===========================  =============================  ==================
continuous statistic         :func:`brain_values_2d`        :func:`brain_values_3d`
categorical groups           :func:`brain_groups_2d`        :func:`brain_groups_3d`
compact layout               :func:`brain_groups_2d_compact`  --
===========================  =============================  ==================

:func:`brain_values` and :func:`brain_groups` dispatch on ``mode="2d"|"3d"`` if
you would rather pass the choice as an argument.

**Which to use.** The 2D glass brain needs nothing but nilearn, renders in a
second, and composes into a multi-panel figure — it is the one to reach for
while working, and usually the one that ends up in a supplementary figure. The
3D surface looks better and shows depth, but needs PyVista, a working GL
context, and a one-off ~700 MB fsaverage download, none of which survive a bare
cluster node. Use it for a main figure, on a machine you control.

**Both are projections onto a template.** Depth contacts are inside the brain,
so a glass brain stacks several shafts on top of one another and a surface
render pins them to the nearest cortex. Read either as a summary of where
effects are, never as a localisation; for that, report anatomical labels.

Provenance: the 2D functions come from ``bimodal_confidence/scripts/
ieeg_metamosquito/figures/brain_plots.py`` and the calling layer around it in
that project's ``figure_panels.py``. The 3D functions follow
``metachange/analysis/patient/seeg/anatomy_utils.py``: ``mne.viz.Brain`` on
fsaverage with PyVista off-screen, foci split by hemisphere on the sign of x,
four viewpoints captured and tiled into one matplotlib figure.
"""

from __future__ import annotations

import numpy as np

#: nilearn's four-projection row: left sagittal, coronal, right sagittal, axial.
DISPLAY_MODE = "lyrz"

#: Curated categorical palette, in a fixed order. Mutually distinct and
#: colourblind-aware, and deliberately containing **no grey** — grey is the
#: all-channel backdrop, and a grey group marker disappears into it. Brown and
#: muddy dark red are avoided for the same legibility reason.
PALETTE = ["#4477AA", "#66CCEE", "#EE6677", "#EE7733", "#AA3377", "#228833",
           "#DDCC77", "#EE3377", "#882255", "#999933", "#009988", "#8833AA",
           "#CC6677", "#117733", "#CCBB44", "#DDAA33", "#33BBEE", "#AA4499",
           "#44AA99"]

#: Left and right hemispheres of one region share a hue and differ in alpha, so
#: a legend stays at one entry per region instead of two.
LEFT_ALPHA, RIGHT_ALPHA = 1.00, 0.55


def palette_for(labels, palette=PALETTE):
    """Deterministic ``{label: colour}`` for a set of group labels.

    Assignment follows sorted order, so the same labels get the same colours in
    every figure of a paper without anyone maintaining a dictionary. Cycles if
    there are more labels than colours.

    >>> from seegma.viz import palette_for
    >>> palette_for(["insula", "amygdala", "insula"])                # by sorted label: the same colours in every figure
    {'amygdala': '#4477AA', 'insula': '#66CCEE'}
    """
    uniq = sorted(dict.fromkeys(labels))
    return {lab: palette[i % len(palette)] for i, lab in enumerate(uniq)}


def hemisphere_alpha(side):
    """Alpha for a hemisphere label: ``"L"``/``"left"`` opaque, right faded.

    >>> from seegma.viz import hemisphere_alpha
    >>> hemisphere_alpha("L") > hemisphere_alpha("R")
    True
    """
    s = str(side).strip().lower()
    return LEFT_ALPHA if s in ("l", "left", "lh") else RIGHT_ALPHA


def bipolar_midpoints(ch_names, contact_coords):
    """MNI coordinates for bipolar channels, as the midpoint of their contacts.

    `contact_coords` maps a *contact* name (``"A1"``) to xyz. Channel names are
    parsed with :func:`seegma.stats.adjacency.parse_bipolar`, so the same
    convention holds. A channel whose name does not parse, or either of whose
    contacts is missing, gets ``nan`` rather than a guess.

    >>> from seegma.viz import bipolar_midpoints
    >>> contacts = {"A1": (-40.0, -20.0, 10.0), "A2": (-44.0, -20.0, 10.0), "A3": (-48.0, -20.0, 10.0)}
    >>> bipolar_midpoints(["A1-A2", "A2-A3", "A3-A4"], contacts).tolist()       # A4 is not in the table: NaN, not a guess
    [[-42.0, -20.0, 10.0], [-46.0, -20.0, 10.0], [nan, nan, nan]]
    """
    from ..stats.adjacency import parse_bipolar

    out = np.full((len(ch_names), 3), np.nan)
    for i, ch in enumerate(ch_names):
        p = parse_bipolar(ch)
        if p is None:
            continue
        shaft, lo, hi = p
        a, b = contact_coords.get(f"{shaft}{lo}"), contact_coords.get(f"{shaft}{hi}")
        if a is not None and b is not None:
            out[i] = (np.asarray(a, float) + np.asarray(b, float)) / 2.0
    return out


def group_marker_specs(coords, groups, show=None, ring=None, colors=None,
                       accent_color=None, sides=None, size_effect=None,
                       base_size=16, ring_size=90):
    """Build ``(grey, colored, ringed)`` specs for :func:`brain_groups_2d`.

    Parameters
    ----------
    coords : ``(n_channels, 3)`` MNI coordinates. All of them form the grey
        backdrop, so the reader sees the whole montage that was tested.
    groups : ``(n_channels,)`` group label per channel (a region, a cluster).
    show : groups to draw as filled markers; defaults to every group.
    ring : groups to ring. One ring per group **centroid**, not around every
        channel, which stays legible when a region has 30 contacts.
    colors : explicit ``{group: colour}``; defaults to :func:`palette_for`.
    accent_color : single colour for every shown group, overriding `colors`.
        Use when the figure's message is "these regions", not "which region".
    sides : optional ``(n_channels,)`` hemisphere labels. When given, a group is
        split by hemisphere: both sides keep the group's hue and are separated
        by alpha, and each side gets **its own** ring. Without this a bilateral
        group's centroid lands on the midline, which is nowhere — so pass
        `sides` whenever a group can span hemispheres.
    size_effect : optional ``{group: value in 0..1}`` scaling marker size
        between 0.6x and 1.5x `base_size`, for showing effect magnitude
        without a second colour scale.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.viz import group_marker_specs
    >>> rng = np.random.default_rng(0)
    >>> coords = np.c_[rng.uniform(-60, 60, 30), rng.uniform(-80, 60, 30), rng.uniform(-30, 60, 30)]    # 30 channels, MNI (mm)
    >>> groups = np.array(["insula"] * 8 + ["amygdala"] * 6 + ["other"] * 16)
    >>> grey, colored, ringed = group_marker_specs(coords, groups, show=["insula", "amygdala"], ring=["insula"])
    >>> grey.shape, len(colored), len(ringed), sorted(colored[0])            # every channel in grey, the two groups in colour, one ring
    ((30, 3), 2, 1, ['alpha', 'color', 'coords', 'label', 'size'])
    """
    coords = np.asarray(coords, float)
    groups = np.asarray(groups)
    sides = None if sides is None else np.asarray(sides)
    show = list(dict.fromkeys(groups)) if show is None else list(show)
    colors = colors or palette_for(groups)

    def _parts(g):
        """(mask, alpha) per hemisphere of group `g`, or one part if no sides."""
        m = groups == g
        if sides is None:
            return [(m, 0.9)]
        return [(m & (sides == sd), hemisphere_alpha(sd))
                for sd in dict.fromkeys(sides[m])]

    colored = []
    for g in show:
        size = base_size
        if size_effect and g in size_effect:
            size = base_size * (0.6 + 0.9 * float(size_effect[g]))
        for m, alpha in _parts(g):
            c = coords[m]
            c = c[np.all(np.isfinite(c), axis=1)]
            if len(c):
                colored.append({"coords": c, "color": accent_color or colors.get(g, "red"),
                                "size": size, "alpha": alpha, "label": str(g)})

    ringed = []
    for g in (ring or []):
        for m, _ in _parts(g):
            c = coords[m]
            c = c[np.all(np.isfinite(c), axis=1)]
            if len(c):
                ringed.append({"coords": c.mean(axis=0, keepdims=True), "color": "k",
                               "size": ring_size, "linewidth": 1.8})

    return coords[np.all(np.isfinite(coords), axis=1)], colored, ringed


def brain_groups_2d(coords_grey=None, colored=None, ringed=None,
                      display_mode=DISPLAY_MODE, figure=None, axes=None,
                      title=None, grey_size=5, black_bg=False, alpha=0.35,
                      title_size=9, edge_width=0.3):
    """Categorical glass-brain panel: grey backdrop, filled and ringed groups.

    Parameters
    ----------
    coords_grey : ``(N, 3)`` MNI coordinates for the faint all-channel backdrop.
    colored : list of dicts drawn as filled markers, each with ``coords`` and
        optionally ``color``, ``size``, ``alpha``.
    ringed : same schema, drawn as hollow rings so they flag a location without
        obscuring what is under them. May also take ``linewidth``.
    figure, axes : matplotlib Figure/Axes to draw into, for GridSpec composition.

    Notes
    -----
    Returns the nilearn display object, which has ``.axes``, ``.add_markers``
    and ``.savefig``.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import brain_groups_2d, group_marker_specs
    >>> rng = np.random.default_rng(0)
    >>> coords = np.c_[rng.uniform(-60, 60, 30), rng.uniform(-80, 60, 30), rng.uniform(-30, 60, 30)]    # 30 channels, MNI (mm)
    >>> groups = np.array(["insula"] * 8 + ["amygdala"] * 6 + ["other"] * 16)
    >>> grey, colored, ringed = group_marker_specs(coords, groups, show=["insula", "amygdala"], ring=["insula"])
    >>> display = brain_groups_2d(grey, colored, ringed, title="two regions")
    >>> type(display).__name__                                  # nilearn's glass brain: display.savefig(path)
    'LYRZProjector'
    >>> display.close()
    """
    from nilearn import plotting

    disp = plotting.plot_glass_brain(
        None, display_mode=display_mode, figure=figure, axes=axes, title=None,
        colorbar=False, black_bg=black_bg, alpha=alpha, annotate=True)
    _title(disp, title, title_size)

    if coords_grey is not None and len(coords_grey):
        grey = np.asarray(coords_grey, float)
        grey = grey[np.all(np.isfinite(grey), axis=1)]
        if len(grey):
            disp.add_markers(marker_coords=grey, marker_color="0.6",
                             marker_size=grey_size, alpha=0.3, linewidths=0)

    for spec in (colored or []):
        c = np.asarray(spec["coords"], float)
        c = c[np.all(np.isfinite(c), axis=1)]
        if not len(c):
            continue
        disp.add_markers(marker_coords=c, marker_color=spec.get("color", "red"),
                         marker_size=spec.get("size", 16),
                         alpha=spec.get("alpha", 0.9),
                         edgecolors="k", linewidths=edge_width)

    for spec in (ringed or []):
        c = np.asarray(spec["coords"], float)
        c = c[np.all(np.isfinite(c), axis=1)]
        if not len(c):
            continue
        disp.add_markers(marker_coords=c, marker_color="none",
                         marker_size=spec.get("size", 90),
                         edgecolors=spec.get("color", "k"),
                         linewidths=spec.get("linewidth", 1.8),
                         alpha=spec.get("alpha", 1.0))
    return disp


def brain_groups_2d_compact(figure, subplot_spec, coords_grey=None, colored=None,
                    ringed=None, title=None, hspace=0.05, **kwargs):
    """The same panel with the four views arranged 2x2 rather than in a row.

    Sagittals on top (``"lr"``), coronal and axial below (``"yz"``). Takes a
    GridSpec ``SubplotSpec`` and splits it internally, so it drops into a
    multi-panel figure where the four-in-a-row layout would be too wide.

    Returns ``(ax_top, ax_bottom)``.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import brain_groups_2d_compact, group_marker_specs
    >>> rng = np.random.default_rng(0)
    >>> coords = np.c_[rng.uniform(-60, 60, 30), rng.uniform(-80, 60, 30), rng.uniform(-30, 60, 30)]    # 30 channels, MNI (mm)
    >>> groups = np.array(["insula"] * 8 + ["amygdala"] * 6 + ["other"] * 16)
    >>> grey, colored, ringed = group_marker_specs(coords, groups, show=["insula"])
    >>> fig = plt.figure(figsize=(6, 5))
    >>> grid = fig.add_gridspec(1, 2)
    >>> top, bottom = brain_groups_2d_compact(fig, grid[0, 0], grey, colored, ringed, title="insula")     # the other cell stays free
    >>> type(top).__name__, type(bottom).__name__
    ('Axes', 'Axes')
    >>> plt.close(fig)
    """
    inner = subplot_spec.subgridspec(2, 1, hspace=hspace)
    ax_top = figure.add_subplot(inner[0])
    ax_bot = figure.add_subplot(inner[1])
    for ax, mode in ((ax_top, "lr"), (ax_bot, "yz")):
        brain_groups_2d(coords_grey=coords_grey, colored=colored, ringed=ringed,
                          figure=figure, axes=ax, title=None,
                          display_mode=mode, **kwargs)
    if title:
        ax_top.text(0.5, 1.08, title, transform=ax_top.transAxes, ha="center",
                    va="bottom", fontsize=12, fontweight="bold")
    return ax_top, ax_bot


def brain_values_2d(coords, values, significant=None, cmap="RdBu_r",
                       vlim=None, size=18, dim_size=5, dim_alpha=0.3,
                       dim_color="0.55", display_mode=DISPLAY_MODE, figure=None,
                       axes=None, title=None, colorbar=True, cbar_label=None,
                       black_bg=False, alpha=0.35, title_size=9, edge_width=0.3):
    """Channels coloured by a continuous statistic, with a colorbar.

    Parameters
    ----------
    coords : ``(n_channels, 3)`` MNI coordinates in mm. Rows containing ``nan``
        are dropped and counted on the returned display's ``n_dropped``.
    values : ``(n_channels,)`` statistic to colour by.
    significant : optional ``(n_channels,)`` boolean. Significant channels are
        drawn at `size` in the colormap; the rest at `dim_size` in a neutral
        `dim_color` — dimmed, not hidden, so the reader can see the whole
        montage that was tested and judge the coverage. They are deliberately
        *not* colour-mapped-and-faded: a value near zero maps to near-white in a
        diverging colormap, so fading it as well makes it invisible and the
        coverage information is lost. Pass ``dim_color=None`` to colour-map them
        anyway.
    vlim : colour limits; defaults to symmetric at the 99th percentile of
        ``|values|``, which suits a signed statistic. Pass an explicit range for
        an unsigned one such as AUC, and change `cmap` with it.

    Notes
    -----
    Markers are small and the coloured ones opaque with a thin dark edge, drawn
    in order of ``|value|`` so the strongest end on top: a glass brain stacks
    every shaft of a projection, and large semi-transparent markers blend into
    a mud in which neither the values nor the coverage can be read.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import brain_values_2d
    >>> rng = np.random.default_rng(0)
    >>> coords = np.c_[rng.uniform(-60, 60, 30), rng.uniform(-80, 60, 30), rng.uniform(-30, 60, 30)]    # 30 channels, MNI (mm)
    >>> t_values = rng.normal(0, 2.0, 30)
    >>> display = brain_values_2d(coords, t_values, significant=np.abs(t_values) > 2, vlim=(-5, 5), cbar_label="t")
    >>> type(display).__name__, display.n_dropped                  # no channel without coordinates here
    ('LYRZProjector', 0)
    >>> display.close()
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from nilearn import plotting

    coords = np.asarray(coords, float)
    values = np.asarray(values, float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must be (n_channels, 3), got {coords.shape}")
    if values.shape[0] != coords.shape[0]:
        raise ValueError(f"{values.size} values for {coords.shape[0]} channels")

    ok = np.all(np.isfinite(coords), axis=1) & np.isfinite(values)
    n_dropped = int((~ok).sum())
    coords, values = coords[ok], values[ok]
    sig = (np.ones(int(ok.sum()), bool) if significant is None
           else np.asarray(significant, bool)[ok])

    if vlim is None:
        v = float(np.nanpercentile(np.abs(values), 99)) if values.size else 1.0
        vlim = (-v, v) if v > 0 else (-1.0, 1.0)
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(*vlim), cmap=cmap)

    disp = plotting.plot_glass_brain(
        None, display_mode=display_mode, figure=figure, axes=axes, title=None,
        colorbar=False, black_bg=black_bg, alpha=alpha, annotate=True)
    _title(disp, title, title_size)

    # Colours are resolved to RGBA here rather than handed to nilearn as a
    # cmap + norm: add_markers forwards to scatter, and only an explicit RGBA
    # array is guaranteed to survive that hop unchanged across nilearn versions.
    if (~sig).any():
        disp.add_markers(marker_coords=coords[~sig],
                         marker_color=(dim_color if dim_color is not None
                                       else sm.to_rgba(values[~sig])),
                         marker_size=dim_size, alpha=dim_alpha, linewidths=0)
    if sig.any():
        order = np.argsort(np.abs(values[sig]))            # strongest drawn last, on top
        disp.add_markers(marker_coords=coords[sig][order],
                         marker_color=sm.to_rgba(values[sig][order]),
                         marker_size=size, alpha=1.0,
                         edgecolors="k", linewidths=edge_width)

    if colorbar:
        fig = figure if figure is not None else plt.gcf()
        cb = fig.colorbar(sm, ax=list(disp.axes.values())[-1].ax,
                          fraction=0.025, pad=0.02)
        if cbar_label:
            cb.set_label(cbar_label)

    disp.n_dropped = n_dropped
    return disp


def _title(disp, title, size):
    """A plain title just above a nilearn display, in place of its large black box.

    Not `disp.title`: nilearn draws that inside the frame, top-aligned, where it covers
    the L/R annotations of the views.
    """
    if title:
        disp.frame_axes.text(0.0, 1.01, title, transform=disp.frame_axes.transAxes,
                             ha="left", va="bottom", size=size, color="k")


def legend_handles(colors, sides=None):
    """Proxy handles for a glass-brain legend, one entry per group.

    nilearn's markers are added straight to the axes and carry no label, so a
    legend has to be built from proxies. With `sides`, left and right share a
    hue and the handle uses the left alpha, keeping one entry per region.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import legend_handles, palette_for
    >>> handles = legend_handles(palette_for(["insula", "amygdala"]))
    >>> [h.get_label() for h in handles]                         # for ax.legend(handles=handles)
    ['amygdala', 'insula']
    """
    from matplotlib.lines import Line2D

    return [Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                   markerfacecolor=c, markeredgecolor="none",
                   alpha=hemisphere_alpha(sides[g]) if sides and g in sides else 1.0,
                   label=str(g))
            for g, c in colors.items()]


# ===========================================================================
# 3D: mne.viz.Brain on fsaverage, rendered off-screen with PyVista
# ===========================================================================

#: The four viewpoints captured and tiled into one figure. Given as explicit
#: azimuth/elevation rather than MNE's named views, which are not stable across
#: versions: the named ``"frontal"`` renders as an oblique three-quarter view on
#: current MNE, which a panel labelled "Frontal" would misrepresent.
VIEWS_3D = [(dict(azimuth=180, elevation=90), "Left lateral"),
            (dict(azimuth=0, elevation=90), "Right lateral"),
            (dict(azimuth=90, elevation=0), "Dorsal"),
            (dict(azimuth=90, elevation=90), "Anterior")]

_SUBJECTS_DIR = None


def fetch_fsaverage(subjects_dir=None):
    """Path to the directory containing ``fsaverage``, downloading it if needed.

    The download is roughly 700 MB and happens once; MNE caches it under
    ``~/mne_data``. Called automatically by the 3D functions, exposed so a
    pipeline can fetch it up front rather than in the middle of a figure.

    Not run by the test suite (a download of 700 MB the first time):

    >>> from seegma.viz import fetch_fsaverage
    >>> subjects_dir = fetch_fsaverage()                       # doctest: +SKIP
    """
    global _SUBJECTS_DIR
    if subjects_dir is not None:
        return subjects_dir
    if _SUBJECTS_DIR is None:
        import os

        import mne
        _SUBJECTS_DIR = os.path.dirname(mne.datasets.fetch_fsaverage(verbose=False))
    return _SUBJECTS_DIR


def _make_brain(subjects_dir=None, alpha=0.25, size=(900, 650),
                cortex="low_contrast", background="white"):
    """A semi-transparent fsaverage surface, off-screen."""
    try:
        import pyvista
    except ImportError as exc:                      # pragma: no cover
        raise ImportError(
            "3D brain plots need PyVista: pip install 'seegma[viz3d]'. "
            "Use the 2D functions (brain_values_2d, brain_groups_2d) if it is "
            "not available — they need only nilearn.") from exc
    import mne

    pyvista.OFF_SCREEN = True
    return mne.viz.Brain("fsaverage", subjects_dir=fetch_fsaverage(subjects_dir),
                         cortex=cortex, alpha=alpha, background=background,
                         hemi="both", size=size)


def _add_foci(brain, coords, color, scale_factor=0.5, alpha=0.8):
    """Spheres at MNI positions, split by hemisphere on the sign of x.

    ``add_foci`` needs a hemisphere, and a focus handed to the wrong one is
    drawn in the wrong place rather than rejected, so the split is on the
    coordinate itself: x <= 0 is left.
    """
    coords = np.asarray(coords, float)
    coords = coords[np.all(np.isfinite(coords), axis=1)]
    if not len(coords):
        return
    left = coords[:, 0] <= 0
    kw = dict(coords_as_verts=False, scale_factor=scale_factor,
              color=color, alpha=alpha)
    if left.any():
        brain.add_foci(coords[left], hemi="lh", **kw)
    if (~left).any():
        brain.add_foci(coords[~left], hemi="rh", **kw)


def tile_views(brain, views=None, title=None, legend=None, figsize=(11, 7.5),
               close=True):
    """Capture several viewpoints and tile them into one matplotlib figure.

    Returns the figure, so it can be saved or embedded like any other. The
    ``Brain`` is closed afterwards unless ``close=False``, because an open
    off-screen render window is a resource leak in a loop over subjects.

    `brain`: an ``mne.viz.Brain``, as the 3D functions build it. Not run by the test suite (pyvista,
    a display):

    >>> fig = tile_views(brain, views=["lateral", "medial"], title="sub-01")     # doctest: +SKIP
    """
    import matplotlib.pyplot as plt

    shots = []
    for view, label in (views or VIEWS_3D):
        brain.show_view(**view) if isinstance(view, dict) else brain.show_view(view)
        shots.append((brain.screenshot(), label))
    if close:
        brain.close()

    n = len(shots)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=figsize, squeeze=False)
    for ax, (img, lbl) in zip(axes.flat, shots):
        ax.imshow(img)
        ax.set_title(lbl, fontsize=8, pad=3)
        ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold", y=1.01)
    if legend:
        fig.legend(handles=legend, loc="lower center", ncol=len(legend),
                   fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
    return fig


def brain_values_3d(coords, values, significant=None, cmap="RdBu_r", vlim=None,
                    scale=0.6, dim_scale=0.4, dim_alpha=0.7, dim_color="0.25",
                    n_colors=32, subjects_dir=None, brain_alpha=0.25,
                    title=None, cbar_label=None, views=None, brain=None):
    """3D counterpart of :func:`brain_values_2d`: channels coloured by a statistic.

    Same arguments and same conventions — non-significant channels are drawn
    smaller and in a neutral `dim_color` rather than colour-mapped and faded, for
    the reason given in :func:`brain_values_2d`. The default `dim_color` is
    darker here than in 2D: the cortex behind it is mid-grey, so the light grey
    that reads as "dimmed" against a white page vanishes against a surface.

    `n_colors` is the only 3D-specific knob. ``add_foci`` takes one colour per
    call, so a continuous scale is quantised into this many bins and drawn as
    that many calls; more bins means a smoother scale and a slower render.

    Returns the tiled matplotlib figure. Pass `brain` to draw into an existing
    ``mne.viz.Brain`` (it is then not closed, and no figure is tiled — the Brain
    is returned instead).

    Not run by the test suite: it needs pyvista, pyvistaqt, a Qt binding, a display and fsaverage
    (`pip install pyvista pyvistaqt pyqt6`; :func:`fetch_fsaverage`).

    >>> from seegma.viz import brain_values_3d
    >>> fig = brain_values_3d(coords, t_values, significant=significant, vlim=(-5, 5), cbar_label="t")    # doctest: +SKIP
    >>> fig.savefig("brain_values_3d.png", dpi=200)                                                      # doctest: +SKIP
    """
    import matplotlib as mpl

    coords = np.asarray(coords, float)
    values = np.asarray(values, float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must be (n_channels, 3), got {coords.shape}")
    if values.shape[0] != coords.shape[0]:
        raise ValueError(f"{values.size} values for {coords.shape[0]} channels")

    ok = np.all(np.isfinite(coords), axis=1) & np.isfinite(values)
    coords, values = coords[ok], values[ok]
    sig = (np.ones(int(ok.sum()), bool) if significant is None
           else np.asarray(significant, bool)[ok])

    if vlim is None:
        v = float(np.nanpercentile(np.abs(values), 99)) if values.size else 1.0
        vlim = (-v, v) if v > 0 else (-1.0, 1.0)
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(*vlim), cmap=cmap)

    own = brain is None
    brain = brain if brain is not None else _make_brain(subjects_dir, alpha=brain_alpha)

    if (~sig).any():
        if dim_color is not None:
            _add_foci(brain, coords[~sig], dim_color, dim_scale, dim_alpha)
        else:
            _add_foci_binned(brain, coords[~sig], values[~sig], sm, vlim,
                             n_colors, dim_scale, dim_alpha)
    if sig.any():
        _add_foci_binned(brain, coords[sig], values[sig], sm, vlim, n_colors,
                         scale, 0.95)

    if not own:
        return brain

    legend = None
    if cbar_label:
        import matplotlib.patches as mpatches
        legend = [mpatches.Patch(color=sm.to_rgba(vlim[1]), label=f"{cbar_label} +"),
                  mpatches.Patch(color=sm.to_rgba(vlim[0]), label=f"{cbar_label} -"),
                  mpatches.Patch(color=dim_color or "0.55", label="not significant")]
    return tile_views(brain, views=views, title=title, legend=legend)


def _add_foci_binned(brain, coords, values, sm, vlim, n_colors, scale, alpha):
    """Quantise a continuous scale into `n_colors` bins, one add_foci per bin."""
    edges = np.linspace(vlim[0], vlim[1], n_colors + 1)
    idx = np.clip(np.digitize(values, edges) - 1, 0, n_colors - 1)
    centres = (edges[:-1] + edges[1:]) / 2
    for b in np.unique(idx):
        _add_foci(brain, coords[idx == b], sm.to_rgba(centres[b]), scale, alpha)


def brain_groups_3d(coords_grey=None, colored=None, ringed=None,
                    subjects_dir=None, brain_alpha=0.25, grey_scale=0.4,
                    title=None, legend=None, views=None, brain=None):
    """3D counterpart of :func:`brain_groups_2d`: a grey backdrop and coloured groups.

    Takes the same ``colored``/``ringed`` specs, so a figure can be switched
    between 2D and 3D without rebuilding them — use
    :func:`group_marker_specs` for both.

    A surface has no hollow marker, so ``ringed`` groups become faint translucent
    haloes at their centroid rather than rings. They are deliberately kept
    smaller and fainter than the data markers: a halo that outweighs the
    channels it flags hides them, which is the opposite of what the 2D ring
    does.

    The same specs as :func:`brain_groups_2d` (`coords`, `groups`: see :func:`group_marker_specs`). Not run by
    the test suite: it needs pyvista, a display and fsaverage.

    >>> from seegma.viz import brain_groups_3d, group_marker_specs
    >>> grey, colored, ringed = group_marker_specs(coords, groups, show=["insula"])     # doctest: +SKIP
    >>> fig = brain_groups_3d(grey, colored, ringed, title="insula")                    # doctest: +SKIP
    """
    own = brain is None
    brain = brain if brain is not None else _make_brain(subjects_dir, alpha=brain_alpha)

    if coords_grey is not None and len(coords_grey):
        _add_foci(brain, coords_grey, "0.6", grey_scale, 0.5)

    for spec in (colored or []):
        _add_foci(brain, spec["coords"], spec.get("color", "red"),
                  spec.get("size", 45) / 75.0,          # 2D points -> 3D mm-ish
                  spec.get("alpha", 0.9))

    for spec in (ringed or []):
        # A surface has no hollow marker, so a ring becomes a translucent halo.
        # It must stay *smaller* and fainter than the data markers it flags:
        # scaled like the 2D ring (90 -> 1.5) it renders as an opaque ball that
        # hides the very channels it is pointing at, inverting the hierarchy.
        _add_foci(brain, spec["coords"], spec.get("color", "k"),
                  spec.get("size", 90) / 110.0, 0.18)

    if not own:
        return brain
    return tile_views(brain, views=views, title=title, legend=legend)


# ===========================================================================
# Dispatchers
# ===========================================================================

def brain_values(coords, values, mode="2d", **kwargs):
    """Dispatch to :func:`brain_values_2d` or :func:`brain_values_3d`.

    The two take different keyword arguments beyond the shared ones (`cmap`,
    `vlim`, `significant`, `title`), so pass only what the chosen backend
    accepts.

    Three channels by their MNI coordinates (mm), coloured by a t value; the one that is not
    significant is drawn small and grey, not hidden:

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np
    >>> from seegma.viz import brain_values
    >>> coords = np.array([[-40.0, -20.0, 10.0], [-42.0, -22.0, 12.0], [38.0, 10.0, 30.0]])
    >>> display = brain_values(coords, np.array([3.2, 0.4, -2.5]),
    ...                        significant=np.array([True, False, True]), mode="2d")
    >>> type(display).__name__                          # nilearn's glass brain, four views
    'LYRZProjector'
    >>> display.close()
    """
    if mode == "2d":
        return brain_values_2d(coords, values, **kwargs)
    if mode == "3d":
        return brain_values_3d(coords, values, **kwargs)
    raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")


def brain_groups(coords_grey=None, colored=None, ringed=None, mode="2d", **kwargs):
    """Dispatch to :func:`brain_groups_2d` or :func:`brain_groups_3d`.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import brain_groups, group_marker_specs
    >>> rng = np.random.default_rng(0)
    >>> coords = np.c_[rng.uniform(-60, 60, 30), rng.uniform(-80, 60, 30), rng.uniform(-30, 60, 30)]    # 30 channels, MNI (mm)
    >>> groups = np.array(["insula"] * 8 + ["amygdala"] * 6 + ["other"] * 16)
    >>> grey, colored, ringed = group_marker_specs(coords, groups, show=["insula"])
    >>> display = brain_groups(grey, colored, ringed, mode="2d")       # mode="3d": on fsaverage, with pyvista
    >>> type(display).__name__
    'LYRZProjector'
    >>> display.close()
    """
    if mode == "2d":
        return brain_groups_2d(coords_grey=coords_grey, colored=colored,
                               ringed=ringed, **kwargs)
    if mode == "3d":
        return brain_groups_3d(coords_grey=coords_grey, colored=colored,
                               ringed=ringed, **kwargs)
    raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
