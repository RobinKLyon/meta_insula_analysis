# Figures

`seegma.viz` draws the figures most projects need. Functions that draw on axes take an `ax` and
return it.

## Plot what you tested

Significance marks must come from a test of the quantity plotted, on the trials plotted, not from a
model fitted on other trials or estimating another quantity (in `y ~ a * m`, the coefficient on `a`
is the effect at `m == 0`).

| function | draws | when |
|---|---|---|
| `condition_timecourse(times, data, labels, sig_mask=...)` | mean ± SEM per condition, one channel, significance bar | the tested statistic is that raw split, on these trials |
| `model_timecourse(times, predictions, sig_mask=...)` | the model's predictions, `{label: (mean, sem)}` | the test is a model |
| `channel_time_image(times, tmap, ch_names, sig=...)` | channels × time statistic, significant cells outlined | a cluster test |
| `effect_scatter(x, y, subjects=...)` | one point per channel, coloured by subject | the correspondence test |

```python
import numpy as np
import matplotlib.pyplot as plt
from seegma.viz import (condition_timecourse, model_timecourse,
                        channel_time_image, effect_scatter)

fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

# one channel, trials x times, split by a label; sig_mask comes from a test on these trials
condition_timecourse(times, data, labels, ax=axs[0, 0], sig_mask=sig_mask)

# the fitted predictions, {label: (mean, sem)} or {label: mean}; sig_mask from the same model
model_timecourse(times, {"hit": (hit, hit_sem), "miss": (miss, miss_sem)},
                 ax=axs[0, 1], sig_mask=sig_mask)

# channels x times statistic; sig has the same shape and is drawn as an outline
channel_time_image(times, tmap, ch_names=names, ax=axs[1, 0], sig=cluster_sig)

# one point per channel, coloured by subject, with the pooled regression line
effect_scatter(effect_a, effect_b, subjects=subject_of_channel, ax=axs[1, 1],
               xlabel="detection", ylabel="confidence")
```

![The four functions on simulated data](img/timecourse_functions.png)

The colour limits of `channel_time_image` are symmetric around zero (99th percentile of |t| unless
`vlim` is given). In `effect_scatter`, read the colours before the slope: an association carried by
one subject shows as a single colour doing all the work.

## Brain maps

```python
from seegma.viz import brain_values

brain_values(mni_coords, values, significant=sig, mode="2d", cbar_label="t")   # nilearn glass brain
brain_values(mni_coords, values, significant=sig, mode="3d", cbar_label="t")   # fsaverage, four views
```

The 2D glass brain needs only nilearn, works on servers, and returns a nilearn display
(`.savefig(...)`). The 3D surface returns a matplotlib figure; it needs pyvista, pyvistaqt and a Qt
binding (`pip install pyvista pyvistaqt pyqt6`), an OpenGL context and a one-off fsaverage download
(~700 MB), and does not work on big-volta. Both take `significant`, `cmap`, `vlim` and `title`.

Non-significant channels are drawn smaller and in grey, not hidden, so that the map shows coverage.
Colour limits are symmetric around zero; for an unsigned statistic such as an AUC, pass `vlim` and a
sequential `cmap`.

![brain_values in 2D on a simulated implantation](img/brain_values_2d.png)

![The same call with mode="3d"](img/brain_values_3d.png)

The maps take MNI coordinates (mm), one row per channel. `bipolar_midpoints(ch_names,
contact_coords)` gives each pair's midpoint from `{contact: xyz}`; a channel that does not parse or
lacks a contact gets NaN and is dropped.

## Groups of channels

```python
from seegma.viz import brain_groups, group_marker_specs

grey, colored, ringed = group_marker_specs(mni_coords, roi_labels, show=["insula", "STG"],
                                           ring=["insula"], sides=hemispheres)
brain_groups(grey, colored, ringed, mode="2d")
```

Every channel forms the grey backdrop; groups in `show` are coloured, and groups in `ring` get a
ring at their centroid. `palette_for` gives a label the same colour in every figure, never grey.
Left and right parts of a region share a hue and differ in transparency (`legend_handles` keeps one
entry per region). Pass `sides` whenever a group can span both hemispheres, or its centroid falls on
the midline.

![group_marker_specs and brain_groups with sides: one ring per hemisphere](img/brain_groups_2d.png)

`brain_groups_2d_compact` puts the four 2D views in a 2 × 2 block; `group_marker_specs(...,
size_effect={group: value})` scales marker size by an effect in 0-1.

Both renderers project depth contacts onto a template (a glass brain stacks shafts, a surface pins
them to the nearest cortex): report anatomy from the labels in the patient's own space.

## Maps on a slice, zoomed on any region

A glass brain puts one dot per channel: hundreds of dots hide the anatomy, and an effect carried by
several patients' channels has no shape. `slice_figure` draws instead a statistic computed on a grid
in the plane of one slice of the MNI template, so the anatomy shows through, zoomed on a box beside
the whole slice:

```python
from seegma.localisation.labels import load_hcp_mmp1_volume
from seegma.viz import HCP_PERISYLVIAN, HCP_PERISYLVIAN_COLORS, slice_figure

atlas = load_hcp_mmp1_volume("MNI_Glasser_HCP_v1.0.nii.gz")        # or load_julich_mpm, load_aal3
fig, results = slice_figure([("Sound − silence", sound, 6), ("Not heard − heard", percept, 3.3)],
                            axis="z", level=8, atlas=atlas, regions=HCP_PERISYLVIAN,
                            colors=HCP_PERISYLVIAN_COLORS, fold="right")
fig.savefig("map.pdf", bbox_inches="tight")
```

Each map takes a table with one row per channel: `subject`, `channel`, `x`, `y`, `z` (MNI, mm) and
`effect`, the channel's effect over a window chosen in advance. The statistic is the searchlight of
`seegma.stats.searchlight_signflip`: at each point, each patient's channels within 15 mm averaged,
and the t across patients with its standard deviation floored at the median across centres, where
at least 8 patients contribute. The map fades out below |t| = 1. Grey dots are the channels within
10 mm of the plane. The black outline encloses the points whose |t| reaches that of the least
significant of the family-wise significant centres. The centres are the channels themselves, and
the null flips the sign of whole patients and takes the largest |t| over the centres;
`results[i].centres` holds each centre's `t` and `p_fwe`. The test is made at the centres; the grid
between them only draws it.

Any slice and any region. `axis` is `"z"` (axial), `"y"` (coronal) or `"x"` (sagittal), `level` its
position in mm. `box=(h0, h1, v0, v1)` frames the zoom, in mm along the two in-plane axes (x and y
axial, x and z coronal, y and z sagittal); left out, it is the box around `regions` in a slab of
±10 mm (`region_box`), and `box="head"` gives the whole slice. `regions` maps a name to the atlas's
label names or values: `{"anterior cingulate": ["a24", "p24", "p32", "a32pr"]}` with HCP-MMP1 on a
sagittal slice at `level=6`, for example, frames the box (y 11 to 69 mm, z −24 to 51 mm). A name matches with or without its hemisphere marker (`L_A1` and `R_A1` for `A1`,
`Insula_L` for `Insula`), so a region covers both hemispheres unless its names say otherwise.
`fold="right"` (the default) mirrors the left hemisphere onto the right, in the data and in the
outlines; `fold=None` keeps the two sides apart, for a whole coronal or axial slice. Channel
positions and atlas must be in the same MNI space.

![slice_figure on 16 simulated patients: an effect planted near the auditory cortex is outlined, the same channels without it are not](img/slice_figure.png)

To lay out panels yourself, the pieces are `template_slice(ax, axis, level, box)`,
`searchlight_slice(ax, effects, axis, level, box, result=...)` (without `result`, the map is drawn
without a test and nothing is outlined), `region_outlines(ax, atlas, regions, axis, level)` and
`zoom_box(fig, ax_whole, ax_zoom, box)`. `searchlight_slice` also takes `vlim=(0, v)` for an
unsigned statistic, which draws only positive values.

## The report of an analysis

`seegma.report.Report` writes the tables and figures of one analysis into one self-contained HTML
file, using only the standard library and matplotlib:

```python
from seegma.report import Report

report = Report("Detected against missed")        # interactive when plotly imports, static otherwise
report.add_text("1000 permutations, seed 0, adjacency by shaft, correction fwe", "Choices")
report.add_cluster(res, times, ch_names, "Patient 0")          # a cluster test (stats.cluster)
report.add_group(table, "Across patients", df=channel_table)  # group_signflip and its channel table
report.add_brain(mni_coords, t_values, "t on the brain", significant=sig)   # nilearn glass brain
report.add_table(floors, "Floors"); report.add_figure(fig, "Anything else")
report.save("results/detected_vs_missed.html")
```

`add_cluster` shows the channels × time image with significant clusters outlined, the channel
table (`p_fwe`, `p_fwe_time`, the peak and its time) and each channel's time course. `add_group`
shows the group table and, given the channel table, one dot per subject and region (the mean of its
channels, weighted as the test weighted them) beside the estimate and the 95 % confidence interval
of the subjects' means. The dots describe the data; the inference is in the table.

With plotly (`pip install plotly` outside the seegma environment), the figures are interactive:
hover for the channel, time, value and subject, pick a channel from a menu, zoom. This adds about
4 MB to the file; `Report(..., interactive=False)` keeps the matplotlib figures.
`tutorial/ex_stats.py` writes an example, `tutorial_report.html`.
