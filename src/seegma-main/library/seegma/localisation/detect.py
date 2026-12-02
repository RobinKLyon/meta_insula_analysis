"""detect.py — candidate contact centres from a post-implant CT.

Contacts are the local intensity maxima of the CT inside the brain. Two things
make the naive version fail on these scans, both seen on the benchmark
subjects before this was written:

* The metal cloud is dominated by what is *outside* the brain: external leads
  looping over the scalp, anchor bolts, dental work. Thresholding the whole
  volume and fitting anything to it converges on the leads. Detection is
  therefore restricted to a skull-stripped brain mask (SynthStrip on the T1,
  carried into the CT grid) dilated by a margin, because the outermost recorded
  contacts sit in cortex right under the bone.
* Adjacent contacts saturate the scanner (3071 HU) and merge into one bar at
  any threshold that keeps them all, so connected components are shafts, not
  contacts. Local maxima of the lightly smoothed CT separate them, since the
  insulating gap between contacts (1.5 mm on a 3.5 mm pitch DIXI lead) still
  dips once partial-volume blur is modelled.

The CT's intensity scale is not assumed: P21's scan is not in HU (max
22 874). The metal threshold is placed between the brain's median and its
extreme upper tail (`metal_threshold`, which says why no bone floor).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def ct_brain_mask(mask_img_data, mask_affine, ct_shape, ct_vox_to_mask_scanner, zooms,
                  margin_mm: float = 6.0) -> np.ndarray:
    """Carry a T1-space brain mask into the CT grid and dilate it by `margin_mm`.

    `ct_vox_to_mask_scanner` maps CT voxel indices to the scanner frame the mask
    affine is expressed in.
    """
    from .coreg import homogeneous
    # a matrix written before 2026-10-26 may carry 0.99999994 in its corner, which scipy refuses
    ct_to_mask_vox = homogeneous(np.linalg.inv(homogeneous(mask_affine)) @ homogeneous(ct_vox_to_mask_scanner))
    m = ndimage.affine_transform((mask_img_data > 0).astype(np.uint8), ct_to_mask_vox,
                                 output_shape=ct_shape, order=0, mode="constant", cval=0)
    if margin_mm > 0:
        dist = ndimage.distance_transform_edt(m == 0, sampling=zooms)
        m = dist <= margin_mm
    return m.astype(bool)


def metal_threshold(ct, mask, frac: float = 0.5, tail_q: float = 99.99) -> float:
    """Halfway (`frac`) between the brain's median and its upper tail.

    On a CT clipped at 3071 HU this is inside the skull (~1200-1650 HU), and bone gives most of the
    peaks (UAB ans904, ans907: 2500 peaks, 6 % of them contacts). The grouping into shafts sorts them
    out, and a shaft no lead of the reference matches is left out of the anatomy file. A floor at the
    99.9th percentile of the mask, tried on 2026-10-22, removed that bone on UAB but cut into the
    contacts of Grenoble sub-garj, whose bone reaches 2277 HU at the 99th percentile and contacts
    start at 2424 (recall 0.99 to 0.85): no percentile separates the two on both. What does is
    saturation: on the clipped CTs, 98-100 % of the contacts reach 0.9 x the CT's maximum within
    one voxel, 0-9 % of the other peaks; not on a CT of a wider range (ans906: 26 % of its contacts)."""
    inside = ct[mask]
    lo, hi = np.median(inside), np.percentile(inside, tail_q)
    return float(lo + frac * (hi - lo))


def detect_peaks(ct, mask, zooms, sigma_mm: float = 0.5, min_sep_mm: float = 1.5,
                 frac: float = 0.5, threshold: float | None = None):
    """Sub-voxel contact candidates, in CT voxel coordinates. `threshold`: the metal threshold, when it is
    already known (a box of the CT around a grid, `surface.metal_peaks`); else `metal_threshold` in `mask`.

    Returns (coords[N,3] float voxel indices, peak intensity[N], threshold).
    """
    zooms = np.asarray(zooms, float)
    sm = ndimage.gaussian_filter(ct.astype(np.float32), sigma=sigma_mm / zooms)
    thr = metal_threshold(sm, mask, frac=frac) if threshold is None else float(threshold)
    radius = np.maximum(np.round(min_sep_mm / zooms).astype(int), 1)
    footprint = np.ones(2 * radius + 1, bool)
    is_max = (sm == ndimage.maximum_filter(sm, footprint=footprint)) & (sm >= thr) & mask
    # plateaus (saturated voxels) yield several equal maxima; keep one per blob
    lab, n = ndimage.label(is_max, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.empty((0, 3)), np.empty(0), thr
    idx = np.arange(1, n + 1)
    seeds = np.rint(np.array(ndimage.center_of_mass(is_max, lab, idx))).astype(int)
    # intensity-weighted centroid in a small neighbourhood for sub-voxel position
    coords, vals = [], []
    r = radius
    for s in seeds:
        lo = np.maximum(s - r, 0)
        hi = np.minimum(s + r + 1, sm.shape)
        patch = sm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        w = np.clip(patch - thr, 0, None)
        if w.sum() == 0:
            continue
        g = np.indices(patch.shape).reshape(3, -1).T + lo
        coords.append((g * w.reshape(-1, 1)).sum(0) / w.sum())
        vals.append(sm[tuple(s)])
    return np.array(coords), np.array(vals), thr
