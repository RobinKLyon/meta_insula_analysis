from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.spatial import cKDTree


DORSAL_CODES = {"id4", "id6", "id7"}


VENTRAL_CODES = {"ia2", "ia3", "id8", "id9", "id10"}


POSTERIOR_CODES = {"ig1", "ig2", "ig3", "ia1", "id1", "id2", "id3", "id5"}


STATUS_ORDER = ("gain_only", "loss_only", "both", "both_prefer_gain", "both_prefer_loss")


DEFAULT_STATUS_COLORS = {
    "gain_only": "#259B55",
    "loss_only": "#B9824A",
    "both": "#8C564B",
    "both_prefer_gain": "#C66A4E",
    "both_prefer_loss": "#65433D",
}


DEFAULT_DV_COLORS = {"Dorsale": "#D95F59", "Ventrale": "#4C83B6"}


DEFAULT_FAMILY_REGION_COLORS = {
    # Warm coral shades: dorsal insula
    "id4": "#B94F45", "id6": "#D46D5F", "id7": "#E99B8E",
    # Blue/teal shades: ventral insula
    "ia2": "#2E718F", "ia3": "#438BA5", "id8": "#62A6BA",
    "id9": "#8BC1CE", "id10": "#B4D9E0",
    # Posterior insula display group
    "ig1": "#C59A18", "ig2": "#E3B729", "ig3": "#F3D457",
    "ia1": "#F8E7A2", "id1": "#E9CC7B",
    "id2": "#A98A29", "id3": "#CEBA68", "id5": "#FAE578",
}


def _adjust_contrast(hex_color, contrast=1.0):
    """Adjust RGB contrast around mid-grey while preserving a smooth parcel palette."""
    rgb = np.asarray(to_rgba(hex_color)[:3], dtype=float)
    value = float(max(0.0, contrast))
    rgb = np.clip((rgb - 0.5) * value + 0.5, 0.0, 1.0)
    return (*rgb, 1.0)


def _family_region_palette(atlas_result, cfg):
    palette = dict(DEFAULT_FAMILY_REGION_COLORS)
    palette.update({str(k).lower(): str(v) for k, v in cfg.get("family_region_colors", {}).items()})
    _names, codes = _label_lookup(atlas_result)
    contrast = float(cfg.get("parcel_color_contrast", 1.0))
    return {lid: _adjust_contrast(palette[code], contrast)
            for lid, code in codes.items() if code in palette}


def _region_code(value) -> str:
    m = re.search(r"(?<![a-z0-9])(ig\d+|ia\d+|id\d+)(?!\d)", str(value).strip().lower())
    return m.group(1) if m else ""


def _dv_group(area) -> str:
    code = _region_code(area)
    if code in DORSAL_CODES:
        return "Dorsale"
    if code in VENTRAL_CODES:
        return "Ventrale"
    return "Non classée"


def _grow_vertex_mask(seed_mask, faces, rings=1):
    mask = np.asarray(seed_mask, dtype=bool).copy()
    for _ in range(max(0, int(rings))):
        hit = np.any(mask[faces], axis=1)
        if not hit.any():
            break
        mask[np.unique(faces[hit])] = True
    return mask


def _context_mask(seed_mask, vertices, faces, cfg):
    """Keep the insula plus nearby cortex on the same inflated surface.

    A Euclidean neighbourhood on the inflated mesh is used as a practical
    local context window, then a few mesh rings are added to avoid jagged edges.
    """
    radius = float(cfg.get("context_distance_mm", 24.0))
    seed_ids = np.flatnonzero(seed_mask)
    if len(seed_ids) == 0:
        return np.asarray(seed_mask, dtype=bool)
    tree = cKDTree(vertices[seed_ids])
    dist, _ = tree.query(vertices, k=1)
    mask = np.asarray(seed_mask, dtype=bool) | (dist <= radius)
    return _grow_vertex_mask(mask, faces, int(cfg.get("context_smoothing_rings", 2)))


def _split_labelled_triangles(vertices, faces, vertex_labels):
    """Split each mesh triangle into label polygons using edge-midpoint borders.

    A face with two labels is split at the midpoints of its label-changing edges.
    A three-label junction uses the triangle centroid as the common junction.
    This prevents whole triangular facets from being coloured as if they were a
    parcel and makes the visible parcel border pass through triangle interiors.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    vertex_labels = np.asarray(vertex_labels, dtype=int)
    polygons, polygon_labels = [], []
    for face in faces:
        tri = vertices[face]
        labs = vertex_labels[face]
        unique = np.unique(labs)
        centroid = tri.mean(axis=0)
        for label in unique:
            points = []
            for i in range(3):
                prev_i = (i - 1) % 3
                next_i = (i + 1) % 3
                if labs[i] != label:
                    continue
                if labs[prev_i] != label:
                    points.append((tri[prev_i] + tri[i]) * 0.5)
                points.append(tri[i])
                if labs[next_i] != label:
                    points.append((tri[i] + tri[next_i]) * 0.5)
            if len(unique) == 3:
                points.append(centroid)
            if len(points) >= 3:
                polygons.append(np.asarray(points, dtype=float))
                polygon_labels.append(int(label))
    return polygons, np.asarray(polygon_labels, dtype=int)


def _camera_direction(elev, azim):
    el, az = np.deg2rad([elev, azim])
    v = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return v / np.linalg.norm(v)


def _shade_polygon_colors(polygons, base_colors, light_direction, strength=0.55, ambient=0.58):
    """Apply one face-normal shading factor to polygons split inside source triangles."""
    colors = np.asarray(base_colors, dtype=float).copy()
    if not len(polygons):
        return colors
    normals = []
    for poly in polygons:
        if len(poly) < 3:
            normals.append([0.0, 0.0, 1.0])
        else:
            normals.append(np.cross(poly[1] - poly[0], poly[2] - poly[0]))
    normals = np.asarray(normals, dtype=float)
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-12
    normals[good] /= lengths[good, None]
    light = np.asarray(light_direction, dtype=float)
    light /= max(np.linalg.norm(light), 1e-12)
    diffuse = np.abs(normals @ light)
    illumination = float(ambient) + (1.0 - float(ambient)) * diffuse
    factor = (1.0 - float(strength)) + float(strength) * illumination
    colors[:, :3] *= factor[:, None]
    colors[:, :3] = np.clip(colors[:, :3], 0.0, 1.0)
    return colors


def _label_lookup(atlas_result):
    by_id = {int(k): str(v) for k, v in atlas_result.region_names.items()}
    code_by_id = {k: _region_code(v) for k, v in by_id.items()}
    return by_id, code_by_id


def _normalize_status(s):
    s = str(s).strip().lower().replace(" ", "_").replace("-", "_")
    return {"both_preger_gain": "both_prefer_gain", "both_preger_loss": "both_prefer_loss"}.get(s, s)


def _category_palette(cfg):
    p = dict(DEFAULT_STATUS_COLORS)
    p.update({str(k).lower(): str(v) for k, v in cfg.get("status_colors", {}).items()})
    return p


def _region_palette(atlas_result, cfg, mode="region_labels"):
    palette = {int(k): to_rgba(v) for k, v in atlas_result.region_colors.items()}
    palette.update(_family_region_palette(atlas_result, cfg))
    overrides = cfg.get("region_colors", {})
    _, code_by_id = _label_lookup(atlas_result)
    group_colors = {**DEFAULT_DV_COLORS, **cfg.get("dv_group_colors", {})}
    for lid, code in code_by_id.items():
        group = _dv_group(code)
        if mode == "dv_groups" and group in group_colors:
            palette[lid] = to_rgba(group_colors[group])
        elif code in overrides:
            palette[lid] = to_rgba(overrides[code])
    return palette


def _triangle_boundary_segments(vertices, faces, labels, edge_predicate):
    """Approximate categorical borders through triangle interiors, not mesh edges.

    For a triangle crossed by a boundary, the crossing point is placed at the
    midpoint of each label-changing edge. Two crossings form one straight segment;
    a three-way junction is connected through the triangle centroid.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    labels = np.asarray(labels)
    segments = []
    local_edges = ((0, 1), (1, 2), (2, 0))
    for face in faces:
        tri_labels = labels[face]
        tri_xyz = vertices[face]
        crossings = []
        for i, j in local_edges:
            if edge_predicate(tri_labels[i], tri_labels[j]):
                crossings.append((tri_xyz[i] + tri_xyz[j]) * 0.5)
        if len(crossings) == 2:
            segments.append([crossings[0], crossings[1]])
        elif len(crossings) == 1:
            center = tri_xyz.mean(axis=0)
            segments.append([crossings[0], center])
        elif len(crossings) == 3:
            center = tri_xyz.mean(axis=0)
            segments.extend([[point, center] for point in crossings])
    if not segments:
        return np.empty((0, 2, vertices.shape[1]), dtype=float)
    return np.asarray(segments, dtype=float)


def _parcel_boundaries(vertices, faces, vertex_labels, roi_vertex_mask=None):
    labels = np.asarray(vertex_labels, dtype=int)
    return _triangle_boundary_segments(
        vertices, faces, labels,
        lambda a, b: (a != b) and ((a > 0) or (b > 0)),
    )


def _region_handles(atlas_result, mode, cfg, parcel_ids):
    """Legend for every atlas parcel present in the plotted mesh."""
    names, codes = _label_lookup(atlas_result)
    palette = _region_palette(atlas_result, cfg, mode)
    swatches = {}
    for lid in sorted(set(parcel_ids) & names.keys(), key=lambda k: (codes[k], k)):
        code = codes[lid]
        group = _dv_group(code)
        if mode == "dv_groups" and group in DEFAULT_DV_COLORS:
            label = group
        else:
            region = "postérieure" if code in POSTERIOR_CODES else group.lower()
            suffix = f" — {region}" if region != "non classée" else ""
            label = f"{code.upper()}{suffix}" if code else names[lid]
        swatches.setdefault(label, palette.get(lid, "#999999"))
    return [Patch(facecolor=color, edgecolor="#555555", linewidth=0.45, label=label)
            for label, color in swatches.items()]


def _status_handles(all_sites, drawn_sites, cfg):
    """Return a category legend only when the CSV really contains status."""
    if "status" not in all_sites.columns:
        return []
    statuses = all_sites["status"].map(_normalize_status)
    known_total = int(statuses.isin(STATUS_ORDER).sum())
    if known_total == 0:
        return []
    drawn = drawn_sites["status"].map(_normalize_status) if "status" in drawn_sites else pd.Series([], dtype=str)
    palette = _category_palette(cfg)
    handles = []
    for category in STATUS_ORDER:
        n_total = int(statuses.eq(category).sum())
        if n_total == 0:
            continue
        n_drawn = int(drawn.eq(category).sum())
        handles.append(Line2D([0], [0], marker="o", linestyle="", color="none",
                              markerfacecolor=palette[category], markeredgecolor="#202020",
                              markersize=5.2, label=f"{category} (n={n_drawn}/{n_total})"))
    return handles


def _input_color_handles(all_sites, drawn_sites, cfg):
    """Legend for the actual per-site CSV colours when there is no status column."""
    if "status" in all_sites.columns or "color" not in all_sites.columns:
        return []
    handles = []
    for color, group in all_sites.groupby("color", sort=False):
        n_total = len(group)
        n_drawn = int(drawn_sites["site_id"].isin(group["site_id"]).sum()) if len(drawn_sites) else 0
        handles.append(Line2D([0], [0], marker="o", linestyle="", color="none",
                              markerfacecolor=str(color), markeredgecolor="#202020",
                              markersize=5.2, label=f"{str(color).upper()} ({n_drawn}/{n_total})"))
    return handles


def _tvalue_norm(sites, cfg):
    if "t_value" not in sites.columns:
        return None
    values = pd.to_numeric(sites["t_value"], errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return None
    limit = float(cfg.get("tvalue_vlim", np.max(np.abs(values))))
    if limit <= 0:
        limit = float(np.max(np.abs(values))) or 1.0
    return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def _get_display_sites(mapped_sites, side, vertex_labels, cfg, meshes=None, combined=False):
    if combined:
        frame = mapped_sites[mapped_sites["hemisphere"].isin(["left", "right"])].copy()
    else:
        frame = mapped_sites[mapped_sites["hemisphere"] == side].copy()
    frame = frame[frame["surface_vertex"].astype(int) >= 0].copy()
    frame = frame.dropna(subset=["surface_x", "surface_y", "surface_z"])
    ids = frame["surface_vertex"].astype(int).to_numpy()
    valid_idx = (ids >= 0) & (ids < len(vertex_labels))
    frame = frame.iloc[np.flatnonzero(valid_idx)].copy()
    ids = ids[valid_idx]
    # Keep every contact with a valid fsLR surface vertex. Contacts outside the
    # thresholded Julich mask are retained as explicitly flagged, hollow markers
    # rather than silently removed. This makes the full dataset visible while
    # distinguishing atlas-supported locations from out-of-mask projections.
    frame["display_on_julich_mask"] = vertex_labels[ids] > 0
    # A high-radius or snapped point can technically touch the insula patch while
    # its exact cortical location remains uncertain. Keep it visible but hollow.
    radii = pd.to_numeric(frame.get("projection_radius_mm", pd.Series(np.nan, index=frame.index)), errors="coerce")
    methods = frame.get("projection_method", pd.Series("", index=frame.index)).astype(str).str.lower()
    snap_distance = pd.to_numeric(frame.get("surface_snap_distance_mm", pd.Series(np.nan, index=frame.index)), errors="coerce")
    max_filled_radius = float(cfg.get("filled_marker_max_projection_radius_mm", 7.5))
    manual_group_snap = methods.str.contains("nearest_julich_(?:dorsale|ventrale)_surface", regex=True)
    # A manual D/V-constrained snap is intentionally accepted as a valid insular
    # marker, even when the original MNI-to-surface discrepancy was large.
    frame["display_projection_uncertain"] = (
        (~frame["display_on_julich_mask"].astype(bool))
        | (((radii > max_filled_radius)
            | methods.str.contains("single_site", regex=True)
            | (snap_distance > float(cfg.get("max_snap_distance_mm", 6.0)))
           ) & ~manual_group_snap)
    ).to_numpy(bool)
    if len(frame) and meshes is not None:
        # Use the exact fsLR vertices from the surface currently being rendered.
        # In combined mode, homologous left/right vertex IDs are represented on
        # the selected target hemisphere, following the FS_LR strategy.
        target = cfg.get("combined_target_hemisphere", side) if combined else side
        tv = meshes[target][0]
        frame["surface_x"] = tv[ids, 0]
        frame["surface_y"] = tv[ids, 1]
        frame["surface_z"] = tv[ids, 2]
        if combined:
            frame["display_origin_hemisphere"] = frame["hemisphere"]
    return frame


def _spread_overlapping_sites_3d(sites, vertices, faces, cfg):
    """Separate colliding contact markers tangentially in display space only.

    Every member of a collision cluster is displaced (not just the later point),
    symmetrically around the shared/near-shared location. Original `surface_*`
    coordinates and vertex IDs remain untouched for anatomical reporting.
    """
    if len(sites) < 2:
        out = sites.copy()
        for axis in "xyz":
            out[f"display_{axis}"] = out[f"surface_{axis}"].to_numpy(float)
        out["display_offset_mm"] = 0.0
        return out

    out = sites.copy().reset_index(drop=True)
    base = out[["surface_x", "surface_y", "surface_z"]].to_numpy(float)
    display = base.copy()
    offsets = np.zeros(len(out), dtype=float)
    collision_distance = float(cfg.get("overlap_detect_distance_mm", 0.75))
    offset_radius = float(cfg.get("overlap_offset_mm", 1.45))
    pairs = cKDTree(base).query_pairs(r=max(collision_distance, 1e-6), output_type="set")
    if not pairs:
        for j, axis in enumerate("xyz"):
            out[f"display_{axis}"] = display[:, j]
        out["display_offset_mm"] = offsets
        return out

    parent = list(range(len(out)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for a, b in pairs:
        union(a, b)
    clusters = {}
    for idx in range(len(out)):
        root = find(idx)
        clusters.setdefault(root, []).append(idx)

    surface_tree = cKDTree(np.asarray(vertices, dtype=float))
    site_ids = out.get("site_id", pd.Series(np.arange(len(out)))).astype(str).to_numpy()
    for members in clusters.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda idx: site_ids[idx])
        center = base[members].mean(axis=0)
        local_ids = surface_tree.query_ball_point(center, float(cfg.get("overlap_tangent_neighborhood_mm", 5.0)))
        local = np.asarray(vertices, dtype=float)[local_ids] if len(local_ids) >= 3 else np.asarray(vertices, dtype=float)
        local_center = local.mean(axis=0)
        try:
            _u, _s, vh = np.linalg.svd(local - local_center, full_matrices=False)
            tangent_1, tangent_2 = vh[0], vh[1]
        except np.linalg.LinAlgError:
            tangent_1, tangent_2 = np.array([1., 0., 0.]), np.array([0., 1., 0.])
        # For two coincident contacts this yields opposite shifts; for larger
        # clusters it distributes all points around a small tangent-plane ring.
        radius = offset_radius * max(1.0, np.sqrt(len(members) / 2.0))
        for order, idx in enumerate(members):
            angle = 2.0 * np.pi * order / len(members)
            delta = radius * (np.cos(angle) * tangent_1 + np.sin(angle) * tangent_2)
            display[idx] = center + delta
            offsets[idx] = float(np.linalg.norm(delta))

    for j, axis in enumerate("xyz"):
        out[f"display_{axis}"] = display[:, j]
    out["display_offset_mm"] = offsets
    return out


def _draw_contacts(ax, sites, camera, cfg, site_color_mode="input_color", norm=None):
    """Draw every projected site with the same filled-marker style.

    Projection confidence / Julich-mask membership is still recorded in the
    CSV reports, but it no longer changes the marker face or outline.
    """
    if len(sites) == 0:
        return None
    display_cols = [f"display_{axis}" for axis in "xyz"]
    coord_cols = display_cols if all(col in sites.columns for col in display_cols) else ["surface_x", "surface_y", "surface_z"]
    xyz = sites[coord_cols].to_numpy(float)
    xyz = xyz + camera[None, :] * float(cfg.get("point_offset_mm", 0.0))
    ax.computed_zorder = False
    size = float(cfg.get("marker_size", 18))
    edge = cfg.get("marker_edge_color", "#202020")
    linewidth = float(cfg.get("marker_edge_width", 0.45))

    if site_color_mode == "t_value":
        if "t_value" not in sites.columns:
            raise ValueError("t_value colour mode requested, but CSV has no t_value column.")
        vals = pd.to_numeric(sites["t_value"], errors="coerce").to_numpy(float)
        cmap = cfg.get("tvalue_cmap", "coolwarm")
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=size,
                   c=vals, cmap=cmap, norm=norm, edgecolors=edge,
                   linewidths=linewidth, depthshade=False, alpha=1.0, zorder=30)
        return None

    statuses = sites.get("status", pd.Series(["unknown"] * len(sites), index=sites.index)).map(_normalize_status)
    palette = _category_palette(cfg)
    colors = np.asarray([palette.get(st, row_color) for st, row_color in zip(statuses, sites["color"].astype(str))], dtype=object)
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=size,
               c=colors.tolist(), edgecolors=edge, linewidths=linewidth,
               depthshade=False, alpha=1.0, zorder=30)
    return None


def _flatten_local_fold(vertices, faces, insula_mask, cfg):
    """Compress local surface depth along the insula patch's PCA normal for display.

    This is a display-only deformation: fsLR vertex identities and stored anatomical
    coordinates remain unchanged. Weighting fades smoothly into neighbouring cortex.
    """
    strength = float(np.clip(cfg.get("fold_flatten_strength", 0.0), 0.0, 0.95))
    if strength <= 0 or int(np.count_nonzero(insula_mask)) < 10:
        return np.asarray(vertices, dtype=float)
    xyz = np.asarray(vertices, dtype=float)
    roi = xyz[np.asarray(insula_mask, dtype=bool)]
    center = roi.mean(axis=0)
    _u, _s, vh = np.linalg.svd(roi - center, full_matrices=False)
    normal = vh[-1]
    normal /= max(np.linalg.norm(normal), 1e-12)
    # Smoothly fade the flattening from full strength on the insula to zero in context.
    tree = cKDTree(roi)
    distance, _ = tree.query(xyz, k=1)
    fade = float(cfg.get("fold_flatten_fade_mm", 22.0))
    if fade <= 0:
        weight = (distance == 0).astype(float)
    else:
        weight = np.exp(-0.5 * (distance / fade) ** 2)
    signed_depth = (xyz - center) @ normal
    out = xyz - (strength * weight * signed_depth)[:, None] * normal[None, :]
    return out


def _add_surface_panel(ax, side, meshes, atlas_surface, mapped_sites, atlas_result,
                       cfg, mode="dv_labels", combined=False,
                       site_color_mode="input_color", tvalue_norm=None):
    vertices, faces = meshes[side]
    labels_img = atlas_surface.left if side == "left" else atlas_surface.right
    vlabels = np.rint(labels_img).astype(int)
    parcel_mask = vlabels > 0
    if not parcel_mask.any():
        ax.set_axis_off()
        ax.set_title(f"{side.capitalize()} hemisphere — no Julich labels")
        return [], [], pd.DataFrame()

    sites = _get_display_sites(mapped_sites, side, vlabels, cfg, meshes=meshes, combined=combined)

    original_vertices = np.asarray(vertices, dtype=float)
    if float(cfg.get("fold_flatten_strength", 0.0)) > 0:
        vertices = _flatten_local_fold(original_vertices, faces, parcel_mask, cfg)

    # Keep the complete atlas insula plus local surrounding inflated cortex.
    # Also retain a cortical neighbourhood beneath any displayed out-of-mask
    # contact, so its hollow QC marker is never floating over a blank background.
    context_seed = parcel_mask.copy()
    if len(sites):
        context_site_ids = sites["surface_vertex"].astype(int).to_numpy()
        context_site_ids = context_site_ids[(context_site_ids >= 0) & (context_site_ids < len(context_seed))]
        context_seed[context_site_ids] = True
    roi_mask = _context_mask(context_seed, original_vertices, faces, cfg)
    face_mask = np.any(roi_mask[faces], axis=1)
    roi_faces = faces[face_mask]
    polygons3d, polygon_labels = _split_labelled_triangles(vertices, roi_faces, vlabels)
    palette = _region_palette(atlas_result, cfg, mode)
    parcel_ids = np.unique(polygon_labels[polygon_labels > 0])
    # Only the non-insular cortical shell is translucent. Julich parcels remain
    # independently opaque (parcel_alpha), so the labels and site markers stay crisp.
    context_alpha = float(np.clip(cfg.get("context_alpha", 0.12), 0.0, 1.0))
    context = to_rgba(cfg.get("context_color", "#E4E7EB"), context_alpha)
    face_colors = np.tile(context, (len(polygons3d), 1))

    for lid in parcel_ids:
        face_colors[polygon_labels == lid] = to_rgba(
            palette.get(lid, "#999999"), float(cfg.get("parcel_alpha", 1.0)))

    # Give the surrounding cortex a stronger light/shadow gradient than the
    # atlas parcels. This preserves the atlas palette but makes the 3D relief clearer.
    elev = float(cfg.get("elev", 18))
    azim = float(cfg.get("left_azim", 180) if side == "left" else cfg.get("right_azim", 0))
    camera = _camera_direction(elev, azim)
    light_direction = camera * 0.72 + np.array([0.0, 0.0, 0.68])
    shaded = face_colors.copy()
    # Shade context and parcels separately to avoid washing out the parcel colours.
    if np.any(polygon_labels <= 0):
        idx = np.flatnonzero(polygon_labels <= 0)
        shaded[idx] = _shade_polygon_colors(
            [polygons3d[i] for i in idx], shaded[idx], light_direction,
            strength=float(cfg.get("context_shading_strength", 0.78)),
            ambient=float(cfg.get("context_ambient", 0.48)))
    if np.any(polygon_labels > 0):
        idx = np.flatnonzero(polygon_labels > 0)
        shaded[idx] = _shade_polygon_colors(
            [polygons3d[i] for i in idx], shaded[idx], light_direction,
            strength=float(cfg.get("parcel_shading_strength", 0.20)),
            ambient=float(cfg.get("parcel_ambient", 0.78)))

    mesh = Poly3DCollection(polygons3d, facecolors=shaded,
                            edgecolors="none", linewidths=0, antialiased=True,
                            zsort="average")
    mesh.set_zorder(1)
    ax.add_collection3d(mesh)

    # Continuous-looking boundaries pass through the interior of each source triangle.
    parcel_lines = _parcel_boundaries(vertices, roi_faces, vlabels, roi_mask)
    if len(parcel_lines):
        grey = Line3DCollection(parcel_lines, colors=cfg.get("parcel_boundary_color", "#747B84"),
                                linewidths=float(cfg.get("parcel_boundary_linewidth", 0.55)), alpha=0.9)
        grey.set_zorder(8)
        ax.add_collection3d(grey)

    if len(sites):
        draw_ids = sites["surface_vertex"].astype(int).to_numpy()
        sites = sites.copy()
        # Start each point exactly on the current (optionally mildly flattened)
        # surface. Then offset every member of a collision cluster tangentially
        # for legibility; the stored surface coordinates remain unchanged.
        sites["surface_x"] = vertices[draw_ids, 0]
        sites["surface_y"] = vertices[draw_ids, 1]
        sites["surface_z"] = vertices[draw_ids, 2]
        sites = _spread_overlapping_sites_3d(sites, vertices, faces, cfg)
    _draw_contacts(ax, sites, camera, cfg, site_color_mode=site_color_mode, norm=tvalue_norm)

    source_sites = mapped_sites if combined else mapped_sites[mapped_sites["hemisphere"] == side]
    shown_group = sites.get("insula_dv_group", pd.Series([], dtype=str))
    counts = shown_group.value_counts()
    title = "Insula fusionnée" if combined else f"Insula {side}"
    counts_text = " · ".join(f"{key} {counts.get(region, 0)}"
                            for key, region in (("D", "Dorsale"), ("V", "Ventrale"), ("P", "Postérieure")))
    ax.set_title(f"{title} · {len(sites)} sites · {counts_text}", fontsize=cfg.get("side_title_fontsize", 11), pad=5)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    try:
        projection = str(cfg.get("projection_type", "persp")).lower()
        if projection == "persp":
            ax.set_proj_type("persp", focal_length=float(cfg.get("focal_length", 0.92)))
        else:
            ax.set_proj_type("ortho")
    except Exception:
        pass

    # Zoom around the actual insular parcel, not the much larger surrounding
    # cortex context mask. The context mesh is still rendered, but its outer
    # parts are cropped by the axes limits. This keeps anatomical context while
    # making the insula substantially larger in the final figure.
    zoom_mask = parcel_mask if bool(cfg.get("zoom_to_insula_only", True)) else roi_mask
    zoom_vertices = vertices[np.flatnonzero(zoom_mask)]
    # Include every projected contact in the camera limits. Otherwise a valid
    # cortical candidate outside the thresholded Julich mask could be drawn but
    # cropped away by the insula-only zoom, which looks like a missing contact.
    if len(sites) and bool(cfg.get("zoom_include_projected_sites", True)):
        contact_xyz = sites[["surface_x", "surface_y", "surface_z"]].to_numpy(float)
        contact_xyz = contact_xyz[np.isfinite(contact_xyz).all(axis=1)]
        if len(contact_xyz):
            zoom_vertices = np.vstack([zoom_vertices, contact_xyz])
    mins, maxs = zoom_vertices.min(axis=0), zoom_vertices.max(axis=0)
    spans = np.maximum(maxs - mins, 1.0)
    pad_fraction = float(cfg.get("zoom_padding_fraction", 0.10))
    pad_mm = float(cfg.get("zoom_context_margin_mm", 5.0))
    pad = np.maximum(spans * pad_fraction, pad_mm)
    ax.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
    ax.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
    ax.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
    ax.set_box_aspect(spans + 2 * pad)

    return _region_handles(atlas_result, mode, cfg, parcel_ids), _status_handles(source_sites, sites, cfg), sites


def _add_legends(fig, region_handles, site_handles, cfg, colorbar_mappable=None):
    if region_handles:
        ncol = min(int(cfg.get("region_legend_ncol", 8)), len(region_handles))
        fig.legend(handles=region_handles, loc="lower center", bbox_to_anchor=(0.5, 0.075),
                   ncol=ncol, frameon=False, fontsize=float(cfg.get("legend_fontsize", 7.5)),
                   title="Parcelles Julich",
                   title_fontsize=float(cfg.get("legend_title_fontsize", 8)),
                   columnspacing=0.9, handletextpad=0.35)
    if site_handles:
        is_status_legend = any(
            any(h.get_label().startswith(key) for key in STATUS_ORDER)
            for h in site_handles
        )
        fig.legend(handles=site_handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=min(6, len(site_handles)), frameon=False,
                   fontsize=float(cfg.get("legend_fontsize", 7.5)),
                   title="Catégories de sites" if is_status_legend else "Sites — couleurs du CSV",
                   title_fontsize=float(cfg.get("legend_title_fontsize", 8)),
                   columnspacing=0.9, handletextpad=0.35)
    if colorbar_mappable is not None:
        cax = fig.add_axes([0.925, 0.31, 0.018, 0.38])
        cb = fig.colorbar(colorbar_mappable, cax=cax)
        cb.set_label("t_value", fontsize=float(cfg.get("colorbar_label_fontsize", 9)))
        cb.ax.tick_params(labelsize=float(cfg.get("colorbar_tick_fontsize", 8)))


def _combined_sites_for_hemisphere(mapped_sites, target="right"):
    # Keep original hemisphere in `display_origin_hemisphere` for auditability.
    out = mapped_sites.copy()
    out["display_origin_hemisphere"] = out["hemisphere"]
    out["hemisphere"] = target
    return out


def _make_bilateral_panel_figure(output, meshes, atlas_surface, mapped_sites, atlas_result,
                                 cfg, mode, filename, combined=False,
                                 site_color_mode="input_color", tvalue_norm=None):
    region_handles, site_handles = [], []
    colorbar_mappable = None
    if combined:
        fig = plt.figure(figsize=tuple(cfg.get("combined_figsize", [12.0, 9.0])), facecolor="white")
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        target = cfg.get("combined_target_hemisphere", "right")
        combined_data = _combined_sites_for_hemisphere(mapped_sites, target=target)
        rh, _sh, shown = _add_surface_panel(
            ax, target, meshes, atlas_surface, combined_data, atlas_result, cfg,
            mode=mode, combined=True, site_color_mode=site_color_mode, tvalue_norm=tvalue_norm)
        region_handles = rh
        site_handles = [] if site_color_mode == "t_value" else _status_handles(mapped_sites, shown, cfg)
        if not site_handles and site_color_mode == "input_color":
            site_handles = _input_color_handles(mapped_sites, shown, cfg)
    else:
        fig = plt.figure(figsize=tuple(cfg.get("bilateral_figsize", [15.0, 8.5])), facecolor="white")
        shown = []
        region_handle_map = {}
        for i, side in enumerate(("left", "right"), start=1):
            ax = fig.add_subplot(1, 2, i, projection="3d")
            r, _s, shown_side = _add_surface_panel(
                ax, side, meshes, atlas_surface, mapped_sites, atlas_result, cfg,
                mode=mode, site_color_mode=site_color_mode, tvalue_norm=tvalue_norm)
            for handle in r:
                region_handle_map[handle.get_label()] = handle
            shown.append(shown_side)
        region_handles = list(region_handle_map.values())
        shown_all = pd.concat(shown, ignore_index=True) if shown else mapped_sites.iloc[0:0]
        site_handles = [] if site_color_mode == "t_value" else _status_handles(mapped_sites, shown_all, cfg)
        if not site_handles and site_color_mode == "input_color":
            site_handles = _input_color_handles(mapped_sites, shown_all, cfg)
    fig.suptitle(cfg.get("title", "Insular sites on fsLR inflated surface"),
                 fontsize=float(cfg.get("title_fontsize", 13)), y=0.98)
    if site_color_mode == "t_value" and tvalue_norm is not None:
        import matplotlib as mpl
        mappable = mpl.cm.ScalarMappable(norm=tvalue_norm, cmap=cfg.get("tvalue_cmap", "coolwarm"))
        colorbar_mappable = mappable
    fig.subplots_adjust(left=0.015, right=0.90 if colorbar_mappable is not None else 0.985,
                        top=0.90, bottom=0.23 if region_handles else 0.10, wspace=0.02)
    _add_legends(fig, region_handles, site_handles, cfg, colorbar_mappable=colorbar_mappable)
    fig.savefig(output / filename, dpi=int(cfg.get("dpi", 300)), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output / filename
