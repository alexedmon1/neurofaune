"""Place a skull EEG array on a subject (and on the hub) through the skull-derived stereotaxic frame.

Electrode layouts are specified in skull millimetres from bregma (e.g. the
H32-style 30-electrode mouse array, ``mouse_array_coords.csv`` columns
``Xbregmm`` = ML, ``Ybregmm`` = AP). Placing those offsets 1:1 in template
millimetres is wrong whenever the template is not skull-scaled (Antwerp is
~3% longer rostro-caudally than skull mm, ~9% near bregma). Here each
electrode is placed by its skull coordinates instead:

1. In the subject's (or hub's) stereotaxic ML/AP maps -- skull coordinates
   carried through the registration -- find the brain voxels whose (ML, AP) is
   nearest the electrode's (ML, AP).
2. Of those, take the most dorsal one: the **cortical projection** of the
   electrode, i.e. the brain surface directly beneath it.

The output is the cortical point under each electrode and the parcel there,
for labelling which cortex an electrode faces. **It is not the electrode
position**: the electrode lies on the skull, above that point, and a forward
model needs it there. For positions use :func:`place_on_skull`, which lays the
layout on the subject's skull in real millimetres. The match through warped
stereotaxic maps can also be ambiguous where those maps change little across
the dorsal surface (``match_spread_mm`` reports it; on the FAC600 pilot the
front rows of the H32 array spread 1-2 mm and landed up to 1.7 mm off).
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np


def read_layout(path: Path, ml_col: str = "Xbregmm", ap_col: str = "Ybregmm",
                label_col: str = "Label", prefix: str = "E") -> List[Dict]:
    """Electrode (label, ML, AP) in skull mm from bregma; rows whose label lacks ``prefix`` are skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:     # Excel CSVs start with a BOM
        return [{"label": r[label_col], "ml": float(r[ml_col]), "ap": float(r[ap_col])}
                for r in csv.DictReader(f) if r[label_col].startswith(prefix)]


def cortical_projection(layout: List[Dict], ml_map: nib.Nifti1Image, ap_map: nib.Nifti1Image,
                        brain: np.ndarray, parcels: Optional[nib.Nifti1Image] = None,
                        names: Optional[Dict[int, str]] = None, tolerance_mm: float = 0.15,
                        world_scale: float = 1.0, spread_depth_mm: float = 0.5) -> List[Dict]:
    """Cortical point beneath each electrode, from stereotaxic ML/AP maps on any grid.

    Not an electrode position (see the module docstring and :func:`place_on_skull`).
    ``world_scale`` divides the image world coordinates (10 for 10x-inflated
    subject images) so reported positions are in true mm. Electrodes with no
    brain voxel within ``tolerance_mm`` of their (ML, AP) -- off the edge of
    the brain -- are reported with ``found = False``. ``match_spread_mm`` is the
    horizontal extent of the matching voxels within ``spread_depth_mm`` of the
    chosen one; well above ``tolerance_mm`` it means the match is ambiguous.
    """
    ml = ml_map.get_fdata()
    ap = ap_map.get_fdata()
    brain = np.asarray(brain, bool) & ((ml != 0) | (ap != 0))
    idx = np.argwhere(brain)
    mlv, apv = ml[brain], ap[brain]
    world = (ml_map.affine @ np.column_stack([idx, np.ones(len(idx))]).T).T[:, :3] / world_scale
    # "dorsal" = +S in world for RAS-ish data; use the world z component
    lab = np.asanyarray(parcels.dataobj) if parcels is not None else None
    rows = []
    for e in layout:
        d = np.hypot(mlv - e["ml"], apv - e["ap"])
        near = d <= tolerance_mm
        row = {"label": e["label"], "ml": e["ml"], "ap": e["ap"], "found": bool(near.any())}
        if near.any():
            k = np.flatnonzero(near)[np.argmax(world[near, 2])]
            # How far apart the candidates near the top are: a large spread means the match is
            # ambiguous and the chosen point is arbitrary along it.
            top = near & (world[:, 2] >= world[k, 2] - spread_depth_mm)
            spread = np.hypot(np.ptp(world[top, 0]), np.ptp(world[top, 1]))
            row.update({"x_mm": float(world[k, 0]), "y_mm": float(world[k, 1]), "z_mm": float(world[k, 2]),
                        "voxel": idx[k].tolist(), "match_error_mm": float(d[k]),
                        "match_spread_mm": float(spread)})
            if lab is not None:
                # The surface voxel can sit in the unlabelled surface-CSF layer; take
                # the most dorsal *labelled* voxel under the electrode instead.
                labelled = near & (lab[brain] > 0)
                if labelled.any():
                    kl = np.flatnonzero(labelled)[np.argmax(world[labelled, 2])]
                    v = int(lab[tuple(idx[kl])])
                    row["parcel_depth_mm"] = float(world[k, 2] - world[kl, 2])
                else:
                    v = 0
                row["parcel_id"] = v
                row["parcel"] = (names or {}).get(v, str(v))
        rows.append(row)
    return rows


def write_rows(rows: List[Dict], path: Path) -> Path:
    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    return Path(path)


def cement_footprint(t2: np.ndarray, brain: np.ndarray, affine: np.ndarray, noise_threshold: float,
                     band_vox: tuple = (4, 9), world_scale: float = 1.0) -> Dict:
    """Signal-free cement cap above the dorsal brain surface, in the horizontal plane.

    ``t2`` and ``brain`` in RAS-canonical orientation (axis 2 dorsal). For each
    column, the mean T2 in a band ``band_vox`` voxels above the dorsal brain
    surface (default 0.6-1.35 mm at 150 um) is compared with
    ``noise_threshold``; the largest connected signal-free region is the cap.

    This is a **weak** implant-route bregma cue: electrodes on a thin-film array
    are not visible on RARE, so all that can be measured is the cement over it.
    The cap's medio-lateral midpoint estimates the midline. Its centroid only
    estimates the array centre if the cement was laid symmetrically, which
    is often not the case where a connector is cemented behind the array.

    Returns the cap mask (2-D), its centroid and per-row ML midpoints in world mm.
    """
    from scipy import ndimage

    brain = np.asarray(brain, bool)
    z = np.arange(brain.shape[2])
    has = brain.any(axis=2)
    top = ndimage.median_filter(np.where(has, np.where(brain, z, -1).max(axis=2), -1), 5)
    band = np.full(has.shape, np.nan)
    for i, j in zip(*np.nonzero(has)):
        zz = top[i, j] + np.arange(*band_vox)
        zz = zz[zz < t2.shape[2]]
        band[i, j] = t2[i, j, zz].mean()
    dark = has & (band < noise_threshold)
    lab, n = ndimage.label(ndimage.binary_opening(dark, iterations=2))
    if n == 0:
        return {"found": False}
    cap = ndimage.binary_fill_holes(lab == (np.argmax(ndimage.sum(dark, lab, range(1, n + 1))) + 1))
    ij = np.argwhere(cap)
    zc = float(top[cap].mean())
    world = (affine @ np.column_stack([ij, np.full(len(ij), zc), np.ones(len(ij))]).T).T[:, :3] / world_scale
    rows = []
    for j in np.unique(ij[:, 1]):
        xs = world[ij[:, 1] == j, 0]
        if xs.size >= 5:
            rows.append({"y_mm": float(world[ij[:, 1] == j, 1].mean()), "x_min": float(xs.min()),
                         "x_max": float(xs.max()), "x_mid": float((xs.min() + xs.max()) / 2)})
    voxel_area = float(np.prod(np.abs(np.diag(affine)[:2]))) / world_scale ** 2
    return {"found": True, "mask": cap, "centroid_mm": world.mean(axis=0).tolist(),
            "area_mm2": float(cap.sum() * voxel_area), "row_midpoints": rows,
            "x_extent_mm": [float(world[:, 0].min()), float(world[:, 0].max())],
            "y_extent_mm": [float(world[:, 1].min()), float(world[:, 1].max())]}


# ---------------------------------------------------------------------------------------------
# Electrode positions: the layout laid on the subject's skull, in real millimetres
# ---------------------------------------------------------------------------------------------
#
# A thin-film array is a physical object: its electrode spacing is fixed in mm whatever the size
# of the head, and it bends over the skull without stretching. So the layout is not warped with
# the brain. It is laid over the subject's own outer skull surface from bregma, in a rigid skull
# frame (:func:`neurofaune.atlas.stereotaxic.fit_subject_skull_frame`):
#
# 1. The brain edge is found on the subject's **unstripped** T2w: in each column of the frame,
#    where the signal falls below ``edge_fraction`` of the brain just beneath it in that column
#    (so a residual bias field does not matter). Its position relative to the brain mask's
#    boundary is the median over the dorsal region, so the mask's own margin cancels.
# 2. The outer skull surface is the level ``skull_mm`` above that edge (the skull and dura are
#    one dark band on T2w RARE; their outer face is not resolved at ~150 um, so this is a set
#    thickness, reported with the result).
# 3. Draping: the layout's AP is arc length along the skull midline from bregma, and its ML is
#    arc length along the skull in the coronal plane at that AP, from the midline. A vertical
#    drop at the nominal ML/AP is computed beside it for comparison; it stretches lateral rows.


def _signed_distance(mask: np.ndarray, vox_mm) -> np.ndarray:
    """Signed distance to the mask boundary (mm; + outside), zero on the voxel faces.

    The plain EDT difference puts the boundary voxels at +-1 voxel; half a voxel is taken off
    each side so the zero level is the face between inside and outside voxels.
    """
    from scipy import ndimage
    mask = np.asarray(mask, bool)
    half = 0.5 * float(np.min(vox_mm))
    out = ndimage.distance_transform_edt(~mask, sampling=vox_mm)
    inn = ndimage.distance_transform_edt(mask, sampling=vox_mm)
    return np.where(mask, -(inn - half), out - half)


def _to_frame_grid(vol: np.ndarray, affine: np.ndarray, frame: Dict, axes, order: int, mode: str) -> np.ndarray:
    from scipy import ndimage
    from neurofaune.atlas.stereotaxic import skull_to_world

    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    w = skull_to_world(frame, np.stack([X, Y, Z], -1).reshape(-1, 3))
    v = (np.linalg.inv(affine) @ np.column_stack([w, np.ones(len(w))]).T)[:3]
    return ndimage.map_coordinates(np.asarray(vol, np.float32), v, order=order, mode=mode,
                                   cval=0.0).reshape(X.shape)


def skull_surface(t2: np.ndarray, t2_affine: np.ndarray, brain: np.ndarray, brain_affine: np.ndarray,
                  frame: Dict, skull_mm: float = 0.25, edge_fraction: float = 0.5, grid_mm: float = 0.05,
                  region: Optional[Dict] = None, margin_mm: float = 1.0, above_mm: float = 2.0) -> Dict:
    """Outer skull surface height over the subject's skull frame (ML, AP -> up), see the notes above.

    ``t2`` must be unstripped; affines are voxel -> world in **true** mm. Raises ``ValueError``
    when the T2w looks skull-stripped (no signal outside the brain), because the brain edge is
    then just the mask again.
    """
    from scipy import ndimage
    from neurofaune.atlas.stereotaxic import MOUSE_DORSAL_REGION, world_to_skull

    region = region or MOUSE_DORSAL_REGION
    brain = np.asarray(brain, bool)
    vox_mm = np.linalg.norm(brain_affine[:3, :3], axis=0)
    sd_native = _signed_distance(brain, vox_mm)
    bw = (brain_affine @ np.column_stack([np.argwhere(brain), np.ones(int(brain.sum()))]).T).T[:, :3]
    bq = world_to_skull(frame, bw)
    lo, hi = bq.min(0) - margin_mm, bq.max(0) + margin_mm
    hi[2] = bq[:, 2].max() + above_mm
    axes = [np.arange(lo[i], hi[i], grid_mm) for i in range(3)]
    sd = _to_frame_grid(sd_native, brain_affine, frame, axes, 1, "nearest")
    t2g = _to_frame_grid(t2, t2_affine, frame, axes, 1, "constant")
    x, y, z = axes

    # 1. brain edge relative to the mask boundary
    ix = np.flatnonzero((x > region["ml"][0]) & (x < region["ml"][1]))[::4]
    iy = np.flatnonzero((y > region["ap"][0]) & (y < region["ap"][1]))[::4]
    edge_sd, outside_vals = [], []
    for i in ix:
        for j in iy:
            col_sd, col_t2 = sd[i, j], t2g[i, j]
            inside = np.flatnonzero(col_sd < -0.4)
            ref_sel = (col_sd > -0.6) & (col_sd < -0.2)
            if not len(inside) or not ref_sel.any():
                continue
            outside_vals.append(col_t2[(col_sd > 0.3) & (col_sd < 0.8)])
            ref = float(np.median(col_t2[ref_sel]))
            if ref <= 0:
                continue
            k0 = inside.max()
            thr = edge_fraction * ref
            below = np.flatnonzero(col_t2[k0:] < thr)
            if len(below) and 0 < below[0] and below[0] * grid_mm < 1.0:
                j = k0 + below[0]                       # interpolate the crossing between j-1 and j
                f = (col_t2[j - 1] - thr) / (col_t2[j - 1] - col_t2[j])
                edge_sd.append(float(col_sd[j - 1] + f * (col_sd[j] - col_sd[j - 1])))
    if not edge_sd:
        raise ValueError("no brain edge found in the dorsal region; is the frame right?")
    out = np.concatenate(outside_vals) if outside_vals else np.zeros(0)
    if out.size and np.mean(out == 0) > 0.5:
        raise ValueError("the T2w has no signal just outside the brain: it looks skull-stripped; "
                         "pass the unstripped image")
    edge = float(np.median(edge_sd))
    level = edge + skull_mm

    # 2. top crossing of the (lightly smoothed) signed distance at `level`, per column, sub-voxel
    s = ndimage.gaussian_filter(sd, 0.1 / grid_mm)
    inside = s <= level
    has = inside.any(2)
    kk = np.clip(inside.shape[2] - 1 - np.argmax(inside[:, :, ::-1], 2), 0, len(z) - 2)
    s0 = np.take_along_axis(s, kk[..., None], 2)[..., 0]
    s1 = np.take_along_axis(s, (kk + 1)[..., None], 2)[..., 0]
    frac = np.clip((level - s0) / np.where(s1 != s0, s1 - s0, 1.0), 0, 1)
    H = np.where(has, z[0] + (kk + frac) * grid_mm, np.nan)
    Hs = ndimage.gaussian_filter(np.where(np.isnan(H), np.nanmin(H), H), 0.15 / grid_mm)
    return {"axes": axes, "height": H, "height_smooth": Hs, "grid_mm": grid_mm,
            "brain_edge_signed_distance_mm": edge,
            "brain_edge_iqr_mm": [float(np.percentile(edge_sd, 25)), float(np.percentile(edge_sd, 75))],
            "n_edge_columns": len(edge_sd), "skull_mm": skull_mm, "surface_level_mm": level,
            "edge_fraction": edge_fraction}


def _arc_to(curve, target: float, lo: float, hi: float, n: int = 4000) -> float:
    """Parameter u (signed) where the arc length from u = 0 along (u, curve(u)) reaches |target|."""
    if target == 0:
        return 0.0
    u = np.linspace(0.0, lo if target < 0 else hi, n)
    h = curve(u)
    bad = np.flatnonzero(np.isnan(h))
    if len(bad):                                  # the surface ends (off the head): stop there
        u, h = u[: bad[0]], h[: bad[0]]
    if len(u) < 2:
        return float("nan")
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(u), np.diff(h)))])
    if abs(target) > arc[-1]:
        return float("nan")
    return float(np.interp(abs(target), arc, np.abs(u)) * np.sign(target))


def drape_layout(layout: List[Dict], surface: Dict) -> List[Dict]:
    """Skull-frame position of each electrode, draped (arc length) and by vertical drop."""
    from scipy.interpolate import RegularGridInterpolator

    x, y, _ = surface["axes"]
    Hi = RegularGridInterpolator((x, y), surface["height"], bounds_error=False)
    Hs = RegularGridInterpolator((x, y), surface["height_smooth"], bounds_error=False)
    rows = []
    for e in layout:
        ap = _arc_to(lambda u: Hs(np.column_stack([np.zeros_like(u), u])), e["ap"], y[0], y[-1])
        ml = (_arc_to(lambda u: Hs(np.column_stack([u, np.full_like(u, ap)])), e["ml"], x[0], x[-1])
              if np.isfinite(ap) else float("nan"))
        up = float(Hi([[ml, ap]])[0]) if np.isfinite(ml) else float("nan")
        drop_up = float(Hi([[e["ml"], e["ap"]]])[0])
        rows.append({"label": e["label"], "ml": e["ml"], "ap": e["ap"],
                     "found": bool(np.isfinite(up)), "skull_ml": ml, "skull_ap": ap, "skull_up": up,
                     "drop_ml": e["ml"], "drop_ap": e["ap"], "drop_up": drop_up})
    return rows


def film_strain(layout: List[Dict], positions: Dict[str, np.ndarray]) -> List[Dict]:
    """Each electrode against its nearest layout neighbour: layout distance vs placed chord.

    A film bends but does not stretch, so for short spacings the chord should match the layout
    distance; large strain means the placement stretched or folded the array.
    """
    lab = [e["label"] for e in layout]
    xy = np.array([[e["ml"], e["ap"]] for e in layout], float)
    pairs = set()
    for n in range(len(lab)):
        d = np.hypot(*(xy - xy[n]).T)
        d[n] = np.inf
        pairs.add(tuple(sorted((n, int(np.argmin(d))))))
    out = []
    for a, b in sorted(pairs):
        d0 = float(np.hypot(*(xy[a] - xy[b])))
        if lab[a] in positions and lab[b] in positions:
            d1 = float(np.linalg.norm(np.asarray(positions[lab[a]]) - np.asarray(positions[lab[b]])))
            out.append({"pair": f"{lab[a]}-{lab[b]}", "layout_mm": d0, "placed_mm": d1, "strain": d1 / d0 - 1})
    return out


def place_on_skull(layout: List[Dict], t2: np.ndarray, t2_affine: np.ndarray, brain: np.ndarray,
                   brain_affine: np.ndarray, frame: Dict, skull_mm: float = 0.25, **surface_kw) -> Dict:
    """Electrode positions: ``layout`` (skull mm from bregma) draped on the subject's outer skull.

    ``frame`` from :func:`neurofaune.atlas.stereotaxic.fit_subject_skull_frame`; images as in
    :func:`skull_surface` (true-mm affines, unstripped T2w). Each row gives the position in
    subject world (``x_mm, y_mm, z_mm``, true mm) and in the skull frame, the vertical-drop
    alternative and how far the two differ, and the signed distance to the brain mask
    (+ outside). ``film`` compares neighbour spacings with the layout (draped and dropped).
    """
    from neurofaune.atlas.stereotaxic import skull_to_world

    surface = skull_surface(t2, t2_affine, brain, brain_affine, frame, skull_mm=skull_mm, **surface_kw)
    rows = drape_layout(layout, surface)
    vox_mm = np.linalg.norm(brain_affine[:3, :3], axis=0)
    sd = _signed_distance(np.asarray(brain, bool), vox_mm)
    from scipy import ndimage
    draped, dropped = {}, {}
    for r in rows:
        if not r["found"]:
            continue
        w = skull_to_world(frame, [[r["skull_ml"], r["skull_ap"], r["skull_up"]]])[0]
        wd = skull_to_world(frame, [[r["drop_ml"], r["drop_ap"], r["drop_up"]]])[0]
        v = (np.linalg.inv(brain_affine) @ np.r_[w, 1.0])[:3]
        r.update({"x_mm": float(w[0]), "y_mm": float(w[1]), "z_mm": float(w[2]),
                  "drape_vs_drop_mm": float(np.linalg.norm(w - wd)),
                  "brain_distance_mm": float(ndimage.map_coordinates(sd, v[:, None], order=1)[0])})
        draped[r["label"]], dropped[r["label"]] = w, wd
    film = {"drape": film_strain(layout, draped), "drop": film_strain(layout, dropped)}
    stats = {k: v for k, v in surface.items() if k not in ("axes", "height", "height_smooth")}
    summary = {k: {"median": float(np.median([p["strain"] for p in v])),
                   "max_abs": float(np.max(np.abs([p["strain"] for p in v])))} for k, v in film.items() if v}
    return {"rows": rows, "surface": stats, "film": film, "film_strain": summary, "_surface": surface}
