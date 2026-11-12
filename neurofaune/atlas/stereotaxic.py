"""Skull-derived stereotaxic frame (bregma origin) for a template, from coordinate maps.

Perens et al. 2023 ship, for every brain voxel of their MRI template, its
coordinates in a skull-derived stereotaxic system. Bregma and lambda were
found where fitted coronal, sagittal and lambdoid sutures meet on micro-CT,
then carried onto the MRI template (``mri_coords_{x,y,z}.nii.gz``, mm):

- x = |medio-lateral| distance from the midline (unsigned)
- y = antero-posterior from bregma (+ rostral)
- z = dorso-ventral below bregma (+ ventral)

The maps exist only inside the brain; bregma itself lies on the skull, just
above it. So the frame is recovered by least squares as an affine map from
world position to (ML, AP, DV) over the brain voxels, and bregma is the point
where that map is zero. The residual of the fit shows whether the maps really
are one rigid, scaled frame.

:func:`fit_subject_skull_frame` then gives a *subject* the same frame, rigid, through
its own T2w -> atlas registration (bregma origin; ML, AP, up in real mm).
"""

from typing import Dict, Tuple

import numpy as np


def fit_frame(coords: Tuple[np.ndarray, np.ndarray, np.ndarray], hemisphere: np.ndarray,
              affine: np.ndarray, max_voxels: int = 400_000, seed: int = 0) -> Dict:
    """Fit world(mm, RAS) -> stereotaxic (ML, AP, DV) as an affine map.

    Parameters
    ----------
    coords : (x, y, z) arrays
        Unsigned ML, signed AP, signed DV, in mm; 0 outside the brain.
    hemisphere : array
        Non-zero on one hemisphere, used to sign ML.
    affine : 4x4
        Voxel index -> world (mm) for the arrays.

    Returns
    -------
    dict
        ``world_to_stereo`` (4x4), ``bregma_world_mm`` (3,), unit axis
        directions in world space (``ml_axis`` = +right after sign fixing,
        ``ap_axis`` = +rostral, ``dv_axis`` = +ventral), per-axis scale
        (stereotaxic mm per world mm) and fit residuals (mm).
    """
    x, y, z = (np.asarray(c, float) for c in coords)
    inside = (x != 0) | (y != 0) | (z != 0)
    idx = np.argwhere(inside)
    rng = np.random.default_rng(seed)
    if len(idx) > max_voxels:
        idx = idx[rng.choice(len(idx), max_voxels, replace=False)]
    i, j, k = idx.T
    side = np.where(np.asarray(hemisphere)[i, j, k] != 0, 1.0, -1.0)
    target = np.column_stack([x[i, j, k] * side, y[i, j, k], z[i, j, k]])
    world = (affine @ np.column_stack([idx, np.ones(len(idx))]).T).T[:, :3]
    design = np.column_stack([world, np.ones(len(world))])
    sol, *_ = np.linalg.lstsq(design, target, rcond=None)      # (4, 3)
    m = np.eye(4)
    m[:3, :3] = sol[:3].T
    m[:3, 3] = sol[3]
    resid = target - design @ sol
    # +ML should point to the subject's right (+x world).
    if m[0, 0] < 0:
        m[0, :] *= -1
    bregma = np.linalg.solve(m[:3, :3], -m[:3, 3])
    inv = np.linalg.inv(m[:3, :3])
    axes = {name: inv[:, n] / np.linalg.norm(inv[:, n]) for n, name in enumerate(("ml_axis", "ap_axis", "dv_axis"))}
    return {
        "world_to_stereo": m,
        "bregma_world_mm": bregma,
        **axes,
        "scale_stereo_per_world": np.linalg.norm(m[:3, :3], axis=1),
        "residual_mm": {"rms": float(np.sqrt((resid ** 2).mean())),
                        "max_abs": float(np.abs(resid).max()),
                        "per_axis_rms": np.sqrt((resid ** 2).mean(axis=0)).tolist()},
    }


def stereo_to_world(frame: Dict, points_stereo: np.ndarray) -> np.ndarray:
    """Stereotaxic (ML, AP, DV) mm -> world mm."""
    inv = np.linalg.inv(frame["world_to_stereo"])
    p = np.atleast_2d(np.asarray(points_stereo, float))
    return (inv @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]


def world_to_stereo(frame: Dict, points_world: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(np.asarray(points_world, float))
    return (frame["world_to_stereo"] @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]


# ---------------------------------------------------------------------------------------------
# A subject's own skull frame (bregma origin), through its registration to an atlas
# ---------------------------------------------------------------------------------------------
#
# The atlas carries bregma and a skull frame (for Antwerp: Perens micro-CT bregma, and the
# local atlas-mm -> skull-mm affine fitted over the dorsal head; see ``antwerp.py``). A subject
# gets them through the T2w -> atlas registration it already has. The frame is kept **rigid**
# (rotation + shift, no scale) so that physical objects placed in it -- an electrode film, a
# probe track -- keep their real millimetres; the warped ``stereotaxic_*_mm`` maps are anatomical
# correspondence, not a ruler (their DV isolines bow ~0.5 mm at the midline).

#: Dorsal head region (skull ML, AP, DV mm) used to fit a mouse frame: the area an EEG array or
#: a cranial window covers. Rat or other uses pass their own.
MOUSE_DORSAL_REGION = {"ml": (-5.0, 5.0), "ap": (-5.5, 3.5), "dv_max": 2.5}


def rigid_fit(src: np.ndarray, dst: np.ndarray):
    """Least-squares rigid map (rotation + translation, no scale) ``src -> dst`` (Kabsch).

    Returns ``R`` (3x3), ``t`` (3,) and the residual distance of every point (mm).
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    sc, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc).T @ (dst - dc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = dc - R @ sc
    return R, t, np.linalg.norm(src @ R.T + t - dst, axis=1)


def load_atlas_skull_frame(path) -> Dict:
    """Atlas bregma (atlas world mm) and the local atlas-mm -> skull (ML, AP, DV) affine.

    Reads generic keys (``bregma_atlas_mm``, ``atlas_to_stereotaxic_affine``) or the Antwerp
    hub's ``stereotaxic.json`` (``bregma_antwerp_mm``, ``antwerp_to_stereotaxic_local_affine``).
    Skull coordinates: ML + = right, AP + = rostral, DV + = ventral, all from bregma.
    """
    import json
    from pathlib import Path

    info = json.loads(Path(path).read_text())
    bregma = info.get("bregma_atlas_mm", info.get("bregma_antwerp_mm"))
    local = info.get("atlas_to_stereotaxic_affine", info.get("antwerp_to_stereotaxic_local_affine"))
    if bregma is None or local is None:
        raise ValueError(f"{path}: no atlas bregma / skull-frame affine (expected bregma_atlas_mm and "
                         "atlas_to_stereotaxic_affine)")
    return {"bregma_atlas_mm": np.asarray(bregma, float), "atlas_to_stereo": np.asarray(local, float),
            "source": info.get("source", str(path)), "path": str(path)}


def fit_subject_skull_frame(brain: np.ndarray, affine: np.ndarray, subject_to_atlas, atlas_to_subject,
                        atlas_frame: Dict, region: Dict = None, shell_mm: float = 1.5,
                        n_points: int = 6000, seed: int = 0) -> Dict:
    """Rigid skull frame (ML, AP, up; mm from bregma) in a subject's world, through its atlas registration.

    Parameters
    ----------
    brain : bool array
        The subject's brain mask (the one its registration used).
    affine : 4x4
        Voxel -> subject world, **true** mm (divide an inflated header by the voxel scale first).
    subject_to_atlas, atlas_to_subject : callables
        Map (n, 3) world points, true mm, between subject and atlas through the registration
        (e.g. :func:`neurofaune.atlas.label_transfer.transform_points_mm` with the scale applied).
    atlas_frame : dict
        From :func:`load_atlas_skull_frame`.
    region : dict
        Skull-frame region to fit over (``ml``, ``ap`` ranges, ``dv_max``); default
        :data:`MOUSE_DORSAL_REGION`.

    Brain points within ``shell_mm`` of the dorsal surface are carried into the atlas and into
    skull coordinates; a rigid fit of those gives the frame, so the axes carry no scale. The ML/AP
    origin is bregma carried into the subject (``bregma_world_mm``). The height origin is left
    where the fit puts it: bregma's height is the least certain coordinate (it lies on the skull,
    outside the brain that drove the registration), so heights should be measured on the
    subject's own image, as :func:`neurofaune.atlas.electrodes.skull_surface` does.

    Returns ``world_to_skull`` (4x4, true mm -> ML, AP, up), ``bregma_world_mm``, where the rigid
    fit itself puts that bregma (``bregma_in_fit_mm``: its ML/AP size shows how far the rigid frame
    and the carried bregma disagree), and the fit residuals.
    """
    from scipy import ndimage

    region = region or MOUSE_DORSAL_REGION
    brain = np.asarray(brain, bool)
    vox_mm = np.linalg.norm(affine[:3, :3], axis=0)
    depth = ndimage.distance_transform_edt(brain, sampling=vox_mm)
    idx = np.argwhere(brain & (depth <= shell_mm))
    world = (affine @ np.column_stack([idx, np.ones(len(idx))]).T).T[:, :3]
    world = world[world[:, 2] > np.median(world[:, 2])]              # coarse dorsal half
    rng = np.random.default_rng(seed)
    if len(world) > n_points:
        world = world[rng.choice(len(world), n_points, replace=False)]
    local = atlas_frame["atlas_to_stereo"]
    stereo = (local @ np.column_stack([subject_to_atlas(world), np.ones(len(world))]).T).T[:, :3]
    keep = ((stereo[:, 0] > region["ml"][0]) & (stereo[:, 0] < region["ml"][1])
            & (stereo[:, 1] > region["ap"][0]) & (stereo[:, 1] < region["ap"][1])
            & (stereo[:, 2] < region["dv_max"]))
    if keep.sum() < 50:
        raise ValueError(f"only {int(keep.sum())} brain points fall in the skull-frame region {region}")
    target = stereo[keep] * np.array([1.0, 1.0, -1.0])               # DV (+ ventral) -> up
    R, t, resid = rigid_fit(world[keep], target)
    bregma = np.asarray(atlas_to_subject(atlas_frame["bregma_atlas_mm"][None, :]), float)[0]
    in_fit = R @ bregma + t
    t = t - np.array([in_fit[0], in_fit[1], 0.0])                   # ML/AP origin exactly at bregma
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, t
    return {"world_to_skull": m, "bregma_world_mm": bregma, "bregma_in_fit_mm": in_fit,
            "n_points": int(keep.sum()), "region": region,
            "residual_mm": {"median": float(np.median(resid)), "p95": float(np.percentile(resid, 95)),
                            "rms": float(np.sqrt((resid ** 2).mean()))},
            "atlas_frame_source": atlas_frame.get("source")}


def world_to_skull(frame: Dict, points_world: np.ndarray) -> np.ndarray:
    """Subject world (true mm) -> skull (ML, AP, up) mm."""
    p = np.atleast_2d(np.asarray(points_world, float))
    return p @ frame["world_to_skull"][:3, :3].T + frame["world_to_skull"][:3, 3]


def skull_to_world(frame: Dict, points_skull: np.ndarray) -> np.ndarray:
    """Skull (ML, AP, up) mm -> subject world (true mm)."""
    p = np.atleast_2d(np.asarray(points_skull, float))
    return (p - frame["world_to_skull"][:3, 3]) @ frame["world_to_skull"][:3, :3]
