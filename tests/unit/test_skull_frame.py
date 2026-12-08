"""Subject skull frame (bregma) and electrode arrays draped on the skull, on synthetic heads."""

import json

import numpy as np
import pytest

from neurofaune.atlas.electrodes import cortical_projection, film_strain, place_on_skull
from neurofaune.atlas.stereotaxic import (load_atlas_skull_frame, rigid_fit, skull_to_world,
                                          fit_subject_skull_frame, world_to_skull)


def _rot(deg_x=0.0, deg_z=0.0):
    ax, az = np.radians(deg_x), np.radians(deg_z)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ rx


def _head(vox=0.1, centre=(0.0, 0.0, -2.0), semi=(4.0, 5.0, 2.2), skull_mm=0.25):
    """Ellipsoid brain (T2 100), a dark skull band skull_mm thick (5), soft tissue above (60)."""
    shape = (110, 130, 75)
    aff = np.diag([vox, vox, vox, 1.0])
    aff[:3, 3] = [-5.5, -6.5, -4.5]
    ijk = np.indices(shape).reshape(3, -1).T
    w = ijk * vox + aff[:3, 3]
    r = np.sqrt((((w - centre) / semi) ** 2).sum(1)).reshape(shape)
    brain = r <= 1.0
    # approximate distance outside the ellipsoid surface (mm) along the radial direction
    d_out = (r - 1.0) * np.min(semi)
    t2 = np.where(brain, 100.0, np.where(d_out < skull_mm, 5.0, np.where(d_out < 1.2, 60.0, 0.0)))
    return t2, brain, aff


def _identity_frame(bregma=(0.0, 0.0, 0.2)):
    m = np.eye(4)
    m[:3, 3] = -np.asarray(bregma) * [1, 1, 0]
    return {"world_to_skull": m, "bregma_world_mm": np.asarray(bregma, float)}


LAYOUT = [{"label": f"E{n}", "ml": ml, "ap": ap} for n, (ml, ap) in enumerate(
    [(ml, ap) for ap in (-3.0, -1.5, 0.0, 1.5) for ml in (-3.0, -1.8, -0.6, 0.6, 1.8, 3.0)], start=1)]


def test_rigid_fit_recovers_rotation_and_shift():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(200, 3))
    R0, t0 = _rot(10, -25), np.array([1.0, -2.0, 0.5])
    R, t, res = rigid_fit(p, p @ R0.T + t0)
    assert np.allclose(R, R0, atol=1e-9) and np.allclose(t, t0, atol=1e-9) and res.max() < 1e-9


def test_load_atlas_skull_frame_reads_generic_and_antwerp_keys(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"bregma_antwerp_mm": [0, 1.5, 2.8], "antwerp_to_stereotaxic_local_affine": np.eye(4).tolist()}))
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"bregma_atlas_mm": [1, 2, 3], "atlas_to_stereotaxic_affine": np.eye(4).tolist()}))
    assert np.allclose(load_atlas_skull_frame(a)["bregma_atlas_mm"], [0, 1.5, 2.8])
    assert np.allclose(load_atlas_skull_frame(g)["bregma_atlas_mm"], [1, 2, 3])
    bad = tmp_path / "b.json"
    bad.write_text("{}")
    with pytest.raises(ValueError):
        load_atlas_skull_frame(bad)


@pytest.mark.parametrize("scale", [1.0, 1.04])
def test_subject_skull_frame_recovers_bregma_and_axes(scale):
    _, brain, aff = _head()
    b_subj = np.array([0.3, 1.0, 0.45])                  # bregma on the skull, subject world
    Rsa, csa = _rot(8, 12), np.array([2.0, -1.0, 3.0])   # subject -> atlas: rotation, scale, shift
    s2a = lambda p: scale * np.asarray(p) @ Rsa.T + csa  # noqa: E731
    a2s = lambda q: ((np.asarray(q) - csa) / scale) @ Rsa  # noqa: E731
    # atlas -> skull (ML, AP, DV): undo the subject->atlas map, measure from bregma, DV downward
    local = np.eye(4)
    local[:3, :3] = np.diag([1, 1, -1]) @ (Rsa.T / scale)
    local[:3, 3] = -np.diag([1, 1, -1]) @ (Rsa.T / scale) @ csa - np.diag([1, 1, -1]) @ b_subj
    frame = fit_subject_skull_frame(brain, aff, s2a, a2s, {"bregma_atlas_mm": s2a(b_subj[None])[0], "atlas_to_stereo": local})
    assert np.allclose(frame["bregma_world_mm"], b_subj, atol=1e-9)
    assert np.allclose(frame["world_to_skull"][:3, :3], np.eye(3), atol=1e-6)       # rigid, axes recovered
    q = world_to_skull(frame, b_subj[None])[0]
    assert q[0] == pytest.approx(0, abs=1e-9) and q[1] == pytest.approx(0, abs=1e-9)
    assert np.allclose(skull_to_world(frame, world_to_skull(frame, [[1.0, 2.0, 3.0]])), [[1.0, 2.0, 3.0]])
    assert frame["residual_mm"]["rms"] < 1e-6 or scale != 1.0


def test_place_on_skull_keeps_spacing_and_sits_skull_mm_outside():
    t2, brain, aff = _head(skull_mm=0.25)
    frame = _identity_frame()
    res = place_on_skull(LAYOUT, t2, aff, brain, aff, frame, skull_mm=0.25, grid_mm=0.1)
    rows = res["rows"]
    assert all(r["found"] for r in rows)
    dist = np.array([r["brain_distance_mm"] for r in rows])
    assert np.all(np.abs(dist - 0.25) < 0.06)                         # skull_mm outside the brain
    assert res["film_strain"]["drape"]["max_abs"] < 0.03                # a film does not stretch
    assert res["film_strain"]["drop"]["max_abs"] > res["film_strain"]["drape"]["max_abs"]
    # the T2 edge sets the surface, so a one-voxel-larger mask barely moves the array
    from scipy import ndimage
    res2 = place_on_skull(LAYOUT, t2, aff, ndimage.binary_dilation(brain), aff, frame, skull_mm=0.25, grid_mm=0.1)
    move = [np.linalg.norm(np.subtract([a["x_mm"], a["y_mm"], a["z_mm"]], [b["x_mm"], b["y_mm"], b["z_mm"]]))
            for a, b in zip(rows, res2["rows"])]
    assert max(move) < 0.08


def test_place_on_skull_refuses_a_skull_stripped_t2():
    t2, brain, aff = _head()
    with pytest.raises(ValueError, match="skull-stripped"):
        place_on_skull(LAYOUT, t2 * brain, aff, brain, aff, _identity_frame(), grid_mm=0.1)


def test_film_strain_pairs_nearest_neighbours():
    lay = [{"label": "A", "ml": 0.0, "ap": 0.0}, {"label": "B", "ml": 1.0, "ap": 0.0}, {"label": "C", "ml": 3.0, "ap": 0.0}]
    out = film_strain(lay, {"A": [0, 0, 0], "B": [1.1, 0, 0], "C": [3.1, 0, 0]})
    pairs = {p["pair"]: p for p in out}
    assert set(pairs) == {"A-B", "B-C"}
    assert pairs["A-B"]["strain"] == pytest.approx(0.1)


def test_cortical_projection_reports_match_spread():
    import nibabel as nib
    shape = (21, 21, 12)
    aff = np.diag([0.1, 0.1, 0.1, 1.0]); aff[:3, 3] = [-1.0, -1.0, 0.0]
    world = np.einsum("ab,bijk->aijk", aff[:3, :3], np.indices(shape)) + aff[:3, 3:4, None, None]
    brain = np.zeros(shape, bool); brain[2:19, 2:19, 1:9] = True
    ml = np.where(brain, world[0], 0.0)
    flat_ap = np.where(brain, np.round(world[1], 0), 0.0)               # degenerate AP map: 1 mm steps
    rows = cortical_projection([{"label": "E1", "ml": 0.3, "ap": 0.0}], nib.Nifti1Image(ml, aff),
                               nib.Nifti1Image(flat_ap, aff), brain, tolerance_mm=0.05)
    assert rows[0]["match_spread_mm"] > 0.5                              # the ambiguity is reported


def test_skull_frame_to_anat_needs_an_atlas_frame(tmp_path):
    from neurofaune.preprocess.workflows.anat_atlas import propagate_skull_frame
    with pytest.raises(ValueError, match="no skull-derived bregma"):
        propagate_skull_frame({"atlas": {}}, "sub-1", "ses-1", tmp_path)


def test_read_layout_tolerates_an_excel_bom(tmp_path):
    from neurofaune.atlas.electrodes import read_layout
    p = tmp_path / "layout.csv"
    p.write_bytes("﻿Label,Xbregmm,Ybregmm\nE1,-4.1,-4.2\nBregma,0,0\n".encode("utf-8"))
    assert read_layout(p) == [{"label": "E1", "ml": -4.1, "ap": -4.2}]
