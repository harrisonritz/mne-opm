"""Tests of the face-only coregistration fit (``custom.preprocessing.coreg``)."""

import numpy as np
import pytest

from custom.preprocessing.coreg import _weighted_rigid, face_points, fit_face_icp

BOX = {"y_min": 0.045, "z_min": -0.07, "z_max": 0.05}


def _rigid(angles_deg, shift):
    """A 4x4 rigid transform from three small rotations (deg) and a shift (m)."""
    from mne.transforms import rotation, translation

    return translation(*shift) @ rotation(*np.radians(angles_deg))


def _head(n=6000, seed=0):
    """Points of a bumpy ellipsoid (so a rigid fit is unique), meters."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    radius = 1 + 0.08 * np.sin(5 * u[:, 0]) * np.cos(4 * u[:, 2]) + 0.05 * u[:, 1] ** 3
    return u * radius[:, None] * np.array([0.075, 0.095, 0.085])


def test_face_points_keeps_the_box():
    points = np.array(
        [[0, 0.08, 0.0], [0, 0.03, 0.0], [0, 0.08, 0.09], [0, 0.08, -0.1]]
    )
    assert face_points(points, BOX).tolist() == [[0, 0.08, 0.0]]


def test_weighted_rigid_recovers_a_transform():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    true = _rigid((10, -20, 5), (0.1, -0.2, 0.3))
    dst = src @ true[:3, :3].T + true[:3, 3]
    np.testing.assert_allclose(_weighted_rigid(src, dst, np.ones(50)), true, atol=1e-10)


@pytest.mark.parametrize("fiducial_weight", [0.0, 10.0])
def test_fit_recovers_the_transform_from_a_poor_start(fiducial_weight):
    from mne.transforms import apply_trans

    scalp = _head()
    true = _rigid((4, -3, 6), (0.004, -0.006, 0.003))  # head -> MRI
    inverse = np.linalg.inv(true)
    head = apply_trans(inverse, scalp)
    face = face_points(head, BOX)
    assert len(face) > 300
    fid_mri = np.array([[-0.075, 0, 0], [0, 0.095, 0], [0.075, 0, 0]])
    fid_head = apply_trans(inverse, fid_mri)
    init = _rigid((2, 2, -2), (0.003, 0.002, -0.003)) @ true
    trans, report = fit_face_icp(
        face, fid_head, scalp, fid_mri, init, fiducial_weight=fiducial_weight
    )
    moved = np.linalg.norm(apply_trans(trans, face) - apply_trans(true, face), axis=1)
    assert moved.max() < 1e-3
    assert report["face_median_mm"] < report["init_face_median_mm"]
    assert report["face_median_mm"] < 0.2
    assert report["moved_mm"] > 1.0 and report["rotation_deg"] > 1.0
    assert set(report["fiducial_error_mm"]) == {"LPA", "NAS", "RPA"}
    assert report["n_face"] == len(face)


def test_outlying_points_do_not_pull_the_fit():
    """A tenth of the face points lifted off the scalp (a beard, glasses) are
    trimmed: the fit stays at the truth."""
    from mne.transforms import apply_trans

    scalp = _head()
    face = face_points(scalp, BOX)
    lifted = face.copy()
    lifted[::10] += np.array([0, 0.012, 0])
    fid = np.array([[-0.075, 0, 0], [0, 0.095, 0], [0.075, 0, 0]])
    trans, _ = fit_face_icp(lifted, fid, scalp, fid, np.eye(4), fiducial_weight=10.0)
    assert np.linalg.norm(apply_trans(trans, face) - face, axis=1).max() < 1e-3


def test_heavy_fiducials_hold_the_fit_at_the_landmarks():
    """With a very large weight the fiducials decide: displaced MRI fiducials
    drag the fit off the surface, which the default weight does not allow."""
    from mne.transforms import apply_trans

    scalp = _head()
    face = face_points(scalp, BOX)
    fid_head = np.array([[-0.075, 0, 0], [0, 0.095, 0], [0.075, 0, 0]])
    fid_mri = fid_head + np.array([0, 0, 0.008])  # misplaced by 8 mm
    light, _ = fit_face_icp(
        face, fid_head, scalp, fid_mri, np.eye(4), fiducial_weight=10.0
    )
    heavy, _ = fit_face_icp(
        face, fid_head, scalp, fid_mri, np.eye(4), fiducial_weight=1e6
    )
    off_light = np.linalg.norm(apply_trans(light, face) - face, axis=1).max()
    off_heavy = np.linalg.norm(apply_trans(heavy, face) - face, axis=1).max()
    assert off_light < 2e-3 < off_heavy
