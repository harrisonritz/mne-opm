"""Automatic coregistration for OPM-MEG data.

This module performs MRI-MEG coregistration using iterative closest point (ICP)
fitting, and writes anatomical landmarks to the BIDS structure. It requires
FreeSurfer fiducials to be defined (either pre-existing or via GUI).

Coregistration Strategy
-----------------------
1. Check for existing fiducials in FreeSurfer subjects directory
2. If none exist, launch GUI for manual fiducial placement
3. If GUI fails or fiducials cannot be set, raise an error
4. Run iterative ICP fitting with configurable parameters
5. Write anatomical landmarks to BIDS structure

Usage
-----
CLI:
    python src/custom/custom_preproc.py --analysis=coreg --config=/path/to/config.py

Programmatic:
    >>> from preprocessing.coreg import run
    >>> run(cfg)

Configuration Attributes
------------------------
Required:
    bids_root : str
        Root directory of BIDS dataset.
    subjects : list
        Subject IDs to process (uses first subject).
    sessions : list
        Session IDs to process (uses first session).
    subjects_dir : str
        FreeSurfer subjects directory (typically set via SUBJECTS_DIR env var).
    task : str
        Task name for MEG data.

Optional:
    _coreg_hair_grow : float
        Hair growth parameter in mm for ICP fitting. Default: 5.0.
    _coreg_omit_distance : float
        Distance threshold for omitting HSP points (meters). Default: 0.0025.
    _coreg_method : str
        ``"icp"`` (default): fiducial fit, omit distant points, MNE's ICP.
        ``"face"``: fiducial fit to start, then a trimmed ICP of the scan's
        face points alone (see ``fit_face_icp``), for optical head scans whose
        hair and helmet points do not lie on the MRI scalp. Its report is
        written to ``{fs_subject}-coreg.json`` beside the trans file.
    _coreg_face_fiducial_weight : float
        Weight of each fiducial against one face point in the face fit.
        Default: 10.
    _coreg_face_keep_fraction : float
        Share of the face points, the closest ones, kept in each round of the
        face fit. Default: 0.8. Lower it for a scan with glasses or a beard.
    _coreg_face_box : dict
        Overrides of the face box (``y_min``, ``z_min``, ``z_max``; meters,
        head coordinates). Default: y > 0.045, -0.07 < z < 0.05.
    _use_precomputed_trans : bool
        If True, skip ICP and load a precomputed trans file instead.
        The landmarks are still written to the BIDS T1w JSON sidecar so
        mne-bids-pipeline's make_forward step can read them. Default: False.
    _precomputed_trans_path : str | None
        Path to the precomputed trans .fif file. When None (default) the
        conventional FreeSurfer location is used:
        {subjects_dir}/{fs_subject}/bem/{fs_subject}-trans.fif

Author: Harrison Ritz, 2025
"""

from __future__ import annotations

import os
from glob import glob
from types import SimpleNamespace
from typing import Any, Dict

import mne
import mne_bids
from mne.io import read_info
from mne_bids import BIDSPath, get_anat_landmarks, write_anat
import numpy as np

from ._base import BaseAnalysis


def face_points(points: np.ndarray, box: Dict[str, float]) -> np.ndarray:
    """Head-shape points on the face, chosen by a box in head coordinates.

    In the head (Neuromag) frame x points to the right ear, y to the nose and
    z up, with the origin between the ears. The box keeps points in front of
    the ears and between chin and brow, which leaves out hair, ears, neck and
    a helmet's rim: the parts of an optical head scan that do not lie on the
    MRI scalp.

    Parameters
    ----------
    points : ndarray, shape (n, 3)
        Head-shape points in head coordinates (meters).
    box : dict
        ``y_min``, ``z_min`` and ``z_max`` (meters).

    Returns
    -------
    face : ndarray, shape (m, 3)
        The points inside the box.
    """
    keep = (
        (points[:, 1] > box["y_min"])
        & (points[:, 2] > box["z_min"])
        & (points[:, 2] < box["z_max"])
    )
    return points[keep]


def _weighted_rigid(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """The 4x4 rigid transform taking ``src`` to ``dst`` in weighted least squares."""
    w = weights / weights.sum()
    c_src, c_dst = w @ src, w @ dst
    u, _, vt = np.linalg.svd((src - c_src).T @ ((dst - c_dst) * w[:, None]))
    rot = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    step = np.eye(4)
    step[:3, :3] = rot
    step[:3, 3] = c_dst - rot @ c_src
    return step


def fit_face_icp(
    face: np.ndarray,
    fiducials_head: np.ndarray,
    scalp: np.ndarray,
    fiducials_mri: np.ndarray,
    init: np.ndarray,
    *,
    fiducial_weight: float = 10.0,
    keep_fraction: float = 0.8,
    n_iterations: int = 100,
    tol: float = 1e-7,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Trimmed ICP of the scan's face points to the MRI scalp.

    Starts from ``init`` (the fiducial fit). Each round pairs every face point
    with its nearest scalp vertex, keeps the closest ``keep_fraction`` (so a
    beard, glasses or stray hair do not pull the fit) and solves the rigid
    transform of those pairs together with the three fiducial pairs, each
    fiducial counting as ``fiducial_weight`` face points. With a few thousand
    face points a weight of 10 keeps the fiducials to about one percent of
    the fit: enough to hold the solution near the anatomical landmarks, not
    enough to override the surface.

    Parameters
    ----------
    face : ndarray, shape (n, 3)
        Face points in head coordinates (meters).
    fiducials_head, fiducials_mri : ndarray, shape (3, 3)
        LPA, nasion, RPA as digitized (head) and as placed on the MRI.
    scalp : ndarray, shape (m, 3)
        Scalp surface vertices in MRI coordinates (meters).
    init : ndarray, shape (4, 4)
        Head-to-MRI transform to start from.
    fiducial_weight : float
        Weight of each fiducial pair relative to one face point (0: none).
    keep_fraction : float
        Share of the face points kept each round.
    n_iterations : int
        Most rounds run.
    tol : float
        The fit stops when a round moves no face point by more than this (m).

    Returns
    -------
    trans : ndarray, shape (4, 4)
        Head-to-MRI transform.
    report : dict
        Face distances (mm) under the initial and the final transform, the
        fiducial errors (mm) under both, and how far the fit moved from its
        start (``moved_mm``: the largest displacement of a face point;
        ``rotation_deg``).
    """
    from mne.transforms import apply_trans
    from scipy.spatial import cKDTree

    tree = cKDTree(scalp)

    def distances(trans):
        return tree.query(apply_trans(trans, face))[0]

    def fiducial_errors(trans):
        return np.linalg.norm(
            apply_trans(trans, fiducials_head) - fiducials_mri, axis=1
        )

    trans = np.array(init, float)
    n_done = 0
    for n_done in range(1, n_iterations + 1):
        moved = apply_trans(trans, face)
        dist, nearest = tree.query(moved)
        keep = dist <= np.quantile(dist, keep_fraction)
        src = np.vstack([moved[keep], apply_trans(trans, fiducials_head)])
        dst = np.vstack([scalp[nearest[keep]], fiducials_mri])
        weights = np.r_[np.ones(int(keep.sum())), np.full(3, float(fiducial_weight))]
        if fiducial_weight <= 0:
            src, dst, weights = src[:-3], dst[:-3], weights[:-3]
        step = _weighted_rigid(src, dst, weights)
        trans = step @ trans
        if np.abs(apply_trans(step, moved) - moved).max() < tol:
            break

    d_init, d_final = distances(init) * 1e3, distances(trans) * 1e3
    delta = trans @ np.linalg.inv(init)
    angle = np.degrees(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
    shift = np.linalg.norm(apply_trans(trans, face) - apply_trans(init, face), axis=1)
    names = ("LPA", "NAS", "RPA")
    report = {
        "n_face": int(len(face)),
        "n_iterations": int(n_done),
        "init_face_median_mm": float(np.median(d_init)),
        "init_face_p90_mm": float(np.quantile(d_init, 0.9)),
        "face_median_mm": float(np.median(d_final)),
        "face_p90_mm": float(np.quantile(d_final, 0.9)),
        "face_pct_within_2mm": float(100 * (d_final < 2).mean()),
        "init_fiducial_error_mm": dict(
            zip(names, (fiducial_errors(init) * 1e3).tolist())
        ),
        "fiducial_error_mm": dict(zip(names, (fiducial_errors(trans) * 1e3).tolist())),
        "moved_mm": float(shift.max() * 1e3),
        "rotation_deg": float(angle),
    }
    return trans, report


class CoregAnalysis(BaseAnalysis):
    """Automatic MRI-MEG coregistration using ICP fitting.

    This analysis performs automated coregistration between MRI and MEG
    coordinate systems using iterative closest point (ICP) fitting.
    Fiducials must be defined before running; if not found, the GUI
    is launched for manual placement. The analysis will fail if
    fiducials cannot be established.

    Attributes
    ----------
    ANALYSIS_KEY : str
        'coreg'
    ANALYSIS_NAME : str
        'coreg'

    See Also
    --------
    mne.coreg.Coregistration : MNE coregistration class.
    mne.gui.coregistration : Interactive coregistration GUI.
    """

    ANALYSIS_KEY = "coreg"
    ANALYSIS_NAME = "coreg"

    # Default coregistration parameters
    DEFAULT_HAIR_GROW: float = 0.0
    """Default hair growth offset in mm."""

    DEFAULT_OMIT_DISTANCE: float = 2.5 / 1e3  # 2.5mm in meters
    """Default distance threshold for omitting head shape points."""

    DEFAULT_METHOD: str = "icp"
    """``_coreg_method``: ``"icp"`` (fiducials, omit far points, MNE's ICP) or
    ``"face"`` (fiducials to start, then :func:`fit_face_icp`)."""

    DEFAULT_FACE_BOX: Dict[str, float] = {"y_min": 0.045, "z_min": -0.07, "z_max": 0.05}
    """``_coreg_face_box``: the face box of :func:`face_points` (meters)."""

    DEFAULT_FACE_FIDUCIAL_WEIGHT: float = 10.0
    """``_coreg_face_fiducial_weight``: each fiducial counts as this many face points."""

    DEFAULT_FACE_KEEP_FRACTION: float = 0.8
    """``_coreg_face_keep_fraction``: share of the face points each round keeps
    (lower it when glasses or a beard cover much of the face)."""

    MIN_FACE_POINTS: int = 500
    """Fewest face points the face fit accepts."""

    def is_enabled(self) -> bool:
        """Check if coregistration is enabled.

        Coregistration is fundamental and always runs when called.

        Returns
        -------
        enabled : bool
            Always True.
        """
        return True

    def load_data(self) -> Dict[str, Any]:
        """Load MEG info for coregistration.

        Finds the MEG data file for the configured subject/session and
        loads the info structure needed for coregistration.

        The subject in config may be in FreeSurfer format (sub-XX_ses-YY)
        or MNE format (XX). This method handles both by parsing accordingly.

        Returns
        -------
        data : dict
            Dictionary containing:
            - info: mne.Info object
            - fname_raw: path to raw MEG file
            - subject: subject ID (without 'sub-' prefix, e.g., '009')
            - session: session ID (without 'ses-' prefix, e.g., '01')
            - fs_subject: FreeSurfer subject name (sub-XX_ses-YY format)

        Raises
        ------
        FileNotFoundError
            If no MEG data is found for the subject/session.
        """
        self.log("Loading MEG info...")

        # Get subject from config (handle list format)
        subject_raw = (
            self.cfg.subjects[0]
            if isinstance(self.cfg.subjects, list)
            else self.cfg.subjects
        )
        session_raw = (
            self.cfg.sessions[0]
            if isinstance(self.cfg.sessions, list)
            else self.cfg.sessions
        )

        # Parse subject - may be in FreeSurfer format (sub-XX_ses-YY) or MNE format (XX)
        if "_ses-" in str(subject_raw):
            # FreeSurfer format: sub-XX_ses-YY
            # Extract subject number and session from the combined string
            fs_subject = str(subject_raw)
            # Parse: "sub-009_ses-01" -> subject="009", session="01"
            parts = fs_subject.split("_ses-")
            subject = parts[0].replace("sub-", "")
            session = parts[1] if len(parts) > 1 else session_raw
            self.log(
                f"Parsed FreeSurfer format: {fs_subject} -> subject={subject}, session={session}"
            )
        else:
            # MNE format: just the subject number - ensure zero-padding to 3 digits
            subject = str(subject_raw).lstrip("0") or "0"  # normalize first
            subject = subject.zfill(3)  # pad to 3 digits (e.g., "8" -> "008")
            session = str(session_raw).zfill(2)  # pad session to 2 digits
            fs_subject = f"sub-{subject}_ses-{session}"

        # Find MEG file using BIDS subject format (just the number)
        paths = mne_bids.find_matching_paths(
            root=self.cfg.bids_root,
            subjects=subject,
            sessions=session,
            tasks=self.cfg.task,
            datatypes="meg",
            extensions=".fif",
            ignore_nosub=True,
        )

        if not paths:
            raise FileNotFoundError(
                f"No MEG data found for subject={subject}, session={session}, "
                f"task={self.cfg.task}"
            )

        fname_raw = paths[0]
        info = read_info(fname_raw)

        self.log(f"Loaded info from {fname_raw}")
        self.log(f"FreeSurfer subject: {fs_subject}")

        return {
            "info": info,
            "fname_raw": fname_raw,
            "subject": subject,
            "session": session,
            "fs_subject": fs_subject,
        }

    def run(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Run coregistration.

        Checks for existing fiducials, launches GUI if needed, then
        performs iterative ICP fitting to align MEG and MRI coordinates.

        Parameters
        ----------
        data : dict
            Dictionary from load_data() containing MEG info and metadata.

        Returns
        -------
        results : dict
            Dictionary containing:
            - coreg: mne.coreg.Coregistration object with fitted transform,
              or None when using a precomputed transform
            - trans: mne.transforms.Transform object
            - All keys from input data

        Raises
        ------
        FileNotFoundError
            If ``_use_precomputed_trans`` is True and the trans file is missing.
        RuntimeError
            If fiducials are not found and cannot be created via GUI.
        """
        info = data["info"]
        fs_subject = data["fs_subject"]
        subjects_dir = self.cfg.subjects_dir

        # --- Precomputed trans path ---
        if getattr(self.cfg, "_use_precomputed_trans", False):
            trans_path = getattr(self.cfg, "_precomputed_trans_path", None)
            if trans_path is None:
                trans_path = os.path.join(
                    subjects_dir, fs_subject, "bem", f"{fs_subject}-trans.fif"
                )
            self.log(f"Loading precomputed trans from {trans_path}")
            if not os.path.exists(trans_path):
                raise FileNotFoundError(
                    f"Precomputed trans not found: {trans_path}. "
                    "Run manual coregistration first and save the trans file "
                    "to that location, or set _precomputed_trans_path explicitly."
                )
            trans = mne.read_trans(trans_path)
            return {"coreg": None, "trans": trans, "info": info, **data}

        # --- ICP coregistration ---
        # Get parameters from config (with defaults)
        hair_grow = getattr(self.cfg, "_coreg_hair_grow", self.DEFAULT_HAIR_GROW)
        omit_distance = getattr(
            self.cfg, "_coreg_omit_distance", self.DEFAULT_OMIT_DISTANCE
        )

        self.log("Coregistration parameters:")
        self.log(f"  Hair grow: {hair_grow} mm")
        self.log(f"  Omit distance: {omit_distance * 1e3:.2f} mm")

        # Check for existing fiducials
        fid_pattern = os.path.join(subjects_dir, fs_subject, "bem", "*fiducials.fif")
        existing_fids = glob(fid_pattern)

        if not existing_fids:
            self.log("No fiducials found - launching GUI for manual placement...")
            try:
                mne.gui.coregistration(
                    inst=data["fname_raw"],
                    subject=fs_subject,
                    subjects_dir=subjects_dir,
                    block=True,
                )
            except Exception as e:
                raise RuntimeError(
                    f"GUI coregistration failed: {e}. "
                    f"Fiducials are required for coregistration. "
                    f"Please ensure a display is available or pre-define fiducials."
                ) from e

            # Check if fiducials were created
            existing_fids = glob(fid_pattern)
            if not existing_fids:
                raise RuntimeError(
                    f"Fiducials were not saved after GUI session. "
                    f"Coregistration requires fiducials to be defined. "
                    f"Expected location: {fid_pattern}"
                )

        self.log(f"Using fiducials: {existing_fids[0]}")

        # Create coregistration object
        self.log("Running automatic coregistration...")
        coreg = mne.coreg.Coregistration(
            info,
            fs_subject,
            subjects_dir,
            fiducials="auto",
        )

        # Fit fiducials
        coreg.set_scale_mode(None)

        coreg.fit_fiducials(
            lpa_weight=5.0,
            nasion_weight=10.0,
            rpa_weight=5.0,
            verbose=True,
        )

        method = getattr(self.cfg, "_coreg_method", self.DEFAULT_METHOD)
        if method not in ("icp", "face"):
            raise ValueError(f"_coreg_method must be 'icp' or 'face', not {method!r}")
        if method == "face":
            return self._run_face(coreg, existing_fids[0], data)

        coreg.omit_head_shape_points(distance=omit_distance)

        coreg.fit_icp(
            lpa_weight=5.0,
            nasion_weight=10.0,
            rpa_weight=5.0,
            n_iterations=100,
            verbose=True,
        )

        # Final distance report
        final_dists = coreg.compute_dig_mri_distances() * 1e3
        self.log(
            f"Final HSP-MRI distance: mean={np.mean(final_dists):.2f} mm, "
            f"median={np.median(final_dists):.2f} mm"
        )

        # Save Trans file
        trans_path = os.path.join(
            subjects_dir, fs_subject, "bem", f"{fs_subject}-trans.fif"
        )
        mne.write_trans(
            fname=trans_path,
            trans=coreg.trans,
            overwrite=True,
        )
        self.log(f"Saved Trans file to {trans_path}")

        return {
            "coreg": coreg,
            "trans": coreg.trans,
            "info": info,
            **data,
        }

    def _run_face(
        self, coreg, fiducials_path: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Finish a coregistration with the face-only fit (``_coreg_method = "face"``).

        ``coreg`` holds the fiducial fit, which starts :func:`fit_face_icp`.
        The transform goes to the usual trans file and the fit's report to
        ``<fs_subject>-coreg.json`` beside it.
        """
        import json

        from mne.io.constants import FIFF

        info, fs_subject = data["info"], data["fs_subject"]
        bem_dir = os.path.join(self.cfg.subjects_dir, fs_subject, "bem")
        box = dict(self.DEFAULT_FACE_BOX, **getattr(self.cfg, "_coreg_face_box", {}))
        weight = getattr(
            self.cfg, "_coreg_face_fiducial_weight", self.DEFAULT_FACE_FIDUCIAL_WEIGHT
        )
        keep = getattr(
            self.cfg, "_coreg_face_keep_fraction", self.DEFAULT_FACE_KEEP_FRACTION
        )

        extra = np.array(
            [d["r"] for d in info["dig"] if d["kind"] == FIFF.FIFFV_POINT_EXTRA]
        )
        cardinal = {
            int(d["ident"]): d["r"]
            for d in info["dig"]
            if d["kind"] == FIFF.FIFFV_POINT_CARDINAL
        }
        mri_fids, _ = mne.io.read_fiducials(fiducials_path)
        mri = {int(f["ident"]): f["r"] for f in mri_fids}
        order = (FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_RPA)
        face = face_points(extra, box) if len(extra) else extra
        if len(face) < self.MIN_FACE_POINTS:
            raise RuntimeError(
                f"only {len(face)} head-shape points fall in the face box {box}; "
                f"the face fit needs at least {self.MIN_FACE_POINTS}"
            )
        surface = next(
            (
                p
                for p in (
                    os.path.join(bem_dir, f"{fs_subject}-head-dense.fif"),
                    os.path.join(bem_dir, f"{fs_subject}-head.fif"),
                )
                if os.path.exists(p)
            ),
            None,
        )
        if surface is None:
            raise FileNotFoundError(
                f"no head surface ({fs_subject}-head[-dense].fif) in {bem_dir}"
            )
        scalp = mne.read_bem_surfaces(surface, verbose=False)[0]["rr"]

        trans, report = fit_face_icp(
            face,
            np.array([cardinal[k] for k in order]),
            scalp,
            np.array([mri[k] for k in order]),
            coreg.trans["trans"],
            fiducial_weight=weight,
            keep_fraction=keep,
        )
        report.update(
            method="face",
            fiducial_weight=float(weight),
            keep_fraction=float(keep),
            face_box=box,
            head_surface=surface,
        )
        self.log(
            f"Face fit: {report['n_face']} points, median {report['face_median_mm']:.2f} mm "
            f"(fiducial start {report['init_face_median_mm']:.2f} mm), "
            f"moved {report['moved_mm']:.1f} mm / {report['rotation_deg']:.1f} deg"
        )
        transform = mne.transforms.Transform("head", "mri", trans)
        trans_path = os.path.join(bem_dir, f"{fs_subject}-trans.fif")
        mne.write_trans(fname=trans_path, trans=transform, overwrite=True)
        with open(os.path.join(bem_dir, f"{fs_subject}-coreg.json"), "w") as f:
            json.dump(report, f, indent=2)
        self.log(f"Saved Trans file to {trans_path}")
        return {
            "coreg": None,
            "trans": transform,
            "info": info,
            "report": report,
            **data,
        }

    def save_results(self, results: Dict[str, Any]) -> None:
        """Save coregistration results to BIDS structure.

        Writes the T1w MRI with anatomical landmarks derived from
        the coregistration transform.

        Parameters
        ----------
        results : dict
            Dictionary from run() containing coregistration results.
        """
        fs_subject = results["fs_subject"]
        subjects_dir = self.cfg.subjects_dir

        self.log("Saving anatomical landmarks to BIDS...")

        trans = results["trans"]
        info = results["info"]
        subject = results["subject"]
        session = results["session"]

        # FreeSurfer T1 path (use T1.mgz to avoid datatype issues)
        t1w_fs_path = os.path.join(subjects_dir, fs_subject, "mri", "T1.mgz")

        if not os.path.exists(t1w_fs_path):
            raise FileNotFoundError(
                f"FreeSurfer T1 not found: {t1w_fs_path}. "
                f"Ensure FreeSurfer recon-all has been run."
            )

        # BIDS anat path
        anat_bids_path = BIDSPath(
            subject=subject,
            session=session,
            root=self.cfg.bids_root,
            suffix="T1w",
            datatype="anat",
        )

        # Get landmarks in voxel space using the coregistration transform
        landmarks = get_anat_landmarks(
            t1w_fs_path,
            info=info,
            trans=trans,
            fs_subject=fs_subject,
            fs_subjects_dir=subjects_dir,
        )

        # Write anatomical data with landmarks
        t1w_bids_path = write_anat(
            image=t1w_fs_path,
            bids_path=anat_bids_path,
            landmarks=landmarks,
            verbose=True,
            overwrite=True,
        )

        self.log(f"Saved T1w with landmarks to {t1w_bids_path}")


def run(cfg: SimpleNamespace) -> None:
    """Module entry point for CLI dispatcher.

    Parameters
    ----------
    cfg : SimpleNamespace
        Loaded configuration object.
    """
    analysis = CoregAnalysis(cfg)

    if not analysis.is_enabled():
        print(f"\n[{analysis.ANALYSIS_NAME}] Disabled in configuration; exiting")
        return

    analysis.execute()
