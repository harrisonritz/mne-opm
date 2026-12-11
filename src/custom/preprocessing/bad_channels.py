"""Bad channel detection for OPM-MEG data.

This module detects bad channels by computing several complementary *per-channel
metrics*, combining them with PCA, and flagging outliers with a Šidák-corrected
generalized ESD (GESD) test — the same unified PCA→GESD procedure used for ICA
component selection (see :mod:`custom.preprocessing.pca_gesd`).

Available per-channel metrics (each selectable via ``cfg._channel_metrics``):

* **log_std** — log of the per-channel standard deviation over the recording
  (broadband power / variance).  Catches channels that are bad for the whole
  session.  ``side=+1`` (side=0 for two-tailed).
* **logit_outlier_frac** — logit of the *fraction of short time windows* in which
  a channel is an upper-tail variance outlier (a windowed GESD).  Catches
  **intermittent** bad channels with a near-normal whole-recording std.
  ``side=+1``.
* **kurtosis** — signed square root of the per-channel temporal kurtosis;
  transient/spiky channels have heavy-tailed amplitude distributions.
  ``side=+1``.
* **lof** — log of the Local Outlier Factor, flagging channels anomalous
  relative to their spatial neighbours.  ``side=+1``.
* **psd** — per-channel mean log10 power over ``[psd_fmin, psd_fmax]``;
  two-tailed (``side=0``) so both dead/low-power and noisy/high-power channels
  are caught.  ``psd_low``, ``psd_med`` and ``psd_high`` do the same over
  ``[psd_fmin, 10]``, ``[10, 20]`` and ``[20, psd_fmax]`` Hz.
* **psd_slope** — log-log slope of a ``1/f^n`` fit to the PSD over
  ``[psd_fmin, psd_fmax]``, ignoring the line-noise bins.  Two-tailed: a flat
  spectrum (dead sensor, white or broadband noise) and an unusually steep one
  (low-frequency drift) are both bad.
* **psd_resid_kurtosis** — signed square root of the kurtosis of the residuals
  from that fit; narrow-band peaks (e.g. sensor vibration) make it high.
  ``side=+1``.  Both spectral-shape metrics match the ``spectral_slope`` and
  ``spectral_resid_kurtosis`` ICA metrics in :mod:`custom.preprocessing.bad_ICs`.

Each selected metric becomes one row of a (metrics × channels) matrix that is
z-scored, projected onto principal components, and GESD-tested per eigenscore
under a single family-wise error rate.  Channels flagged on any component are
marked ``status="bad"`` in ``channels.tsv`` and added to ``raw.info['bads']``.

Detection runs on bandpass-filtered data (using the global ``l_freq``/``h_freq``)
for the variance/kurtosis/spatial metrics; the PSD metric runs on the unfiltered
data so it sees the full spectrum / noise floor.  The spectral-shape metrics
leave out the bins within ±1 Hz of the 60 Hz harmonics that are notched for the
other metrics, so mains pickup does not count as a sensor peak.

Usage
-----
CLI:
    python src/custom/custom_preproc.py --analysis=bad_channels --config=/path/to/config.py

Programmatic:
    >>> from preprocessing.bad_channels import run
    >>> run(cfg)

Configuration Attributes
------------------------
Required:
    ch_types : list
        Channel types to process (e.g., ['mag']).
    l_freq, h_freq : float
        Bandpass filter band for detection.
    bids_root, subjects, sessions, task : see other steps.

Optional (with conservative defaults):
    process_empty_room : bool
        Also process the empty-room noise recording. Default: False.
    _channel_metrics : list of str | None
        Which per-channel metrics to feed into the PCA→GESD. Valid names are in
        ``AVAILABLE_CHANNEL_METRICS``. ``None`` (default) uses all of them; an
        empty list disables detection.
    _bad_channel_significance_level : float
        Family-wise GESD significance level (also the per-window alpha for the
        outlier-fraction metric). Default: 0.05.
    _bad_channel_window_sec : float
        Window length (seconds) for the outlier-fraction metric. Default: 2.0.
    _bad_channel_lfreq, _bad_channel_hfreq : float
        Frequency band (Hz) for filter + PSD metric. Defaults: 3.0, 90.0.
    _bad_channel_psd_nfft : int
        FFT length for the PSD metrics. Default: 2048.
    _bad_channel_lof_neighbors : int
        Number of neighbours for the LOF metric. Default: 20.
    _bad_channel_n_jobs : int
        Jobs for the notch and band-pass filters of the metric copy.
        Default: -1 (all cores).

Author: Harrison Ritz, 2025
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import mne
import numpy as np
from mne.annotations import _annotations_starts_stops
from scipy.stats import kurtosis as scipy_kurtosis

from osl_ephys.preprocessing.osl_wrappers import gesd as osl_gesd

import mne_bids

from ._base import BaseAnalysis
from ._io import (
    find_custom_input_paths,
    read_raw_bids_with_retry,
    write_raw_bids_custom_step,
)
from ._spectral import fit_power_law, log10_power
from .pca_gesd import (
    MetricSpec,
    log_transform,
    logit,
    run_pca_gesd,
    save_pca_gesd_figures,
    signed_sqrt,
)


# Default parameters.
_DEFAULT_SIGNIFICANCE: float = 0.05
_DEFAULT_WINDOW_SEC: float = 2.0
_DEFAULT_PSD_FMIN: float = 3.0
_DEFAULT_PSD_FMAX: float = 90.0
_DEFAULT_PSD_NFFT: int = 2048
_DEFAULT_LOF_NEIGHBORS: int = 20
_MIN_FILTER_SEGMENT_SAMPLES: int = 10

# Mains harmonics notched before the time-domain metrics, and left out of the
# spectral-shape fit (± _LINE_HALF_WIDTH Hz) for the same reason.
_LINE_FREQS = np.arange(60, 241, 60)
_LINE_HALF_WIDTH: float = 1.0

# Fraction of outliers cap passed to GESD (channels are rarely >50% bad).
_GESD_P_OUT: float = 0.5

# Suffix used for the (legacy) per-recording candidates sidecar. The PCA→GESD
# procedure no longer writes candidates, but the path helper is retained so the
# manual_channel step can look one up (and gracefully find none).
_CANDIDATES_SUFFIX = "_badchannel-candidates.tsv"


def _mask_short_filter_segments(raw: mne.io.BaseRaw) -> int:
    """Exclude good spans too short for MNE's spectral notch filter.

    Work only on the metric copy: BAD spans still prevent filtering across
    artifacts, while tiny gaps between them are omitted from the metrics.
    MNE's default DPSS notch uses eight tapers and cannot process fewer than
    nine samples; ten also avoids its one-sample overlap step of zero.
    """
    starts, stops = _annotations_starts_stops(raw, ("edge", "bad"), invert=True)
    short = [
        (int(start), int(stop))
        for start, stop in zip(starts, stops)
        if 0 < stop - start < _MIN_FILTER_SEGMENT_SAMPLES
    ]
    if short:
        sfreq = float(raw.info["sfreq"])
        raw.annotations.append(
            [raw.first_time + start / sfreq for start, _ in short],
            [(stop - start) / sfreq for start, stop in short],
            ["BAD_short_filter_segment"] * len(short),
        )
    return len(short)


def candidates_sidecar_path(bids_path: mne_bids.BIDSPath) -> Path:
    """Return the candidates-TSV path that pairs with a given BIDSPath.

    Retained for compatibility with the ``manual_channel`` step, which looks for
    such a sidecar.  The PCA→GESD bad-channel detector does not write one.

    Parameters
    ----------
    bids_path : mne_bids.BIDSPath
        Path of the data file the candidates would relate to.

    Returns
    -------
    pathlib.Path
        Path to the ``*_badchannel-candidates.tsv`` sidecar.
    """
    return Path(bids_path.directory) / f"{bids_path.basename}{_CANDIDATES_SUFFIX}"


class BadChannelsAnalysis(BaseAnalysis):
    """Detect bad channels via PCA-whitened, Šidák-corrected GESD.

    Computes per-channel metrics (variance, intermittent-outlier fraction,
    kurtosis, LOF, PSD power), combines them with PCA, and flags outlier
    channels with a GESD test whose family-wise error rate is controlled by a
    Šidák correction across the retained principal components.  Flagged channels
    are marked bad in BIDS.

    When processing multiple tasks (e.g. main task + noise), channels are scored
    per recording and the union of flagged channels is marked in all recordings.

    Attributes
    ----------
    ANALYSIS_KEY : str
        'badchannels'
    ANALYSIS_NAME : str
        'bad_channels'

    See Also
    --------
    custom.preprocessing.pca_gesd.run_pca_gesd : the shared PCA→GESD procedure.
    mne.preprocessing.find_bad_channels_lof : Local Outlier Factor scores.
    """

    ANALYSIS_KEY = "badchannels"
    ANALYSIS_NAME = "bad_channels"

    # All available per-channel metric names (used for validation / defaults).
    AVAILABLE_CHANNEL_METRICS = [
        "log_std",
        "logit_outlier_frac",
        "kurtosis",
        "lof",
        "psd",
        "psd_low",
        "psd_med",
        "psd_high",
        "psd_slope",
        "psd_resid_kurtosis",
    ]

    def is_enabled(self) -> bool:
        """Always enabled (no config flag required for this analysis)."""
        return True

    # ------------------------------------------------------------------
    # Parameter helpers
    # ------------------------------------------------------------------

    def _significance(self) -> float:
        """Return the GESD significance level."""
        return float(
            getattr(self.cfg, "_bad_channel_significance_level", _DEFAULT_SIGNIFICANCE)
        )

    def _channel_metrics(self) -> set:
        """Resolve which per-channel metrics to use.

        Reads ``cfg._channel_metrics``; ``None`` selects all available metrics,
        an empty list disables detection, and unknown names raise ``ValueError``.
        """
        selected = getattr(self.cfg, "_channel_metrics", None)
        if selected is None:
            return set(self.AVAILABLE_CHANNEL_METRICS)
        unknown = set(selected) - set(self.AVAILABLE_CHANNEL_METRICS)
        if unknown:
            raise ValueError(
                f"Unknown _channel_metrics names: {unknown}. "
                f"Available: {self.AVAILABLE_CHANNEL_METRICS}"
            )
        return set(selected)

    # ------------------------------------------------------------------
    # BaseAnalysis interface
    # ------------------------------------------------------------------

    def load_data(self) -> Dict[str, Any]:
        """Load raw data for bad channel detection (one entry per task)."""
        self.log("Loading data...")
        data: Dict[str, Any] = {}

        tasks = [self.cfg.task]
        if getattr(self.cfg, "process_empty_room", False) and getattr(
            self.cfg, "_bad_channel_emptyroom", False
        ):
            tasks.insert(0, "noise")

        for task in tasks:
            paths = find_custom_input_paths(self.cfg, task=task)
            if not paths:
                raise FileNotFoundError(f"No raw data found for task={task}")
            raw = read_raw_bids_with_retry(paths[0], extra_params={"preload": True})
            data[task] = raw
            self.log(f"Loaded raw data for task={task} at {paths[0].fpath}")

        return data

    def run(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Score each task with PCA→GESD and union the flagged channels.

        Parameters
        ----------
        data : dict
            Dictionary from load_data() with raw data per task.

        Returns
        -------
        results : dict
            Raw data per task plus ``bads`` : sorted list of flagged channels.
        """
        metrics = sorted(self._channel_metrics())
        alpha = self._significance()
        self.log(f"Channel metrics={metrics} | alpha={alpha}")

        results: Dict[str, Any] = {}
        confirmed: set = set()
        # Stored per-task (ch_names, PCAGesdResult) for figure generation.
        self._metric_results: Dict[str, Tuple[List[str], Any]] = {}

        for task, raw in data.items():
            self.log(f"\nProcessing task={task}")
            ch_names, specs = self._compute_channel_metrics(raw)
            if not specs:
                self.log(f"  no channel metrics computed; skipping task={task}")
                results[task] = raw
                continue

            result = run_pca_gesd(specs, alpha=alpha, p_out=_GESD_P_OUT, log=self.log)
            flagged = [ch_names[i] for i in np.where(result.flagged)[0].tolist()]
            self.log(f"  flagged {len(flagged)}: {sorted(flagged)}")

            confirmed.update(flagged)
            self._metric_results[task] = (ch_names, result)
            results[task] = raw

        results["bads"] = sorted(confirmed)
        self.log(f"Flagged bad channels: {len(results['bads'])} ({results['bads']})")
        return results

    def save_results(self, results: Dict[str, Any]) -> None:
        """Mark flagged channels bad in BIDS and save the diagnostic figures."""
        self.log("Saving results...")

        confirmed = sorted(set(results.get("bads", []) or []))
        tasks = {k: v for k, v in results.items() if k != "bads"}

        for task, raw in tasks.items():
            paths = find_custom_input_paths(self.cfg, task=task)
            if not paths:
                raise FileNotFoundError(f"No file found for task={task}")
            source_bp = paths[0]

            if confirmed:
                existing_bads = raw.info.get("bads", [])
                merged_bads = sorted(set(existing_bads) | set(confirmed))
                raw.info["bads"] = merged_bads
                self.log(f"task={task}: {len(merged_bads)} total bad channels")

            output_bp = write_raw_bids_custom_step(raw, self.cfg, source_bp)

            if confirmed:
                mne_bids.mark_channels(
                    bids_path=output_bp,
                    ch_names=confirmed,
                    status="bad",
                    descriptions=["auto:pca-gesd"] * len(confirmed),
                )

            self._save_channel_figures(task, output_bp)

            self.log(f"Saved task={task} → {output_bp.fpath}")

    # ------------------------------------------------------------------
    # Per-channel metric computation
    # ------------------------------------------------------------------

    def _compute_channel_metrics(
        self, raw: mne.io.BaseRaw
    ) -> Tuple[List[str], List[MetricSpec]]:
        """Compute the selected per-channel metrics for one recording.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data to analyse.

        Returns
        -------
        ch_names : list of str
            Names of the (good) channels scored, in metric-array order.
        specs : list of MetricSpec
            One metric per selected, transformed entry.
        """
        picks = self.cfg.ch_types[0]
        selected = self._channel_metrics()

        ch_idx = np.array(
            mne.pick_types(
                raw.info, meg=picks, ref_meg=False, eyetrack=False, exclude=[""]
            )
        )
        ch_names = [raw.ch_names[i] for i in ch_idx]
        if not selected:
            self.log("  no channel metrics selected; nothing to compute")
            return ch_names, []
        if ch_idx.size < 3:
            self.log("  too few channels; skipping channel metrics")
            return ch_names, []

        self.log(f"initial bad channels ({len(raw.info['bads'])}): {raw.info['bads']}")
        self.log(f"number of channels to test: {ch_idx.size}")

        # Do not filter across BAD spans: ringing outside an annotation would
        # otherwise leak a large artifact into the channel scores.
        filt = raw.copy()
        n_short = _mask_short_filter_segments(filt)
        if n_short:
            self.log(
                f"  excluded {n_short} short unannotated segment(s) from channel metrics"
            )
        if not any(
            stop - start >= _MIN_FILTER_SEGMENT_SAMPLES
            for start, stop in zip(
                *_annotations_starts_stops(filt, ("edge", "bad"), invert=True)
            )
        ):
            raise ValueError(
                "No unannotated segment is long enough for bad-channel filtering"
            )
        n_jobs = getattr(self.cfg, "_bad_channel_n_jobs", -1)
        filt = filt.notch_filter(
            _LINE_FREQS,
            method="spectrum_fit",
            n_jobs=n_jobs,
            skip_by_annotation=("edge", "bad"),
        ).filter(
            l_freq=getattr(self.cfg, "_bad_channel_lfreq", _DEFAULT_PSD_FMIN),
            h_freq=getattr(self.cfg, "_bad_channel_hfreq", _DEFAULT_PSD_FMAX),
            method="iir",
            n_jobs=n_jobs,
            skip_by_annotation=("edge", "bad"),
        )

        data = filt.get_data(picks=ch_idx, reject_by_annotation="omit")

        specs: List[MetricSpec] = []

        if "log_std" in selected:
            std = data.std(axis=1)
            # Two-tailed: dead (low) and noisy (high) channels both flagged.
            specs.append(MetricSpec("log_std", log_transform(std), 0))

        if "logit_outlier_frac" in selected:
            frac = self._outlier_fraction(data, float(filt.info["sfreq"]))
            specs.append(MetricSpec("logit_outlier_frac", logit(frac), 1))

        if "kurtosis" in selected:
            kurt = scipy_kurtosis(data, axis=1, fisher=True)
            specs.append(MetricSpec("kurtosis", signed_sqrt(kurt), 0))

        if "lof" in selected:
            lof = self._lof_scores(data)
            if lof is not None:
                specs.append(MetricSpec("lof", log_transform(lof), 1))

        psd_names = [n for n in self.AVAILABLE_CHANNEL_METRICS if n.startswith("psd")]
        if selected.intersection(psd_names):
            psd_metrics = self._psd_metrics(raw, ch_idx)
            for name in psd_names:
                if name not in selected or name not in psd_metrics:
                    continue
                if name == "psd_resid_kurtosis":
                    specs.append(MetricSpec(name, signed_sqrt(psd_metrics[name]), 1))
                else:
                    # Two-tailed: low and high power (or flat and steep
                    # spectra) are both bad.
                    specs.append(MetricSpec(name, psd_metrics[name], 0))

        del filt
        for s in specs:
            self.log(
                f"  metric {s.name}: mean={np.nanmean(s.values):.3f}, "
                f"std={np.nanstd(s.values):.3f}"
            )
        return ch_names, specs

    def _outlier_fraction(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        """Fraction of windows in which each channel is a variance outlier.

        The recording is split into non-overlapping windows; within each window
        a one-sided GESD on the per-channel std flags abnormally high-variance
        channels.  Returns the per-channel flag fraction in [0, 1].
        """
        window_sec = float(
            getattr(self.cfg, "_bad_channel_window_sec", _DEFAULT_WINDOW_SEC)
        )
        alpha = self._significance()
        n_ch, n_times = data.shape

        win = max(1, int(round(sfreq * window_sec)))
        n_windows = n_times // win
        if n_windows < 2:
            self.log(
                f"  [outlier_frac] only {n_windows} full window(s); returning zeros"
            )
            return np.zeros(n_ch)

        trimmed = data[:, : n_windows * win].reshape(n_ch, n_windows, win)
        win_std = trimmed.std(axis=2)

        counts = np.zeros(n_ch, dtype=float)
        for w in range(n_windows):
            mask, _ = osl_gesd(win_std[:, w], alpha=alpha, p_out=0.5, outlier_side=1)
            counts += np.asarray(mask, dtype=float)
        return counts / n_windows

    def _lof_scores(self, data: np.ndarray) -> "np.ndarray | None":
        """Per-channel Local Outlier Factor (higher = more outlying).

        ``data`` has already omitted BAD-annotated spans. Sklearn returns
        negative outlier factors (≈ -1 for inliers, more negative for outliers);
        we negate so high = bad. Returns ``None`` on failure.
        """
        from sklearn.neighbors import LocalOutlierFactor

        n_neighbors = int(
            getattr(self.cfg, "_bad_channel_lof_neighbors", _DEFAULT_LOF_NEIGHBORS)
        )
        n_good = int(data.shape[0])
        if n_good < 3:
            return None
        n_neighbors = min(n_neighbors, n_good - 1)
        try:
            model = LocalOutlierFactor(n_neighbors=n_neighbors)
            model.fit_predict(data)
            scores = model.negative_outlier_factor_
        except Exception as exc:
            self.log(f"  [lof] skipped ({exc})")
            return None
        scores = np.asarray(scores, dtype=float)
        if scores.shape[0] != n_good:
            self.log(f"  [lof] score length {scores.shape[0]} != {n_good}; skipping")
            return None
        # Negate so larger = more outlying; shift to stay positive for the log.
        lof = -scores
        return lof - lof.min() + 1.0

    def _psd_metrics(
        self, raw: mne.io.BaseRaw, ch_idx: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Per-channel PSD metrics over the configured band.

        Returns mean log10 power over the whole band (``psd``) and three
        sub-bands (``psd_low``, ``psd_med``, ``psd_high``), plus the slope and
        residual kurtosis of a ``1/f^n`` fit (``psd_slope``,
        ``psd_resid_kurtosis``) with the line-noise bins left out.  Returns an
        empty dict if the PSD cannot be computed.
        """
        fmin = float(getattr(self.cfg, "_bad_channel_lfreq", _DEFAULT_PSD_FMIN))
        fmax = float(getattr(self.cfg, "_bad_channel_hfreq", _DEFAULT_PSD_FMAX))
        n_fft = int(getattr(self.cfg, "_bad_channel_psd_nfft", _DEFAULT_PSD_NFFT))
        try:
            psd = raw.compute_psd(
                picks=ch_idx,
                exclude=[""],
                fmin=fmin,
                fmax=fmax,
                n_fft=n_fft,
                reject_by_annotation=True,
                verbose=False,
            )
        except Exception as exc:
            self.log(f"  [psd] skipped ({exc})")
            return {}
        power = psd.get_data(picks="all", exclude=[""])  # (n_ch, n_freqs)
        freqs = psd.freqs
        log_power = log10_power(power)

        metrics: Dict[str, np.ndarray] = {}
        for name, lo, hi in (
            ("psd", fmin, fmax),
            ("psd_low", 0.0, 10.0),
            ("psd_med", 10.0, 20.0),
            ("psd_high", 20.0, fmax),
        ):
            band = (freqs >= lo) & (freqs <= hi)
            if band.any():
                metrics[name] = log_power[:, band].mean(axis=1)

        fit = freqs > 0
        for line in _LINE_FREQS:
            fit &= np.abs(freqs - line) > _LINE_HALF_WIDTH
        if fit.sum() >= 3:
            slope, resid_kurtosis = fit_power_law(freqs[fit], power[:, fit])
            metrics["psd_slope"] = slope
            metrics["psd_resid_kurtosis"] = resid_kurtosis
        else:
            self.log("  [psd] too few frequency bins for the spectral-shape fit")
        return metrics

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def _save_channel_figures(self, task: str, output_bp: mne_bids.BIDSPath) -> None:
        """Save the PCA→GESD diagnostic figures for one recording."""
        res = getattr(self, "_metric_results", {}).get(task)
        if res is None:
            return
        ch_names, result = res
        if result is None or result.n_pcs == 0:
            return
        try:
            out_dir = Path(output_bp.directory) / "badchannels"
            basename = output_bp.basename
        except (TypeError, ValueError):  # e.g. non-filesystem BIDSPath in tests
            return
        save_pca_gesd_figures(
            result,
            out_dir,
            basename,
            item_label="channel",
            item_names=ch_names,
            log=self.log,
        )


def run(cfg: SimpleNamespace) -> None:
    """Module entry point for CLI dispatcher.

    Parameters
    ----------
    cfg : SimpleNamespace
        Loaded configuration object.
    """
    analysis = BadChannelsAnalysis(cfg)

    if not analysis.is_enabled():
        print(f"\n[{analysis.ANALYSIS_NAME}] Disabled in configuration; exiting")
        return

    analysis.execute()
