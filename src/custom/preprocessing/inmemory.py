"""In-memory versions of the custom preprocessing steps.

The analysis classes in this subpackage are bound to an mne-bids-pipeline
config and read and write BIDS derivatives.  The functions here run the same
algorithms on MNE objects that are already in memory: explicit keyword
arguments, no config, no BIDS paths, and no file is read or written (the one
exception is :func:`find_bad_ics`, which reads the corrmap template files when
a corrmap score is selected).

Each function builds the few settings its analysis class needs and calls that
class's own method, so the two routes share one implementation.  The keyword
defaults are the TSX defaults (``TSX_OPM/config/TSX/base_config.py``); where
they differ from the fallback a class uses when its option is missing from the
config, the docstring says so.

Functions
---------
annotate_breaks
    Add ``BAD_break`` annotations to a Raw.
select_first_responses
    Keep the first response annotation of each trial.
annotate_bad_segments
    One stage of GESD bad-segment detection on a Raw.
find_bad_channels
    PCA→GESD bad-channel detection on a Raw.
apply_hfc
    Homogeneous field correction.
apply_amm
    Adaptive multipole models.
find_bad_ics
    PCA→GESD selection of ICA components.
drop_bad_epochs
    GESD rejection of epochs.

Order of the steps
------------------
``src/run/run_preproc.sh`` runs, on the unfiltered recording:
``annotate_breaks`` → ``select_trial_response`` → ``bad_segments_1`` →
``bad_channels`` (the trunk), then ``apply_hfc`` / ``apply_amm`` (whichever the
config enables), then mne-bids-pipeline's filtering, resampling, epoching and
ICA fit, then ``bad_ICs`` on the band-pass filtered recording, ICA
application, and ``bad_epochs`` on the cleaned epochs.

Examples
--------
>>> from custom.preprocessing import inmemory
>>> inmemory.annotate_breaks(raw)
>>> raw, segments = inmemory.annotate_bad_segments(raw, stage="1")
>>> bads, channel_table, _ = inmemory.find_bad_channels(raw, n_jobs=1)
>>> raw.info["bads"] = sorted(set(raw.info["bads"]) | set(bads))
>>> inmemory.apply_hfc(raw, order=3)

Author: Harrison Ritz, 2026
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
from mne.annotations import _annotations_starts_stops

from .annotate_breaks import AnnotateBreaksAnalysis
from .apply_amm import ApplyAMMAnalysis
from .apply_hfc import ApplyHFCAnalysis
from .bad_channels import BadChannelsAnalysis
from .bad_epochs import BadEpochsAnalysis
from .bad_ICs import BadICAnalysis
from .bad_segments import BadSegmentsAnalysis
from .pca_gesd import PCAGesdResult
from .select_trial_response import SelectTrialResponseAnalysis


# Key the analysis classes file their single in-memory recording under.
_TASK = "task"

BAD_SEGMENT_STAGE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "1": {
        "channel_threshold": 0.20,
        "noise_channel_threshold": 0.50,
        "segment_len_sec": 2.5,
    },
    "2": {
        "channel_threshold": 0.05,
        "noise_channel_threshold": 0.30,
        "segment_len_sec": 1.0,
    },
}
"""TSX settings of the two bad-segment stages (``_bad_segments_params``)."""

DEFAULT_CHANNEL_METRICS: Tuple[str, ...] = ("log_std", "kurtosis", "lof")
"""TSX choice of per-channel metrics (``_channel_metrics``)."""

DEFAULT_ICA_METRICS: Tuple[str, ...] = (
    "log_hf_ratio",
    "log_line_ratio",
    "temporal_kurtosis_sqrt",
    "autocorr_fisher_z",
    "spectral_slope",
    "spatial_kurtosis_sqrt",
    "spectral_deriv_kurtosis_sqrt",
    "log_mean_abs_gradient",
    "reference",
    "corrmap_eog",
)
"""TSX choice of per-component scores (``_ica_metrics``)."""


def _cfg(ch_type: str = "mag", **settings: Any) -> SimpleNamespace:
    """Build the minimal config namespace an analysis class needs."""
    return SimpleNamespace(task=_TASK, ch_types=[ch_type], **settings)


def _bad_seconds(raw: mne.io.BaseRaw) -> float:
    """Seconds of the recording covered by ``BAD*`` annotations (their union)."""
    starts, stops = _annotations_starts_stops(raw, "bad")
    return float(np.sum(stops - starts) / raw.info["sfreq"])


# -----------------------------------------------------------------------------
# Annotations
# -----------------------------------------------------------------------------


def annotate_breaks(
    raw: mne.io.BaseRaw,
    *,
    min_break_duration: float = 6.0,
    t_start_after_previous: float = 1.5,
    t_stop_before_next: float = 1.5,
) -> mne.io.BaseRaw:
    """Annotate the breaks between events as ``BAD_break``.

    Runs :func:`mne.preprocessing.annotate_break` on the event annotations of
    ``raw`` and appends the breaks that are not already annotated, as the
    ``annotate_breaks`` step does (it is the first step of the pipeline, on the
    unfiltered recording).

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Recording whose annotations mark the events; every annotation that does
        not start with ``BAD_`` or ``EDGE_`` counts as an event.  Modified in
        place.
    min_break_duration : float
        Shortest gap between events, in seconds, that counts as a break.
    t_start_after_previous : float
        Seconds after the last event before a break at which it starts.
    t_stop_before_next : float
        Seconds before the first event after a break at which it stops.

    Returns
    -------
    raw : mne.io.BaseRaw
        The same object, with the new ``BAD_break`` annotations.

    Notes
    -----
    The step also trims the recording's annotations to its ``events.tsv``
    before annotating; that needs the file and is not done here.
    """
    cfg = _cfg(
        min_break_duration=min_break_duration,
        t_break_annot_start_after_previous_event=t_start_after_previous,
        t_break_annot_stop_before_next_event=t_stop_before_next,
    )
    return AnnotateBreaksAnalysis(cfg).run({_TASK: raw})[_TASK]


def select_first_responses(
    raw: mne.io.BaseRaw,
    *,
    trial_conditions: Sequence[str] = ("trial",),
    response_conditions: Sequence[str] = ("response/left", "response/right"),
    max_latency: float | None = 5.05,
) -> Tuple[mne.io.BaseRaw, Dict[str, Any]]:
    """Keep only the first response annotation that follows each trial.

    Each trial annotation is paired with the first response in
    ``[trial_onset, min(next_trial_onset, trial_onset + max_latency))``; every
    other response annotation (extra presses, and presses outside every
    window) is removed.  This is the ``select_trial_response`` step, which the
    pipeline runs after ``annotate_breaks`` and before artifact detection, for
    the analyses that set ``_select_trial_response`` (off in the TSX base
    config).  The pairing is
    :func:`custom.preprocessing._io.first_response_per_trial`.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Recording whose annotations hold the trial and response events.
        Modified in place.
    trial_conditions : sequence of str
        Annotation descriptions of trial onsets, matched hierarchically
        (``"trial"`` matches ``"trial/a"``).
    response_conditions : sequence of str
        Annotation descriptions of responses.
    max_latency : float | None
        Response deadline in seconds after trial onset (exclusive); ``None``
        bounds each window by the next trial onset only.  The class's fallback
        when ``_response_max_latency`` is missing is ``None``.

    Returns
    -------
    raw : mne.io.BaseRaw
        The same object, with the other response annotations removed.
    summary : dict
        ``trial_has_response`` (bool array, one entry per trial in
        chronological order), ``keep_onsets`` (onsets in seconds of the kept
        responses) and ``n_dropped`` (number of response annotations removed).

    Notes
    -----
    Works on annotations, not on an events array; convert one with
    :func:`mne.annotations_from_events` first.  The step also removes the
    dropped rows from the derivative ``events.tsv``, which is not done here.
    """
    cfg = _cfg(
        _trial_conditions=tuple(trial_conditions),
        _response_conditions=tuple(response_conditions),
        _response_max_latency=max_latency,
    )
    result = SelectTrialResponseAnalysis(cfg).run({_TASK: raw})[_TASK]
    return result.pop("raw"), result


def annotate_bad_segments(
    raw: mne.io.BaseRaw,
    *,
    stage: str = "1",
    channel_threshold: float | None = None,
    segment_len_sec: float | None = None,
    significance_level: float = 0.05,
    l_freq: float | None = 0.5,
    h_freq: float | None = 32.0,
    amplitude: Dict[str, Any] | None = None,
    noise: bool = False,
    ch_type: str = "mag",
) -> Tuple[mne.io.BaseRaw, Dict[str, Any]]:
    """Annotate bad segments with one stage of GESD segment detection.

    A copy of ``raw`` is band-pass filtered (IIR, not across ``BAD``/``EDGE``
    annotations), cut into windows of ``segment_len_sec``, and osl-ephys'
    ``bad_segments`` flags a window when more than ``channel_threshold`` of
    the channels have an outlying standard deviation in it (GESD across
    windows, per channel).  The annotations found on the filtered copy are
    appended to ``raw``, which stays unfiltered.  Samples already annotated
    ``BAD`` (breaks, earlier stages) are left out of the statistics.

    The pipeline runs stage ``"1"`` on the unfiltered recording after
    ``annotate_breaks`` and before ``bad_channels``; stage ``"2"`` holds the
    stricter settings for a later pass (after spatial filtering).  Call the
    function once per stage and keep the summaries.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded recording.  Modified in place (annotations, and
        ``info["bads"]`` when ``amplitude`` marks channels).
    stage : str
        Label of the stage.  ``"1"`` and ``"2"`` select the defaults in
        ``BAD_SEGMENT_STAGE_DEFAULTS`` for ``channel_threshold`` and
        ``segment_len_sec``; any other label needs both given.
    channel_threshold : float | None
        Fraction of channels that must be outliers for a window to be bad.
        ``None`` uses the stage default: 0.20 (stage 1) or 0.05 (stage 2), and
        0.50 or 0.30 when ``noise`` is True.
    segment_len_sec : float | None
        Window length in seconds.  ``None`` uses the stage default: 2.5
        (stage 1) or 1.0 (stage 2).  The class's own fallbacks, when the config
        has no ``_bad_segments_params``, are 1.0 and 0.5.
    significance_level : float
        GESD significance level of the per-channel outlier test.
    l_freq, h_freq : float | None
        Band of the detection copy in Hz (the pipeline's ``l_freq`` and
        ``h_freq``).
    amplitude : dict | None
        Keyword arguments for :func:`mne.preprocessing.annotate_amplitude`,
        run on the filtered copy before the detection; ``None`` skips it.
    noise : bool
        True for an empty-room recording: selects the stage's
        ``noise_channel_threshold`` when ``channel_threshold`` is None.
    ch_type : str
        Channel type to score.  Reference channels are not used.

    Returns
    -------
    raw : mne.io.BaseRaw
        The same object, with the new annotations.
    summary : dict
        ``stage``, ``channel_threshold``, ``segment_len_sec``, ``n_new``
        (annotations added), ``seconds_new`` (seconds of the recording newly
        covered by a ``BAD`` annotation), ``seconds_bad`` (seconds covered by
        any ``BAD`` annotation afterwards, breaks included) and
        ``new_bad_channels`` (channels ``amplitude`` added to
        ``info["bads"]``).

    Notes
    -----
    Breaks are not annotated here (the class can, as a fallback for a failed
    ``annotate_breaks`` step); call :func:`annotate_breaks` first.
    """
    defaults = BAD_SEGMENT_STAGE_DEFAULTS.get(stage, {})
    if channel_threshold is None:
        channel_threshold = defaults.get(
            "noise_channel_threshold" if noise else "channel_threshold"
        )
    if segment_len_sec is None:
        segment_len_sec = defaults.get("segment_len_sec")
    if channel_threshold is None or segment_len_sec is None:
        raise ValueError(
            f"Stage {stage!r} has no defaults; give channel_threshold and "
            "segment_len_sec"
        )

    params: Dict[str, Any] = {
        "channel_threshold": channel_threshold,
        "noise_channel_threshold": channel_threshold,
        "segment_len_sec": segment_len_sec,
        "significance_level": significance_level,
    }
    if amplitude:
        params["amplitude"] = dict(amplitude)
    cfg = _cfg(
        ch_type,
        l_freq=l_freq,
        h_freq=h_freq,
        _bad_segments_stage=stage,
        _bad_segments_params={stage: params},
        _bad_segments_find_breaks=False,
    )

    n_before = len(raw.annotations)
    seconds_before = _bad_seconds(raw)
    bads_before = set(raw.info["bads"])
    BadSegmentsAnalysis(cfg)._detect_bad_segments(raw, is_noise=noise)
    seconds_bad = _bad_seconds(raw)

    summary = {
        "stage": stage,
        "channel_threshold": channel_threshold,
        "segment_len_sec": segment_len_sec,
        "n_new": len(raw.annotations) - n_before,
        "seconds_new": seconds_bad - seconds_before,
        "seconds_bad": seconds_bad,
        "new_bad_channels": sorted(set(raw.info["bads"]) - bads_before),
    }
    return raw, summary


# -----------------------------------------------------------------------------
# Bad channels
# -----------------------------------------------------------------------------


def find_bad_channels(
    raw: mne.io.BaseRaw,
    *,
    metrics: Sequence[str] | None = DEFAULT_CHANNEL_METRICS,
    alpha: float = 0.05,
    l_freq: float | None = 1.0,
    h_freq: float | None = 90.0,
    window_sec: float = 5.0,
    psd_n_fft: int = 1024,
    lof_neighbors: int = 16,
    ch_type: str = "mag",
    n_jobs: int = 1,
) -> Tuple[List[str], pd.DataFrame, PCAGesdResult | None]:
    """Find bad channels with PCA→GESD over per-channel metrics.

    Each metric gives one value per channel; the metrics are z-scored,
    projected onto the principal components that keep 99% of their variance,
    and a GESD test (at most half the channels per component) is run on each
    component at a Šidák-corrected ``alpha``.  A channel flagged on any
    component is bad.  This is the ``bad_channels`` step; the pipeline runs it
    on the unfiltered recording after ``bad_segments_1`` and before spatial
    filtering.

    The time-domain metrics (``log_std``, ``logit_outlier_frac``, ``kurtosis``,
    ``lof``) are computed on a copy that is notch filtered at 60, 120, 180 and
    240 Hz and band-pass filtered to ``l_freq``–``h_freq`` (IIR), with the
    ``BAD``-annotated samples left out, so annotate breaks and bad segments
    first.  The ``psd*`` metrics use the unfiltered data over the same band.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded recording.  Not modified.
    metrics : sequence of str | None
        Metrics to combine, from
        ``BadChannelsAnalysis.AVAILABLE_CHANNEL_METRICS``; ``None`` uses all of
        them (the class's fallback), an empty sequence disables detection.
    alpha : float
        Family-wise GESD significance level; also the per-window level of
        ``logit_outlier_frac``.
    l_freq, h_freq : float | None
        Band in Hz of the metric copy and of the PSD metrics.  The class's
        fallbacks are 3.0 and 90.0.
    window_sec : float
        Window in seconds of ``logit_outlier_frac``.  Class fallback: 2.0.
    psd_n_fft : int
        FFT length of the PSD metrics.  Class fallback: 2048.
    lof_neighbors : int
        Neighbours of the ``lof`` metric (capped at the number of channels
        minus one).  Class fallback: 20.
    ch_type : str
        Channel type to score.  Reference and eye-tracking channels are left
        out.
    n_jobs : int
        Jobs for the two filters.  The class uses -1 unless the config sets
        ``_bad_channel_n_jobs``; the result does not depend on it.

    Returns
    -------
    bads : list of str
        Sorted names of the flagged channels.  Channels already in
        ``raw.info["bads"]`` are scored too and can be among them; add the
        list to ``raw.info["bads"]`` yourself.
    table : pd.DataFrame
        One row per scored channel (index: channel name), one column per
        metric that entered the PCA (transformed, before z-scoring) and a
        boolean ``flagged`` column.
    result : PCAGesdResult | None
        The PCA and GESD detail, for
        :func:`custom.preprocessing.pca_gesd.save_pca_gesd_figures`; ``None``
        when no metric could be computed (none selected, or fewer than three
        channels).
    """
    cfg = _cfg(
        ch_type,
        _channel_metrics=None if metrics is None else list(metrics),
        _bad_channel_significance_level=alpha,
        _bad_channel_lfreq=l_freq,
        _bad_channel_hfreq=h_freq,
        _bad_channel_window_sec=window_sec,
        _bad_channel_psd_nfft=psd_n_fft,
        _bad_channel_lof_neighbors=lof_neighbors,
        _bad_channel_n_jobs=n_jobs,
    )
    analysis = BadChannelsAnalysis(cfg)
    bads = analysis.run({_TASK: raw})["bads"]

    if _TASK not in analysis._metric_results:
        return bads, pd.DataFrame({"flagged": pd.Series(dtype=bool)}), None
    ch_names, result = analysis._metric_results[_TASK]
    table = pd.DataFrame(index=pd.Index(ch_names, name="channel"))
    if result.M.ndim == 2 and result.M.shape[1] == len(ch_names):
        for name, values in zip(result.metric_names, result.M):
            table[name] = values
    table["flagged"] = [name in bads for name in ch_names]
    return bads, table, result


# -----------------------------------------------------------------------------
# Spatial filters
# -----------------------------------------------------------------------------


def apply_hfc(
    raw: mne.io.BaseRaw,
    *,
    order: int = 3,
    noise: mne.io.BaseRaw | None = None,
    ch_type: str = "mag",
) -> mne.io.BaseRaw:
    """Apply homogeneous field correction (HFC).

    Computes the projectors with :func:`mne.preprocessing.compute_proj_hfc`
    from the sensor geometry of the good channels of ``raw``, adds them and
    applies them.  This is the ``apply_hfc`` step; the pipeline runs it on the
    unfiltered recording after the bad channels are marked, when the spatial
    filter is HFC.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded recording with sensor positions and orientations, and its
        bad channels in ``info["bads"]``.  Modified in place.
    order : int
        Order of the spherical harmonics removed: 1 the homogeneous field
        (3 projectors), 2 adds the gradients (8), 3 the next order (15).  The
        class's fallback when ``_hfc_order`` is missing is 1.
    noise : mne.io.BaseRaw | None
        Empty-room recording to give the same projectors.  Modified in place.
    ch_type : str
        Channel type the projectors are computed for.

    Returns
    -------
    raw : mne.io.BaseRaw
        The same object, with the projectors added and applied.
    """
    cfg = _cfg(ch_type, _hfc_order=order)
    return ApplyHFCAnalysis(cfg)._apply_hfc(raw, noise)[0]


def apply_amm(
    raw: mne.io.BaseRaw,
    *,
    int_order: int = 9,
    ext_order: int = 2,
    corr_lim: float = 1.0,
    window: float = 10.0,
    coord_frame: str = "head",
    center_basis: bool = False,
    noise: mne.io.BaseRaw | None = None,
) -> mne.io.BaseRaw:
    """Apply adaptive multipole models (AMM).

    Fits prolate spheroidal harmonics to the good channels of ``raw`` and
    projects out the external space with :func:`mne.preprocessing.apply_amm`
    (stored as projectors), optionally followed by its temporal extension.
    This is the ``apply_amm`` step; the pipeline runs it on the unfiltered
    recording after the bad channels are marked, when the spatial filter is
    AMM.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded recording with sensor positions and orientations (and a
        device-to-head transform for ``coord_frame="head"``), and its bad
        channels in ``info["bads"]``.  Modified in place.
    int_order : int
        Order of the internal harmonics; needs about
        ``int_order**2 + 2 * int_order`` good channels (99 for 9).
    ext_order : int
        Order of the external harmonics.
    corr_lim : float
        Correlation limit of the temporal extension; 1 turns it off.
    window : float
        Window of the temporal extension in seconds (used when
        ``corr_lim < 1``).
    coord_frame : str
        Frame the spheroid is fitted in, ``"head"`` or ``"meg"``.
    center_basis : bool
        Centre the basis across channels, as SPM does.
    noise : mne.io.BaseRaw | None
        Empty-room recording to give the projectors of ``raw``.  Modified in
        place.

    Returns
    -------
    raw : mne.io.BaseRaw
        The same object, AMM applied.
    """
    cfg = _cfg(
        _amm_li=int_order,
        _amm_le=ext_order,
        _amm_corr_lim=corr_lim,
        _amm_window=window,
        _amm_coord_frame=coord_frame,
        _amm_center_basis=center_basis,
    )
    data = {_TASK: raw}
    if noise is not None:
        data["noise"] = noise
    return ApplyAMMAnalysis(cfg).run(data)[_TASK]


# -----------------------------------------------------------------------------
# ICA components
# -----------------------------------------------------------------------------


def find_bad_ics(
    ica: mne.preprocessing.ICA,
    raw: mne.io.BaseRaw,
    *,
    metrics: Sequence[str] | None = DEFAULT_ICA_METRICS,
    alpha: float = 0.05,
    p_out: float = 0.5,
    n_pcs: int | None = None,
    include_preexcluded: bool = False,
    corrmap_template_dir: str | None = None,
    n_eog_templates: int = 2,
    n_ecg_templates: int = 0,
    ref_random_state: int | None = None,
) -> Tuple[List[int], pd.DataFrame, PCAGesdResult | None]:
    """Select the ICA components to exclude with PCA→GESD over their scores.

    Every selected score gives one value per component; the scores are
    z-scored, projected onto principal components, and a GESD test is run on
    each principal component at a Šidák-corrected ``alpha``.  A component
    flagged on any principal component is excluded.  This is the ``bad_ICs``
    step; the pipeline runs it after the ICA fit, on the band-pass filtered
    recording the ICA was fitted to, before the ICA is applied.

    What decides an exclusion is listed here in full; nothing else does:

    * ``alpha``, ``p_out`` and ``n_pcs`` of the GESD;
    * ``ica.exclude`` on entry, which is kept as it is and returned with the
      new components (the step never un-excludes);
    * ``include_preexcluded``, which decides whether those components are
      tested and shape the PCA;
    * the size of the candidate set: with fewer than five components left
      unexcluded, or fewer than five to test, nothing is tested.

    No fixed threshold on a single score is used.  In particular the ``"ecg"``
    and ``"eog"`` scores call ``ica.find_bads_ecg`` / ``ica.find_bads_eog``
    only for their correlation values and discard the components those
    functions flag at their own thresholds.  On the TSX data MNE's built-in
    ECG detection, run with a low threshold and no ECG channel, flagged all 64
    components in two subjects; if such a detector ran on ``ica`` first its
    result is in ``ica.exclude`` and is returned unchanged, so clear
    ``ica.exclude`` (or check its length) before calling.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted ICA.  Not modified.
    raw : mne.io.BaseRaw
        Preloaded recording the ICA was fitted to, before any component is
        removed, holding the ICA's channels.  The ``"reference"`` score needs
        its ``ref_meg`` channels, ``"eog"`` its EOG channels; a score whose
        channels are missing is skipped with a message.  Not modified.
    metrics : sequence of str | None
        Scores to combine, from ``BadICAnalysis.AVAILABLE_ICA_SCORES``:
        the properties of the component time course and topography
        (``BadICAnalysis.AVAILABLE_ICA_METRICS``) and the targeted scores
        ``"eog"``, ``"ecg"``, ``"reference"``, ``"corrmap_eog"`` and
        ``"corrmap_ecg"``.  ``None`` uses all of them (the class's fallback);
        an empty sequence tests nothing.
    alpha : float
        Family-wise GESD significance level.
    p_out : float
        Largest fraction of the tested components GESD may flag on one
        principal component.
    n_pcs : int | None
        Number of principal components to test; ``None`` keeps 99% of the
        variance.
    include_preexcluded : bool
        Test the components already in ``ica.exclude`` too.  The class's
        fallback when ``_bad_ICs_include_preexcluded`` is missing is True.
    corrmap_template_dir : str | None
        Directory with ``<type>_templates.npy`` and
        ``<type>_channel_names.npy`` for the ``corrmap_*`` scores (TSX:
        ``TSX_OPM/config/TSX/ICA``).  ``None`` skips those scores.
    n_eog_templates, n_ecg_templates : int
        Number of template columns correlated with each topography; 0 skips
        the type.  Class fallbacks: 3 and 0.
    ref_random_state : int | None
        Seed of the ICA fitted to the reference channels for the
        ``"reference"`` score (picard, 99% of the variance, 1 Hz high-pass,
        every second sample).  ``None``, as in the pipeline, leaves it
        unseeded, so the score varies slightly between calls.

    Returns
    -------
    exclude : list of int
        Sorted components to exclude: those in ``ica.exclude`` on entry and
        the newly flagged ones.  Assign it to ``ica.exclude`` yourself.
    table : pd.DataFrame
        One row per component: ``component``, ``status``,
        ``status_description`` and ``method_gesd`` (1 when the GESD flagged
        it), and, when the GESD ran, ``gesd_pcs_flagged``, the eigenscores
        ``gesd_score_PC<n>`` and one ``score_<name>`` column per score that
        entered the PCA.
    result : PCAGesdResult | None
        The PCA and GESD detail, for
        :func:`custom.preprocessing.pca_gesd.save_pca_gesd_figures`; ``None``
        when no score was selected or available.

    Notes
    -----
    The scores are computed on the whole of ``raw``, annotated spans included.
    The step's overlay figures are not made, and ICALabel attributions (read
    from the pipeline's components TSV) are ``"n/a"``.
    """
    cfg = _cfg(
        _ica_metrics=None if metrics is None else list(metrics),
        _bad_ICs_alpha=alpha,
        _bad_ICs_p_out=p_out,
        _bad_ICs_n_pcs=n_pcs,
        _bad_ICs_include_preexcluded=include_preexcluded,
        _bad_ICs_overlay=False,
        _bad_ICs_ref_random_state=ref_random_state,
        _corrmap_template_dir=corrmap_template_dir or "",
        _n_eog_templates=n_eog_templates,
        _n_ecg_templates=n_ecg_templates,
    )
    analysis = BadICAnalysis(cfg)
    labeled = analysis._bad_ICs(ica.copy(), raw)
    table = analysis._components_table(labeled)
    return [int(i) for i in labeled.exclude], table, analysis._gesd_result


# -----------------------------------------------------------------------------
# Epochs
# -----------------------------------------------------------------------------


def drop_bad_epochs(
    epochs: mne.BaseEpochs,
    *,
    significance_level: float = 0.05,
    max_percentage: float = 0.1,
    ch_type: str = "mag",
) -> Tuple[mne.BaseEpochs, np.ndarray]:
    """Drop outlying epochs with a GESD test.

    The standard deviation over time of each good channel is averaged across
    channels to give one value per epoch, and osl-ephys' ``drop_bad_epochs``
    drops the epochs a two-sided GESD test finds outlying.  This is the
    ``bad_epochs`` step, the last of the pipeline: it runs on the epochs after
    filtering, ICA and amplitude rejection.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Preloaded epochs.  Modified in place.
    significance_level : float
        GESD significance level.
    max_percentage : float
        Largest fraction of the epochs that can be dropped.
    ch_type : str
        Channel type to score; bad channels are left out.

    Returns
    -------
    epochs : mne.BaseEpochs
        The same object, without the bad epochs.
    dropped : np.ndarray of int
        Indices, into ``epochs`` as passed in, of the epochs dropped.
    """
    cfg = _cfg(
        ch_type,
        _bad_epochs_significance_level=significance_level,
        _bad_epochs_max_percentage=max_percentage,
    )
    selection_before = np.array(epochs.selection)
    epochs = BadEpochsAnalysis(cfg)._drop_bad_epochs(epochs)
    dropped = np.flatnonzero(~np.isin(selection_before, epochs.selection))
    return epochs, dropped
