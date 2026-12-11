"""Preprocessing analysis modules for OPM-MEG data.

This subpackage contains individual analysis modules and shared utilities
for preprocessing OPM-MEG data. Each analysis can be run independently
via the CLI dispatcher in custom_preproc.py.

In-Memory API
-------------
inmemory
    The same algorithms as plain functions on MNE objects already in memory
    (``annotate_breaks``, ``select_first_responses``, ``annotate_bad_segments``,
    ``find_bad_channels``, ``apply_hfc``, ``apply_amm``, ``find_bad_ics``,
    ``drop_bad_epochs``): explicit keyword arguments, no config, no BIDS paths.

Available Analyses
------------------
init_derivatives
    Clear leftover ``proc-<custom_proc>`` derivatives from a previous run so
    preprocessing starts from the raw BIDS data.
bad_segments
    Detect and annotate bad raw data segments.
bad_channels
    Statistical detection of bad channels using GESD.
manual_channel
    Interactive visual marking of bad channels.
apply_hfc
    Apply homogeneous field correction (HFC) projections.
apply_amm
    Apply adaptive multipole models (AMM).
bad_epochs
    Drop bad epochs post-epoching using GESD.
bad_ICs
    Automatic ICA component labeling based on reference sensors.
manual_ica
    Interactive ICA component review and selection.
ica_convergence
    Check and plot whether the pipeline ICA fit converged.

Shared Utilities
----------------
_base
    BaseAnalysis class and shared constants.
_config
    Configuration loading and validation utilities.
_io
    Data loading and saving utilities for BIDS.
_bids_utils
    BIDS path construction helper functions.

Author: Harrison Ritz, 2025
"""

# Import analysis modules for convenient access
from . import (
    bad_ICs,
    init_derivatives,
    bad_segments,
    bad_channels,
    manual_channel,
    apply_hfc,
    apply_amm,
    zca_filter,
    select_trial_response,
    bad_epochs,
    manual_ica,
    ica_convergence,
    coreg,
    inmemory,
)

# Import shared utilities
from ._base import BaseAnalysis, SEGMENT_LEN_SEC
from ._config import load_config, normalize_analysis_key
from ._io import (
    read_ica_bids,
    save_ica_bids,
    get_bids_path_for_task,
    get_custom_proc,
    find_custom_input_paths,
    get_custom_output_path,
    write_raw_bids_custom_step,
    assert_not_raw_bids_write,
    count_condition_events_in_raw,
    count_condition_events_in_tsv,
    first_response_per_trial,
    drop_response_rows_from_events_tsv,
    verify_event_count_after_write,
)
from ._bids_utils import get_bids_path

__all__ = [
    # Analysis modules
    "init_derivatives",
    "bad_segments",
    "bad_channels",
    "manual_channel",
    "apply_hfc",
    "apply_amm",
    "zca_filter",
    "select_trial_response",
    "bad_epochs",
    "bad_ICs",
    "manual_ica",
    "ica_convergence",
    "coreg",
    "inmemory",
    # Shared utilities
    "BaseAnalysis",
    "SEGMENT_LEN_SEC",
    "load_config",
    "normalize_analysis_key",
    "read_ica_bids",
    "save_ica_bids",
    "first_response_per_trial",
    "drop_response_rows_from_events_tsv",
    "get_bids_path_for_task",
    "get_bids_path",
    "get_custom_proc",
    "find_custom_input_paths",
    "get_custom_output_path",
    "write_raw_bids_custom_step",
    "assert_not_raw_bids_write",
    "count_condition_events_in_raw",
    "count_condition_events_in_tsv",
    "verify_event_count_after_write",
]
