"""Tests for inmemory.py — the config-free API of the preprocessing steps.

Each step is run through its function on small synthetic data, and compared
with the analysis class given the equivalent config: the two share one
implementation, so they must agree exactly.
"""

from __future__ import annotations

from types import SimpleNamespace

import mne
import numpy as np
import pytest

import custom.preprocessing as pp
from custom.preprocessing import inmemory
from custom.preprocessing.annotate_breaks import AnnotateBreaksAnalysis
from custom.preprocessing.apply_amm import ApplyAMMAnalysis
from custom.preprocessing.apply_hfc import ApplyHFCAnalysis
from custom.preprocessing.bad_channels import BadChannelsAnalysis
from custom.preprocessing.bad_epochs import BadEpochsAnalysis
from custom.preprocessing.bad_ICs import BadICAnalysis
from custom.preprocessing.bad_segments import BadSegmentsAnalysis
from custom.preprocessing.pca_gesd import PCAGesdResult
from custom.preprocessing.select_trial_response import SelectTrialResponseAnalysis

from .conftest import _make_info
from .test_amm import make_info, opm_array, synthetic_data


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


def _annotations(raw):
    """Annotations as a sorted list of (onset, duration, description)."""
    ann = raw.annotations
    return sorted(zip(ann.onset.tolist(), ann.duration.tolist(), ann.description))


@pytest.fixture()
def raw_events(rng) -> mne.io.RawArray:
    """30 s of data with trials and responses, and a 15 s gap between blocks."""
    info = _make_info(n_meg=10, n_ref=0, sfreq=100.0)
    raw = mne.io.RawArray(rng.randn(10, 3000) * 1e-13, info)
    events = [
        (0.5, "response/left"),  # before the first trial
        (1.0, "trial"),
        (1.5, "response/left"),
        (1.7, "response/right"),  # second press
        (3.0, "trial"),  # no response
        (5.0, "trial"),
        (5.2, "response/right"),
        (20.0, "trial"),
        (26.0, "response/left"),  # after the deadline
    ]
    onsets, descriptions = zip(*events)
    raw.set_annotations(mne.Annotations(onsets, [0.0] * len(onsets), descriptions))
    return raw


@pytest.fixture()
def raw_bad_channel(rng) -> mne.io.RawArray:
    """20 magnetometers at 600 Hz for 10 s; MEG003 has 100 times the variance."""
    info = _make_info(n_meg=20, n_ref=0, sfreq=600.0)
    data = rng.randn(20, 6000) * 1e-13
    data[3] *= 100.0
    return mne.io.RawArray(data, info)


@pytest.fixture()
def ica_and_raw():
    """A 10-component ICA fitted to 20 magnetometers, with 4 reference channels."""
    rng = np.random.RandomState(7)
    names = [f"MEG{i:03d}" for i in range(20)] + [f"REF{i:03d}" for i in range(4)]
    info = mne.create_info(names, 300.0, ["mag"] * 20 + ["ref_meg"] * 4)
    data = rng.randn(24, 1800) * 1e-13
    # A spiky source on a few channels, to give the GESD something to find.
    spikes = np.zeros(1800)
    spikes[::150] = 5e-11
    data[:3] += spikes
    raw = mne.io.RawArray(data, info)
    with raw.info._unlock():
        raw.info["line_freq"] = 60.0
    ica = mne.preprocessing.ICA(
        n_components=10, method="fastica", random_state=0, max_iter=200
    )
    ica.fit(raw, picks="mag")
    return ica, raw


@pytest.fixture()
def epochs_outlier(rng) -> mne.Epochs:
    """40 one-second epochs; epoch 7 has 50 times the amplitude."""
    info = _make_info(n_meg=10, n_ref=0, sfreq=100.0)
    data = rng.randn(10, 4000) * 1e-13
    data[:, 700:800] *= 50.0
    raw = mne.io.RawArray(data, info)
    events = np.array([[i * 100, 0, 1] for i in range(40)])
    return mne.Epochs(
        raw, events, tmin=0, tmax=0.99, baseline=None, preload=True, verbose=False
    )


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


def test_exported_from_package():
    """The module is reachable from the subpackage and documents itself."""
    assert pp.inmemory is inmemory
    assert "inmemory" in pp.__all__
    for name in (
        "annotate_breaks",
        "select_first_responses",
        "annotate_bad_segments",
        "find_bad_channels",
        "apply_hfc",
        "apply_amm",
        "find_bad_ics",
        "drop_bad_epochs",
    ):
        assert getattr(inmemory, name).__doc__.strip()
        assert name in inmemory.__doc__


# ---------------------------------------------------------------------------
# annotate_breaks
# ---------------------------------------------------------------------------


class TestAnnotateBreaks:
    def test_annotates_the_gap(self, raw_events):
        out = inmemory.annotate_breaks(raw_events)
        assert out is raw_events
        breaks = [a for a in raw_events.annotations if a["description"] == "BAD_break"]
        # One break, between the response at 5.2 s and the trial at 20 s.
        middle = [a for a in breaks if 5.0 < a["onset"] < 20.0]
        assert len(middle) == 1
        np.testing.assert_allclose(middle[0]["onset"], 5.2 + 1.5)
        np.testing.assert_allclose(middle[0]["duration"], 20.0 - 1.5 - 6.7)

    def test_repeat_adds_nothing(self, raw_events):
        inmemory.annotate_breaks(raw_events)
        before = _annotations(raw_events)
        inmemory.annotate_breaks(raw_events)
        assert _annotations(raw_events) == before

    def test_min_break_duration(self, raw_events):
        inmemory.annotate_breaks(raw_events, min_break_duration=100.0)
        assert "BAD_break" not in raw_events.annotations.description

    def test_matches_class(self, raw_events):
        cfg = SimpleNamespace(
            task="T",
            min_break_duration=6,
            t_break_annot_start_after_previous_event=1.5,
            t_break_annot_stop_before_next_event=1.5,
        )
        expected = AnnotateBreaksAnalysis(cfg).run({"T": raw_events.copy()})["T"]
        inmemory.annotate_breaks(raw_events)
        assert _annotations(raw_events) == _annotations(expected)


# ---------------------------------------------------------------------------
# select_first_responses
# ---------------------------------------------------------------------------


class TestSelectFirstResponses:
    def test_keeps_first_response_per_trial(self, raw_events):
        out, summary = inmemory.select_first_responses(raw_events)
        assert out is raw_events
        np.testing.assert_array_equal(
            summary["trial_has_response"], [True, False, True, False]
        )
        np.testing.assert_allclose(summary["keep_onsets"], [1.5, 5.2])
        assert summary["n_dropped"] == 3
        responses = [
            a["onset"]
            for a in raw_events.annotations
            if a["description"].startswith("response")
        ]
        np.testing.assert_allclose(responses, [1.5, 5.2])
        assert list(raw_events.annotations.description).count("trial") == 4

    def test_no_deadline_keeps_late_response(self, raw_events):
        _, summary = inmemory.select_first_responses(raw_events, max_latency=None)
        np.testing.assert_allclose(summary["keep_onsets"], [1.5, 5.2, 26.0])

    def test_matches_class(self, raw_events):
        cfg = SimpleNamespace(task="T", _response_max_latency=5.05)
        expected = SelectTrialResponseAnalysis(cfg).run({"T": raw_events.copy()})["T"]
        _, summary = inmemory.select_first_responses(raw_events)
        assert _annotations(raw_events) == _annotations(expected["raw"])
        np.testing.assert_array_equal(summary["keep_onsets"], expected["keep_onsets"])


# ---------------------------------------------------------------------------
# annotate_bad_segments
# ---------------------------------------------------------------------------


class TestAnnotateBadSegments:
    def test_flags_the_artifact(self, raw_with_artifact_segment):
        raw = raw_with_artifact_segment
        data_before = raw.get_data().copy()
        out, summary = inmemory.annotate_bad_segments(
            raw, stage="1", segment_len_sec=1.0, l_freq=0.1, h_freq=30.0
        )
        assert out is raw
        np.testing.assert_array_equal(raw.get_data(), data_before)  # unfiltered
        assert summary["stage"] == "1"
        assert summary["channel_threshold"] == 0.20
        assert summary["n_new"] == len(raw.annotations) >= 1
        assert 1.0 <= summary["seconds_new"] <= 3.0
        assert summary["seconds_bad"] == summary["seconds_new"]
        assert summary["new_bad_channels"] == []
        onsets = raw.annotations.onset
        ends = onsets + raw.annotations.duration
        assert onsets.min() < 4.5 < ends.max()  # covers the 4–5 s artifact

    def test_stage_defaults(self, raw_with_artifact_segment):
        _, first = inmemory.annotate_bad_segments(raw_with_artifact_segment)
        assert (first["channel_threshold"], first["segment_len_sec"]) == (0.20, 2.5)
        _, second = inmemory.annotate_bad_segments(raw_with_artifact_segment, stage="2")
        assert (second["channel_threshold"], second["segment_len_sec"]) == (0.05, 1.0)
        _, noise = inmemory.annotate_bad_segments(
            raw_with_artifact_segment, stage="2", noise=True
        )
        assert noise["channel_threshold"] == 0.30
        # Stage 2 sees the spans stage 1 annotated as already bad.
        assert second["seconds_bad"] >= first["seconds_bad"]

    def test_unknown_stage_needs_settings(self, raw_with_artifact_segment):
        with pytest.raises(ValueError, match="no defaults"):
            inmemory.annotate_bad_segments(raw_with_artifact_segment, stage="late")
        _, summary = inmemory.annotate_bad_segments(
            raw_with_artifact_segment,
            stage="late",
            channel_threshold=0.1,
            segment_len_sec=1.0,
        )
        assert summary["stage"] == "late"

    def test_amplitude_marks_flat_channel(self, raw_with_artifact_segment):
        raw = raw_with_artifact_segment
        raw._data[0] = 0.0
        _, summary = inmemory.annotate_bad_segments(
            raw, segment_len_sec=1.0, amplitude=dict(flat=1e-20, bad_percent=50)
        )
        assert summary["new_bad_channels"] == ["MEG000"]
        assert "MEG000" in raw.info["bads"]

    def test_matches_class(self, raw_with_artifact_segment):
        cfg = SimpleNamespace(
            task="T",
            ch_types=["mag"],
            l_freq=0.5,
            h_freq=32.0,
            _bad_segments_stage="1",
            _bad_segments_params={
                "1": {"channel_threshold": 0.20, "segment_len_sec": 1.0}
            },
        )
        expected = BadSegmentsAnalysis(cfg)._detect_bad_segments(
            raw_with_artifact_segment.copy()
        )
        inmemory.annotate_bad_segments(raw_with_artifact_segment, segment_len_sec=1.0)
        assert _annotations(raw_with_artifact_segment) == _annotations(expected)


# ---------------------------------------------------------------------------
# find_bad_channels
# ---------------------------------------------------------------------------


class TestFindBadChannels:
    def test_finds_the_noisy_channel(self, raw_bad_channel):
        bads_before = list(raw_bad_channel.info["bads"])
        data_before = raw_bad_channel.get_data().copy()
        bads, table, result = inmemory.find_bad_channels(raw_bad_channel)
        assert bads == ["MEG003"]
        assert isinstance(result, PCAGesdResult)
        assert list(table.index) == raw_bad_channel.ch_names
        assert set(table.columns) == {"log_std", "kurtosis", "lof", "flagged"}
        assert table.index[table["flagged"]].tolist() == ["MEG003"]
        assert table["log_std"].idxmax() == "MEG003"
        # The recording is left as it was.
        assert raw_bad_channel.info["bads"] == bads_before
        np.testing.assert_array_equal(raw_bad_channel.get_data(), data_before)

    def test_no_metrics_disables_detection(self, raw_bad_channel):
        bads, table, result = inmemory.find_bad_channels(raw_bad_channel, metrics=[])
        assert bads == []
        assert result is None
        assert len(table) == 0 and "flagged" in table.columns

    def test_unknown_metric_raises(self, raw_bad_channel):
        with pytest.raises(ValueError, match="Unknown _channel_metrics"):
            inmemory.find_bad_channels(raw_bad_channel, metrics=["nope"])

    def test_matches_class(self, raw_bad_channel):
        cfg = SimpleNamespace(
            task="T",
            ch_types=["mag"],
            _channel_metrics=["log_std", "kurtosis", "lof"],
            _bad_channel_significance_level=0.05,
            _bad_channel_window_sec=5.0,
            _bad_channel_lfreq=1.0,
            _bad_channel_hfreq=90.0,
            _bad_channel_psd_nfft=1024,
            _bad_channel_lof_neighbors=16,
            _bad_channel_n_jobs=1,
        )
        analysis = BadChannelsAnalysis(cfg)
        expected = analysis.run({"T": raw_bad_channel.copy()})["bads"]
        bads, table, result = inmemory.find_bad_channels(raw_bad_channel)
        assert bads == expected
        expected_result = analysis._metric_results["T"][1]
        np.testing.assert_array_equal(result.M, expected_result.M)
        np.testing.assert_array_equal(result.eigenscores, expected_result.eigenscores)


# ---------------------------------------------------------------------------
# apply_hfc / apply_amm
# ---------------------------------------------------------------------------


class TestSpatialFilters:
    @pytest.mark.parametrize("order, n_proj", [(1, 3), (2, 8)])
    def test_hfc_adds_and_applies_projectors(self, raw_meg, order, n_proj):
        before = raw_meg.get_data(picks="mag").copy()
        out = inmemory.apply_hfc(raw_meg, order=order)
        assert out is raw_meg
        assert len(raw_meg.info["projs"]) == n_proj
        assert all(p["active"] for p in raw_meg.info["projs"])
        assert not np.array_equal(raw_meg.get_data(picks="mag"), before)

    def test_hfc_noise_gets_the_same_projectors(self, raw_meg):
        noise = raw_meg.copy()
        inmemory.apply_hfc(raw_meg, order=1, noise=noise)
        assert len(noise.info["projs"]) == 3
        np.testing.assert_array_equal(noise.get_data(), raw_meg.get_data())

    def test_hfc_matches_class(self, raw_meg):
        cfg = SimpleNamespace(task="T", ch_types=["mag"], _hfc_order=3)
        expected = ApplyHFCAnalysis(cfg).run({"T": raw_meg.copy()})["T"]
        inmemory.apply_hfc(raw_meg)
        np.testing.assert_array_equal(raw_meg.get_data(), expected.get_data())

    def test_amm_matches_class(self):
        pos, ori = opm_array()
        info = make_info(pos, ori, bads=[2])
        data, _ = synthetic_data(pos, ori, 600)
        raw = mne.io.RawArray(data * 1e-15, info, verbose=False)
        noise = mne.io.RawArray(
            np.random.default_rng(5).normal(size=data.shape) * 1e-15,
            info,
            verbose=False,
        )
        cfg = SimpleNamespace(
            task="T",
            _amm_li=7,
            _amm_le=2,
            _amm_corr_lim=0.98,
            _amm_window=1.0,
            _amm_coord_frame="meg",
        )
        expected = ApplyAMMAnalysis(cfg).run({"T": raw.copy(), "noise": noise.copy()})

        before = raw.get_data().copy()
        out = inmemory.apply_amm(
            raw,
            int_order=7,
            corr_lim=0.98,
            window=1.0,
            coord_frame="meg",
            noise=noise,
        )
        assert out is raw
        assert len(raw.info["projs"]) == len(noise.info["projs"]) > 0
        assert not np.array_equal(raw.get_data(), before)
        np.testing.assert_array_equal(raw.get_data(), expected["T"].get_data())
        np.testing.assert_array_equal(noise.get_data(), expected["noise"].get_data())


# ---------------------------------------------------------------------------
# find_bad_ics
# ---------------------------------------------------------------------------


class TestFindBadICs:
    diagnostics = list(BadICAnalysis.AVAILABLE_ICA_METRICS)

    def test_returns_exclusions_and_table(self, ica_and_raw):
        ica, raw = ica_and_raw
        exclude, table, result = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics
        )
        assert ica.exclude == []  # the ICA passed in is not modified
        assert isinstance(result, PCAGesdResult)
        assert exclude == sorted(set(exclude)) and len(exclude) >= 1
        assert all(0 <= i < ica.n_components_ for i in exclude)
        assert len(table) == ica.n_components_
        assert table.index[table["status"] == "bad"].tolist() == exclude
        assert table["method_gesd"].astype(bool).tolist() == [
            i in exclude for i in range(ica.n_components_)
        ]
        for name in result.metric_names:
            assert f"score_{name}" in table.columns
        assert "gesd_score_PC1" in table.columns

    def test_alpha_drives_exclusion(self, ica_and_raw):
        ica, raw = ica_and_raw
        loose, _, _ = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics, alpha=0.5
        )
        strict, _, _ = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics, alpha=1e-12
        )
        assert strict == []
        assert set(strict) <= set(loose)

    def test_preexcluded_are_kept(self, ica_and_raw):
        ica, raw = ica_and_raw
        ica.exclude = [9]
        exclude, table, result = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics, alpha=1e-12
        )
        assert exclude == [9]
        assert ica.exclude == [9]
        # Not a candidate, and not attributed to the GESD.
        assert 9 not in result.item_indices
        assert table.loc[9, "status"] == "bad" and table.loc[9, "method_gesd"] == 0
        _, _, with_pre = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics, include_preexcluded=True
        )
        assert 9 in with_pre.item_indices

    def test_too_few_candidates_tests_nothing(self, ica_and_raw):
        ica, raw = ica_and_raw
        ica.exclude = list(range(6))
        exclude, _, result = inmemory.find_bad_ics(
            ica, raw, metrics=self.diagnostics, alpha=0.5
        )
        assert exclude == list(range(6))
        assert result.n_pcs == 0

    def test_no_metrics_tests_nothing(self, ica_and_raw):
        ica, raw = ica_and_raw
        ica.exclude = [1]
        exclude, table, result = inmemory.find_bad_ics(ica, raw, metrics=[])
        assert exclude == [1]
        assert result is None
        assert len(table) == ica.n_components_

    def test_reference_score_is_seeded(self, ica_and_raw):
        pytest.importorskip("picard")
        ica, raw = ica_and_raw
        raw_before = raw.get_data().copy()
        tables = [
            inmemory.find_bad_ics(ica, raw, metrics=["reference"], ref_random_state=0)[
                1
            ]
            for _ in range(2)
        ]
        assert "score_reference" in tables[0].columns
        np.testing.assert_array_equal(
            tables[0]["score_reference"], tables[1]["score_reference"]
        )
        assert raw.ch_names == ica_and_raw[1].ch_names
        np.testing.assert_array_equal(raw.get_data(), raw_before)

    def test_reference_skipped_without_ref_channels(self, ica_and_raw):
        ica, raw = ica_and_raw
        exclude, _, result = inmemory.find_bad_ics(
            ica, raw.copy().pick("mag"), metrics=["reference"]
        )
        assert exclude == [] and result is None

    def test_matches_class(self, ica_and_raw):
        ica, raw = ica_and_raw
        cfg = SimpleNamespace(
            task="T",
            ch_types=["mag"],
            _ica_metrics=self.diagnostics,
            _bad_ICs_alpha=0.05,
            _bad_ICs_include_preexcluded=False,
            _bad_ICs_overlay=False,
        )
        analysis = BadICAnalysis(cfg)
        expected = analysis._bad_ICs(ica.copy(), raw)
        exclude, _, result = inmemory.find_bad_ics(ica, raw, metrics=self.diagnostics)
        assert exclude == expected.exclude
        np.testing.assert_array_equal(result.M, analysis._gesd_result.M)
        np.testing.assert_array_equal(
            result.eigenscores, analysis._gesd_result.eigenscores
        )


# ---------------------------------------------------------------------------
# drop_bad_epochs
# ---------------------------------------------------------------------------


class TestDropBadEpochs:
    def test_drops_the_outlier(self, epochs_outlier):
        out, dropped = inmemory.drop_bad_epochs(epochs_outlier)
        assert out is epochs_outlier
        np.testing.assert_array_equal(dropped, [7])
        assert len(epochs_outlier) == 39
        assert 7 not in epochs_outlier.selection

    def test_strict_level_drops_nothing(self, epochs_outlier):
        _, dropped = inmemory.drop_bad_epochs(epochs_outlier, significance_level=0.0)
        assert dropped.size == 0
        assert len(epochs_outlier) == 40

    def test_matches_class(self, epochs_outlier):
        cfg = SimpleNamespace(task="T", ch_types=["mag"])
        expected = BadEpochsAnalysis(cfg).run({"T": epochs_outlier.copy()})["T"]
        inmemory.drop_bad_epochs(epochs_outlier)
        np.testing.assert_array_equal(epochs_outlier.selection, expected.selection)
