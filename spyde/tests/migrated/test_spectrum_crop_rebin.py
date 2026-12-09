"""
Crop and Rebin on a spectrum image (EELS, EDS, any 1-D signal).

Crop is the same panel as for an image: on a spectrum its signal box is a span
over the energy axis, and the scan keeps its rectangle on the navigator. Rebin
Spectrum sums counts along the energy axis, the scan, or both. What has to hold:

* calibration follows the cut / the bins (offset and scale in eV);
* a factor that does not divide the spectrum drops its last channels;
* binning only the energy axis is a child node of the displayed one; binning the
  scan, like a crop, opens a new dataset;
* a lazy spectrum image stays lazy — nothing reads the whole dataset;
* both act on the node the window shows (after Remove Background, the
  subtracted one), not on the root.
"""
from __future__ import annotations

import types

import dask.array as da
import numpy as np
import pytest

from spyde.actions import crop as crop_module
from spyde.actions.base import RebinSpectrumAction, rebin_spectrum
from spyde.actions.crop import crop_open, crop_run, crop_set_range
from spyde.actions.lifecycle import show_tree_node
from spyde.data import eels_si
from spyde.tests.migrated.conftest import _settle

CHANNELS = 1022     # 4 does not divide it: 1020 kept, 255 bins
OFFSET, STOP = 200.0, 800.0
SCALE = (STOP - OFFSET) / (CHANNELS - 1)


def _eels(lazy: bool):
    signal = eels_si(nav=(4, 6), n_channels=CHANNELS, noise=False)
    if lazy:
        signal = signal.as_lazy()
        signal.data = signal.data.rechunk((2, 3, CHANNELS))
    return signal


@pytest.fixture
def loaded(window, monkeypatch):
    """Load the synthetic EELS spectrum image; yields a namespace."""
    states = []
    monkeypatch.setattr(crop_module, "emit", states.append)
    session = window["window"]

    def load(lazy=False):
        signal = _eels(lazy)
        data = np.asarray(signal.data.compute() if lazy else signal.data).copy()
        tree = session._add_signal(signal, source_path=None)
        _settle(session, 4.0)
        plot = next(p for p in session._plots
                    if not p.is_navigator and p.signal_tree is tree)
        return types.SimpleNamespace(session=session, tree=tree, plot=plot,
                                     signal=tree.root, data=data, states=states,
                                     messages=window["messages"])
    return load


def _errors(messages):
    return [m.get("text") or m.get("message") for m in messages if m.get("type") == "error"]


@pytest.fixture
def no_full_read(monkeypatch):
    """Fail if anything computes an array of the whole dataset's shape."""
    original = da.Array.compute
    guarded = set()

    def compute(self, *args, **kwargs):
        if tuple(self.shape) in guarded:
            raise AssertionError(f"the whole dataset {self.shape} was computed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(da.Array, "compute", compute)
    return guarded


class TestRebinSpectrum:
    def test_a_factor_that_does_not_divide_drops_the_last_channels(self):
        signal = _eels(lazy=False)
        kwargs = RebinSpectrumAction.build_kwargs(None, signal, energy=4)
        assert kwargs["scale"] == [1, 1, 4]
        assert kwargs["length"] == 1020
        out = rebin_spectrum(signal, **kwargs)
        assert out.data.shape == (4, 6, 255)
        expected = signal.data[..., :1020].reshape(4, 6, 255, 4).sum(-1)
        assert np.allclose(out.data, expected)

    def test_a_factor_that_divides_keeps_every_channel(self):
        signal = _eels(lazy=False)
        assert RebinSpectrumAction.build_kwargs(None, signal, energy=2)["length"] is None

    def test_the_calibration_is_the_bin_centres(self):
        signal = _eels(lazy=False)
        out = rebin_spectrum(signal, **RebinSpectrumAction.build_kwargs(None, signal, energy=4))
        axis = out.axes_manager.signal_axes[0]
        assert axis.scale == pytest.approx(4 * SCALE)
        assert axis.offset == pytest.approx(OFFSET + 1.5 * SCALE)
        assert axis.units == "eV"
        assert out.metadata.Signal.signal_type == "EELS"

    def test_a_scan_factor_that_does_not_divide_is_refused(self):
        signal = _eels(lazy=False)
        with pytest.raises(RuntimeError, match="does not divide"):
            RebinSpectrumAction.build_kwargs(None, signal, energy=1, scan_y=3)

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    def test_binning_the_energy_axis_adds_a_child_node(self, loaded, lazy, no_full_read):
        view = loaded(lazy)
        no_full_read.add(tuple(view.signal.data.shape))
        view.messages.clear()
        view.session._dispatch_toolbar_action(view.plot, "Rebin Spectrum", {"energy": 4})
        _settle(view.session)
        assert not _errors(view.messages)

        node = view.tree.get_node(view.signal).children
        assert list(node) == ["Binned"]
        binned = node["Binned"].signal
        assert view.plot.plot_state.current_signal is binned
        assert binned._lazy is lazy
        assert binned.data.shape == (4, 6, 255)
        expected = view.data[..., :1020].reshape(4, 6, 255, 4).sum(-1)
        assert np.allclose(np.asarray(binned.data[1:3].compute() if lazy
                                      else binned.data[1:3]), expected[1:3])
        statuses = [m.get("text", "") for m in view.messages if m.get("type") == "status"]
        assert any("last 2 dropped" in text for text in statuses), statuses

    def test_binning_the_scan_opens_a_new_dataset(self, loaded):
        view = loaded(lazy=True)
        trees = len(view.session.signal_trees)
        view.session._dispatch_toolbar_action(
            view.plot, "Rebin Spectrum", {"energy": 4, "scan_x": 3, "scan_y": 2})
        _settle(view.session, 4.0)
        assert len(view.session.signal_trees) == trees + 1
        binned = view.session.signal_trees[-1].root
        assert binned._lazy and binned.data.shape == (2, 2, 255)
        expected = view.data[..., :1020].reshape(2, 2, 2, 3, 255, 4).sum((1, 3, 5))
        assert np.allclose(binned.data.compute(), expected)

    def test_rebin_offered_on_a_spectrum_and_not_on_an_image(self, loaded, stem_4d_dataset):
        from spyde.drawing.toolbars.plot_control_toolbar import (
            get_toolbar_config_for_plot,
        )

        view = loaded()
        names = [action["name"] for action in get_toolbar_config_for_plot(view.plot.plot_state)]
        assert {"Rebin Spectrum", "Crop"} <= set(names)
        assert "Rebin" not in names
        image = next(p for p in stem_4d_dataset["window"]._plots
                     if not p.is_navigator and p.plot_state is not None)
        names = [action["name"] for action in get_toolbar_config_for_plot(image.plot_state)]
        assert "Rebin Spectrum" not in names and "Rebin" in names


class TestCropSpectrum:
    def _crop(self, view, ranges):
        crop_open(view.session, view.plot, {})
        crop_set_range(view.session, view.plot, {"ranges": ranges})
        trees = len(view.session.signal_trees)
        crop_run(view.session, view.plot)
        _settle(view.session, 4.0)
        assert len(view.session.signal_trees) == trees + 1
        return view.session.signal_trees[-1].root

    def test_the_panel_has_the_energy_axis_and_the_scan(self, loaded):
        view = loaded()
        crop_open(view.session, view.plot, {})
        state = view.states[-1]
        assert sorted((axis["key"], axis["units"]) for axis in state["axes"]) == [
            ("nav0", "nm"), ("nav1", "nm"), ("sig0", "eV")]
        controller = view.tree._crop_controller
        assert sorted(tuple(box.keys) for box in controller.boxes) == [
            ("nav0", "nav1"), ("sig0",)]

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    def test_an_energy_crop_keeps_its_calibration(self, loaded, lazy, no_full_read):
        view = loaded(lazy)
        no_full_read.add(tuple(view.signal.data.shape))
        cropped = self._crop(view, {"sig0": (100, 900)})
        assert cropped._lazy is lazy
        assert cropped.data.shape == (4, 6, 800)
        axis = cropped.axes_manager.signal_axes[0]
        assert axis.offset == pytest.approx(OFFSET + 100 * SCALE)
        assert axis.scale == pytest.approx(SCALE)
        assert (axis.name, axis.units) == ("Energy loss", "eV")
        assert cropped.metadata.Signal.signal_type == "EELS"
        values = cropped.data[:2].compute() if lazy else cropped.data[:2]
        assert np.array_equal(np.asarray(values), view.data[:2, :, 100:900])

    def test_the_scan_box_crops_the_scan_too(self, loaded):
        view = loaded()
        cropped = self._crop(view, {"nav0": (2, 5), "nav1": (1, 3), "sig0": (10, 20)})
        assert np.array_equal(np.asarray(cropped.data), view.data[1:3, 2:5, 10:20])

    def test_crop_and_rebin_act_on_the_displayed_node(self, loaded):
        """After Remove Background the window shows the subtracted node; that
        is what a crop or a rebin must cut."""
        view = loaded()

        def subtract_background(signal):
            return signal - 1.0

        subtracted = view.tree.add_transformation(
            parent_signal=view.signal, function=subtract_background,
            node_name="background removed")
        show_tree_node(view.plot, view.tree, subtracted)
        _settle(view.session)

        view.session._dispatch_toolbar_action(view.plot, "Rebin Spectrum", {"energy": 2})
        _settle(view.session)
        binned = view.tree.get_node(subtracted).children["Binned"].signal
        assert np.allclose(binned.data, (view.data - 1.0).reshape(4, 6, 511, 2).sum(-1))

        show_tree_node(view.plot, view.tree, subtracted)
        _settle(view.session)
        cropped = self._crop(view, {"sig0": (5, 50)})
        assert np.allclose(np.asarray(cropped.data), view.data[..., 5:50] - 1.0)
