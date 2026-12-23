# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Regression tests for physical and index signal ROI selection."""

from __future__ import annotations

import numpy as np
import pytest

from sigima.objects import create_signal, create_signal_roi
from sigima.proc.signal import extract_roi, extract_rois


@pytest.mark.parametrize(
    ("x", "bounds", "selected"),
    [
        (list(range(11)), [2.4, 6.6], [3, 4, 5, 6]),
        (list(range(10, -1, -1)), [2, 6], [4, 5, 6, 7, 8]),
        ([5, 9, 2, 0, 3, 6, 8], [2, 6], [0, 2, 4, 5]),
    ],
    ids=["increasing", "decreasing", "non-monotonic"],
)
def test_physical_signal_roi(x, bounds, selected) -> None:
    """Select by X value, preserving sample order and uncertainty."""
    x = np.asarray(x, dtype=float)
    y = np.arange(x.size, dtype=float)
    signal = create_signal("signal", x, y, dx=y + 100, dy=y + 200)
    signal.roi = create_signal_roi(bounds)
    np.testing.assert_array_equal(np.flatnonzero(~signal.maskdata[0]), selected)
    masked_x, masked_y = signal.get_data(0)
    np.testing.assert_array_equal(masked_x, x[selected])
    np.testing.assert_array_equal(masked_y, y[selected])
    params = signal.roi.to_params(signal)
    for result in [extract_roi(signal, params[0]), extract_rois(signal, params)]:
        np.testing.assert_array_equal(result.x, x[selected])
        np.testing.assert_array_equal(result.y, y[selected])
        np.testing.assert_array_equal(result.dx, (y + 100)[selected])
        np.testing.assert_array_equal(result.dy, (y + 200)[selected])


@pytest.mark.parametrize("indices", [[5, 11], [10, 11]])
def test_index_roi_can_reach_last_sample(indices) -> None:
    """Keep index bounds half-open, including an end bound equal to length."""
    x = np.arange(10.0, -1.0, -1.0)
    signal = create_signal("signal", x, x)
    signal.roi = create_signal_roi(indices, indices=True)
    params = signal.roi.to_params(signal)
    xr = extract_roi(signal, params[0]).x
    np.testing.assert_array_equal(xr, x[slice(*indices)])
    assert params[0].to_single_roi(signal).get_indices_coords(signal) == indices


def test_refuse_ambiguous_index_roi_conversion() -> None:
    """A physical interval cannot preserve only one of two equal X values."""
    x = np.array([0.0, 1.0, 1.0, 2.0])
    signal = create_signal("signal", x, x)
    signal.roi = create_signal_roi([0, 2], indices=True)
    assert np.flatnonzero(~signal.maskdata[0]).tolist() == [0, 1]
    with pytest.raises(ValueError, match="single physical interval"):
        signal.roi.to_params(signal)


def test_inverted_physical_roi_excludes_original_bounds() -> None:
    """An ROI and its complement must not both select boundary samples."""
    x = np.arange(11.0)
    signal = create_signal("signal", x, x)
    inside = create_signal_roi([2.0, 6.0])
    outside = inside.inverted(0.0, 10.0)
    np.testing.assert_array_equal(~inside.to_mask(signal), outside.to_mask(signal))


def test_move_index_roi_using_physical_bounds_on_decreasing_x() -> None:
    """Moving an index ROI to physical bounds targets the matching samples."""
    x = np.arange(10.0, -1.0, -1.0)
    signal = create_signal("signal", x, x)
    roi = create_signal_roi([0, 2], indices=True).get_single_roi(0)
    roi.set_physical_coords(signal, np.array([2.0, 6.0]))
    assert roi.get_indices_coords(signal) == [4, 9]
    np.testing.assert_array_equal(roi.get_data(signal)[0], [6, 5, 4, 3, 2])


@pytest.mark.parametrize("direction", [1, -1], ids=["increasing", "decreasing"])
@pytest.mark.parametrize("indices", [[2, 6], [7, 11], [10, 11]])
def test_set_indices_coords_on_physical_roi(direction, indices) -> None:
    """Preserve the half-open slice when moving a physical ROI."""
    x = direction * np.arange(11.0)
    y = np.arange(x.size, dtype=float)
    signal = create_signal("signal", x, y)
    roi = create_signal_roi([0.0, 1.0]).get_single_roi(0)

    roi.set_indices_coords(signal, np.array(indices))

    assert not roi.indices
    selected = slice(*indices)
    actual_x, actual_y = roi.get_data(signal)
    np.testing.assert_array_equal(actual_x, x[selected])
    np.testing.assert_array_equal(actual_y, y[selected])
    assert roi.get_indices_coords(signal) == indices


def test_set_indices_coords_refuses_ambiguous_physical_roi() -> None:
    """Leave the ROI unchanged if the slice divides equal X coordinates."""
    x = np.array([0.0, 1.0, 1.0, 2.0])
    signal = create_signal("signal", x, x)
    roi = create_signal_roi([0.0, 2.0]).get_single_roi(0)

    with pytest.raises(ValueError, match="single physical interval"):
        roi.set_indices_coords(signal, np.array([0, 2]))

    np.testing.assert_array_equal(roi.get_physical_coords(signal), [0.0, 2.0])
