# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Signal extraction and ROI operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations

import numpy as np

from sigima.objects import ROI1DParam, SignalObj
from sigima.proc.base import dst_1_to_1
from sigima.proc.contracts import EXACT, ReplayQualification
from sigima.proc.decorator import computation_function


@computation_function(
    operation_id="sigima.signal.extract_rois",
    contract_version=1,
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def extract_rois(src: SignalObj, params: list[ROI1DParam]) -> SignalObj:
    """Extract multiple regions of interest from data

    Args:
        src: source signal
        params: list of ROI parameters

    Returns:
        Signal with multiple regions of interest
    """
    suffix = None
    if len(params) == 1:
        p: ROI1DParam = params[0]
        suffix = f"{p.xmin:.3g}≤x≤{p.xmax:.3g}"
    dst = dst_1_to_1(src, "extract_rois", suffix)
    x, y = src.get_data()
    src_dx, src_dy = src.dx, src.dy
    selected = np.zeros(x.shape, dtype=bool)
    for p in params:
        selected |= p.sample_mask(src)
    keep = selected & ~np.isnan(x) & ~np.isnan(y)
    dst.set_xydata(
        x[keep],
        y[keep],
        dx=None if src_dx is None else src_dx[keep],
        dy=None if src_dy is None else src_dy[keep],
    )
    # Remove ROI from destination signal: the extracted data no longer needs ROI
    dst.roi = None
    return dst


@computation_function(
    operation_id="sigima.signal.extract_roi",
    contract_version=1,
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def extract_roi(src: SignalObj, p: ROI1DParam) -> SignalObj:
    """Extract single region of interest from data

    Args:
        src: source signal
        p: ROI parameters

    Returns:
        Signal with single region of interest
    """
    dst = dst_1_to_1(src, "extract_roi", f"{p.xmin:.3g}≤x≤{p.xmax:.3g}")
    selected = p.sample_mask(src)
    src_dx, src_dy = src.dx, src.dy
    dx = None if src_dx is None else src_dx[selected]
    dy = None if src_dy is None else src_dy[selected]
    dst.set_xydata(src.x[selected], src.y[selected], dx=dx, dy=dy)
    # Remove ROI from destination signal: the extracted data no longer needs ROI
    dst.roi = None
    return dst
