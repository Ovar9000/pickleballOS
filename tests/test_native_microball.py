"""Tests for the Rust AVX2+FMA3 YUV frontend, strip-fused MicroBallEngine, and YUV/ROI utilities."""

from __future__ import annotations

import numpy as np
import pytest

from pbos.calibration import Calibration
from pbos.players import court_player_roi
from pbos.yuv_source import YuvFrame


def _native_available() -> bool:
    try:
        from pbos.native import load_lib

        load_lib()
        return True
    except Exception:
        return False


def test_court_player_roi_and_yuv_frame():
    calib = Calibration.from_points(
        {
            "near_left_corner": (200.0, 620.0),
            "near_right_corner": (1080.0, 620.0),
            "far_left_corner": (420.0, 260.0),
            "far_right_corner": (860.0, 260.0),
        },
        (1280, 720),
    )
    x0, y0, x1, y1 = court_player_roi(calib)
    assert x0 % 2 == 0 and y0 % 2 == 0 and x1 % 2 == 0 and y1 % 2 == 0
    assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720

    # Round-trip YuvFrame crop_bgr vs full to_bgr
    h, w = 64, 96
    raw = np.full(h * w * 3 // 2, 128, dtype=np.uint8)
    raw[: h * w] = 180
    yf = YuvFrame(raw, w, h)
    crop = yf.crop_bgr((16, 16, 64, 48))
    full = yf.to_bgr()[16:48, 16:64]
    assert crop.shape == (32, 48, 3)
    assert np.array_equal(crop, full)


@pytest.mark.skipif(not _native_available(), reason="pbos_core native library not built")
def test_native_frontend_bgr_vs_yuv420p_and_uv_hist():
    import cv2
    from pbos.native import NativeYuvFrontend

    rng = np.random.default_rng(7)
    frames = [rng.integers(20, 235, size=(128, 160, 3), dtype=np.uint8) for _ in range(4)]

    fe_bgr = NativeYuvFrontend((16, 16, 144, 112))
    fe_yuv = NativeYuvFrontend((16, 16, 144, 112))

    for f in frames:
        fe_bgr.push_bgr(f)
        # Convert with exact BT.601 studio formula (matching ffmpeg yuv420p and Rust push_bgr24)
        img = f.astype(np.int32)
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        y = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).astype(np.uint8)
        r2 = (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2] + 2) >> 2
        g2 = (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2] + 2) >> 2
        b2 = (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2] + 2) >> 2
        u = (((-38 * r2 - 74 * g2 + 112 * b2 + 128) >> 8) + 128).astype(np.uint8)
        v = (((112 * r2 - 94 * g2 - 18 * b2 + 128) >> 8) + 128).astype(np.uint8)
        fe_yuv.push_yuv420p(np.ascontiguousarray(y), np.ascontiguousarray(u), np.ascontiguousarray(v))

    diff = np.max(np.abs(fe_bgr.feat_nhwc_view() - fe_yuv.feat_nhwc_view()))
    assert diff == 0.0

    hist = fe_yuv.uv_histogram(np.array([30.0, 20.0, 90.0, 100.0]))
    assert hist is not None and hist.shape == (64,)
    assert abs(float(hist.sum()) - 1.0) < 1e-5
