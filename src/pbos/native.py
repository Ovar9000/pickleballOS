"""Python ctypes bridge to the Rust SIMD library `pbos_core` (`crates/pbos-core`).

Loads `pbos_core.dll` / `libpbos_core.so` / `libpbos_core.dylib` directly with zero Python-version
ABI coupling, so the exact same compiled binary works across `.venv` (3.12) and `.venv-gpu-train` (3.13).
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

from .ball import BallCandidate


class _CandidateC(ctypes.Structure):
    _fields_ = [("u", ctypes.c_float), ("v", ctypes.c_float), ("score", ctypes.c_float)]


_LIB: ctypes.CDLL | None = None


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    sys_name = platform.system()
    if sys_name == "Windows":
        name = "pbos_core.dll"
    elif sys_name == "Darwin":
        name = "libpbos_core.dylib"
    else:
        name = "libpbos_core.so"
    for profile in ("release", "debug"):
        cand = root / "crates" / "pbos-core" / "target" / profile / name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"pbos_core native library not found. Build with: "
        f"cargo build --manifest-path crates/pbos-core/Cargo.toml --release"
    )


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_default_lib_path()))

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_candp = ctypes.POINTER(_CandidateC)
    c_sz = ctypes.c_size_t

    lib.pbos_has_avx2.restype = ctypes.c_int

    lib.pbos_frontend_new.argtypes = [c_sz, c_sz, c_sz, c_sz, ctypes.c_uint32]
    lib.pbos_frontend_new.restype = c_vp
    lib.pbos_frontend_free.argtypes = [c_vp]
    lib.pbos_frontend_reset.argtypes = [c_vp]

    lib.pbos_frontend_push_yuv420p.argtypes = [c_vp, c_u8p, c_sz, c_u8p, c_sz, c_u8p, c_sz, c_sz, c_sz]
    lib.pbos_frontend_push_yuv420p.restype = ctypes.c_float

    lib.pbos_frontend_push_bgr24.argtypes = [c_vp, c_u8p, c_sz, c_sz, c_sz]
    lib.pbos_frontend_push_bgr24.restype = ctypes.c_float

    lib.pbos_frontend_frame_count.argtypes = [c_vp]
    lib.pbos_frontend_frame_count.restype = ctypes.c_uint64

    lib.pbos_frontend_feat_ptr.argtypes = [c_vp]
    lib.pbos_frontend_feat_ptr.restype = c_f32p

    lib.pbos_frontend_copy_nchw.argtypes = [c_vp, c_f32p]

    lib.pbos_frontend_classical_yuv.argtypes = [
        c_vp, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        c_sz, c_sz, c_sz, c_candp, c_sz,
    ]
    lib.pbos_frontend_classical_yuv.restype = c_sz

    lib.pbos_frontend_uv_hist.argtypes = [c_vp, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, c_f32p]
    lib.pbos_frontend_uv_hist.restype = ctypes.c_int

    lib.pbos_microball_load.argtypes = [ctypes.c_char_p, c_sz]
    lib.pbos_microball_load.restype = c_vp
    lib.pbos_microball_free.argtypes = [c_vp]

    lib.pbos_microball_detect_frontend.argtypes = [c_vp, c_vp, ctypes.c_float, ctypes.c_float, c_sz, c_candp]
    lib.pbos_microball_detect_frontend.restype = c_sz

    lib.pbos_microball_detect_crop.argtypes = [
        c_vp, c_vp, ctypes.c_float, ctypes.c_float, c_sz, c_sz, ctypes.c_float, ctypes.c_float, c_sz, c_candp
    ]
    lib.pbos_microball_detect_crop.restype = c_sz

    lib.pbos_microball_decode_last.argtypes = [c_vp, ctypes.c_float, ctypes.c_float, c_sz, c_candp]
    lib.pbos_microball_decode_last.restype = c_sz

    lib.pbos_microball_forward_raw.argtypes = [c_vp, c_f32p, c_sz, c_sz, c_f32p]

    _LIB = lib
    return lib


def has_avx2() -> bool:
    return bool(load_lib().pbos_has_avx2())


class NativeYuvFrontend:
    """Thin Python wrapper around Rust `YuvFrontend`."""

    def __init__(self, roi: tuple[int, int, int, int], bg_shift: int = 6):
        self._lib = load_lib()
        x0, y0, x1, y1 = roi
        # Align ROI to even origin and multiples of 16 (so half-res H/2, W/2 are multiples of 8).
        x0 = (x0 // 2) * 2
        y0 = (y0 // 2) * 2
        w = ((x1 - x0) // 16) * 16
        h = ((y1 - y0) // 16) * 16
        self.roi = (x0, y0, x0 + w, y0 + h)
        self.roi_w, self.roi_h = w, h
        self.hw, self.hh = w // 2, h // 2
        self._ptr = self._lib.pbos_frontend_new(x0, y0, w, h, bg_shift)
        self._cand_buf = (_CandidateC * 64)()

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.pbos_frontend_free(self._ptr)
            self._ptr = None

    def reset(self) -> None:
        self._lib.pbos_frontend_reset(self._ptr)

    @property
    def frame_count(self) -> int:
        return int(self._lib.pbos_frontend_frame_count(self._ptr))

    def push_bgr(self, frame: np.ndarray) -> float:
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        h, w = arr.shape[:2]
        return float(
            self._lib.pbos_frontend_push_bgr24(
                self._ptr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.strides[0], w, h
            )
        )

    def push_yuv420p(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        h, w = y.shape
        return float(
            self._lib.pbos_frontend_push_yuv420p(
                self._ptr,
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), y.strides[0],
                u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), u.strides[0],
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), v.strides[0],
                w, h,
            )
        )

    def feat_nhwc_view(self) -> np.ndarray:
        """Zero-copy numpy view of Rust's `(hh, hw, 9)` f32 feature tensor."""
        ptr = self._lib.pbos_frontend_feat_ptr(self._ptr)
        return np.ctypeslib.as_array(ptr, shape=(self.hh, self.hw, 9))

    def feat_nchw(self) -> np.ndarray:
        out = np.empty((9, self.hh, self.hw), dtype=np.float32)
        self._lib.pbos_frontend_copy_nchw(self._ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def classical_candidates(
        self, diff_thr: int = 16, y_min: int = 120, u_max: int = 108, v_min: int = 112, v_max: int = 165,
        min_area: int = 2, max_area: int = 220, max_side: int = 36,
    ) -> list[BallCandidate]:
        n = int(
            self._lib.pbos_frontend_classical_yuv(
                self._ptr, diff_thr, y_min, u_max, v_min, v_max,
                min_area, max_area, max_side, self._cand_buf, 64,
            )
        )
        return [
            BallCandidate(np.array([self._cand_buf[i].u, self._cand_buf[i].v], dtype=np.float64), float(self._cand_buf[i].score))
            for i in range(n)
        ]

    def uv_histogram(self, box: np.ndarray) -> np.ndarray | None:
        out = np.empty(64, dtype=np.float32)
        ok = self._lib.pbos_frontend_uv_hist(
            self._ptr, float(box[0]), float(box[1]), float(box[2]), float(box[3]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out if ok else None


class NativeMicroBallDetector:
    """Drop-in BallDetector backed by Rust `YuvFrontend` + AVX2 `MicroBallEngine`."""

    def __init__(
        self,
        weights_path: str | Path,
        threads: int | None = None,
        threshold: float = 0.65,
        search_threshold: float = 0.22,
        max_candidates: int = 5,
        nms_radius_px: float = 6.0,
        crop_size: int = 160,
        adaptive: bool = False,
    ):
        self._lib = load_lib()
        p = str(weights_path).encode("utf-8")
        self._eng = self._lib.pbos_microball_load(p, 0 if threads is None else int(threads))
        if not self._eng:
            raise RuntimeError(f"failed to load MicroBall weights from {weights_path}")
        self.threshold = threshold
        self.search_threshold = search_threshold
        self.max_candidates = max_candidates
        self.nms_radius_px = nms_radius_px
        self.crop_size = crop_size
        self.adaptive = adaptive
        self.roi: tuple[int, int, int, int] | None = None
        self.frontend: NativeYuvFrontend | None = None
        self._cand_buf = (_CandidateC * 32)()
        self._has_full_out = False
        self._last_thumb_diff = 0.0
        self.stats_crop_frames = 0
        self.stats_full_frames = 0
        self._crop_streak = 0

    def __del__(self):
        if getattr(self, "_eng", None):
            self._lib.pbos_microball_free(self._eng)
            self._eng = None

    def set_roi(self, roi: tuple[int, int, int, int] | None) -> None:
        if roi is None:
            self.roi = None
            self.frontend = None
            return
        x0, y0, x1, y1 = roi
        aligned = ((x0 // 2) * 2, (y0 // 2) * 2, (x0 // 2) * 2 + ((x1 - (x0 // 2) * 2) // 16) * 16,
                   (y0 // 2) * 2 + ((y1 - (y0 // 2) * 2) // 16) * 16)
        if aligned == self.roi and self.frontend is not None:
            return
        self.roi = aligned
        self.frontend = NativeYuvFrontend(aligned)
        self._has_full_out = False

    def reset(self) -> None:
        if self.frontend is not None:
            self.frontend.reset()
        self._has_full_out = False
        self._crop_streak = 0

    def _ensure_frontend(self, w: int, h: int) -> None:
        if self.frontend is None:
            self.set_roi((0, 0, w, h))

    def _to_cands(self, n: int) -> list[BallCandidate]:
        return [
            BallCandidate(
                np.array([self._cand_buf[i].u, self._cand_buf[i].v], dtype=np.float64),
                float(self._cand_buf[i].score),
            )
            for i in range(n)
        ]

    def push_bgr(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        self._ensure_frontend(w, h)
        self._last_thumb_diff = self.frontend.push_bgr(frame)
        self._has_full_out = False
        return self._last_thumb_diff

    def push_yuv420p(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        h, w = y.shape
        self._ensure_frontend(w, h)
        self._last_thumb_diff = self.frontend.push_yuv420p(y, u, v)
        self._has_full_out = False
        return self._last_thumb_diff

    def detect_full(self, thr: float | None = None) -> list[BallCandidate]:
        if self.frontend is None or self.frontend.frame_count < 3:
            return []
        t = self.threshold if thr is None else thr
        n = int(
            self._lib.pbos_microball_detect_frontend(
                self._eng, self.frontend._ptr, t, self.nms_radius_px, self.max_candidates, self._cand_buf
            )
        )
        self._has_full_out = True
        self.stats_full_frames += 1
        self._crop_streak = 0
        return self._to_cands(n)

    def detect_crop(self, uv: np.ndarray, crop_size: int | None = None, thr: float | None = None) -> list[BallCandidate]:
        if self.frontend is None or self.frontend.frame_count < 3:
            return []
        cs = self.crop_size if crop_size is None else crop_size
        ch = max(8, ((cs // 2) // 8) * 8)
        t = self.search_threshold if thr is None else thr
        n = int(
            self._lib.pbos_microball_detect_crop(
                self._eng, self.frontend._ptr, float(uv[0]), float(uv[1]), ch, ch,
                t, self.nms_radius_px, self.max_candidates, self._cand_buf,
            )
        )
        self._has_full_out = False
        self.stats_crop_frames += 1
        self._crop_streak += 1
        return self._to_cands(n)

    def decode_last(self, thr: float) -> list[BallCandidate]:
        """Zero-compute re-decode of the last forward pass at a lower threshold (~0.01 ms)."""
        n = int(
            self._lib.pbos_microball_decode_last(
                self._eng, thr, self.nms_radius_px, self.max_candidates, self._cand_buf
            )
        )
        return self._to_cands(n)

    def __call__(self, frame) -> list[BallCandidate]:
        if hasattr(frame, "y") and hasattr(frame, "u") and hasattr(frame, "v"):
            self.push_yuv420p(frame.y, frame.u, frame.v)
        else:
            self.push_bgr(frame)
        return self.detect_full(self.threshold)

    def search_near(self, uv: np.ndarray, radius: float) -> list[BallCandidate]:
        if self._has_full_out:
            cands = self.decode_last(self.search_threshold)
            return [c for c in cands if np.linalg.norm(c.uv - uv) <= radius]
        cs = max(self.crop_size, int(radius * 2.5))
        cs = min(cs, 256)
        return self.detect_crop(uv, crop_size=cs, thr=self.search_threshold)

    def forward_raw(self, nhwc: np.ndarray) -> np.ndarray:
        """Debug/test helper: run raw NHWC f32 (H, W, 9) -> (H, W, 3) logits."""
        arr = np.ascontiguousarray(nhwc, dtype=np.float32)
        h, w, _ = arr.shape
        out = np.empty((h, w, 3), dtype=np.float32)
        self._lib.pbos_microball_forward_raw(
            self._eng,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h, w,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out
