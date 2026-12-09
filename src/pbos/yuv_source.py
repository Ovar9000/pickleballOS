"""Zero-copy raw YUV420p video reader via ffmpeg pipe (skips full-frame software BGR conversion).

On CPU-only systems, decoding H.264/HEVC directly to YUV420p gives `YuvFrontend` the native
luma (Y) and half-res chroma (U, V) planes immediately. BGR conversion is deferred and performed
only when a frame actually needs it (e.g. player detector frames or video rendering).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class YuvFrame:
    """Raw YUV420p planar frame (`y`: HxW, `u`/`v`: (H/2)x(W/2)) with lazy BGR conversion."""

    raw: np.ndarray  # flat uint8 buffer of size h*w*3//2
    w: int
    h: int
    _bgr: np.ndarray | None = None

    @property
    def y(self) -> np.ndarray:
        return self.raw[: self.h * self.w].reshape(self.h, self.w)

    @property
    def u(self) -> np.ndarray:
        n = self.h * self.w
        q = (self.h // 2) * (self.w // 2)
        return self.raw[n : n + q].reshape(self.h // 2, self.w // 2)

    @property
    def v(self) -> np.ndarray:
        n = self.h * self.w
        q = (self.h // 2) * (self.w // 2)
        return self.raw[n + q : n + 2 * q].reshape(self.h // 2, self.w // 2)

    def to_bgr(self) -> np.ndarray:
        if self._bgr is None:
            i420 = self.raw.reshape((self.h * 3) // 2, self.w)
            self._bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
        return self._bgr

    def crop_bgr(self, roi: tuple[int, int, int, int]) -> np.ndarray:
        """Convert ONLY an even-aligned ROI `(x0, y0, x1, y1)` to BGR24 (avoids full-frame CSC)."""
        if self._bgr is not None:
            x0, y0, x1, y1 = roi
            return self._bgr[y0:y1, x0:x1]
        x0, y0, x1, y1 = roi
        x0 = (max(0, x0) // 2) * 2
        y0 = (max(0, y0) // 2) * 2
        x1 = (min(self.w, x1) // 2) * 2
        y1 = (min(self.h, y1) // 2) * 2
        rw, rh = x1 - x0, y1 - y0
        yc = np.ascontiguousarray(self.y[y0:y1, x0:x1])
        uc = np.ascontiguousarray(self.u[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2])
        vc = np.ascontiguousarray(self.v[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2])
        i420 = np.empty((rh * 3 // 2, rw), dtype=np.uint8)
        i420[:rh, :] = yc
        half_flat = i420[rh:, :].reshape(-1)
        q = (rh // 2) * (rw // 2)
        half_flat[:q] = uc.reshape(-1)
        half_flat[q : 2 * q] = vc.reshape(-1)
        return cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)


class YuvVideoReader:
    """Sequential YUV420p frame reader backed by an `ffmpeg` subprocess pipe."""

    def __init__(self, path: str, start: float = 0.0, duration: float | None = None):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(path)
        self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        self.frame_bytes = (self.w * self.h * 3) // 2
        cmd = [ffmpeg, "-v", "error"]
        if start > 0.0:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", path]
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.frame_bytes * 4
        )

    def read(self) -> YuvFrame | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        buf = self._proc.stdout.read(self.frame_bytes)
        if len(buf) < self.frame_bytes:
            return None
        return YuvFrame(np.frombuffer(buf, dtype=np.uint8), self.w, self.h)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> YuvVideoReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()
