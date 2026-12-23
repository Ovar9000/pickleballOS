"""Ball detection, tracking and 3D flight estimation from one camera.

Detection is classical and causal: a pixel is a ball candidate if it differs from *both* of the
two previous frames (so the ball's ghost at its old position is rejected) and is optic-yellow, in
a blob of ball-like size. On a fixed camera this needs no training data and runs in a few ms.

The court homography cannot place a ball that is in the air: it only maps ground points. Instead,
each flight between two velocity changes (paddle contact or bounce) is fitted with a ballistic
arc under known gravity, using the full 3D camera. Gravity is what makes this solvable from one
view: how fast the ball "falls" in the image depends on how far away it is. The fit is linear least
squares in the six unknowns (start position, start velocity). Air drag is ignored, so speeds and
heights are estimates; bounces are placed with the homography from the image point at touchdown,
which is exact because the ball is on the ground there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import court
from .calibration import Calibration
from .camera3d import Camera3D

G_FT = 32.174  # ft/s^2
FT_PER_S_TO_KMH = court.FT_TO_M * 3.6


@dataclass
class BallCandidate:
    uv: np.ndarray
    area: float


class BallDetector:
    def __init__(self, hsv_lo=(22, 65, 135), hsv_hi=(45, 255, 255), diff_thr: int = 18,
                 min_area: int = 2, max_area: int = 220, max_side: int = 36, bg_alpha: float = 0.02,
                 lime_lo=(42, 48, 185), lime_hi=(58, 255, 255)):
        self.hsv_lo, self.hsv_hi = hsv_lo, hsv_hi
        self.lime_lo, self.lime_hi = lime_lo, lime_hi
        self.diff_thr = diff_thr
        self.min_area, self.max_area, self.max_side = min_area, max_area, max_side
        self.bg_alpha = bg_alpha
        self.roi: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1; None = whole frame
        self._grays: list[np.ndarray] = []  # last three blurred grey ROI crops, oldest first
        self._bg: np.ndarray | None = None  # slow EMA background to catch slow/apex balls and reject static logos
        self._frame: np.ndarray | None = None  # current colour ROI crop

    def reset(self) -> None:
        self._grays.clear()
        self._bg = None

    def set_roi(self, roi: tuple[int, int, int, int] | None) -> None:
        if roi == self.roi:
            return
        self.roi = roi
        self.reset()

    def _blobs(self, grays, colour, diff_thr, hsv_lo, hsv_hi, min_area, max_area, offset,
               bg: np.ndarray | None = None, lime: tuple | None = None) -> list[BallCandidate]:
        cur, p1, p2 = grays[-1], grays[-2], grays[-3]
        _, m1 = cv2.threshold(cv2.absdiff(cur, p1), diff_thr, 255, cv2.THRESH_BINARY)
        _, m2 = cv2.threshold(cv2.absdiff(cur, p2), diff_thr, 255, cv2.THRESH_BINARY)
        moving = cv2.bitwise_and(m1, m2)
        if bg is not None:
            # Slow/apex balls overlap between adjacent frames; background diff catches them while
            # staying zero on static yellow logos/overlays baked into the background.
            _, m_bg = cv2.threshold(cv2.absdiff(cur, bg.astype(np.uint8)), max(diff_thr + 4, 22), 255, cv2.THRESH_BINARY)
            moving = cv2.bitwise_or(moving, m_bg)
        hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, hsv_lo, hsv_hi)
        if lime is not None:
            # Bright neon-lime pickleballs (e.g. Dura Fast 40 under stadium lights) without triggering on dark green.
            yellow = cv2.bitwise_or(yellow, cv2.inRange(hsv, lime[0], lime[1]))
        mask = cv2.bitwise_and(moving, cv2.dilate(yellow, np.ones((3, 3), np.uint8)))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            area, w, h = stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if min_area <= area <= max_area and max(w, h) <= self.max_side:
                out.append(BallCandidate(cents[i].astype(np.float64) + offset, float(area)))
        return out

    def __call__(self, frame: np.ndarray) -> list[BallCandidate]:
        x0, y0 = 0, 0
        if self.roi is not None:
            x0, y0, x1, y1 = self.roi
            frame = frame[y0:y1, x0:x1]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if self._grays and self._grays[-1].shape != gray.shape:
            self._grays.clear()
            self._bg = None
        if self._bg is None:
            self._bg = gray.astype(np.float32)
        self._grays = (self._grays + [gray])[-3:]
        self._frame = frame
        cands = []
        if len(self._grays) >= 3:
            # Global search stays strict 3-frame diff to avoid static/slow player-gear false positives.
            cands = self._blobs(self._grays, frame, self.diff_thr, self.hsv_lo, self.hsv_hi,
                                self.min_area, self.max_area, np.array([x0, y0], dtype=np.float64),
                                bg=None, lime=(self.lime_lo, self.lime_hi))
        cv2.accumulateWeighted(gray.astype(np.float32), self._bg, self.bg_alpha)
        return cands

    def search_near(self, uv: np.ndarray, radius: float) -> list[BallCandidate]:
        """Relaxed second look in a window where the tracker expects the ball (call after __call__).

        Motion blur washes out the ball's colour and contrast, so the global thresholds miss it.
        Near a confident prediction a fainter, less saturated blob is still most likely the ball.
        """
        if len(self._grays) < 3 or self._frame is None:
            return []
        x0, y0 = (self.roi[0], self.roi[1]) if self.roi is not None else (0, 0)
        h, w = self._grays[-1].shape
        cx, cy = uv[0] - x0, uv[1] - y0
        r = int(radius)
        a0, b0 = max(int(cx) - r, 0), max(int(cy) - r, 0)
        a1, b1 = min(int(cx) + r, w), min(int(cy) + r, h)
        if a1 - a0 < 4 or b1 - b0 < 4:
            return []
        crops = [g[b0:b1, a0:a1] for g in self._grays]
        return self._blobs(crops, self._frame[b0:b1, a0:a1], max(self.diff_thr // 2, 6), (18, 28, 110),
                           (65, 255, 255), 1, self.max_area, np.array([x0 + a0, y0 + b0], dtype=np.float64),
                           bg=None)


class LearnedBallDetector:
    """Heatmap ball detector (ballnet.py, exported to ONNX), a drop-in for BallDetector.

    Keeps the last three frames of the ROI, runs the network on (t-2, t-1, t) and returns heatmap
    peaks as candidates. `search_near` re-reads the last heatmap with a lower threshold where the
    tracker expects the ball, mirroring the classical detector's relaxed second look.
    """

    def __init__(self, model_path: str, device: str = "cpu", threshold: float = 0.7,
                 search_threshold: float = 0.2, max_candidates: int = 5):
        from .players import ort_session

        self.session = ort_session(str(model_path), device)
        self.threshold, self.search_threshold, self.max_candidates = threshold, search_threshold, max_candidates
        self.roi: tuple[int, int, int, int] | None = None
        self._frames: list[np.ndarray] = []
        self._heat: np.ndarray | None = None

    def reset(self) -> None:
        self._frames.clear()
        self._heat = None

    def set_roi(self, roi: tuple[int, int, int, int] | None) -> None:
        if roi is not None:  # the network needs sizes divisible by 8
            x0, y0, x1, y1 = roi
            roi = (x0, y0, x0 + (x1 - x0) // 8 * 8, y0 + (y1 - y0) // 8 * 8)
        if roi == self.roi:
            return
        self.roi = roi
        self.reset()

    def _offset(self) -> np.ndarray:
        return np.array(self.roi[:2] if self.roi is not None else (0, 0), dtype=np.float64)

    def _run_triplet(self, frames: list[np.ndarray]) -> np.ndarray:
        stacked = np.concatenate(frames, axis=2)[None]  # (1, H, W, 9) uint8
        name = self.session.get_inputs()[0].name
        if name == "frames":  # older export: float NCHW input
            stacked = np.ascontiguousarray(stacked.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        return self.session.run(None, {name: stacked})[0][0, 0]

    def _push_frame(self, frame: np.ndarray) -> bool:
        if self.roi is None:
            h, w = frame.shape[:2]
            self.set_roi((0, 0, w, h))
        x0, y0, x1, y1 = self.roi
        crop = frame[y0:y1, x0:x1]
        if self._frames and self._frames[-1].shape != crop.shape:
            self._frames.clear()
        self._frames = (self._frames + [crop])[-3:]
        return len(self._frames) >= 3

    def _peaks(self, heat: np.ndarray, thr: float, window=None, extra_off=(0.0, 0.0)) -> list[BallCandidate]:
        x0 = y0 = 0
        if window is not None:
            x0, y0, x1, y1 = window
            heat = heat[y0:y1, x0:x1]
        if heat.size == 0:
            return []
        local_max = heat >= cv2.dilate(heat, np.ones((5, 5), np.uint8))
        ys, xs = np.nonzero(local_max & (heat >= thr))
        kept: list[int] = []
        for k in np.argsort(-heat[ys, xs]):  # greedy: drop peaks next to a stronger one (plateaus)
            if all((xs[k] - xs[j]) ** 2 + (ys[k] - ys[j]) ** 2 > 36 for j in kept):
                kept.append(k)
            if len(kept) == self.max_candidates:
                break
        off = self._offset() + (x0 + extra_off[0], y0 + extra_off[1])
        out = []
        for k in kept:
            # Sub-pixel position: heat-weighted centroid of the 5x5 neighbourhood.
            a0, b0 = max(xs[k] - 2, 0), max(ys[k] - 2, 0)
            win = heat[b0:ys[k] + 3, a0:xs[k] + 3]
            gy, gx = np.mgrid[0:win.shape[0], 0:win.shape[1]]
            uv = np.array([(gx * win).sum(), (gy * win).sum()]) / max(float(win.sum()), 1e-9) + (a0, b0)
            # `area` carries the confidence, so acquisition prefers the strongest peak.
            out.append(BallCandidate(uv + off, float(heat[ys[k], xs[k]]) * 100))
        return out

    def __call__(self, frame: np.ndarray) -> list[BallCandidate]:
        if not self._push_frame(frame):
            return []
        self._heat = self._run_triplet(self._frames)
        return self._peaks(self._heat, self.threshold)

    def detect_crop(self, frame: np.ndarray, center_uv: np.ndarray, crop_size: int = 256,
                    thr: float | None = None, push: bool = True) -> list[BallCandidate]:
        """Fast cropped inference (~15x fewer pixels than full ROI) around a tracker prediction."""
        if push and not self._push_frame(frame):
            return []
        if len(self._frames) < 3:
            return []
        h, w = self._frames[-1].shape[:2]
        cs = min(crop_size, (h // 8) * 8, (w // 8) * 8)
        if cs < 32:
            return []
        cx, cy = center_uv - self._offset()
        a0 = int(np.clip(round(cx - cs / 2), 0, w - cs))
        b0 = int(np.clip(round(cy - cs / 2), 0, h - cs))
        crops = [f[b0:b0 + cs, a0:a0 + cs] for f in self._frames]
        heat = self._run_triplet(crops)
        self._heat = None
        return self._peaks(heat, self.search_threshold if thr is None else thr, extra_off=(a0, b0))

    def search_near(self, uv: np.ndarray, radius: float) -> list[BallCandidate]:
        if self._heat is None:
            return []
        cx, cy = uv - self._offset()
        r = int(radius)
        h, w = self._heat.shape
        window = (max(int(cx) - r, 0), max(int(cy) - r, 0), min(int(cx) + r, w), min(int(cy) + r, h))
        return self._peaks(self._heat, self.search_threshold, window)


class HybridBallDetector:
    """Classical global recall (~4 ms) + cropped BallNet sub-pixel precision (~2 ms) around tracker hint."""

    def __init__(self, classical: BallDetector, learned: LearnedBallDetector, crop_size: int = 256):
        self.classical = classical
        self.learned = learned
        self.crop_size = crop_size
        self.roi: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        self.classical.reset()
        self.learned.reset()

    def set_roi(self, roi: tuple[int, int, int, int] | None) -> None:
        self.roi = roi
        self.classical.set_roi(roi)
        self.learned.set_roi(roi)

    def __call__(self, frame: np.ndarray) -> list[BallCandidate]:
        self.learned._push_frame(frame)
        return self.classical(frame)

    def search_near(self, uv: np.ndarray, radius: float, missed: bool = True) -> list[BallCandidate]:
        # Run BallNet on a 256x256 crop around the prediction for ~0.34 px precision; use the strict
        # threshold when refining an existing classical hit and search_threshold only when classical missed.
        thr = self.learned.search_threshold if missed else self.learned.threshold
        learned_cands = self.learned.detect_crop(None, uv, self.crop_size, thr=thr, push=False)
        classical_cands = self.classical.search_near(uv, radius) if missed else []
        out = list(learned_cands)
        for c in classical_cands:
            if not any(np.linalg.norm(c.uv - lc.uv) <= 6.0 for lc in learned_cands):
                out.append(c)
        return out


def _drag_terms(tau: np.ndarray | float, drag: float):
    """(phi, z_grav) for dv/dt = -drag*v + (0, 0, -G_FT). Reduces smoothly to (tau, -0.5*g*tau^2)."""
    if drag < 1e-4:
        return tau, -0.5 * G_FT * tau * tau
    phi = (1.0 - np.exp(-drag * tau)) / drag
    return phi, -(G_FT / drag) * (tau - phi)


@dataclass
class Flight:
    t0: float
    p0: np.ndarray  # ft, (x, y, height) at t0
    v0: np.ndarray  # ft/s at t0
    rms_px: float
    drag: float = 0.0  # linearized air drag rate k (1/s); 0 = drag-free parabola

    def position(self, t: float) -> np.ndarray:
        tau = t - self.t0
        phi, zg = _drag_terms(tau, self.drag)
        return self.p0 + self.v0 * phi + np.array([0.0, 0.0, zg])

    def velocity(self, t: float) -> np.ndarray:
        tau = t - self.t0
        if self.drag < 1e-4:
            return self.v0 + np.array([0.0, 0.0, -G_FT * tau])
        e = float(np.exp(-self.drag * tau))
        return self.v0 * e + np.array([0.0, 0.0, -(G_FT / self.drag) * (1.0 - e)])

    def ground_hit_time(self, t_near: float, dt_lo: float = -0.06, dt_hi: float = 0.10) -> float | None:
        """Sub-frame touchdown time where z(t) == 0 while falling, near t_near."""
        t = t_near
        for _ in range(5):
            z = float(self.position(t)[2])
            vz = float(self.velocity(t)[2])
            if abs(vz) < 1e-3:
                return None
            step = z / vz
            t -= step
            if abs(step) < 1e-5:
                break
        if t_near + dt_lo <= t <= t_near + dt_hi and float(self.velocity(t)[2]) < -0.5:
            return float(t)
        return None

    @property
    def horizontal_kmh(self) -> float:
        return float(np.linalg.norm(self.v0[:2]) * FT_PER_S_TO_KMH)

    def avg_horizontal_kmh(self, t_end: float) -> float:
        dt = max(t_end - self.t0, 1e-3)
        dp = self.position(t_end)[:2] - self.p0[:2]
        return float(np.linalg.norm(dp) / dt * FT_PER_S_TO_KMH)

    def plausible(self, t_end: float | None = None) -> bool:
        """Small residual, sane speed, and the arc stays around THIS court (rejecting adjacent courts)
        and above the floor for the whole time it was observed."""
        if not (self.rms_px < 4.5 and self.horizontal_kmh < 150.0):
            return False
        t1 = t_end if t_end is not None else self.t0
        t_mid = 0.5 * (self.t0 + t1)
        near_play = False
        for t in (self.t0, t_mid, t1):
            x, y, z = self.position(t)
            if not (-7.0 <= x <= court.WIDTH_FT + 7.0 and -12.0 <= y <= court.LENGTH_FT + 12.0 and -0.8 <= z <= 25.0):
                return False
            if -4.0 <= x <= court.WIDTH_FT + 4.0 and -8.0 <= y <= court.LENGTH_FT + 8.0:
                near_play = True
        return near_play


def fit_ballistic(ts, uvs, P: np.ndarray, iterations: int = 3, drag_coeff: float = 0.0,
                  anchors: list[tuple[float, np.ndarray, np.ndarray]] | tuple = (),
                  sigma_px: float = 1.5) -> Flight:
    """Least-squares 3D flight through 2D detections with optional linearized drag and soft 3D anchors.

    Each anchor is (t_anchor, xyz_target, sigma_xyz) in court feet; use np.inf for unconstrained axes.
    """
    ts = np.asarray(ts, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float64)
    t0 = ts[0]
    tau = ts - t0
    w = np.ones(len(ts))
    x = np.zeros(6)
    drag = 0.0
    for it in range(iterations):
        phi, zg = _drag_terms(tau, drag)
        rows, rhs = [], []
        for i, (u, v) in enumerate(uvs):
            c = np.array([0.0, 0.0, zg[i]])
            for row in (P[0] - u * P[2], P[1] - v * P[2]):
                a, b = row[:3], row[3]
                rows.append(w[i] * np.concatenate([a, a * phi[i]]))
                rhs.append(-w[i] * (a @ c + b))
        # Soft Gaussian priors (bounce z=0, hitter court position, flight continuity) in pixel-equivalent units.
        # On iteration 0 w=1 so image rows are scaled by depth (~40 ft); match that scale for anchors.
        anc_scale = sigma_px if it > 0 else 40.0 * sigma_px
        for t_a, xyz_a, sig_a in anchors:
            pa, zga = _drag_terms(float(t_a - t0), drag)
            c_a = (0.0, 0.0, float(zga))
            for j in range(3):
                s = float(sig_a[j])
                if np.isfinite(s) and s > 0:
                    wt = anc_scale / s
                    r = np.zeros(6)
                    r[j] = wt
                    r[3 + j] = wt * float(pa)
                    rows.append(r)
                    rhs.append(wt * (float(xyz_a[j]) - c_a[j]))
        x, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        if drag_coeff > 0.0:
            drag = float(np.clip(drag_coeff * np.linalg.norm(x[3:]), 0.0, 1.8))
        phi, zg = _drag_terms(tau, drag)
        X = x[:3] + np.outer(phi, x[3:]) + np.stack([np.zeros_like(tau), np.zeros_like(tau), zg], 1)
        depth = np.hstack([X, np.ones((len(X), 1))]) @ P[2]
        w = 1.0 / np.maximum(np.abs(depth), 1e-6)
    flight = Flight(t0, x[:3], x[3:], 0.0, drag=drag)
    proj = np.array([flight.position(t) for t in ts])
    h = np.hstack([proj, np.ones((len(proj), 1))]) @ P.T
    flight.rms_px = float(np.sqrt(np.mean(np.sum((h[:, :2] / h[:, 2:3] - uvs) ** 2, axis=1))))
    return flight


def intersect_vertical_plane(uv: np.ndarray, camera: Camera3D, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray | None:
    """Intersect camera ray through pixel uv with the vertical flight plane connecting court points p_a -> p_b.

    Used as a geometric fallback for ultra-short volleys (2-4 frames) where gravity curvature is too small.
    """
    ab = np.asarray(p_b[:2], dtype=np.float64) - np.asarray(p_a[:2], dtype=np.float64)
    L = float(np.linalg.norm(ab))
    if L < 1.5:
        return None
    normal = np.array([-ab[1] / L, ab[0] / L, 0.0])
    C = camera.center
    u_lin, v_lin = camera.undistort([uv])[0]
    # Ray direction in world coordinates: d = R^-1 K^-1 [u, v, 1]^T
    ray_cam = np.linalg.solve(camera.K, np.array([float(u_lin), float(v_lin), 1.0]))
    d = np.linalg.solve(camera.R, ray_cam)
    denom = float(normal @ d)
    if abs(denom) < 1e-5:
        return None
    s = float(normal @ (np.array([p_a[0], p_a[1], 0.0]) - C)) / denom
    if s <= 0:
        return None
    X = C + s * d
    frac = float(np.dot(X[:2] - p_a[:2], ab) / (L * L))
    if not (-0.25 <= frac <= 1.25 and -0.5 <= X[2] <= 25.0):
        return None
    return X


@dataclass
class BallEvent:
    kind: str  # "bounce" | "hit"
    t: float
    uv: np.ndarray
    court_xy: np.ndarray | None  # bounce: exact ground point; hit: estimate from the 3D arc, if fitted
    speed_kmh: float | None  # horizontal speed of the flight that ended here, if it was fitted
    solved: bool = False  # kind comes from the whole rally's 3D path (ballchain.py), not from one local bend


@dataclass
class BallState:
    uv: np.ndarray | None = None  # detected this frame
    predicted_uv: np.ndarray | None = None  # where the fitted arc puts it when not detected (coasting)
    trail: list = field(default_factory=list)
    xyz: np.ndarray | None = None  # 3D estimate (ft) from the current flight fit
    flight_kmh: float | None = None  # current flight, horizontal
    last_kmh: float | None = None  # last completed fitted flight, horizontal
    events: list[BallEvent] = field(default_factory=list)  # emitted this frame
    seg_id: int = 0  # flight segment id, for look-ahead retrofitting on the minimap


@dataclass(eq=False)  # compared by identity
class _Hypothesis:
    """A side track kept next to the main one, so the tracker can switch to the real ball."""
    pts: list = field(default_factory=list)
    flight: Flight | None = None
    junk: bool = False  # a retired main track: keeps absorbing its blob so it is not picked up again


class BallTracker:
    """Links candidates into a track and splits it into flights at velocity changes.

    Temporal context comes from three places: the fitted arc predicts where the ball will be (and
    lets the track coast through short occlusions); after a hit, when the ball leaves the arc, it
    is searched for around its last position in a radius that grows with elapsed time; and
    `search_hint` tells the detector where a relaxed second look is worthwhile.

    Candidates the main track doesn't take feed side hypotheses. A blob that keeps moving without
    ever fitting a ballistic arc (a shoe, a shirt, a ball on the next court) is not the ball in
    play, so a main track like that is retired, and the tracker switches to a hypothesis that does
    fit an arc whenever the main track has none or has lost the ball. Coasting on an arc is limited
    to about as long as the arc was observed, since a short fit extrapolates badly.
    """

    def __init__(self, calib: Calibration, camera: Camera3D | None, min_fit: int = 5, break_px: float = 7.0,
                 gate_px: float = 45.0, max_gap_s: float = 0.3, max_coast_s: float = 0.5, min_coast_s: float = 0.15,
                 reach_base_px: float = 20.0, reach_px_per_s: float = 1500.0, reach_max_px: float = 160.0,
                 speed_min_points: int = 8, speed_min_kmh: float = 10.0, speed_max_kmh: float = 110.0,
                 stale_points: int = 8, max_hypotheses: int = 8, hyp_window: int = 12,
                 acquire_mask: np.ndarray | None = None, drag_coeff: float = 0.0):
        self.calib = calib
        self.speed_min_points = speed_min_points
        self.speed_min_kmh = speed_min_kmh
        self.speed_max_kmh = speed_max_kmh
        self.camera = camera
        self.min_fit = min_fit
        self.break_px = break_px
        self.gate_px = gate_px
        self.max_gap_s = max_gap_s
        self.max_coast_s = max_coast_s
        self.min_coast_s = min_coast_s
        self.reach_base_px = reach_base_px
        self.reach_px_per_s = reach_px_per_s
        self.reach_max_px = reach_max_px
        self.stale_points = stale_points
        self.max_hypotheses = max_hypotheses
        self.hyp_window = hyp_window
        self.drag_coeff = drag_coeff
        self.acquire_mask = acquire_mask if acquire_mask is not None else acquisition_mask(calib)
        self._ref_ft_per_px = self._compute_ref_scale(calib)
        self._seg: list[tuple[float, np.ndarray]] = []
        self._pending: list[tuple[float, np.ndarray]] = []
        self._flight: Flight | None = None
        self._start_anchor: tuple[float, np.ndarray, np.ndarray] | None = None
        self._trail: list[np.ndarray] = []
        self._hyps: list[_Hypothesis] = []
        self._seg_id = 0
        self.flights: dict[int, Flight] = {}  # recent seg_id -> most mature fitted Flight
        self.seg_last_det_t: dict[int, float] = {}  # recent seg_id -> last real detection timestamp
        self.last_kmh: float | None = None
        self._low_bounce_streak: int = 0

    @staticmethod
    def _compute_ref_scale(calib: Calibration) -> float:
        center_uv, ok = calib.court_to_image([[court.CENTER_X, court.NET_Y]])
        if ok[0] and np.all(np.isfinite(center_uv[0])):
            return max(calib.ft_per_px(center_uv[0]), 1e-3)
        return 0.1

    def _px_scale(self, uv: np.ndarray) -> float:
        """Perspective multiplier relative to mid-court: stays >=0.8 so centroid noise doesn't false-split."""
        ft_px = self.calib.ft_per_px(uv)
        if not np.isfinite(ft_px) or ft_px <= 1e-4:
            return 1.0
        return float(np.clip(self._ref_ft_per_px / ft_px, 0.80, 1.35))

    def _new_seg_id(self) -> int:
        self._seg_id += 1
        if len(self.flights) > 64:
            for k in sorted(self.flights)[:len(self.flights) - 48]:
                self.flights.pop(k, None)
        if len(self.seg_last_det_t) > 128:
            for k in sorted(self.seg_last_det_t)[:len(self.seg_last_det_t) - 96]:
                self.seg_last_det_t.pop(k, None)
        return self._seg_id

    def set_geometry(self, calib: Calibration, camera: Camera3D | None) -> None:
        """New calibration after the camera moved. The current arc is refitted on the next point."""
        self.calib, self.camera = calib, camera
        self.acquire_mask = acquisition_mask(calib)
        self._ref_ft_per_px = self._compute_ref_scale(calib)
        self._flight = None
        for h in self._hyps:
            h.flight = None

    def _project(self, flight: Flight, t: float) -> np.ndarray:
        return self.camera.project(flight.position(t))[0]

    def _predict(self, t: float) -> np.ndarray | None:
        if self._flight is not None and self.camera is not None:
            return self._project(self._flight, t)
        if len(self._seg) >= 2:
            (t1, p1), (t2, p2) = self._seg[-2], self._seg[-1]
            return p2 + (p2 - p1) * (t - t2) / max(t2 - t1, 1e-6)
        if self._seg:
            return self._seg[-1][1]
        return None

    def _fit(self, pts, anchors=(), min_pts: int | None = None) -> Flight | None:
        # Always require min_fit points to confirm an arc online (prevents 3 noisy points from validating
        # a non-ball blob); closing segments with BOTH start & end anchors may pass min_pts=3.
        req = self.min_fit if min_pts is None else min_pts
        if self.camera is None or len(pts) < req:
            return None
        uvs = self.camera.undistort([p[1] for p in pts])
        f = fit_ballistic([p[0] for p in pts], uvs, self.camera.P,
                          drag_coeff=self.drag_coeff, anchors=anchors)
        if f.plausible(pts[-1][0]):
            return f
        # If an outdated anchor spoiled a fit, retry unanchored — but on short 5-6 pt segments
        # reject an unanchored fallback that teleports far from the start anchor (prevents
        # hallucinating a kinked 4+1 hit segment as a fake parabola 30 ft near the camera).
        if anchors and len(pts) >= self.min_fit:
            f = fit_ballistic([p[0] for p in pts], uvs, self.camera.P, drag_coeff=self.drag_coeff)
            if f.plausible(pts[-1][0]):
                if len(pts) >= max(self.min_fit + 2, 7):
                    return f
                t_a, xyz_a, sig_a = anchors[0]
                finite = np.isfinite(sig_a)
                if not np.any(finite) or float(np.linalg.norm((f.position(t_a) - xyz_a)[finite])) <= 12.0:
                    return f
        return None

    def _close_segment(self, t_end: float, uv_end: np.ndarray, events: list[BallEvent],
                       player_xy: np.ndarray | None = None,
                       next_pt: tuple[float, np.ndarray] | None = None,
                       end_xyz: np.ndarray | None = None) -> None:
        pts = [p for p in self._seg if p[0] <= t_end]
        anc = (self._start_anchor,) if self._start_anchor is not None else ()
        flight = self._fit(pts, anchors=anc) if len(pts) >= self.min_fit else None

        # Short flights (3-4 frames, e.g. fast kitchen volleys/dinks): solvable when BOTH start
        # and end 3D anchors exist (previous bounce/hitter + receiver court location or next arc).
        if flight is None and 3 <= len(pts) < self.min_fit and self._start_anchor is not None:
            short_end = None
            if end_xyz is not None:
                short_end = (t_end, np.asarray(end_xyz, dtype=np.float64), np.array([1.2, 1.2, 1.2]))
            elif player_xy is not None:
                short_end = (t_end, np.array([player_xy[0], player_xy[1], 3.0]), np.array([2.2, 2.2, 2.2]))
            if short_end is not None:
                short_f = self._fit(pts, anchors=(self._start_anchor, short_end), min_pts=3)
                if short_f is not None and short_f.rms_px < 2.8 and short_f.horizontal_kmh <= 110.0:
                    p_end_s = short_f.position(t_end)
                    if -0.3 <= float(p_end_s[2]) <= 12.0:
                        flight = short_f

        if flight is None:
            # Even without an incoming arc, anchor the next flight to the hitter if known.
            self._start_anchor = (
                (t_end, np.array([player_xy[0], player_xy[1], 3.0]), np.array([2.5, 2.5, 2.5]))
                if player_xy is not None else None
            )
            return  # no verified arc: not evidence of a hit or bounce (rolling, carried, noise)

        # Ending low and falling = bounce (ground point -> exact court position); otherwise a hit.
        # If a player's paddle (player_xy) is right at the break and the ball isn't on the floor,
        # prefer hit over bounce so low volleys aren't pulled onto the z=0 plane.
        z_end = float(flight.position(t_end)[2])
        vz_end = float(flight.velocity(t_end)[2])
        is_bounce = z_end < (0.6 if player_xy is not None else 1.5) and vz_end < 0

        # Two-endpoint refinement: pin the closing end to touchdown z=0 (bounce, z-only so
        # rays set x,y with zero parallax bias) or receiver court xy (hit) to curb depth drift.
        if len(pts) >= self.min_fit:
            end_anc = None
            if is_bounce:
                t_b0 = flight.ground_hit_time(t_end, dt_lo=-0.04, dt_hi=0.06)
                if t_b0 is not None:
                    end_anc = (t_b0, np.array([0.0, 0.0, 0.0]), np.array([np.inf, np.inf, 0.15]))
            elif player_xy is not None:
                z_est = float(np.clip(z_end, 0.8, 6.0))
                end_anc = (t_end, np.array([player_xy[0], player_xy[1], z_est]), np.array([2.2, 2.2, 2.2]))
            if end_anc is not None:
                refined = self._fit(pts, anchors=anc + (end_anc,))
                if refined is not None and refined.rms_px <= max(flight.rms_px + 0.6, 2.8):
                    flight = refined
                    z_end = float(flight.position(t_end)[2])
                    vz_end = float(flight.velocity(t_end)[2])
                    is_bounce = z_end < (0.6 if player_xy is not None else 1.5) and vz_end < 0

        self.flights[self._seg_id] = flight
        kmh = flight.avg_horizontal_kmh(t_end) if self.drag_coeff > 0 else flight.horizontal_kmh
        if len(pts) >= self.speed_min_points and self.speed_min_kmh <= kmh <= self.speed_max_kmh:
            self.last_kmh = kmh  # only live, well-observed flights drive the speed card (not dead rolls)
        t_ev, uv_ev = t_end, uv_end
        if is_bounce:
            # Solve exact sub-frame touchdown z(t)=0 rather than using the last in-air frame.
            t_b = flight.ground_hit_time(t_end)
            if t_b is not None:
                t_ev = t_b
                xy = flight.position(t_b)[:2]
                uv_ev = self.camera.project([[xy[0], xy[1], 0.0]])[0]
            else:
                xy = self.calib.image_to_court([uv_end])[0]
            self._start_anchor = (t_ev, np.array([xy[0], xy[1], 0.0]), np.array([0.4, 0.4, 0.15]))
            # Suppress repeated low-energy dead-ball bounce chains after a point ends.
            max_z = max(float(flight.position(p[0])[2]) for p in pts)
            if kmh < 12.0 and max_z < 1.8:
                self._low_bounce_streak += 1
                if self._low_bounce_streak >= 2:
                    return
            else:
                self._low_bounce_streak = 0
        else:
            self._low_bounce_streak = 0
            p_end = flight.position(t_end)
            xy = p_end[:2]
            if player_xy is not None:
                # Blend continuity endpoint with hitter court location as a soft start anchor.
                self._start_anchor = (t_end, np.array([player_xy[0], player_xy[1], float(np.clip(p_end[2], 0.5, 6.5))]),
                                      np.array([2.5, 2.5, 2.0]))
            else:
                self._start_anchor = (t_end, p_end.copy(), np.array([1.2, 1.2, 1.2]))
        events.append(BallEvent("bounce" if is_bounce else "hit", t_ev, uv_ev, xy, kmh))

    def _reach(self, dt: float) -> float:
        return min(self.reach_base_px + self.reach_px_per_s * max(dt, 0.0), self.reach_max_px)

    def search_hint(self, t: float) -> tuple[np.ndarray, float] | None:
        """(where, radius) the ball should be this frame, for a relaxed second detection pass."""
        if not self._seg:
            return None
        if self._flight is not None:
            pred = self._predict(t)
            return pred, 3 * self.break_px * self._px_scale(pred)
        return self._seg[-1][1], self._reach(t - self._seg[-1][0])

    def _reset(self) -> None:
        self._seg, self._pending, self._flight, self._trail = [], [], None, []
        self._start_anchor = None

    def _lost(self, t: float) -> bool:
        """Main track gone: not seen for too long, or coasting on an arc for longer than the arc was
        observed, or out of the picture."""
        if not self._seg:
            return False
        gap = t - self._seg[-1][0]
        if self._flight is None:
            return gap > self.max_gap_s
        span = self._seg[-1][0] - self._seg[0][0]
        if gap > min(self.max_coast_s, max(self.min_coast_s, span)):
            return True
        if gap > 0 and self.camera is not None:
            u, v = self._project(self._flight, t)
            w, h = self.calib.image_size
            return not (-50 <= u <= w + 50 and -50 <= v <= h + 50)
        return False

    def update(self, t: float, candidates: list[BallCandidate], audio_pop: bool = False,
               player_xy: np.ndarray | None = None, avoid_boxes=()) -> BallState:
        events: list[BallEvent] = []
        if self._lost(t):
            self._reset()  # ball dead, occluded too long, or its arc no longer trustworthy

        rest = list(candidates)
        chosen = None
        if self._seg and rest:
            pick = self._choose(t, rest)
            if pick is not None:
                cand, off_arc = pick
                rest = [c for c in rest if c is not cand]
                chosen = cand.uv
                self._add_point(t, chosen, off_arc, events, audio_pop=audio_pop, player_xy=player_xy)
                self._trail = (self._trail + [chosen])[-10:]

        rest = self._feed_hypotheses(t, rest)
        if not self._seg:
            h = self._best_hypothesis(t, need_arc=False)
            if h is not None:
                chosen = self._adopt(h)
            else:
                ok = [c for c in rest if self._acquirable(c.uv, avoid_boxes)]
                if ok:
                    cand = max(ok, key=lambda c: c.area)
                    rest = [c for c in rest if c is not cand]
                    chosen = cand.uv
                    self._new_seg_id()
                    self._seg, self._trail = [(t, chosen)], [chosen]
        elif chosen is None or (self._flight is None and (self._start_anchor is None or len(self._seg) >= self.min_fit)):
            # Take a side track with a verified arc if the main track missed, if a cold-started
            # main track has no arc, or if an anchored track still failed to fit by min_fit pts.
            # Never hijack a real ball during its first 1..min_fit-1 frames right after a hit/bounce.
            h = self._best_hypothesis(t, need_arc=True)
            if h is not None:
                chosen = self._adopt(h)
        for c in rest:
            if len(self._hyps) < self.max_hypotheses and self._acquirable(c.uv, avoid_boxes):
                self._hyps.append(_Hypothesis([(t, c.uv)]))

        if self._seg and self._flight is None and len(self._seg) >= self.stale_points:
            # Many points and still no ballistic arc: not the ball in play.
            self._hyps.append(_Hypothesis(self._seg[-self.hyp_window:], junk=True))
            self._reset()
            chosen = None

        if chosen is not None and self._seg_id:
            self.seg_last_det_t[self._seg_id] = t
        if self._flight is not None:
            self.flights[self._seg_id] = self._flight
        state = BallState(uv=chosen, trail=list(self._trail), last_kmh=self.last_kmh, events=events,
                          seg_id=self._seg_id if self._seg else 0)
        if self._flight is not None:
            xyz = self._flight.position(t)
            if chosen is not None:
                state.xyz = xyz
                state.flight_kmh = self._flight.horizontal_kmh
            elif self.camera is not None:
                # Only emit open-loop coasting predictions for mature, tight, in-frame, above-floor arcs.
                gap = t - self._seg[-1][0]
                span = self._seg[-1][0] - self._seg[0][0]
                pred_uv = self.camera.project(xyz)[0]
                w_img, h_img = self.calib.image_size
                if (
                    len(self._seg) >= 7
                    and self._flight.rms_px <= 2.2
                    and self._flight.horizontal_kmh <= 115.0
                    and gap <= min(0.25, 0.7 * span)
                    and xyz[2] >= -0.15
                    and 0.0 <= pred_uv[0] < w_img
                    and 0.0 <= pred_uv[1] < h_img
                ):
                    state.xyz = xyz
                    state.flight_kmh = self._flight.horizontal_kmh
                    state.predicted_uv = pred_uv
        return state

    def _choose(self, t: float, candidates: list[BallCandidate]) -> tuple[BallCandidate, bool] | None:
        """The main track's candidate this frame, and whether it is off the current arc."""
        pred = self._predict(t)
        last_t, last_uv = (self._pending or self._seg)[-1]
        if pred is not None:
            sc = self._px_scale(pred)
            gate = self.gate_px * sc
            brk = self.break_px * sc
            d_pred = [np.linalg.norm(c.uv - pred) for c in candidates]
            k = int(np.argmin(d_pred))
            if d_pred[k] <= gate:
                return candidates[k], self._flight is not None and d_pred[k] > brk
        d_last = [np.linalg.norm(c.uv - last_uv) for c in candidates]
        k = int(np.argmin(d_last))
        if d_last[k] <= self._reach(t - last_t):
            # Not where the arc said: after a hit the ball restarts from where it was.
            return candidates[k], self._flight is not None
        return None

    def _add_point(self, t: float, uv: np.ndarray, off_arc: bool, events: list[BallEvent],
                   audio_pop: bool = False, player_xy: np.ndarray | None = None) -> None:
        # Even before an arc reaches min_fit (3-4 frame kitchen volley), an audio pop paired
        # with a clear 2D velocity break signals contact and lets two-endpoint fitting close it.
        if not off_arc and audio_pop and self._flight is None and len(self._seg) >= 3:
            pred = self._predict(t)
            if pred is not None and np.linalg.norm(uv - pred) > self.break_px * self._px_scale(pred):
                off_arc = True
        if off_arc:
            self._pending.append((t, uv))
            need_pending = 1 if audio_pop else 2
            if len(self._pending) >= need_pending:
                # Velocity changed between the last good point and the first pending one.
                self._close_segment(self._seg[-1][0], self._seg[-1][1], events,
                                    player_xy=player_xy, next_pt=self._pending[0])
                self._new_seg_id()
                self._seg, self._pending, self._flight = list(self._pending), [], None
        else:
            self._pending = []  # a single off-arc point was an outlier
            self._seg.append((t, uv))
            self._refit(events)

    def _feed_hypotheses(self, t: float, candidates: list[BallCandidate]) -> list[BallCandidate]:
        """Extend the side tracks with candidates the main track didn't take; returns the unused ones."""
        self._hyps = [h for h in self._hyps if t - h.pts[-1][0] <= self.max_gap_s]
        free = list(candidates)
        for h in sorted(self._hyps, key=lambda h: (h.junk, -len(h.pts))):
            if not free:
                break
            last_t, last_uv = h.pts[-1]
            k = None
            if not h.junk and h.flight is not None and self.camera is not None:
                pred = self._project(h.flight, t)
                dists = [np.linalg.norm(c.uv - pred) for c in free]
                if min(dists) <= self.gate_px * self._px_scale(pred):
                    k = int(np.argmin(dists))
            if k is None:
                dists = [np.linalg.norm(c.uv - last_uv) for c in free]
                lim = min(22.0, self._reach(t - last_t)) if h.junk else self._reach(t - last_t)
                if min(dists) > lim:
                    continue
                k = int(np.argmin(dists))
            h.pts = (h.pts + [(t, free.pop(k).uv)])[-self.hyp_window:]
            h.flight = self._fit(h.pts)
            if h.flight is None and len(h.pts) > self.min_fit:
                tail = h.pts[-self.min_fit:]
                h.flight = self._fit(tail)
                if h.flight is not None:
                    h.pts = tail  # the ball changed velocity before the tail
            if h.flight is not None:
                h.junk = False
        return free

    def _best_hypothesis(self, t: float, need_arc: bool) -> _Hypothesis | None:
        live = [h for h in self._hyps if h.pts[-1][0] == t and not h.junk
                and (h.flight is not None or not need_arc)]
        if not live:
            return None

        def _score(h: _Hypothesis):
            on_court = 0
            if h.flight is not None:
                p = h.flight.position(t)
                if -2.0 <= p[0] <= court.WIDTH_FT + 2.0 and -6.0 <= p[1] <= court.LENGTH_FT + 6.0:
                    on_court = 1
            return (h.flight is not None, on_court, len(h.pts))

        return max(live, key=_score)

    def _adopt(self, h: _Hypothesis) -> np.ndarray:
        """Make a side track the main one. A main track without an arc goes back to the side tracks."""
        self._hyps.remove(h)
        if self._seg and self._flight is None:
            self._hyps.append(_Hypothesis(self._seg[-self.hyp_window:], junk=len(self._seg) >= self.stale_points))
        self._new_seg_id()
        self._start_anchor = None
        self._seg, self._pending, self._flight = list(h.pts), [], h.flight
        if self._flight is not None:
            self.flights[self._seg_id] = self._flight
        self._trail = [p[1] for p in h.pts][-10:]
        return h.pts[-1][1]

    def _refit(self, events: list[BallEvent]) -> None:
        anc = (self._start_anchor,) if self._start_anchor is not None else ()
        fit = self._fit(self._seg, anchors=anc)
        if fit is not None:
            self._flight = fit
            return
        self._flight = None
        # The segment may span a hit that happened before any arc was established (short flights).
        # If the most recent points alone make a good arc, split there.
        if len(self._seg) > self.min_fit:
            tail = self._seg[-self.min_fit:]
            fit = self._fit(tail)
            if fit is not None:
                head_end = self._seg[-self.min_fit - 1]
                self._close_segment(head_end[0], head_end[1], events, next_pt=tail[0],
                                    end_xyz=fit.position(head_end[0]))
                self._new_seg_id()
                self._seg, self._flight = list(tail), fit
                self.flights[self._seg_id] = fit

    def _acquirable(self, uv: np.ndarray, avoid_boxes=()) -> bool:
        u, v = int(round(uv[0])), int(round(uv[1]))
        h, w = self.acquire_mask.shape
        if not (0 <= u < w and 0 <= v < h and self.acquire_mask[v, u] > 0):
            return False
        # Never seed a brand-new ball track on a player's head/hair (e.g. blonde ponytail); an
        # already-tracked ball flying past a player still links normally.
        for x1, y1, x2, y2 in avoid_boxes:
            if x1 <= uv[0] <= x2 and y1 <= uv[1] <= y2:
                return False
        return True


def detect_and_track(detector: BallDetector, tracker: BallTracker, frame: np.ndarray, t: float,
                     audio_pop: bool = False, player_xy: np.ndarray | None = None,
                     avoid_boxes=()) -> BallState:
    """One frame: global detection (or adaptive crop-first for NativeMicroBallDetector), update."""
    if getattr(detector, "adaptive", False) and hasattr(detector, "detect_crop") and hasattr(detector, "detect_full"):
        if hasattr(frame, "y") and hasattr(frame, "u") and hasattr(frame, "v"):
            detector.push_yuv420p(frame.y, frame.u, frame.v)
        else:
            detector.push_bgr(frame)
        hint = tracker.search_hint(t)
        locked = tracker._flight is not None and hint is not None and hint[0] is not None
        need_refresh = audio_pop or (getattr(detector, "_crop_streak", 0) >= 10)
        if locked and not need_refresh:
            uv, radius = hint
            cands = detector.detect_crop(uv, crop_size=detector.crop_size, thr=detector.threshold)
            near_ok = any(np.linalg.norm(c.uv - uv) <= max(radius, 36.0) for c in cands)
            if not near_ok:
                extra = [c for c in detector.decode_last(detector.search_threshold)
                         if np.linalg.norm(c.uv - uv) <= radius]
                if extra:
                    cands = extra
                    near_ok = True
            if not near_ok:
                # Crop missed near expected arc (e.g. abrupt hit/bounce): fall back to full court.
                cands = detector.detect_full(detector.threshold)
                if not any(np.linalg.norm(c.uv - uv) <= radius for c in cands):
                    cands = cands + [c for c in detector.decode_last(detector.search_threshold)
                                     if np.linalg.norm(c.uv - uv) <= radius]
        else:
            cands = detector.detect_full(detector.threshold)
            if hint is not None and hint[0] is not None:
                uv, radius = hint
                if not any(np.linalg.norm(c.uv - uv) <= radius for c in cands):
                    cands = cands + [c for c in detector.decode_last(detector.search_threshold)
                                     if np.linalg.norm(c.uv - uv) <= radius]
        return tracker.update(t, cands, audio_pop=audio_pop, player_xy=player_xy, avoid_boxes=avoid_boxes)

    cands = detector(frame)
    hint = tracker.search_hint(t)
    if hint is not None and hint[0] is not None:
        uv, radius = hint
        missed = not any(np.linalg.norm(c.uv - uv) <= radius for c in cands)
        if isinstance(detector, HybridBallDetector):
            extra = detector.search_near(uv, radius, missed=missed)
            if extra:
                cands = extra + [c for c in cands if not any(np.linalg.norm(c.uv - e.uv) <= 6.0 for e in extra)]
        elif missed:
            cands = cands + detector.search_near(uv, radius)
    return tracker.update(t, cands, audio_pop=audio_pop, player_xy=player_xy, avoid_boxes=avoid_boxes)


def detection_roi(calib: Calibration, lift_px: int = 260, pad_px: int = 40) -> tuple[int, int, int, int]:
    """Bounding box of where the ball can be: the court plus margins, and high lobs above it."""
    ys, xs = np.nonzero(acquisition_mask(calib, lift_px))
    w, h = calib.image_size
    if len(xs) == 0:
        return 0, 0, w, h
    return (max(int(xs.min()) - pad_px, 0), max(int(ys.min()) - pad_px, 0),
            min(int(xs.max()) + pad_px, w), min(int(ys.max()) + pad_px, h))


def acquisition_mask(calib: Calibration, lift_px: int = 150) -> np.ndarray:
    """Where a new ball track may start: over the court (plus margins) and up to `lift_px` above it,
    since the ball is usually in the air. Balls on neighbouring courts start outside this."""
    ground = calib.court_mask(side_margin=6.0, end_margin=12.0)
    kernel = np.zeros((2 * lift_px + 1, 1), np.uint8)
    kernel[lift_px:, 0] = 1  # dilate upwards only
    return cv2.dilate(ground, kernel, anchor=(0, lift_px))
