"""Refine a clicked calibration against the painted lines themselves.

A dozen hand clicks carry 1-3 px of error each, and on an oblique camera one vertical pixel is
0.3-0.6 ft of court on the far half. The painted lines are a much better ruler: they give hundreds of
sub-pixel measurements, and because they are straight in the real world, the way they bend in the
image also pins down lens distortion (which clicks alone cannot do reliably).

1. A temporal median over many frames removes players and leaves the empty court.
2. Every painted line of the current model is sampled; at each sample the white stripe is located
   along the line's normal with sub-pixel precision.
3. Focal length, pose and radial distortion are re-fitted to those points with a robust loss, and the
   search window shrinks as the model gets closer.

`holdout_errors` is the honest check: refit with one whole line hidden, then measure how far off the
prediction for that line is.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import court
from .calibration import Calibration, CalibrationError, _distort
from .camera3d import Camera3D

HALF_LINE_FT = 1.0 / 12.0  # lines are 2 in wide; court dimensions run to their outside edges
_W, _L, _H = court.WIDTH_FT, court.LENGTH_FT, HALF_LINE_FT

# Centre of each painted stripe (the 7 ft kitchen depth includes its line).
STRIPES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "left_side": ((_H, 0.0), (_H, _L)),
    "right_side": ((_W - _H, 0.0), (_W - _H, _L)),
    "near_base": ((0.0, _H), (_W, _H)),
    "far_base": ((0.0, _L - _H), (_W, _L - _H)),
    "near_kitchen": ((0.0, court.NEAR_KITCHEN_Y + _H), (_W, court.NEAR_KITCHEN_Y + _H)),
    "far_kitchen": ((0.0, court.FAR_KITCHEN_Y - _H), (_W, court.FAR_KITCHEN_Y - _H)),
    "near_centre": ((court.CENTER_X, 0.0), (court.CENTER_X, court.NEAR_KITCHEN_Y)),
    "far_centre": ((court.CENTER_X, court.FAR_KITCHEN_Y), (court.CENTER_X, _L)),
}


@dataclass
class _Model:
    p: np.ndarray  # rvec(3), t(3), log f, k1
    mirror: np.ndarray
    size: tuple[int, int]

    def camera(self) -> Camera3D:
        R, _ = cv2.Rodrigues(self.p[:3])
        f = float(np.exp(self.p[6]))
        K = np.array([[f, 0, self.size[0] / 2.0], [0, f, self.size[1] / 2.0], [0, 0, 1.0]])
        return Camera3D(K, R @ self.mirror, self.p[3:6].copy(), float(self.p[7]), self.size)

    def project(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Court points on the ground -> pixels, and a mask of points in front of the camera."""
        cam = self.camera()
        X = np.column_stack([xy, np.zeros(len(xy)), np.ones(len(xy))])
        h = X @ cam.P.T
        ok = h[:, 2] > 0.3
        z = np.where(ok, h[:, 2], 1.0)
        return _distort(h[:, :2] / z[:, None], self.size, cam.k1), ok


def _whiteness(img: np.ndarray) -> np.ndarray:
    """High on painted white, low on coloured court: the smallest colour channel."""
    g = img.min(axis=2) if img.ndim == 3 else img
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)


def _stripe_offsets(white: np.ndarray, uv: np.ndarray, normal: np.ndarray, width_px: np.ndarray, window: float,
                    min_contrast: float) -> np.ndarray:
    """Signed distance along `normal` from each uv to the centre of the white stripe (nan if none)."""
    s = np.arange(-window - 8, window + 8.01, 0.5)
    pts = uv[:, None, :] + s[None, :, None] * normal[:, None, :]
    prof = cv2.remap(white, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    out = np.full(len(uv), np.nan)
    for i, row in enumerate(prof):
        if not np.all(np.isfinite(row)):
            continue
        half = int(np.clip(round(width_px[i]), 2, 14))  # samples are 0.5 px apart: half = stripe width/2
        side = half + 4
        c = np.convolve(row, np.ones(2 * half + 1) / (2 * half + 1), mode="same")
        resp = np.full(len(row), -np.inf)
        k = np.arange(side + 2, len(row) - side - 2)
        # A stripe is brighter than BOTH sides, which rejects edges between court colours.
        resp[k] = c[k] - np.maximum(row[k - side - 1], row[k + side + 1])
        resp[np.abs(s) > window] = -np.inf
        j = int(np.argmax(resp))
        if resp[j] < min_contrast:
            continue
        lo, hi = max(j - side, 0), min(j + side + 1, len(row))
        base = max(row[lo], row[hi - 1])
        w = np.clip(row[lo:hi] - base, 0, None)
        if w.sum() > 1e-6:
            out[i] = float((w * s[lo:hi]).sum() / w.sum())
    return out


def _measure(model: _Model, white: np.ndarray, window: float, skip: set[str], step_px: float = 6.0,
             min_contrast: float = 12.0):
    """(court points, normals, measured pixels, stripe name) for every stripe sample found."""
    w, h = model.size
    xy_all, n_all, m_all, names = [], [], [], []
    for name, (a, b) in STRIPES.items():
        if name in skip:
            continue
        a, b = np.array(a), np.array(b)
        dense = a + np.linspace(0, 1, 400)[:, None] * (b - a)
        uv, ok = model.project(dense)
        ok &= (uv[:, 0] > 4) & (uv[:, 0] < w - 5) & (uv[:, 1] > 4) & (uv[:, 1] < h - 5)
        if ok.sum() < 3:
            continue
        # Resample evenly in pixels, so near and far parts count by how well they are seen.
        idx = np.flatnonzero(ok)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(uv[idx], axis=0), axis=1))])
        n = max(int(arc[-1] / step_px), 3)
        xy = np.column_stack([np.interp(np.linspace(0, arc[-1], n), arc, dense[idx, k]) for k in (0, 1)])
        d = (b - a) / np.linalg.norm(b - a)
        across = np.array([-d[1], d[0]])
        uv, _ = model.project(xy)
        tan = model.project(xy + 0.05 * d)[0] - model.project(xy - 0.05 * d)[0]
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        nor = np.column_stack([-tan[:, 1], tan[:, 0]])
        width = np.abs(((model.project(xy + _H * across)[0] - model.project(xy - _H * across)[0]) * nor).sum(1))
        off = _stripe_offsets(white, uv, nor, width, window, min_contrast)
        good = np.isfinite(off)
        xy_all.append(xy[good])
        n_all.append(nor[good])
        m_all.append(uv[good] + off[good, None] * nor[good])
        names += [name] * int(good.sum())
    if not xy_all:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.array([])
    return np.vstack(xy_all), np.vstack(n_all), np.vstack(m_all), np.array(names)


def _initial(calib: Calibration) -> _Model:
    cam = Camera3D.from_calibration(calib)
    mirror = np.eye(3) if np.linalg.det(cam.R) > 0 else np.diag([1, 1, -1.0])
    rvec, _ = cv2.Rodrigues(cam.R @ mirror)
    return _Model(np.concatenate([rvec.ravel(), cam.t, [np.log(cam.focal_px), calib.k1]]), mirror, tuple(calib.image_size))


def _fit(model: _Model, white: np.ndarray, skip: set[str], windows, free_k1: bool = True) -> _Model:
    from scipy.optimize import least_squares

    for win in windows:
        xy, nor, meas, _ = _measure(model, white, win, skip)
        if len(xy) < 30:
            raise CalibrationError("too few painted-line pixels found; check the clicked calibration")
        free = np.arange(8 if free_k1 else 7)

        def residual(q, xy=xy, nor=nor, meas=meas):
            p = model.p.copy()
            p[free] = q
            uv, _ = _Model(p, model.mirror, model.size).project(xy)
            return ((uv - meas) * nor).sum(1)

        sol = least_squares(residual, model.p[free], loss="soft_l1", f_scale=max(win / 15.0, 0.5), x_scale="jac",
                            max_nfev=60)
        p = model.p.copy()
        p[free] = sol.x
        model = _Model(p, model.mirror, model.size)
    return model


def line_errors(calib: Calibration, img: np.ndarray, window: float = 40.0) -> dict[str, float]:
    """Median distance (px) between each projected stripe and the painted one, for any calibration."""
    m = _initial(calib)
    xy, nor, meas, names = _measure(m, _whiteness(img), window, set())
    uv, _ = calib.court_to_image(xy)  # score the calibration itself, not the derived camera
    e = np.abs(((uv - meas) * nor).sum(1))
    return {n: float(np.median(e[names == n])) for n in STRIPES if (names == n).any()}


def compare_to_paint(old: Calibration, new: Calibration, img: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """{stripe: (old px, new px, old worst ft)}: distance of both calibrations to the same painted lines.

    The paint is located once, close to the refined model. Searching widely around each model instead can
    lock on to a neighbouring line where several run close together (the far end of the court).
    """
    xy, nor, meas, names = _measure(_initial(new), _whiteness(img), 5.0, set())
    err = [np.abs(((c.court_to_image(xy)[0] - meas) * nor).sum(1)) for c in (old, new)]
    ft = np.linalg.norm(old.image_to_court(new.court_to_image(xy)[0]) - xy, axis=1)
    return {n: (float(np.median(err[0][names == n])), float(np.median(err[1][names == n])), float(ft[names == n].max()))
            for n in STRIPES if (names == n).any()}


WINDOWS = (40.0, 25.0, 14.0, 8.0, 5.0, 4.0)


def _to_calibration(model: _Model, src: Calibration) -> Calibration:
    cam = model.camera()
    P = cam.P
    H = np.linalg.inv(P[:, [0, 1, 3]])
    names = list(court.KEYPOINTS)
    uv, ok = model.project(np.array([court.KEYPOINTS[n] for n in names]))
    w, h = model.size
    ok &= (uv[:, 0] > -0.1 * w) & (uv[:, 0] < 1.1 * w) & (uv[:, 1] > -0.1 * h) & (uv[:, 1] < 1.1 * h)
    pts = {n: (float(u), float(v)) for n, (u, v), k in zip(names, uv, ok) if k}
    return Calibration(H=H / H[2, 2], image_size=src.image_size, image_points=pts, court_id=src.court_id,
                       k1=float(cam.k1), net_points={})


def refine_with_lines(calib: Calibration, img: np.ndarray, skip: set[str] = frozenset()) -> Calibration:
    """Calibration re-fitted to the painted lines in `img` (ideally a player-free median frame).

    The returned `image_points` are the model's own keypoint projections, so the 3D camera derived
    from it is the same camera that was fitted here.
    """
    white = _whiteness(img)
    return _to_calibration(_fit(_initial(calib), white, set(skip), WINDOWS), calib)


def holdout_errors(calib: Calibration, img: np.ndarray) -> dict[str, tuple[float, float]]:
    """{stripe: (median px, median ft)} when that stripe is hidden from the fit and then predicted."""
    full = refine_with_lines(calib, img)
    white = _whiteness(img)
    out = {}
    for name in STRIPES:
        try:
            part = _to_calibration(_fit(_initial(full), white, {name}, (5.0, 4.0)), calib)
        except CalibrationError:
            continue
        xy, nor, meas, names = _measure(_initial(full), white, 5.0, set(STRIPES) - {name})
        if len(xy) < 5:
            continue
        uv, _ = part.court_to_image(xy)
        ft = np.linalg.norm(part.image_to_court(meas) - part.image_to_court(meas - ((meas - uv) * nor).sum(1)[:, None] * nor), axis=1)
        out[name] = (float(np.median(np.abs(((uv - meas) * nor).sum(1)))), float(np.median(ft)))
    return out


def median_background(video: str, start: float, end: float, n: int = 31, ref: np.ndarray | None = None) -> np.ndarray:
    """Player-free image of a fixed-camera segment: the median of n frames, ignoring cut-aways."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    for t in np.linspace(start, end, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, x = cap.read()
        if ok:
            frames.append(x)
    cap.release()
    if not frames:
        raise CalibrationError(f"no frames between {start}s and {end}s")
    thumbs = [cv2.resize(x, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16) for x in frames]
    mid = cv2.resize(ref, (64, 36), interpolation=cv2.INTER_AREA) if ref is not None else np.median(thumbs, axis=0)
    keep = [x for x, th in zip(frames, thumbs) if np.abs(th - mid).mean() < 18]
    return np.median(np.stack(keep or frames), axis=0).astype(np.uint8)
