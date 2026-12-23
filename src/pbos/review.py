"""Look at the whole clip before drawing it: the accurate, recorded-video path.

The frame-by-frame tracker has to decide where the ball is, and at what depth, from what it has seen so
far. For a recording there is no need to: this module makes one analysis pass first and only then
decides, using everything before *and* after each moment.

1. Analysis pass: camera checks, player detections and BallNet5 ball candidates for every frame.
2. Court: every stretch of steady camera gets its calibration snapped to the painted lines, on a
   player-free median image of that stretch (linefit.py).
3. Ball in the image: best path through all candidates (balltrack2d.py).
4. Ball on the court: chains of flights that share their contact points (ballchain.py).

`run_track` then replays the video with these answers for fusion, statistics and drawing.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .ball import BallEvent, BallState
from .ballchain import BallPath3D, reachable, solve_track
from .balltrack2d import fill_gaps, track_ball
from .calibration import Calibration, CalibrationError
from .camera_motion import CameraMotionMonitor

MAX_STEP_PX = 120.0  # no ball moves further than this between frames, for a picture 1280 px wide
LAG = 2  # BallNet5 sees two frames past the one it answers for


class Ball5Detector:
    """BallNet5 through ONNX Runtime. Feed frames in order; answers arrive two frames later."""

    def __init__(self, model_path: str, device: str = "cpu", roi: tuple[int, int, int, int] | None = None,
                 min_p: float = 0.03, top_k: int = 8, threads: int | None = None):
        from .players import ort_session

        self.session = ort_session(str(model_path), device, threads)
        self.roi, self.min_p, self.top_k = roi, min_p, top_k
        self._frames: deque[np.ndarray] = deque(maxlen=5)

    def reset(self) -> None:
        self._frames.clear()

    def _crop(self, shape) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        x0, y0, x1, y1 = self.roi or (0, 0, w, h)
        # The network halves its input four times: grow the region to multiples of 16 inside the frame.
        cw, ch = min(-(-(x1 - x0) // 16) * 16, w // 16 * 16), min(-(-(y1 - y0) // 16) * 16, h // 16 * 16)
        return min(max(x0, 0), w - cw), min(max(y0, 0), h - ch), cw, ch

    def push(self, frame: np.ndarray) -> list[tuple[float, float, float]] | None:
        """Candidates [(p, u, v)], best first, for the frame two pushes ago (None while filling up)."""
        x, y, w, h = self._crop(frame.shape)
        crop = frame[y:y + h, x:x + w]
        if not self._frames:  # start of a clip: repeat the first frame for the two before it
            self._frames.extend([crop, crop])
        self._frames.append(crop)
        if len(self._frames) < 5:
            return None
        blob = np.concatenate(list(self._frames), axis=2)[None]
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0]
        return [(p, u + x, v + y) for p, u, v in decode(out, self.min_p, self.top_k)]


def decode(out: np.ndarray, min_p: float = 0.03, top_k: int = 8) -> list[tuple[float, float, float]]:
    """Local maxima of a (3, h, w) network output (probability, dx, dy) as (p, u, v) in input pixels."""
    p = out[0]
    peak = (p >= min_p) & (p >= cv2.dilate(p, np.ones((5, 5), np.uint8)))
    iy, ix = np.nonzero(peak)
    order = np.argsort(-p[iy, ix])[:top_k]
    iy, ix = iy[order], ix[order]
    u = (ix + 0.5 + out[1, iy, ix]) * 2.0 - 0.5
    v = (iy + 0.5 + out[2, iy, ix]) * 2.0 - 0.5
    return [(float(a), float(b), float(c)) for a, b, c in zip(p[iy, ix], u, v)]


def is_ball5(model_path: str | None) -> bool:
    """Whether an ONNX file is a five-frame BallNet5 (as opposed to the older three-frame BallNet)."""
    if not model_path or not str(model_path).endswith(".onnx"):
        return False
    import onnx

    graph = onnx.load(str(model_path), load_external_data=False).graph
    return any(i.name == "frames5_u8" for i in graph.input)


@dataclass
class CameraSpan:
    """A stretch of video with one camera position."""

    first: int
    last: int
    calib: Calibration
    snapped: bool = False  # aligned to the painted lines
    line_px: float | None = None  # median distance between drawn and painted lines after alignment


def snap_to_lines(calib: Calibration, image: np.ndarray, max_move_px: float = 90.0) -> tuple[Calibration, float | None]:
    """Calibration aligned to the painted lines in `image`, or the original one if that cannot be trusted."""
    from .linefit import line_errors, refine_with_lines

    try:
        new = refine_with_lines(calib, image)
        before, after = line_errors(calib, image, 12.0), line_errors(new, image, 12.0)
    except (CalibrationError, ValueError, np.linalg.LinAlgError, cv2.error):
        return calib, None
    # A line at the image border may drop out when the model moves a few pixels; losing more is a bad sign.
    if len(after) < 3 or len(after) < len(before) - 1:
        return calib, None
    err = float(np.median(list(after.values())))
    w, h = calib.image_size
    grid = np.array([(x, y) for x in (0.0, 10.0, 20.0) for y in (0.0, 15.0, 29.0, 44.0)])
    a, ok_a = calib.court_to_image(grid)
    b, ok_b = new.court_to_image(grid)
    seen = ok_a & ok_b & (a[:, 0] > 0) & (a[:, 0] < w) & (a[:, 1] > 0) & (a[:, 1] < h)
    if seen.sum() < 3 or np.linalg.norm(a - b, axis=1)[seen].max() > max_move_px or err > 3.0:
        return calib, None
    return new, err


@dataclass
class Review:
    """Everything decided about a clip before it is replayed."""

    fps: float
    first_frame: int
    status: list[str]  # camera status per frame index (0 = first frame of the clip)
    calibs: list[Calibration]  # calibration in force per frame index
    dets: dict[int, list]  # player detections (pixels) on the frames where the detector ran
    camera_events: list[dict]
    spans: list[CameraSpan]
    track: dict[int, tuple] = field(default_factory=dict)  # frame index -> (u, v, p); p = 0 is interpolated
    path: BallPath3D | None = None
    cameras: dict[int, object] = field(default_factory=dict)  # id(calibration) -> Camera3D or None
    seconds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self._events: list | None = None

    def camera3d(self, i: int):
        return self.cameras.get(id(self.calibs[i]))

    def xyz(self, i: int) -> np.ndarray | None:
        return self.path.position(i / self.fps) if self.path else None

    def ball_state(self, i: int, t: float) -> BallState:
        """The same record the frame-by-frame tracker produces, for frame index i at video time t."""
        if self._events is None:
            self._events = sorted(self.path.contacts, key=lambda c: c.t) if self.path else []
            self._next = 0
            self._last_kmh = None
            self._trail: list = []
        hit = self.track.get(i)
        s = BallState()
        now = i / self.fps
        s.xyz = self.xyz(i)
        if hit is not None:
            uv = np.array(hit[:2], dtype=np.float64)
            if hit[2] > 0:
                s.uv = uv
            else:
                s.predicted_uv = uv
            if self._trail and np.linalg.norm(uv - self._trail[-1]) > MAX_STEP_PX * self.calibs[i].image_size[0] / 1280:
                self._trail = []  # another object: no line across the picture
            self._trail = (self._trail + [uv])[-12:]
        elif s.xyz is not None and self.camera3d(i) is not None:
            s.predicted_uv = self.camera3d(i).project(s.xyz)[0]  # hidden for a moment, but the flight is known
        elif i - 1 not in self.track:
            self._trail = []
        s.trail = list(self._trail)
        while self._next < len(self._events) and self._events[self._next].t <= now + 1e-9:
            c = self._events[self._next]
            self._next += 1
            f = min((k for k in (int(c.t * self.fps), int(c.t * self.fps) + 1, int(c.t * self.fps) - 1) if k in self.track),
                    key=lambda k: abs(k - c.t * self.fps), default=None)
            if f is None:
                continue
            kmh = self.path.speed_kmh(c.t - 0.02)
            self._last_kmh = kmh if kmh is not None else self._last_kmh
            s.events.append(BallEvent(c.kind, t - (now - c.t), np.array(self.track[f][:2]), c.xyz[:2].copy(), kmh,
                                      solved=c.kind == "bounce" or self.path.returned(c)))
        s.last_kmh = self._last_kmh
        s.flight_kmh = self.path.speed_kmh(now) if self.path and s.xyz is not None else None
        return s


def _spans(status: list[str], calibs: list[Calibration], join_px: float = 14.0) -> list[CameraSpan]:
    """Runs of frames with (nearly) the same camera position. Lost frames stay with the run before."""
    grid = np.array([(x, y) for x in (0.0, 10.0, 20.0) for y in (0.0, 15.0, 29.0, 44.0)])

    def moved(a: Calibration, b: Calibration) -> float:
        pa, ok_a = a.court_to_image(grid)
        pb, ok_b = b.court_to_image(grid)
        w, h = a.image_size
        ok = ok_a & ok_b & (pa[:, 0] > 0) & (pa[:, 0] < w) & (pa[:, 1] > 0) & (pa[:, 1] < h)
        return float(np.median(np.linalg.norm(pa - pb, axis=1)[ok])) if ok.any() else np.inf

    out = [CameraSpan(0, 0, calibs[0])]
    for i in range(1, len(calibs)):
        if status[i] != "lost" and calibs[i] is not out[-1].calib and calibs[i] is not calibs[i - 1] \
                and moved(out[-1].calib, calibs[i]) > join_px:
            out.append(CameraSpan(i, i, calibs[i]))
        out[-1].last = i
    return out


def analyse(video: str, calib: Calibration, start: float, end: float, cfg, detector, ball_model: str,
            progress: bool = True) -> Review:
    from .ball import detection_roi
    from .pipeline import camera_or_none, detect_players

    clock: dict[str, float] = {"decode": 0.0, "camera": 0.0, "detect": 0.0, "pose": 0.0, "ball_net": 0.0}
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    first = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
    n = int((end - start) * fps)
    ball = Ball5Detector(ball_model, cfg.device, _wide(detection_roi(calib), calib), threads=cfg.threads)
    monitor = None
    status: list[str] = []
    calibs: list[Calibration] = []
    dets: dict[int, list] = {}
    cands: dict[int, list] = {}
    events: list[dict] = []
    stills: dict[int, np.ndarray] = {}
    still_every = max(1, int(round(fps * max((end - start) / 90.0, 1.0))))  # at most about 90 kept
    every = max(1, int(round(cfg.camera_check_s * fps)))
    it = range(n)
    if progress:
        from tqdm import tqdm

        it = tqdm(it, unit="f", desc="analysing")
    for i in it:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        clock["decode"] += time.perf_counter() - t0
        if not ok:
            break
        t0 = time.perf_counter()
        if monitor is None:
            monitor = CameraMotionMonitor(frame, calib)
            now, active = "steady", calib
        elif monitor.scene_changed(frame) or i % every == 0:
            st = monitor.check(frame)
            if st.status != now:
                events.append({"i": i, "status": st.status, "shift_px": st.shift_px, "inliers": st.inliers})
            if st.status != "lost" and st.calib is not active:
                roi = _wide(detection_roi(st.calib), calib)
                if roi != ball.roi:
                    ball.roi = roi
                    ball.reset()
            now, active = st.status, st.calib
        status.append(now)
        calibs.append(active)
        clock["camera"] += time.perf_counter() - t0
        if now != "lost":
            if i % cfg.det_every == 0:
                dets[i] = detect_players(frame, detector, active, cfg, clock)
            if i % still_every == 0:
                stills[i] = frame.copy()
        t0 = time.perf_counter()
        got = ball.push(frame)
        if got is not None:
            cands[i - LAG] = got
        clock["ball_net"] += time.perf_counter() - t0
        last = frame
    if not status:
        raise ValueError(f"no frames could be read from {video} at {start}s")
    for k in range(LAG):  # the last two frames have no future: repeat the last one
        got = ball.push(last)
        if got is not None:
            cands[len(status) - LAG + k] = got
    cap.release()

    t0 = time.perf_counter()
    spans = _spans(status, calibs)
    for s in spans:
        imgs = [stills[i] for i in sorted(stills) if s.first <= i <= s.last and status[i] != "lost"][:31]
        if cfg.snap_lines and imgs:
            s.calib, s.line_px = snap_to_lines(s.calib, np.median(np.stack(imgs), axis=0).astype(np.uint8))
            s.snapped = s.line_px is not None
        for i in range(s.first, s.last + 1):
            calibs[i] = s.calib
    clock["court"] = time.perf_counter() - t0
    rev = Review(fps, first, status, calibs, dets, events, spans)
    for s in spans:
        rev.cameras[id(s.calib)] = camera_or_none(s.calib)

    t0 = time.perf_counter()
    cands = {i: c for i, c in cands.items() if 0 <= i < len(status) and status[i] != "lost"}
    track = track_ball(cands) if cands else {}
    clock["ball_link"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    where = _players(rev, cfg)

    def players_at(t, uv):
        return reachable(where.get(int(round(t * fps)), []), uv)

    rev.path = solve_track(track, fps, lambda i: rev.camera3d(i), players_at)
    rev.track = fill_gaps(track)
    clock["ball_3d"] = time.perf_counter() - t0
    rev.seconds = clock
    return rev


def _wide(roi: tuple[int, int, int, int], calib: Calibration) -> tuple[int, int, int, int]:
    """Full image width (balls leave the court sideways), and the same vertical range as the court needs."""
    return 0, roi[1], int(calib.image_size[0]), roi[3]


def _players(rev: Review, cfg) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Frame index -> [(court position, image box)] from a first run of the player tracker."""
    from .pipeline import measure
    from .tracking import CourtTracker

    tracker = CourtTracker(max_age_s=cfg.player_max_age_s)
    out: dict[int, list] = {}
    for i, status in enumerate(rev.status):
        cam = rev.camera3d(i)
        m = None
        if i in rev.dets and status != "lost":
            m, _ = measure(rev.dets[i], rev.calibs[i], cfg, camera3d=cam)
        tracker.step(i / rev.fps, m, camera3d=cam)
        out[i] = [(tr.xy.copy(), np.asarray(tr.box, float)) for tr in tracker.players().values() if tr.box is not None]
    return out
