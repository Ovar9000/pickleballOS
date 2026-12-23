"""Phase 3 offline pipeline: video -> players on the court plane -> distance, position log, overlay video.

The loop is causal (it never looks at future frames), so the same code becomes the live worker in
Phase 8 by swapping the frame source for a camera and pacing it to wall-clock time. The exception is a
BallNet5 ball model: that is for recordings, and review.py then analyses the whole clip first.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import court
from .audio import OnsetDetector, load_audio
from .ball import (
    BallDetector,
    BallTracker,
    HybridBallDetector,
    LearnedBallDetector,
    detect_and_track,
    detection_roi,
    intersect_vertical_plane,
)
from .calibration import Calibration
from .camera3d import Camera3D, CameraModelError, net_top_points
from .camera_motion import CameraMotionMonitor
from .eventlog import EventLog
from .fusion import ContactFusion, PlayerSnapshot, RallyTracker
from .players import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PersonDetection,
    PlayerDetector,
)
from .render import render_frame
from .scoring import DoublesScorekeeper, estimate_rally_outcome
from .stats import analyze_db
from .tracking import CourtTracker, DistanceMeter, FixedLagSmoother, Measurement


@dataclass
class _SmoothedTrack:
    """Lightweight duck-typed Track carrying RTS-smoothed court coordinates."""

    id: int
    slot: str
    xy: np.ndarray
    last_update: float
    box: np.ndarray | None = None

    def coasting(self, t: float, max_fresh_s: float = 0.15) -> bool:
        return (t - self.last_update) > max_fresh_s


@dataclass
class TrackConfig:
    det_every: int = 2  # run detector + pose every N frames; Kalman predicts in between
    mode: str = "lightweight"
    device: str = "cpu"  # cpu | cuda | dml
    threads: int | None = None  # cap CPU threads for inference (emulates smaller machines)
    ball_model: str | None = None  # learned ball detector (.onnx or Rust MicroBallNet .pbm); None = classical
    snap_lines: bool = True  # align to the painted lines: up front with a BallNet5 model, else after camera moves
    ball_threshold: float | None = None  # learned peak threshold (None -> 0.65 for .pbm, 0.7 for .onnx)
    ball_hybrid: bool = False  # classical global recall + cropped BallNet precision around tracker hint
    ball_adaptive: bool = True  # for .pbm MicroBallNet: fast 160x160 crop when flight locked, full court on miss
    crop_det: bool = False  # crop player detector input to calibrated court ROI
    use_yuv: bool = False  # decode directly to YUV420p via ffmpeg pipe (skips BGR conversion on non-det frames)
    ball_drag_coeff: float = 0.015  # pickleball aerodynamic drag (~0.015 ft^-1); 0 disables drag
    lookahead_s: float = 0.45  # render delay buffer matching ContactFusion.settle_s
    side_margin_ft: float = 4.0  # people further outside the court than this are ignored
    end_margin_ft: float = 10.0
    camera_check_s: float = 1.0
    log_hz: float = 10.0
    kp_thr: float = 0.3
    ankle_sigma_px: float = 2.0
    box_sigma_px: float = 4.0
    ankle_height_ft: float = 0.25  # shoe/malleolus height; removes radial bias without pulling far baseline in
    hip_height_ft: float = 2.65  # athletic pickleball ready-stance hip height (measured ~2.55-2.75 ft)
    shoulder_height_ft: float = 4.2
    low_det_thr: float = 0.15  # ByteTrack stage-2 threshold for partially occluded players
    player_max_age_s: float = 1.4  # bridges partner occlusions on oblique cameras (velocity damps to ~0 by 0.5 s)


class VideoSink:
    """H.264 via an ffmpeg pipe (with the source audio when available); falls back to OpenCV mp4v."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], audio_src: str | None = None,
                 audio_start: float = 0.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        ffmpeg = shutil.which("ffmpeg")
        self.proc = self.writer = None
        if ffmpeg:
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps}", "-i", "-"]
            if audio_src:
                cmd += ["-ss", f"{audio_start}", "-i", audio_src, "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-shortest"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.writer.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.writer.release()


def _net_band_v(calib: Calibration, camera3d: Camera3D | None, u: float) -> tuple[float, float] | None:
    """Image y interval (v_top, v_ground) spanned by the net mesh at column u, or None if out of span."""
    if camera3d is None:
        return None
    top = camera3d.project(net_top_points(9))
    gnd, ok = calib.court_to_image(np.column_stack([np.linspace(0.0, court.WIDTH_FT, 9), np.full(9, court.NET_Y)]))
    if not ok.all():
        return None
    ot, og = np.argsort(top[:, 0]), np.argsort(gnd[:, 0])
    xt, yt = top[ot, 0], top[ot, 1]
    xg, yg = gnd[og, 0], gnd[og, 1]
    if u < min(xt[0], xg[0]) - 20 or u > max(xt[-1], xg[-1]) + 20:
        return None
    return float(np.interp(u, xt, yt)), float(np.interp(u, xg, yg))


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x1, y1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ub = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(ua + ub - inter, 1e-6)


def measure(dets: list[PersonDetection], calib: Calibration, cfg: TrackConfig,
            camera3d: Camera3D | None = None, frame: np.ndarray | None = None) -> tuple[list[Measurement], Counter]:
    out, cues = [], Counter()
    # Process highest-confidence detections first so duplicate/partial boxes on the same player are suppressed.
    for d in sorted(dets, key=lambda x: -x.det_score):
        uv, cue = d.ground_point(cfg.kp_thr)
        if camera3d is not None and cue in ("ankles", "ankle") and d.kp_scores is not None:
            rough_xy = calib.image_to_court([uv])[0]
            band = _net_band_v(calib, camera3d, float(uv[0]))
            min_ank = min(d.kp_scores[k] for k in (LEFT_ANKLE, RIGHT_ANKLE) if d.kp_scores[k] >= cfg.kp_thr)
            # Only treat far-court ankles as net-occluded when they actually fall inside the projected
            # net mesh strip AND are weak/clipped (preserve good visible ankles seen through mesh).
            if rough_xy[1] > court.NET_Y - 1.0 and band is not None:
                v_top, v_gnd = band
                in_mesh = (v_top - 4.0) <= uv[1] <= (v_gnd + 4.0)
                if in_mesh and (uv[1] <= v_top + 2.0 or min_ank < 0.42):
                    upper = d.upper_body_point(max(cfg.kp_thr, 0.50))
                    if upper is not None:
                        uv, cue = upper

        z_plane = 0.0
        if camera3d is not None:
            if cue in ("ankles", "ankle"):
                z_plane = cfg.ankle_height_ft
            elif cue == "hips":
                z_plane = cfg.hip_height_ft
            elif cue == "shoulders":
                z_plane = cfg.shoulder_height_ft
            xy = camera3d.image_to_plane([uv], z_plane)[0]
            J = camera3d.plane_jacobian(uv, z_plane)
        else:
            if cue in ("hips", "shoulders"):
                uv, cue = d.box_bottom(), "box"
            xy = calib.image_to_court([uv])[0]
            J = calib.jacobian(uv)

        if not np.all(np.isfinite(xy)) or not court.in_court(*xy, side_margin=cfg.side_margin_ft, end_margin=cfg.end_margin_ft):
            continue
        # Suppress duplicate overlapping detections on the same player.
        if any(m.box is not None and _box_iou(d.box, m.box) > 0.45 and np.linalg.norm(xy - m.xy) < 2.5 for m in out):
            continue
        if cue == "ankles":
            su = sv = cfg.ankle_sigma_px
        elif cue == "ankle":
            su, sv = cfg.ankle_sigma_px * 1.8, cfg.ankle_sigma_px * 1.2
        elif cue == "hips":
            su = sv = cfg.box_sigma_px * 1.5
        elif cue == "shoulders":
            su = sv = cfg.box_sigma_px * 1.8
        else:
            su = sv = cfg.box_sigma_px
        cov = J @ np.diag([su**2, sv**2]) @ J.T + np.eye(2) * (0.15**2)
        sigma_ft = float(np.sqrt(0.5 * np.trace(cov)))
        z_hip_obs = z_sh_obs = None
        if camera3d is not None and cue == "ankles" and d.keypoints is not None and d.kp_scores is not None:
            kp_hi = max(cfg.kp_thr, 0.45)
            hips_uv = d._pair_mid(LEFT_HIP, RIGHT_HIP, kp_hi)
            if hips_uv is not None:
                z_hip_obs = camera3d.height_over_point(hips_uv, xy)
            sh_uv = d._pair_mid(LEFT_SHOULDER, RIGHT_SHOULDER, kp_hi)
            if sh_uv is not None:
                z_sh_obs = camera3d.height_over_point(sh_uv, xy)
        hist = d.body_histogram(frame) if frame is not None else None
        out.append(Measurement(xy, max(0.15, sigma_ft), d.box, cue, d.keypoints, d.kp_scores,
                               cov=cov, hist=hist, det_score=d.det_score, uv=uv,
                               z_hip_obs=z_hip_obs, z_shoulder_obs=z_sh_obs))
        cues[cue] += 1
    return out, cues


def detect_players(frame: np.ndarray, detector: PlayerDetector, calib: Calibration, cfg: TrackConfig,
                   timings: dict) -> list[PersonDetection]:
    t0 = time.perf_counter()
    if hasattr(detector, "detect_scored"):
        boxes, det_scores = detector.detect_scored(frame, score_thr=cfg.low_det_thr)
    else:
        boxes = detector.detect(frame)
        det_scores = np.ones(len(boxes), dtype=np.float64)
    t1 = time.perf_counter()
    # Gate on the cheap box-bottom point first (with generous far-end margin for net-clipped boxes).
    keep_b, keep_s = [], []
    for b, sc in zip(boxes, det_scores):
        xy = calib.image_to_court([PersonDetection(b).box_bottom()])[0]
        if court.in_court(*xy, side_margin=cfg.side_margin_ft + 2, end_margin=cfg.end_margin_ft + 6):
            keep_b.append(b)
            keep_s.append(float(sc))
    boxes = np.array(keep_b).reshape(-1, 4)
    kps, scores = detector.pose(frame, boxes)
    t2 = time.perf_counter()
    timings["detect"] += t1 - t0
    timings["pose"] += t2 - t1
    return [PersonDetection(b, k, s, sc) for b, k, s, sc in zip(boxes, kps, scores, keep_s)]


def camera_or_none(calib: Calibration) -> Camera3D | None:
    try:
        return Camera3D.from_calibration(calib)
    except CameraModelError:
        return None  # ball is still tracked in 2D and bounces are still placed; no 3D arcs or speed


def run_track(video: str, calib: Calibration, start: float = 0.0, end: float | None = None,
              out_video: str | None = None, db_path: str | None = None, cfg: TrackConfig | None = None,
              detector: PlayerDetector | None = None, progress: bool = True, frame_hook=None) -> dict:
    """frame_hook(frame_index, t, players, calib), if given, sees every frame's player tracks and the
    calibration in force (re-aligned after camera moves); evaluation uses it to score what the map shows."""
    cfg = cfg or TrackConfig()
    if detector is None:
        from .players import RtmlibDetector, court_player_roi

        det_roi = court_player_roi(calib) if cfg.crop_det else None
        detector = RtmlibDetector(cfg.mode, cfg.device, threads=cfg.threads, det_roi=det_roi)
    elif cfg.crop_det and hasattr(detector, "det_roi") and detector.det_roi is None:
        from .players import court_player_roi

        detector.det_roi = court_player_roi(calib)

    from .review import analyse, is_ball5, snap_to_lines

    aligned: dict[int, tuple] = {}  # id(re-based calibration) -> (it, the same aligned to the painted lines)

    review = None
    two_pass = is_ball5(cfg.ball_model)
    yuv_reader = None
    cap = None
    if cfg.use_yuv and not two_pass:
        from .yuv_source import YuvVideoReader

        try:
            probe = cv2.VideoCapture(video)
            if not probe.isOpened():
                raise FileNotFoundError(video)
            fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
            total = probe.get(cv2.CAP_PROP_FRAME_COUNT) / fps
            end = min(end if end is not None else total, total)
            first_frame = int(round(start * fps))
            n_frames = int((end - start) * fps)
            probe.release()
            yuv_reader = YuvVideoReader(video, start=start, duration=max(end - start, 0.1) + 0.5)
        except Exception:
            yuv_reader = None
    if yuv_reader is None:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise FileNotFoundError(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        end = min(end if end is not None else total, total)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        first_frame = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        n_frames = int((end - start) * fps)
    if two_pass:
        review = analyse(video, calib, start, end, cfg, detector, cfg.ball_model, progress=progress)
        n_frames = min(n_frames, len(review.status))
        calib = review.calibs[0]

    log = EventLog(db_path) if db_path else None
    sid = log.start_session(calib.court_id, fps, "offline",
                            {"video": Path(video).name, "start": start, "end": end, "detector": detector.name,
                             **asdict(cfg)}) if log else None
    sink = None
    tracker = CourtTracker(max_age_s=cfg.player_max_age_s)
    smoother = FixedLagSmoother()
    meters: dict[str, DistanceMeter] = defaultdict(DistanceMeter)
    slot_shots: Counter = Counter()
    scorekeeper = DoublesScorekeeper()
    rally_outcomes: list[dict] = []
    slot_track: dict[str, int] = {}
    player_buf: deque = deque()
    monitor = None
    cam_status = "steady"
    cam_every = max(1, int(round(cfg.camera_check_s * fps)))
    log_every = max(1, int(round(fps / cfg.log_hz)))
    timings: dict[str, float] = defaultdict(float)
    cues: Counter = Counter()
    camera_events = []
    active_calib = calib
    camera3d = camera_or_none(calib)
    if cfg.ball_model and str(cfg.ball_model).endswith(".pbm"):
        from .native import NativeMicroBallDetector

        thr = 0.65 if cfg.ball_threshold is None else cfg.ball_threshold
        ball_det = NativeMicroBallDetector(
            cfg.ball_model, threads=cfg.threads, threshold=thr, adaptive=cfg.ball_adaptive
        )
    elif two_pass:
        ball_det = None
    elif cfg.ball_model and cfg.ball_hybrid:
        thr = 0.7 if cfg.ball_threshold is None else cfg.ball_threshold
        ball_det = HybridBallDetector(BallDetector(), LearnedBallDetector(cfg.ball_model, cfg.device, threshold=thr))
    elif cfg.ball_model:
        thr = 0.7 if cfg.ball_threshold is None else cfg.ball_threshold
        ball_det = LearnedBallDetector(cfg.ball_model, cfg.device, threshold=thr)
    else:
        ball_det = BallDetector()
    if ball_det is not None:
        ball_det.set_roi(detection_roi(calib))
    ball_tr = BallTracker(calib, camera3d, drag_coeff=cfg.ball_drag_coeff)
    ball_seen = -1e9
    recent_contacts: list = []  # recent resolved hits & bounces for synced minimap rendering & plane fallback
    ball_path: list[tuple[float, np.ndarray]] = []  # recent ground track, for the court map
    player_paths: dict[str, list[tuple[float, np.ndarray]]] = defaultdict(list)
    ball_stats: Counter = Counter()
    render_buf: deque = deque()
    stat_buf: deque = deque()  # lightweight (t, seg_id, had_causal_3d) for honest look-ahead 3D coverage count
    try:
        onsets = OnsetDetector().detect(load_audio(video, start, end), start)
    except Exception:  # no audio track or no ffmpeg: contacts then come from vision alone
        onsets = []
    onset_times = np.array([o.t for o in onsets], dtype=np.float64)
    next_onset = 0
    fusion = ContactFusion(require_audio=bool(onsets))
    rallies = RallyTracker()
    contact_stats: Counter = Counter()

    def _on_rally_closed(closed) -> None:
        if closed is None:
            return
        hits_ev = [e for e in closed.events if e.kind == "hit"]
        srv_slot = hits_ev[0].slot if hits_ev else None
        last_hit = hits_ev[-1] if hits_ev else None
        trailing = [
            (float(e.court_xy[0]), float(e.court_xy[1]))
            for e in closed.events
            if e.kind == "bounce" and e.court_xy is not None and (last_hit is None or e.t > last_hit.t)
        ]
        last_xy = (
            (float(last_hit.court_xy[0]), float(last_hit.court_xy[1]))
            if (last_hit is not None and last_hit.court_xy is not None) else None
        )
        outcome = estimate_rally_outcome(last_hit.slot if last_hit else None, last_xy, trailing)
        snap = scorekeeper.on_rally_end(
            outcome.winner_team, server_slot=srv_slot, end_reason=outcome.end_reason, source=outcome.source
        )
        rally_outcomes.append({
            "start": round(closed.start, 2),
            "end": round(closed.end, 2),
            "hits": closed.hits,
            "bounces": closed.bounces,
            "winner_team": outcome.winner_team,
            "end_reason": outcome.end_reason,
            "callout": snap.callout,
        })
        if log:
            log.add_rally(
                sid, closed.start, closed.end, closed.hits, closed.bounces,
                winner_team=outcome.winner_team, outcome_source=outcome.source if outcome.winner_team else None,
                end_reason=outcome.end_reason,
            )

    def _record_contacts(contacts, now_t: float | None = None) -> None:
        nonlocal recent_contacts
        for c in contacts:
            contact_stats[f"{c.kind}_{c.source}"] += 1
            if c.kind == "hit" and c.slot:
                slot_shots[c.slot] += 1
            _on_rally_closed(rallies.on_contact(c))
            recent_contacts.append(c)
            if log:
                log.add_event(sid, c.t, "contact" if c.kind == "hit" else "bounce", slot=c.slot,
                              court_xy=c.court_xy, img_uv=c.uv, source=c.source,
                              extra={"speed_kmh_est": c.speed_kmh})
        if now_t is not None and len(recent_contacts) > 32:
            cutoff = now_t - cfg.lookahead_s - 4.0
            recent_contacts = [c for c in recent_contacts if c.t >= cutoff]

    def _resolve_ball_xyz(item_t: float, seg_id: int, uv, causal_xyz, item_cam3d) -> tuple[np.ndarray | None, bool]:
        """Use the mature fitted flight from the look-ahead window, else vertical-plane fallback between contacts."""
        if seg_id and seg_id in ball_tr.flights:
            xyz = ball_tr.flights[seg_id].position(item_t)
            if -0.5 < xyz[2] < 30.0:
                return xyz, False
        if causal_xyz is not None and -0.5 < causal_xyz[2] < 30.0:
            return causal_xyz, False
        if uv is not None and item_cam3d is not None and recent_contacts:
            prev_c = max((c for c in recent_contacts if c.t <= item_t and c.court_xy is not None and item_t - c.t <= 0.8),
                         key=lambda c: c.t, default=None)
            next_c = min((c for c in recent_contacts if c.t >= item_t and c.court_xy is not None and c.t - item_t <= 0.8),
                         key=lambda c: c.t, default=None)
            if prev_c is not None and next_c is not None:
                xyz = intersect_vertical_plane(uv, item_cam3d, prev_c.court_xy, next_c.court_xy)
                if xyz is not None:
                    return xyz, True
        return None, False

    def _emit_rendered(item, smoothed_players: dict[str, _SmoothedTrack]) -> None:
        nonlocal ball_path
        b_frame, item_t, item_calib, item_cam3d, c_status, b_raw, r_view = item
        t0 = time.perf_counter()
        uv, pred_uv, trail, causal_xyz, seg_id, kmh, fresh = b_raw
        # Look-ahead coasting confirmation: suppress coasted dots that happened AFTER the last
        # real detection of this flight (i.e. post-hit/post-bounce overshoots), keeping only
        # true mid-flight occlusion bridges where the ball resumed on the same segment.
        if review is None and uv is None and pred_uv is not None:
            last_det = ball_tr.seg_last_det_t.get(seg_id, -1e9)
            if item_t > last_det:
                pred_uv = None
        xyz, plane_est = _resolve_ball_xyz(item_t, seg_id, uv, causal_xyz, item_cam3d)
        on_map = xyz is not None and (uv is not None or pred_uv is not None)
        if on_map:
            if ball_path and np.linalg.norm(xyz[:2] - ball_path[-1][1]) > 5.0:
                ball_path = []
            ball_path = [b for b in ball_path if item_t - b[0] < 0.6] + [(item_t, xyz[:2].copy())]
        elif ball_path and item_t - ball_path[-1][0] > 0.15:
            ball_path = []
        bounces_now = [(c.court_xy, 1.0 - (item_t - c.t) / 3.0) for c in recent_contacts
                       if c.kind == "bounce" and c.court_xy is not None and 0.0 <= item_t - c.t < 3.0]
        pulses = {}
        for c in recent_contacts:
            if c.kind == "hit" and c.slot is not None and 0.0 <= item_t - c.t < 0.30:
                pulses[c.slot] = max(pulses.get(c.slot, 0.0), 1.0 - (item_t - c.t) / 0.30)
        p_view = {
            s: {
                "xy": tr.xy.copy(),
                "box": tr.box.copy() if tr.box is not None else None,
                "trail": [xy for _, xy in player_paths[s]],
                "coasting": tr.coasting(item_t),
            }
            for s, tr in smoothed_players.items()
        }
        dists = {s: m.total_ft * court.FT_TO_M for s, m in meters.items()}
        effort_view = {s: m.effort_summary(shots=slot_shots.get(s, 0)) for s, m in meters.items()}
        ball_view = {
            "uv": uv, "predicted_uv": pred_uv, "trail": trail,
            "xy": xyz[:2] if on_map else None,
            "z": float(xyz[2]) if on_map else None,
            "coasted": bool(plane_est or (uv is None and pred_uv is not None)),
            "map_trail": [xy for _, xy in ball_path],
            "kmh": kmh,
            "bounces": bounces_now,
            "hitter_pulses": pulses,
        }
        view = render_frame(b_frame, item_calib, p_view, dists, c_status, ball_view, r_view,
                            score=scorekeeper.state_dict(), effort=effort_view)
        timings["render"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        sink.write(view)
        timings["encode"] += time.perf_counter() - t0

    def _flush_outputs(up_to_t: float) -> None:
        while stat_buf and stat_buf[0][0] <= up_to_t:
            st_t, st_seg, st_uv, st_xyz, st_cam = stat_buf.popleft()
            xyz, _ = _resolve_ball_xyz(st_t, st_seg, st_uv, st_xyz, st_cam)
            if xyz is not None:
                ball_stats["frames_3d"] += 1
        while player_buf and player_buf[0][2] <= up_to_t:
            f_idx, i_local, pt, p_calib, p_snap = player_buf.popleft()
            t_sm = time.perf_counter()
            smoothed: dict[str, _SmoothedTrack] = {}
            for slot, (tid, raw_xy, last_upd, box) in p_snap.items():
                s_xy = smoother.smooth_at(slot, tid, pt, raw_xy)
                tr_s = _SmoothedTrack(tid, slot, s_xy, last_upd, box)
                smoothed[slot] = tr_s
                if slot_track.get(slot) != tid:
                    meters[slot].restart()  # a different track now holds this slot: no distance across the gap
                    player_paths[slot] = []
                    slot_track[slot] = tid
                if last_upd == pt:  # measured this frame; predictions alone never add distance
                    in_rally = (
                        (rallies.current is not None and rallies.current.start <= pt <= rallies.current.end + 1.0)
                        or any(r.start <= pt <= r.end for r in rallies.rallies[-2:])
                    )
                    meters[slot].add(s_xy, pt, in_rally=in_rally)
                if sink:
                    player_paths[slot] = [q for q in player_paths[slot] if pt - q[0] < 2.0] + [(pt, s_xy.copy())]
            if log and i_local % log_every == 0:
                for slot, tr_s in smoothed.items():
                    log.add_position(sid, pt, slot, float(tr_s.xy[0]), float(tr_s.xy[1]))
            if frame_hook is not None:
                frame_hook(f_idx, pt, smoothed, p_calib)
            timings["track"] += time.perf_counter() - t_sm
            if sink and render_buf and abs(render_buf[0][1] - pt) <= 1e-4:
                _emit_rendered(render_buf.popleft(), smoothed)

    frames = range(n_frames)
    if progress:
        from tqdm import tqdm

        frames = tqdm(frames, unit="f", desc="tracking")
    wall0 = time.perf_counter()
    done = 0
    for i in frames:
        t0 = time.perf_counter()
        yuv_frame = None
        if yuv_reader is not None:
            yuv_frame = yuv_reader.read()
            ok = yuv_frame is not None
            frame = None
        else:
            ok, frame = cap.read()
        timings["decode"] += time.perf_counter() - t0
        if not ok:
            break
        t = start + i / fps
        frame_w = yuv_frame.w if yuv_frame is not None else frame.shape[1]
        frame_h = yuv_frame.h if yuv_frame is not None else frame.shape[0]
        if sink is None and out_video:
            sink = VideoSink(out_video, fps, (frame_w, frame_h), video, start)

        cam_img = yuv_frame.y if yuv_frame is not None else frame
        t0 = time.perf_counter()
        if review is not None:
            if review.status[i] != cam_status:
                cam_status = review.status[i]
                info = next((e for e in review.camera_events if e["i"] == i), {"shift_px": 0.0, "inliers": 0})
                camera_events.append({"t": round(t, 2), "status": cam_status, "shift_px": round(info["shift_px"], 1),
                                      "inliers": info["inliers"]})
                if log:
                    log.add_event(sid, t, f"camera_{cam_status}", frame=i, source="vision",
                                  extra={"shift_px": info["shift_px"], "inliers": info["inliers"]})
            active_calib, camera3d = review.calibs[i], review.camera3d(i)
        elif monitor is None:
            monitor = CameraMotionMonitor(cam_img, calib)
        elif monitor.scene_changed(cam_img) or i % cam_every == 0:
            prev_calib = active_calib
            ignore = [tr.box for tr in tracker.players().values() if tr.box is not None]
            st = monitor.check(cam_img, ignore_boxes=ignore)
            if st.status != cam_status:
                camera_events.append({"t": round(t, 2), "status": st.status, "shift_px": round(st.shift_px, 1),
                                      "inliers": st.inliers})
                if log:
                    log.add_event(sid, t, f"camera_{st.status}", frame=i, source="vision",
                                  extra={"shift_px": st.shift_px, "inliers": st.inliers})
            cam_status = st.status
            active_calib = st.calib
            if cfg.snap_lines and st.status == "rebased":
                # Feature matching lands within several pixels; the painted lines settle the rest.
                if id(st.calib) not in aligned:
                    colour = frame if frame is not None else yuv_frame.to_bgr()
                    aligned = {id(st.calib): (st.calib, snap_to_lines(st.calib, colour)[0])}
                active_calib = aligned[id(st.calib)][1]
            if st.status == "lost":
                ball_det.reset()
            elif active_calib is not prev_calib:
                camera3d = camera_or_none(active_calib)
                ball_tr.set_geometry(active_calib, camera3d)
                new_roi = detection_roi(active_calib)
                if new_roi != ball_det.roi:
                    ball_det.set_roi(new_roi)
                if cfg.crop_det and hasattr(detector, "det_roi"):
                    from .players import court_player_roi

                    detector.det_roi = court_player_roi(active_calib)
        timings["camera"] += time.perf_counter() - t0

        measurements = None
        if i % cfg.det_every == 0 and cam_status != "lost":
            if frame is None:
                frame = yuv_frame.to_bgr()
            dets = (review.dets.get(i, []) if review is not None
                    else detect_players(frame, detector, active_calib, cfg, timings))
            t0 = time.perf_counter()
            measurements, c = measure(dets, active_calib, cfg, camera3d=camera3d, frame=frame)
            cues.update(c)
            timings["track"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        tracker.step(t, measurements, camera3d=camera3d)
        players = tracker.players()
        for slot, tr in players.items():
            smoother.push(slot, tr)
        player_buf.append((
            first_frame + i,
            i,
            t,
            active_calib if cam_status != "lost" else None,
            {
                s: (tr.id, tr.xy.copy(), tr.last_update, tr.box.copy() if tr.box is not None else None)
                for s, tr in players.items()
            },
        ))
        timings["track"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        audio_pop = False
        if onset_times.size:
            idx = int(np.searchsorted(onset_times, t))
            if (idx < onset_times.size and abs(onset_times[idx] - t) <= 0.05) or (
                idx > 0 and abs(onset_times[idx - 1] - t) <= 0.05
            ):
                audio_pop = True
        # Find nearest player's court position to the tracker's expected ball location for hitter anchoring.
        near_player_xy = None
        hint = ball_tr.search_hint(t)
        if hint is not None and hint[0] is not None and players:
            best_d = np.inf
            for tr in players.values():
                if tr.box is None:
                    continue
                h_box = max(float(tr.box[3] - tr.box[1]), 1.0)
                if tr.keypoints is not None and tr.kp_scores is not None:
                    ok_w = [k for k in (LEFT_WRIST, RIGHT_WRIST) if tr.kp_scores[k] >= cfg.kp_thr]
                    if ok_w:
                        d_w = float(np.min(np.linalg.norm(tr.keypoints[ok_w] - hint[0], axis=1))) / h_box
                        if d_w <= 0.65 and d_w < best_d:
                            best_d, near_player_xy = d_w, tr.xy.copy()
        head_boxes = [
            (float(tr.box[0] + 0.15 * (tr.box[2] - tr.box[0])), float(tr.box[1]),
             float(tr.box[2] - 0.15 * (tr.box[2] - tr.box[0])), float(tr.box[1] + 0.28 * (tr.box[3] - tr.box[1])))
            for tr in players.values() if tr.box is not None and not tr.coasting(t)
        ]
        ball_input = yuv_frame if (yuv_frame is not None and hasattr(ball_det, "push_yuv420p")) else (
            frame if frame is not None else yuv_frame.to_bgr()
        )
        if review is not None:
            bs = review.ball_state(i, t)
        else:
            bs = (detect_and_track(ball_det, ball_tr, ball_input, t, audio_pop=audio_pop, player_xy=near_player_xy,
                                   avoid_boxes=head_boxes)
                  if cam_status != "lost" else ball_tr.update(t, []))
        if bs.uv is not None:
            ball_seen = t
            ball_stats["frames_detected"] += 1
        if bs.uv is not None or bs.predicted_uv is not None:
            ball_stats["frames_tracked"] += 1  # detected, or coasting on a fitted arc
        stat_buf.append((t, bs.seg_id, bs.uv, bs.xyz, camera3d))
        for e in bs.events:  # raw direction changes, kept for evaluation; fusion decides what they were
            ball_stats["direction_changes"] += 1
            if log:
                log.add_event(sid, e.t, "ball_break", court_xy=e.court_xy, img_uv=e.uv, source="vision",
                              extra={"vision_kind": e.kind, "speed_kmh_est": e.speed_kmh})
        timings["ball"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        while next_onset < len(onsets) and onsets[next_onset].t <= t:
            fusion.add_onsets([onsets[next_onset]])
            next_onset += 1
        snaps = {}
        for slot, tr in players.items():
            if tr.box is None:
                continue
            wrists = np.zeros((0, 2))
            if tr.keypoints is not None and tr.kp_scores is not None:
                ok_w = [k for k in (LEFT_WRIST, RIGHT_WRIST) if tr.kp_scores[k] >= cfg.kp_thr]
                wrists = tr.keypoints[ok_w]
            snaps[slot] = PlayerSnapshot(tr.box, wrists, tr.xy.copy())
        fusion.add_frame(t, bs.uv if bs.uv is not None else bs.predicted_uv, snaps,
                         in_flight=bs.xyz is not None, ball_xy=bs.xyz[:2] if bs.xyz is not None else None)
        fusion.add_vision(bs.events)
        _record_contacts(fusion.resolve(t), t)
        _on_rally_closed(rallies.step(t))
        timings["fusion"] += time.perf_counter() - t0

        if sink:
            if frame is None:
                frame = yuv_frame.to_bgr()
            fresh = t - ball_seen < 0.1
            if rallies.current is not None:
                rally_view = {"hits": rallies.current.hits, "live": True}
            elif rallies.rallies:
                rally_view = {"hits": rallies.rallies[-1].hits, "live": False}
            else:
                rally_view = None
            ball_raw = (
                bs.uv.copy() if bs.uv is not None else None,
                bs.predicted_uv.copy() if bs.predicted_uv is not None else None,
                [p.copy() for p in bs.trail] if t - ball_seen < 0.3 else [],
                bs.xyz.copy() if bs.xyz is not None else None,
                bs.seg_id,
                bs.last_kmh,
                fresh,
            )
            render_buf.append((
                frame.copy(), t, active_calib, camera3d, cam_status, ball_raw, rally_view,
            ))
        _flush_outputs(t - cfg.lookahead_s)
        done += 1

    if done:
        t0 = time.perf_counter()
        _record_contacts(fusion.flush())
        _on_rally_closed(rallies.flush())
        timings["fusion"] += time.perf_counter() - t0
        _flush_outputs(float("inf"))

    wall = time.perf_counter() - wall0
    if cap is not None:
        cap.release()
    if yuv_reader is not None:
        yuv_reader.close()
    if sink:
        sink.close()
    derived_stats = None
    if log:
        log.end_session(sid)
        log.close()
        derived_stats = {k: v for k, v in analyze_db(db_path, sid).items()
                         if k not in ("session_id", "distance_m_est", "rallies")}

    if review is not None:
        for k, v in review.seconds.items():
            timings[k] += v
    per_frame_ms = {k: round(1000 * v / max(done, 1), 2) for k, v in timings.items()}
    analysis_ms = sum(v for k, v in per_frame_ms.items() if k not in ("render", "encode"))
    out = {
        "video": Path(video).name, "start": start, "end": round(start + done / fps, 2), "frames": done, "fps": fps,
        "detector": detector.name, "det_every": cfg.det_every,
        "ball_detector": Path(cfg.ball_model).name if cfg.ball_model else "classical",
        "distance_m_est": {s: round(m.total_ft * court.FT_TO_M, 1) for s, m in sorted(meters.items())},
        "distance_rejected_jumps": {s: m.rejected_jumps for s, m in sorted(meters.items())},
        "player_effort": {
            s: {**m.effort_summary(shots=slot_shots.get(s, 0)), "shots": slot_shots.get(s, 0)}
            for s, m in sorted(meters.items())
        },
        "score_est": scorekeeper.state_dict(),
        "ground_point_cues": dict(cues),
        "ball": {**dict(ball_stats),
                 "detected_share": round(ball_stats["frames_detected"] / max(done, 1), 3),
                 "tracked_share": round(ball_stats["frames_tracked"] / max(done, 1), 3),
                 "fitted_3d_share": round(ball_stats["frames_3d"] / max(done, 1), 3),
                 "camera_focal_px": round(camera3d.focal_px, 1) if camera3d else None,
                 "camera_position_ft": [round(v, 1) for v in camera3d.center] if camera3d else None},
        "contacts": {**dict(contact_stats), "audio_onsets": len(onsets)},
        "rallies": rally_outcomes,
        "camera_events": camera_events,
        "court_fit": [{"from_s": round(start + s.first / fps, 2), "to_s": round(start + s.last / fps, 2),
                       "aligned_to_lines": s.snapped, "line_error_px": round(s.line_px, 2) if s.line_px else None}
                      for s in review.spans] if review is not None else None,
        "ms_per_frame": per_frame_ms,
        "analysis_fps": round(1000 / analysis_ms, 1) if analysis_ms else None,
        "overall_fps": round(done / wall, 1) if wall else None,
        "session_id": sid,
    }
    if derived_stats is not None:
        out["stats"] = derived_stats
    return out
