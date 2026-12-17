"""Multi-player tracking in court space (feet), plus distance covered.

Tracking happens on the court plane rather than in pixels: four players in a 20 x 44 ft box with a
known maximum speed is an easy association problem there, and court distance is the same near and
far from the camera. Each track is a constant-velocity Kalman filter; detections are assigned with
the Hungarian algorithm inside a distance gate. Confirmed tracks hold one of four session slots
(P1-P4). When a track is lost and a new one appears, it takes the free slot whose last known
position is nearest, so a short occlusion doesn't create a "new player". No appearance features.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import court

SLOTS = ("P1", "P2", "P3", "P4")
_H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
_RTS_EYE4 = 1e-6 * np.eye(4)


def _hist_dist(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Bhattacharyya distance in [0, 1] between two normalized histograms (0 if either is absent)."""
    if a is None or b is None:
        return 0.0
    bc = float(np.sum(np.sqrt(np.maximum(a * b, 0.0))))
    return float(np.sqrt(max(0.0, 1.0 - min(bc, 1.0))))


@dataclass
class Measurement:
    xy: np.ndarray  # court feet
    sigma_ft: float  # isotropic fallback noise; used when cov is None
    box: np.ndarray | None = None
    cue: str = "box"
    keypoints: np.ndarray | None = None  # (17, 2) pixels, COCO order
    kp_scores: np.ndarray | None = None
    cov: np.ndarray | None = None  # (2, 2) anisotropic measurement covariance in court ft^2
    hist: np.ndarray | None = None  # in-session appearance histogram (discarded at session end)
    det_score: float = 1.0
    uv: np.ndarray | None = None  # image pixel of the ground/upper-body cue
    z_hip_obs: float | None = None  # observed personal hip height (ft) when ankles + hips both visible
    z_shoulder_obs: float | None = None  # observed personal shoulder height (ft) when ankles + shoulders visible

    def covariance(self) -> np.ndarray:
        return self.cov if self.cov is not None else np.eye(2) * (self.sigma_ft ** 2)


@dataclass
class Track:
    id: int
    x: np.ndarray  # [x, y, vx, vy]
    P: np.ndarray
    t: float
    last_update: float
    hits: int = 1
    confirmed: bool = False
    slot: str | None = None
    box: np.ndarray | None = None
    keypoints: np.ndarray | None = None
    kp_scores: np.ndarray | None = None
    last_measured_xy: np.ndarray | None = None
    hist: np.ndarray | None = None
    z_hip: float | None = None  # online-calibrated personal hip height (ft)
    z_shoulder: float | None = None  # online-calibrated personal shoulder height (ft)
    last_F: np.ndarray | None = None  # transition matrix used by the latest _predict (for RTS smoothing)
    last_x_pred: np.ndarray | None = None
    last_P_pred: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.last_measured_xy is None:
            self.last_measured_xy = self.x[:2].copy()

    @property
    def xy(self) -> np.ndarray:
        return self.x[:2]

    def coasting(self, t: float, max_fresh_s: float = 0.15) -> bool:
        return (t - self.last_update) > max_fresh_s


@dataclass
class _Slot:
    track_id: int | None = None
    last_xy: np.ndarray | None = None
    hist: np.ndarray | None = None
    z_hip: float | None = None
    z_shoulder: float | None = None


class CourtTracker:
    def __init__(self, max_players: int = 4, gate_ft: float = 5.0, confirm_hits: int = 3,
                 max_age_s: float = 0.8, tentative_age_s: float = 0.5, accel_sigma: float = 8.0,
                 reacquire_ft: float = 8.0, spawn_side_margin: float = 1.5, spawn_end_margin: float = 10.0,
                 coast_tau_s: float = 0.30, max_coast_speed: float = 18.0, maha_gate: float = 16.0,
                 high_score_thr: float = 0.3):
        self.max_players = max_players
        # New tracks start only near the lines (servers stand behind the baseline, so the end
        # margin is generous). Referees and ball crew beside the court never become players, but a
        # tracked player can still chase a wide ball outside this zone.
        self.spawn_side_margin = spawn_side_margin
        self.spawn_end_margin = spawn_end_margin
        self.gate_ft = gate_ft
        self.confirm_hits = confirm_hits
        self.max_age_s = max_age_s
        self.tentative_age_s = tentative_age_s
        self.accel_sigma = accel_sigma
        self.reacquire_ft = reacquire_ft
        self.coast_tau_s = coast_tau_s
        self.max_coast_speed = max_coast_speed
        self.maha_gate = maha_gate
        self.high_score_thr = high_score_thr
        self.tracks: list[Track] = []
        self.slots = {s: _Slot() for s in SLOTS[:max_players]}
        self._next_id = 1

    # --- Kalman --------------------------------------------------------------------------

    def _predict(self, tr: Track, t: float) -> None:
        dt = t - tr.t
        if dt <= 0:
            tr.last_F = np.eye(4)
            tr.last_x_pred = tr.x.copy()
            tr.last_P_pred = tr.P.copy()
            return
        coasting = (t - tr.last_update) > 0.08
        vel_scale = 1.0
        if coasting:
            # Damp velocity while occluded so a sprinting player doesn't rocket across the court.
            vel_scale = float(np.exp(-dt / self.coast_tau_s))
            spd = float(np.linalg.norm(tr.x[2:] * vel_scale))
            if spd > self.max_coast_speed:
                vel_scale *= self.max_coast_speed / spd
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt * vel_scale
        F[2, 2] = F[3, 3] = vel_scale
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        tr.x = F @ tr.x
        if coasting and tr.last_measured_xy is not None:
            # Never coast a player through the net.
            if tr.last_measured_xy[1] < court.NET_Y:
                tr.x[1] = min(tr.x[1], court.NET_Y - 0.5)
            else:
                tr.x[1] = max(tr.x[1], court.NET_Y + 0.5)
        tr.P = F @ tr.P @ F.T + G @ G.T * self.accel_sigma**2
        tr.last_F = F
        tr.last_x_pred = tr.x.copy()
        tr.last_P_pred = tr.P.copy()
        tr.t = t

    @staticmethod
    def _update(tr: Track, m: Measurement, camera3d=None) -> None:
        xy_meas = m.xy
        # When ankles are hidden behind the net/partner, re-project upper-body keypoints onto
        # this specific player's calibrated hip/shoulder height to eliminate step-jumps.
        if camera3d is not None and m.uv is not None:
            z_personal = (
                tr.z_hip if m.cue == "hips" else (tr.z_shoulder if m.cue == "shoulders" else None)
            )
            if z_personal is not None:
                cand_xy = camera3d.image_to_plane([m.uv], z_personal)[0]
                if np.all(np.isfinite(cand_xy)) and court.in_court(*cand_xy, side_margin=8.0, end_margin=16.0):
                    xy_meas = cand_xy
        R = m.covariance()
        S = _H @ tr.P @ _H.T + R
        K = tr.P @ _H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (xy_meas - _H @ tr.x)
        I_KH = np.eye(4) - K @ _H
        tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T  # Joseph form: guaranteed symmetric PSD
        tr.last_measured_xy = tr.xy.copy()
        if m.z_hip_obs is not None and 2.0 <= m.z_hip_obs <= 3.4:
            tr.z_hip = m.z_hip_obs if tr.z_hip is None else (0.90 * tr.z_hip + 0.10 * m.z_hip_obs)
        if m.z_shoulder_obs is not None and 3.2 <= m.z_shoulder_obs <= 5.2:
            tr.z_shoulder = m.z_shoulder_obs if tr.z_shoulder is None else (0.90 * tr.z_shoulder + 0.10 * m.z_shoulder_obs)
        if m.hist is not None:
            if tr.hist is None:
                tr.hist = m.hist.copy()
            else:
                h = 0.85 * tr.hist + 0.15 * m.hist
                s = float(h.sum())
                tr.hist = h / s if s > 0 else tr.hist

    # --- Step ----------------------------------------------------------------------------

    def step(self, t: float, measurements: list[Measurement] | None, camera3d=None) -> None:
        """Advance to time t. Pass None on frames where the detector didn't run."""
        for tr in self.tracks:
            self._predict(tr, t)
        if measurements is not None:
            unmatched_high = self._associate(t, measurements, camera3d=camera3d)
            for m in unmatched_high:
                if court.in_court(*m.xy, side_margin=self.spawn_side_margin, end_margin=self.spawn_end_margin):
                    self._spawn(t, m)
        self._confirm_and_assign()
        self._expire(t)

    def _pair_cost(self, t: float, tr: Track, m: Measurement, max_euclid: float) -> float:
        d = m.xy - tr.xy
        euclid = float(np.linalg.norm(d))
        # Allow a coasting track to reconnect to a player who walked/ran during a brief occlusion.
        age = max(0.0, t - tr.last_update)
        lim = min(max_euclid + 12.0 * age, 16.0)
        if euclid > lim:
            return 1e6
        S = _H @ tr.P @ _H.T + m.covariance()
        try:
            maha = float(d @ np.linalg.solve(S, d))
        except np.linalg.LinAlgError:
            maha = euclid**2
        if maha > self.maha_gate and euclid > min(self.gate_ft + 8.0 * age, 12.0):
            return 1e6
        # Prefer small Mahalanobis distance (naturally accounts for anisotropic far-court depth noise)
        # plus appearance similarity when histograms are present (prevents partner swaps on crossing).
        return float(np.sqrt(max(maha, 0.0))) + 0.35 * euclid + 4.5 * _hist_dist(tr.hist, m.hist)

    def _match_group(self, t: float, group: list[Track], ms: list[Measurement], indices: list[int],
                     max_euclid: float, camera3d=None) -> tuple[list[Track], list[int]]:
        if not group or not indices:
            return group, indices
        cost = np.array([[self._pair_cost(t, tr, ms[j], max_euclid) for j in indices] for tr in group])
        rows, cols = linear_sum_assignment(cost)
        used_m, used_tr = set(), set()
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e5:
                continue
            tr, m = group[r], ms[indices[c]]
            self._update(tr, m, camera3d=camera3d)
            tr.last_update, tr.hits, tr.box = t, tr.hits + 1, m.box
            tr.keypoints, tr.kp_scores = m.keypoints, m.kp_scores
            used_tr.add(r)
            used_m.add(indices[c])
        left_tr = [tr for r, tr in enumerate(group) if r not in used_tr]
        left_m = [j for j in indices if j not in used_m]
        return left_tr, left_m

    def _associate(self, t: float, ms: list[Measurement], camera3d=None) -> list[Measurement]:
        high = [j for j, m in enumerate(ms) if m.det_score >= self.high_score_thr]
        low = [j for j, m in enumerate(ms) if m.det_score < self.high_score_thr]
        confirmed = [tr for tr in self.tracks if tr.confirmed]
        tentative = [tr for tr in self.tracks if not tr.confirmed]
        # Stage 1: confirmed tracks pick from confident detections first (with anisotropic Mahalanobis gate).
        unmatched_conf, high = self._match_group(t, confirmed, ms, high, max_euclid=max(self.gate_ft, 7.5), camera3d=camera3d)
        # Stage 2 (ByteTrack): occluded confirmed tracks recover from low-score detections.
        if unmatched_conf and low:
            self._match_group(t, unmatched_conf, ms, low, max_euclid=self.gate_ft, camera3d=camera3d)
        # Stage 3: tentative tracks only match remaining confident detections.
        _, high = self._match_group(t, tentative, ms, high, max_euclid=self.gate_ft, camera3d=camera3d)
        return [ms[j] for j in high]

    def _spawn(self, t: float, m: Measurement) -> None:
        P = np.zeros((4, 4))
        P[:2, :2] = m.covariance()
        P[2, 2] = P[3, 3] = 25.0  # unknown velocity, up to ~5 ft/s
        x0 = np.array([*m.xy, 0.0, 0.0])
        z_h = m.z_hip_obs if (m.z_hip_obs is not None and 2.0 <= m.z_hip_obs <= 3.4) else None
        z_s = m.z_shoulder_obs if (m.z_shoulder_obs is not None and 3.2 <= m.z_shoulder_obs <= 5.2) else None
        self.tracks.append(Track(self._next_id, x0, P, t, t, box=m.box,
                                 keypoints=m.keypoints, kp_scores=m.kp_scores,
                                 last_measured_xy=m.xy.copy(), hist=m.hist.copy() if m.hist is not None else None,
                                 z_hip=z_h, z_shoulder=z_s,
                                 last_F=np.eye(4), last_x_pred=x0.copy(), last_P_pred=P.copy()))
        self._next_id += 1

    def _confirm_and_assign(self) -> None:
        """Give newly confirmed tracks a free slot, jointly (Hungarian), not first-come-first-served.

        Cost tiers, cheapest first: a released slot on the same side of the net whose last position
        is close (<= reacquire_ft); a released same-side slot further away; a never-used slot; a
        slot from the other end. Players only change ends between games, and which side of the net
        someone is on stays reliable even where the calibration is poor. If more tracks are ready
        than slots are free, the rest stay tentative: four players are already on court.
        """
        ready = [tr for tr in self.tracks if not tr.confirmed and tr.hits >= self.confirm_hits]
        free = [s for s, info in self.slots.items() if info.track_id is None]
        if not ready or not free:
            return
        # Near side first, then left to right, so a fresh session gets readable P1-P4 labels.
        ready.sort(key=lambda tr: (tr.x[1], tr.x[0]))
        cost = np.zeros((len(ready), len(free)))
        # Rank tracks left-to-right within each half so P1/P3 are left and P2/P4 are right,
        # while a lone player confirming on a half still claims P1 (near) or P3 (far) first.
        near_rank = {id(tr): k for k, tr in enumerate(t for t in ready if t.x[1] < court.NET_Y)}
        far_rank = {id(tr): k for k, tr in enumerate(t for t in ready if t.x[1] >= court.NET_Y)}
        for i, tr in enumerate(ready):
            x, y = tr.xy
            is_near = bool(y < court.NET_Y)
            # Ties go to whoever is inside the lines rather than standing well outside them.
            outside = max(0.0, -x, x - court.WIDTH_FT) + max(0.0, -y, y - court.LENGTH_FT)
            for j, s in enumerate(free):
                last = self.slots[s].last_xy
                if last is None:
                    # Canonical doubles semantics: P1/P2 belong to the near half (Team A),
                    # P3/P4 belong to the far half (Team B), left-to-right within each half.
                    slot_near = s in ("P1", "P2") if self.max_players == 4 else True
                    side_pen = 0.0 if (self.max_players != 4 or slot_near == is_near) else 1000.0
                    s_ord = 0 if s in ("P1", "P3") else 1
                    t_ord = near_rank[id(tr)] if is_near else far_rank[id(tr)]
                    cost[i, j] = 300.0 + side_pen + (t_ord - s_ord) ** 2 + 10.0 * outside
                    continue
                d = float(np.linalg.norm(last - tr.xy))
                h_dist = _hist_dist(self.slots[s].hist, tr.hist)
                app = 18.0 * h_dist
                if (last[1] < court.NET_Y) != is_near:
                    cost[i, j] = 1000.0 + d + app
                elif self.slots[s].hist is not None and tr.hist is not None:
                    # With appearance histograms, allow partners who switched sides (stacking or
                    # between-point cuts) to reacquire their true slot without a hard distance cliff.
                    cost[i, j] = d + app + (40.0 if d > 22.0 else 0.0)
                else:
                    cost[i, j] = d if d <= self.reacquire_ft else 200.0 + d
        # Doubles has two players per side. A third person confirming on one side is a bystander or a
        # duplicate, so it stays tentative. (Existing tracks may still cross, e.g. at a change of ends.)
        per_side = self.max_players // 2
        on_side = {True: 0, False: 0}
        for tr in self.tracks:
            if tr.confirmed:
                on_side[bool(tr.x[1] < court.NET_Y)] += 1
        rows, cols = linear_sum_assignment(cost)
        for r, c in sorted(zip(rows, cols), key=lambda rc: cost[rc]):
            tr, slot = ready[r], free[c]
            side = bool(tr.x[1] < court.NET_Y)
            if on_side[side] >= per_side:
                continue
            on_side[side] += 1
            tr.confirmed, tr.slot = True, slot
            self.slots[slot].track_id = tr.id
            if tr.z_hip is None and self.slots[slot].z_hip is not None:
                tr.z_hip = self.slots[slot].z_hip
            if tr.z_shoulder is None and self.slots[slot].z_shoulder is not None:
                tr.z_shoulder = self.slots[slot].z_shoulder

    def _expire(self, t: float) -> None:
        keep = []
        for tr in self.tracks:
            age = t - tr.last_update
            if tr.confirmed and age > self.max_age_s:
                self.slots[tr.slot].track_id = None
                self.slots[tr.slot].last_xy = (tr.last_measured_xy if tr.last_measured_xy is not None else tr.xy).copy()
                if tr.hist is not None:
                    self.slots[tr.slot].hist = tr.hist.copy()
                if tr.z_hip is not None:
                    self.slots[tr.slot].z_hip = tr.z_hip
                if tr.z_shoulder is not None:
                    self.slots[tr.slot].z_shoulder = tr.z_shoulder
            elif not tr.confirmed and age > self.tentative_age_s:
                pass
            else:
                keep.append(tr)
        self.tracks = keep

    def players(self) -> dict[str, Track]:
        """Confirmed tracks by slot."""
        out = {}
        for tr in self.tracks:
            if tr.confirmed:
                self.slots[tr.slot].last_xy = (tr.last_measured_xy if tr.last_measured_xy is not None else tr.xy).copy()
                if tr.hist is not None:
                    self.slots[tr.slot].hist = tr.hist.copy()
                if tr.z_hip is not None:
                    self.slots[tr.slot].z_hip = tr.z_hip
                if tr.z_shoulder is not None:
                    self.slots[tr.slot].z_shoulder = tr.z_shoulder
                out[tr.slot] = tr
        return out


@dataclass
class _SmoothStep:
    t: float
    F: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray


class FixedLagSmoother:
    """Rauch-Tung-Striebel (RTS) fixed-lag Kalman smoother over the look-ahead render window.

    Uses the exact `(F, x_pred, P_pred, x_filt, P_filt)` produced by `CourtTracker` to eliminate
    causal phase lag, interpolate across `det_every` skipped frames, and smoothly bridge brief
    player occlusions with ~0.04 ms/frame total CPU cost.
    """

    def __init__(self, max_len: int = 32):
        self.max_len = max_len
        self._buf: dict[str, tuple[int, deque[_SmoothStep]]] = {}

    def push(self, slot: str, tr: Track) -> None:
        entry = self._buf.get(slot)
        if entry is None or entry[0] != tr.id:
            dq: deque[_SmoothStep] = deque(maxlen=self.max_len)
            self._buf[slot] = (tr.id, dq)
        else:
            dq = entry[1]
        F = tr.last_F.copy() if tr.last_F is not None else np.eye(4)
        xp = tr.last_x_pred.copy() if tr.last_x_pred is not None else tr.x.copy()
        Pp = tr.last_P_pred.copy() if tr.last_P_pred is not None else tr.P.copy()
        dq.append(_SmoothStep(tr.t, F, xp, Pp, tr.x.copy(), tr.P.copy()))

    def smooth_at(self, slot: str, track_id: int, t: float, fallback_xy: np.ndarray) -> np.ndarray:
        """Return RTS-smoothed (x, y) at timestamp `t` using all buffered future steps for `track_id`."""
        entry = self._buf.get(slot)
        if entry is None or entry[0] != track_id or not entry[1]:
            return fallback_xy.copy()
        dq = entry[1]
        idx = -1
        for k, st in enumerate(dq):
            if abs(st.t - t) <= 1e-4:
                idx = k
                break
        if idx < 0:
            return fallback_xy.copy()
        xs = dq[-1].x_filt.copy()
        for k in range(len(dq) - 2, idx - 1, -1):
            st_k = dq[k]
            st_n = dq[k + 1]
            diff = xs - st_n.x_pred
            if not np.any(diff):
                xs = st_k.x_filt.copy()
                continue
            try:
                C = np.linalg.solve(st_n.P_pred + _RTS_EYE4, st_n.F @ st_k.P_filt).T
            except np.linalg.LinAlgError:
                return dq[idx].x_filt[:2].copy()
            xs = st_k.x_filt + C @ diff
        xy = xs[:2].copy()
        # Keep smoothed trajectory on the same side of the net if all filtered steps stayed on one side.
        ys_filt = [dq[k].x_filt[1] for k in range(idx, len(dq))]
        if all(y < court.NET_Y for y in ys_filt):
            xy[1] = min(xy[1], court.NET_Y - 0.5)
        elif all(y > court.NET_Y for y in ys_filt):
            xy[1] = max(xy[1], court.NET_Y + 0.5)
        # Drop steps strictly older than `t` once emitted.
        while dq and dq[0].t < t - 1e-4:
            dq.popleft()
        return xy


@dataclass
class DistanceMeter:
    """Distance covered from a smoothed position stream, with a deadband against jitter.

    Positions are first smoothed with an exponential moving average (`alpha` per sample), then
    distance is added only once the player has moved `deadband_ft` from the last anchor. Without
    both, a player standing still at the kitchen line accumulates feet of fake distance from
    detection noise. The cost is a small undercount of very slow shuffling; the evaluation measures
    both effects.
    """

    deadband_ft: float = 0.3
    alpha: float = 0.3
    max_speed_fps: float = 25.0  # faster than any player sprints: an identity or geometry glitch
    sprint_thr_mps: float = 3.0  # ~10 ft/s: high-intensity pickleball burst
    active_thr_mps: float = 0.6  # moving vs standing
    total_ft: float = 0.0
    active_ft: float = 0.0
    rejected_jumps: int = 0
    current_speed_mps: float = 0.0
    peak_speed_mps: float = 0.0
    sprint_count: int = 0
    accel_bursts: int = 0
    active_time_s: float = 0.0
    total_time_s: float = 0.0
    _smooth: np.ndarray | None = field(default=None, repr=False)
    _anchor: np.ndarray | None = field(default=None, repr=False)
    _last: tuple[float, np.ndarray] | None = field(default=None, repr=False)
    _vel_hist: deque = field(default_factory=lambda: deque(maxlen=12), repr=False)
    _prev_speed_mps: float = field(default=0.0, repr=False)
    _sprint_start_t: float | None = field(default=None, repr=False)
    _last_sprint_t: float = field(default=-1e9, repr=False)
    _last_accel_t: float = field(default=-1e9, repr=False)
    _cells: set = field(default_factory=set, repr=False)

    def restart(self) -> None:
        """Forget the anchor (e.g. the slot now follows a different track) without losing totals."""
        self._smooth = self._anchor = self._last = None
        self._vel_hist.clear()
        self.current_speed_mps = 0.0
        self._prev_speed_mps = 0.0
        self._sprint_start_t = None

    def add(self, xy: np.ndarray, t: float | None = None, in_rally: bool = False) -> float:
        xy = np.asarray(xy, dtype=np.float64)
        if t is not None and self._last is not None:
            dt = t - self._last[0]
            if dt > 0 and np.linalg.norm(xy - self._last[1]) / dt > self.max_speed_fps:
                self.rejected_jumps += 1
                self.restart()
        prev_t = self._last[0] if self._last is not None else None
        if t is not None:
            self._last = (t, xy.copy())
        if self._anchor is None:
            self._smooth, self._anchor = xy.copy(), xy.copy()
            if t is not None:
                self._vel_hist.append((t, self._smooth.copy()))
            self._cells.add((int(np.floor(xy[0] / 2.0)), int(np.floor(xy[1] / 2.0))))
            return self.total_ft
        self._smooth = self.alpha * xy + (1 - self.alpha) * self._smooth
        sxy = self._smooth
        self._cells.add((int(np.floor(sxy[0] / 2.0)), int(np.floor(sxy[1] / 2.0))))
        if t is not None:
            self._vel_hist.append((t, sxy.copy()))
            if prev_t is not None and 0.0 < (t - prev_t) <= 0.5:
                dt_step = t - prev_t
                self.total_time_s += dt_step
                # Estimate speed over a ~0.25 s window to suppress single-frame jitter.
                ref = self._vel_hist[0]
                for pt_t, pt_xy in reversed(self._vel_hist):
                    ref = (pt_t, pt_xy)
                    if t - pt_t >= 0.22:
                        break
                span = t - ref[0]
                if span >= 0.08:
                    spd = float(np.linalg.norm(sxy - ref[1]) / span * court.FT_TO_M)
                    spd = min(spd, self.max_speed_fps * court.FT_TO_M)
                    accel = (spd - self._prev_speed_mps) / max(dt_step, 0.03)
                    self.current_speed_mps = spd
                    if spd > self.peak_speed_mps and span >= 0.18:
                        self.peak_speed_mps = spd
                    if spd >= self.active_thr_mps:
                        self.active_time_s += dt_step
                    if spd >= self.sprint_thr_mps:
                        if self._sprint_start_t is None:
                            self._sprint_start_t = t
                        elif (t - self._sprint_start_t) >= 0.25 and (t - self._last_sprint_t) >= 1.0:
                            self.sprint_count += 1
                            self._last_sprint_t = t
                    else:
                        self._sprint_start_t = None
                    if accel >= 3.5 and spd >= 1.8 and (t - self._last_accel_t) >= 0.8:
                        self.accel_bursts += 1
                        self._last_accel_t = t
                    self._prev_speed_mps = spd
        step = float(np.linalg.norm(sxy - self._anchor))
        if step >= self.deadband_ft:
            self.total_ft += step
            if in_rally:
                self.active_ft += step
            self._anchor = sxy.copy()
        return self.total_ft

    @property
    def coverage_m2(self) -> float:
        """Approximate court area covered (2x2 ft grid cells visited, converted to m^2)."""
        return len(self._cells) * (2.0 * court.FT_TO_M) ** 2

    def effort_summary(self, shots: int = 0) -> dict:
        """Per-player movement & hustle summary (all values labelled as court estimates)."""
        dist_m = self.total_ft * court.FT_TO_M
        active_m = self.active_ft * court.FT_TO_M
        mins = max(self.total_time_s / 60.0, 1e-3)
        active_ratio = self.active_time_s / max(self.total_time_s, 1e-3)
        pace_m_per_min = dist_m / mins
        # Normalized 0-100 hustle/effort index combining movement pace, sprint bursts, active %, coverage & shot load.
        score = (
            min(pace_m_per_min / 65.0, 1.0) * 35.0
            + min(active_ratio / 0.65, 1.0) * 25.0
            + min((self.sprint_count / mins) / 6.0, 1.0) * 20.0
            + min(self.coverage_m2 / 28.0, 1.0) * 10.0
            + min((shots / mins) / 10.0, 1.0) * 10.0
        )
        return {
            "distance_m": round(dist_m, 1),
            "rally_distance_m": round(active_m, 1),
            "peak_speed_kmh": round(self.peak_speed_mps * 3.6, 1),
            "sprints": self.sprint_count,
            "accel_bursts": self.accel_bursts,
            "active_pct": round(active_ratio * 100.0, 1),
            "coverage_m2": round(self.coverage_m2, 1),
            "effort_index": int(round(np.clip(score, 0.0, 100.0))),
        }
