"""Multi-player tracking in court space (feet), plus distance covered.

Tracking happens on the court plane rather than in pixels: four players in a 20 x 44 ft box with a
known maximum speed is an easy association problem there, and court distance is the same near and
far from the camera. Each track is a constant-velocity Kalman filter; detections are assigned with
the Hungarian algorithm inside a distance gate. Confirmed tracks hold one of four session slots
(P1-P4). When a track is lost and a new one appears, it takes the free slot whose last known
position is nearest, so a short occlusion doesn't create a "new player". No appearance features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import court

SLOTS = ("P1", "P2", "P3", "P4")
_H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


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
            return
        coasting = (t - tr.last_update) > 0.08
        if coasting:
            # Damp velocity while occluded so a sprinting player doesn't rocket across the court.
            decay = float(np.exp(-dt / self.coast_tau_s))
            tr.x[2:] *= decay
            spd = float(np.linalg.norm(tr.x[2:]))
            if spd > self.max_coast_speed:
                tr.x[2:] *= self.max_coast_speed / spd
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        tr.x = F @ tr.x
        if coasting and tr.last_measured_xy is not None:
            # Never coast a player through the net.
            if tr.last_measured_xy[1] < court.NET_Y:
                tr.x[1] = min(tr.x[1], court.NET_Y - 0.5)
            else:
                tr.x[1] = max(tr.x[1], court.NET_Y + 0.5)
        tr.P = F @ tr.P @ F.T + G @ G.T * self.accel_sigma**2
        tr.t = t

    @staticmethod
    def _update(tr: Track, m: Measurement) -> None:
        R = m.covariance()
        S = _H @ tr.P @ _H.T + R
        K = tr.P @ _H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (m.xy - _H @ tr.x)
        I_KH = np.eye(4) - K @ _H
        tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T  # Joseph form: guaranteed symmetric PSD
        tr.last_measured_xy = tr.xy.copy()
        if m.hist is not None:
            if tr.hist is None:
                tr.hist = m.hist.copy()
            else:
                h = 0.85 * tr.hist + 0.15 * m.hist
                s = float(h.sum())
                tr.hist = h / s if s > 0 else tr.hist

    # --- Step ----------------------------------------------------------------------------

    def step(self, t: float, measurements: list[Measurement] | None) -> None:
        """Advance to time t. Pass None on frames where the detector didn't run."""
        for tr in self.tracks:
            self._predict(tr, t)
        if measurements is not None:
            unmatched_high = self._associate(t, measurements)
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
        # plus appearance similarity when histograms are present.
        return float(np.sqrt(max(maha, 0.0))) + 0.35 * euclid + 2.5 * _hist_dist(tr.hist, m.hist)

    def _match_group(self, t: float, group: list[Track], ms: list[Measurement], indices: list[int],
                     max_euclid: float) -> tuple[list[Track], list[int]]:
        if not group or not indices:
            return group, indices
        cost = np.array([[self._pair_cost(t, tr, ms[j], max_euclid) for j in indices] for tr in group])
        rows, cols = linear_sum_assignment(cost)
        used_m, used_tr = set(), set()
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e5:
                continue
            tr, m = group[r], ms[indices[c]]
            self._update(tr, m)
            tr.last_update, tr.hits, tr.box = t, tr.hits + 1, m.box
            tr.keypoints, tr.kp_scores = m.keypoints, m.kp_scores
            used_tr.add(r)
            used_m.add(indices[c])
        left_tr = [tr for r, tr in enumerate(group) if r not in used_tr]
        left_m = [j for j in indices if j not in used_m]
        return left_tr, left_m

    def _associate(self, t: float, ms: list[Measurement]) -> list[Measurement]:
        high = [j for j, m in enumerate(ms) if m.det_score >= self.high_score_thr]
        low = [j for j, m in enumerate(ms) if m.det_score < self.high_score_thr]
        confirmed = [tr for tr in self.tracks if tr.confirmed]
        tentative = [tr for tr in self.tracks if not tr.confirmed]
        # Stage 1: confirmed tracks pick from confident detections first (with anisotropic Mahalanobis gate).
        unmatched_conf, high = self._match_group(t, confirmed, ms, high, max_euclid=max(self.gate_ft, 7.5))
        # Stage 2 (ByteTrack): occluded confirmed tracks recover from low-score detections.
        if unmatched_conf and low:
            self._match_group(t, unmatched_conf, ms, low, max_euclid=self.gate_ft)
        # Stage 3: tentative tracks only match remaining confident detections.
        _, high = self._match_group(t, tentative, ms, high, max_euclid=self.gate_ft)
        return [ms[j] for j in high]

    def _spawn(self, t: float, m: Measurement) -> None:
        P = np.zeros((4, 4))
        P[:2, :2] = m.covariance()
        P[2, 2] = P[3, 3] = 25.0  # unknown velocity, up to ~5 ft/s
        self.tracks.append(Track(self._next_id, np.array([*m.xy, 0.0, 0.0]), P, t, t, box=m.box,
                                 keypoints=m.keypoints, kp_scores=m.kp_scores,
                                 last_measured_xy=m.xy.copy(), hist=m.hist.copy() if m.hist is not None else None))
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
        for i, tr in enumerate(ready):
            x, y = tr.xy
            # Ties go to whoever is inside the lines rather than standing well outside them.
            outside = max(0.0, -x, x - court.WIDTH_FT) + max(0.0, -y, y - court.LENGTH_FT)
            for j, s in enumerate(free):
                last = self.slots[s].last_xy
                if last is None:
                    cost[i, j] = 300.0 + (i - j) ** 2 + 10.0 * outside
                    continue
                d = float(np.linalg.norm(last - tr.xy))
                app = 4.0 * _hist_dist(self.slots[s].hist, tr.hist)
                if (last[1] < court.NET_Y) != (tr.x[1] < court.NET_Y):
                    cost[i, j] = 1000.0 + d + app
                else:
                    cost[i, j] = (d + app) if d <= self.reacquire_ft else 200.0 + d + app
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

    def _expire(self, t: float) -> None:
        keep = []
        for tr in self.tracks:
            age = t - tr.last_update
            if tr.confirmed and age > self.max_age_s:
                self.slots[tr.slot].track_id = None
                self.slots[tr.slot].last_xy = (tr.last_measured_xy if tr.last_measured_xy is not None else tr.xy).copy()
                if tr.hist is not None:
                    self.slots[tr.slot].hist = tr.hist.copy()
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
                out[tr.slot] = tr
        return out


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
    total_ft: float = 0.0
    rejected_jumps: int = 0
    _smooth: np.ndarray | None = field(default=None, repr=False)
    _anchor: np.ndarray | None = field(default=None, repr=False)
    _last: tuple[float, np.ndarray] | None = field(default=None, repr=False)

    def restart(self) -> None:
        """Forget the anchor (e.g. the slot now follows a different track) without losing the total."""
        self._smooth = self._anchor = self._last = None

    def add(self, xy: np.ndarray, t: float | None = None) -> float:
        xy = np.asarray(xy, dtype=np.float64)
        if t is not None and self._last is not None:
            dt = t - self._last[0]
            if dt > 0 and np.linalg.norm(xy - self._last[1]) / dt > self.max_speed_fps:
                self.rejected_jumps += 1
                self.restart()
        if t is not None:
            self._last = (t, xy.copy())
        if self._anchor is None:
            self._smooth, self._anchor = xy.copy(), xy.copy()
            return self.total_ft
        self._smooth = self.alpha * xy + (1 - self.alpha) * self._smooth
        xy = self._smooth
        step = float(np.linalg.norm(xy - self._anchor))
        if step >= self.deadband_ft:
            self.total_ft += step
            self._anchor = xy.copy()
        return self.total_ft
