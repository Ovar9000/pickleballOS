"""3D ball path from one camera, solved as a chain of flights that share their end points.

Fitting each flight on its own means 6 unknowns from a fraction of a second of pixels: depth is poorly
determined and the ball jumps on the court map at every contact. But flights are not independent. The
ball leaves each contact from exactly where it arrived, and at a bounce it is on the ground, where
the court homography gives its position exactly.

So the unknowns here are the 3D *contact points* (and their times). Given two consecutive contacts,
gravity and drag, the flight between them is fully determined. That halves the unknowns, makes the
path continuous by construction, and lets every bounce fix the depth of the flights on both sides.

1. `segment`   splits the 2D track at velocity changes (dynamic programming over ballistic fits).
2. `solve`     decides bounce or hit for every contact, then refines the whole chain together.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import court
from .ball import G_FT
from .camera3d import Camera3D

BALL_R_FT = 0.12
REACH_FT = 3.0  # arm plus paddle, from between the feet to the ball
GROUND_TOL_FT = 0.3  # how well the calibrated ground plane matches the real one
DRAG = 0.015  # 1/ft; deceleration = DRAG * speed * velocity (matches TrackConfig.ball_drag_coeff)


@dataclass
class Contact:
    t: float
    xyz: np.ndarray
    kind: str  # "bounce" | "hit" | "end" (start or end of an observed run) | "knot" (path bends, no contact)


@dataclass
class Chain:
    contacts: list[Contact]
    rms_px: float
    seg_px: list[float] = field(default_factory=list)  # median miss per flight; one bad detection is no reason to drop it

    def position(self, t: float) -> np.ndarray | None:
        c = self.contacts
        if not c or not (c[0].t - 1e-6 <= t <= c[-1].t + 1e-6):
            return None
        k = min(max(int(np.searchsorted([x.t for x in c], t, side="right")) - 1, 0), len(c) - 2)
        X, _, _ = _flight(c[k].xyz[None], c[k + 1].xyz[None], np.array([c[k + 1].t - c[k].t]), np.array([t - c[k].t]))
        return X[0]

    def speed_kmh(self, t: float) -> float | None:
        """Average horizontal speed of the flight in progress at t."""
        c = self.contacts
        for a, b in zip(c, c[1:]):
            if a.t <= t <= b.t:
                return float(np.linalg.norm((b.xyz - a.xyz)[:2]) / max(b.t - a.t, 1e-3) * court.FT_TO_M * 3.6)
        return None


def _flight(p0, p1, T, tau):
    """Positions at tau of flights from p0 (tau=0) to p1 (tau=T); also start and end velocities. Vectorised.

    Air drag grows with the square of speed, so speed falls as v0 / (1 + a t) with a = DRAG * v0. Along a
    flight of length D that makes a T = exp(DRAG * D) - 1, and gravity integrates in closed form too.
    """
    T = np.maximum(T, 1e-3)
    dist = np.minimum(np.linalg.norm(p1 - p0, axis=1), 120.0)
    a = np.maximum(np.expm1(DRAG * dist) / T, 1e-2)

    def travel(x):  # distance covered per unit of starting speed
        return np.log(np.maximum(1.0 + a * x, 0.1)) / a

    def fall(x):  # height lost to gravity
        m = np.maximum(1.0 + a * x, 0.1)
        return G_FT * ((m**2 - 1.0) / 2.0 - np.log(m)) / (2.0 * a**2)

    LT, Lt = travel(T), travel(tau)
    v0 = (p1 - p0) / LT[:, None]
    v0[:, 2] += fall(T) / LT
    X = p0 + v0 * Lt[:, None]
    X[:, 2] -= fall(tau)
    slow = 1.0 + a * T
    v1 = v0 / slow[:, None]
    v1[:, 2] -= G_FT * (T + 0.5 * a * T**2) / slow
    return X, v0, v1


def segment(t: np.ndarray, uv_lin: np.ndarray, P: np.ndarray, sigma_px: float = 0.9, seg_cost: float = 18.0,
            max_s: float = 2.0, min_pts: int = 3) -> list[tuple[int, int]]:
    """Split one run of undistorted detections into ballistic flights: [(first, last), ...] inclusive."""
    n = len(t)
    if n < min_pts:
        return []
    mu = np.array([court.CENTER_X, court.NET_Y, 3.0, 0.0, 0.0, 4.0])
    prior = np.diag(1.0 / np.array([14.0, 24.0, 4.0, 35.0, 55.0, 22.0]) ** 2)
    depth = np.full(n, float(P[2] @ np.array([court.CENTER_X, court.NET_Y, 3.0, 1.0])))
    cuts: list[tuple[int, int]] = []
    for _ in range(2):  # second pass uses the depths found by the first for true pixel weights
        a = np.stack([P[0, :3] - uv_lin[:, :1] * P[2, :3], P[1, :3] - uv_lin[:, 1:] * P[2, :3]], 1)
        b = np.stack([P[0, 3] - uv_lin[:, 0] * P[2, 3], P[1, 3] - uv_lin[:, 1] * P[2, 3]], 1)
        w = 1.0 / (depth * sigma_px)
        cost = np.full(n + 1, np.inf)
        cost[0] = 0.0
        prev = np.zeros(n + 1, int)
        sols = {}
        for i in range(n - min_pts + 1):
            if not np.isfinite(cost[i]):
                continue
            m = int(np.searchsorted(t, t[i] + max_s))
            tau = t[i:m] - t[i]
            A = np.concatenate([a[i:m], a[i:m] * tau[:, None, None]], 2) * w[i:m, None, None]
            y = -(b[i:m] - 0.5 * G_FT * tau[:, None] ** 2 * a[i:m, :, 2]) * w[i:m, None]
            AA = np.cumsum(np.einsum("nki,nkj->nij", A, A), 0) + prior
            Ay = np.cumsum(np.einsum("nki,nk->ni", A, y), 0) + prior @ mu
            yy = np.cumsum((y**2).sum(1)) + mu @ prior @ mu
            x = np.linalg.solve(AA, Ay[..., None])[..., 0]
            sse = yy - np.einsum("ni,ni->n", x, Ay)
            tot = cost[i] + np.maximum(sse, 0) + seg_cost
            for j in range(min_pts - 1, m - i):
                e = i + j + 1
                if tot[j] < cost[e]:
                    cost[e], prev[e] = tot[j], i
                    sols[e] = x[j]
        e = n
        while e > 0 and not np.isfinite(cost[e]):
            e -= 1
        cuts = []
        while e > 0:
            i = int(prev[e])
            cuts.append((i, e - 1))
            tau = t[i:e] - t[i]
            X = sols[e][:3] + sols[e][3:] * tau[:, None]
            X[:, 2] -= 0.5 * G_FT * tau**2
            depth[i:e] = np.maximum(X @ P[2, :3] + P[2, 3], 2.0)
            e = i
        cuts.reverse()
    return cuts


class _Problem:
    """Least-squares over contact points for a run of flights."""

    def __init__(self, t, uv_lin, cuts, P, kinds, players=None, sigma_px=0.9):
        self.P, self.kinds, self.sigma = P, list(kinds), sigma_px
        self.t = np.concatenate([t[i:j + 1] for i, j in cuts])
        self.uv = np.concatenate([uv_lin[i:j + 1] for i, j in cuts])
        self.seg = np.concatenate([np.full(j - i + 1, k) for k, (i, j) in enumerate(cuts)])
        self.K = len(cuts)
        self.lo = np.array([t[cuts[0][0]]] + [t[a[1]] for a in cuts[:-1]] + [t[cuts[-1][1]]])
        self.hi = np.array([t[cuts[0][0]]] + [t[b[0]] for b in cuts[1:]] + [t[cuts[-1][1]]])
        self.players = players  # one (n, 2) array of court positions per contact, or None

    def unpack(self, q):
        X = q[:3 * (self.K + 1)].reshape(-1, 3)
        s = np.zeros(self.K + 1)
        s[1:-1] = q[3 * (self.K + 1):]
        return X, self.lo + (self.hi - self.lo) * (0.5 + 0.5 * np.sin(s))

    def project(self, X):
        h = X @ self.P[:, :3].T + self.P[:, 3]
        return h[:, :2] / np.maximum(h[:, 2:3], 0.5)

    def residuals(self, q):
        X, tc = self.unpack(q)
        k = self.seg
        T = np.diff(tc)
        pos, _, _ = _flight(X[k], X[k + 1], T[k], self.t - tc[k])
        r = (self.project(pos) - self.uv) / self.sigma
        d = np.linalg.norm(r, axis=1, keepdims=True)
        r = r * np.sqrt(np.where(d > 3.0, 6.0 * d - 9.0, d * d)) / np.maximum(d, 1e-9)  # Huber
        out = [r.ravel(), np.minimum(pos[:, 2] - BALL_R_FT, 0) / 0.15]
        _, v0, v1 = _flight(X[:-1], X[1:], T, T)
        out.append(np.maximum(np.linalg.norm(np.vstack([v0, v1]), axis=1) - 75.0, 0) / 8.0)
        # Weak: play happens over the court plus run-off.
        out.append(np.maximum(np.abs(X[:, 0] - court.CENTER_X) - 16.0, 0) / 3.0)
        out.append(np.maximum(np.abs(X[:, 1] - court.NET_Y) - 32.0, 0) / 4.0)
        z = np.empty(self.K + 1)
        phys = np.zeros((self.K + 1, 3))
        reach, low, turn = np.zeros((3, self.K + 1))
        for c, kind in enumerate(self.kinds):
            if kind == "bounce":
                z[c] = (X[c, 2] - BALL_R_FT) / GROUND_TOL_FT
                if 0 < c < self.K:  # keeps most of its horizontal speed and about 60% of its vertical speed
                    vi, vo = v1[c - 1], v0[c]
                    s = 3.0 + 0.2 * np.linalg.norm(vi[:2])
                    phys[c, :2] = (vo[:2] - 0.75 * vi[:2]) / s
                    phys[c, 2] = (vo[2] + 0.62 * vi[2]) / (2.0 + 0.2 * abs(vi[2]))
            else:
                z[c] = (X[c, 2] - 2.8) / (2.5 if kind == "hit" else 4.0)
                if kind == "hit":  # a paddle cannot get under a ball at ankle height
                    low[c] = max(1.0 - X[c, 2], 0.0) / 0.3
                    if 0 < c < self.K:  # and it sends the ball back over the net, not onwards
                        turn[c] = 2.0 / (1.0 + np.exp(-np.clip(v1[c - 1][1] * v0[c][1] / 40.0, -30, 30)))
                if kind == "hit" and self.players is not None and len(self.players[c]):
                    gap = np.linalg.norm(self.players[c] - X[c, :2], axis=1).min()
                    reach[c] = max(gap - REACH_FT, 0.0) / 0.8
        out += [z, phys.ravel(), reach, low, turn]
        return np.concatenate(out)

    def start(self):
        """Contact points on their camera rays, at the depth where the height is a plausible one."""
        X = []
        C = -np.linalg.solve(self.P[:, :3], self.P[:, 3])
        for c, kind in enumerate(self.kinds):
            near = []
            if c > 0:
                near.append(self.uv[self.seg == c - 1][-1])
            if c < self.K:
                near.append(self.uv[self.seg == c][0])
            d = np.linalg.solve(self.P[:, :3], np.append(np.mean(near, axis=0), 1.0))
            zc = BALL_R_FT if kind == "bounce" else 3.0
            s = (zc - C[2]) / d[2] if abs(d[2]) > 1e-9 else -1.0
            x = C + s * d
            if s <= 0 or not (-8 < x[0] < 28 and -14 < x[1] < 58):
                # Nearly horizontal ray: walk along it to the court's mid-line region instead.
                S = np.linspace(4, 70, 200)[:, None] * d / np.linalg.norm(d) * np.sign(self.P[2, :3] @ d)
                pts = C + S
                bad = (np.maximum(np.abs(pts[:, 0] - 10) - 12, 0) + np.maximum(np.abs(pts[:, 1] - 22) - 26, 0)
                       + np.maximum(-pts[:, 2], 0) * 3 + np.maximum(pts[:, 2] - 8, 0))
                x = pts[int(np.argmin(bad + 0.02 * np.abs(pts[:, 2] - 3.0)))]
            X.append(x)
        return np.concatenate([np.array(X).ravel(), np.zeros(self.K - 1)])

    def sparsity(self, m):
        from scipy.sparse import lil_matrix

        S = lil_matrix((m, 3 * (self.K + 1) + self.K - 1), dtype=int)
        n = len(self.t)

        def cols(k):  # parameters of flight k
            c = list(range(3 * k, 3 * k + 6))
            return c + [3 * (self.K + 1) + j - 1 for j in (k, k + 1) if 0 < j < self.K]

        for i, k in enumerate(self.seg):
            S[2 * i, cols(k)] = S[2 * i + 1, cols(k)] = 1
            S[2 * n + i, cols(k)] = 1
        o = 3 * n
        for k in range(self.K):
            S[o + k, cols(k)] = S[o + self.K + k, cols(k)] = 1
        o += 2 * self.K
        for c in range(self.K + 1):
            for b in range(2):
                S[o + b * (self.K + 1) + c, 3 * c + b] = 1
            S[o + 2 * (self.K + 1) + c, 3 * c + 2] = 1
            nb = sorted({j for k in (c - 1, c) if 0 <= k < self.K for j in cols(k)})
            for b in range(3):
                S[o + 3 * (self.K + 1) + 3 * c + b, nb] = 1
            S[o + 6 * (self.K + 1) + c, [3 * c, 3 * c + 1]] = 1
            S[o + 7 * (self.K + 1) + c, 3 * c + 2] = 1
            S[o + 8 * (self.K + 1) + c, nb] = 1
        return S

    def solve(self, q0=None, nfev=40):
        from scipy.optimize import least_squares

        q0 = self.start() if q0 is None else q0
        r0 = self.residuals(q0)
        kw = {"jac_sparsity": self.sparsity(len(r0))} if self.K > 4 else {}
        sol = least_squares(self.residuals, q0, method="trf", x_scale=np.concatenate([np.full(3 * (self.K + 1), 2.0), np.full(self.K - 1, 0.5)]),
                            max_nfev=nfev, ftol=1e-4, xtol=1e-4, **kw)
        return sol.x, 2 * sol.cost

    def reprojection(self, q):
        X, tc = self.unpack(q)
        k = self.seg
        pos, _, _ = _flight(X[k], X[k + 1], np.diff(tc)[k], self.t - tc[k])
        return np.linalg.norm(self.project(pos) - self.uv, axis=1)


def _judge(t, uv_lin, a, b, P, near, sigma):
    """Cost and contact points of flights a and b meeting in a bounce, and in a hit."""
    cost, sol = {}, {}
    for k in ("bounce", "hit"):
        pr = _Problem(t, uv_lin, [a, b], P, ["end", k, "end"], near, sigma)
        q, cost[k] = pr.solve(nfev=25)
        sol[k] = pr.unpack(q)[0]
    return cost, sol


def noise_px(t: np.ndarray, uv: np.ndarray) -> float:
    """Detection noise estimated from the track itself: third differences cancel any smooth flight."""
    ok = np.ptp(np.stack([t[i:len(t) - 3 + i] for i in range(4)]), axis=0) < 3.6 * np.median(np.diff(t)) if len(t) > 8 else None
    if ok is None or ok.sum() < 6:
        return 0.9
    d3 = np.diff(uv, n=3, axis=0)[ok]
    return float(np.clip(1.4826 * np.median(np.abs(d3)) / np.sqrt(20.0), 0.6, 3.0))


def solve(t, uv, camera: Camera3D, players_at=None, force: dict[int, str] | None = None,
          cuts: list[tuple[int, int]] | None = None, bounce_bias: float = 0.0,
          contact_cost: float = 14.0) -> Chain | None:
    """Solve one run of detections (times t in s, observed pixels uv).

    `players_at(t, ball_uv)`, if given, returns the court positions (n, 2) of the players who could be touching
    the ball at that moment. A hit is then expected within reach of one of them, which settles its depth.
    """
    t = np.asarray(t, float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    uv_lin = camera.undistort(uv)
    P = camera.P
    if P[2] @ np.array([court.CENTER_X, court.NET_Y, 0, 1.0]) < 0:
        P = -P
    sigma = noise_px(t, uv_lin)
    cuts = segment(t, uv_lin, P, sigma) if cuts is None else cuts
    if not cuts:
        return None
    cuts = [tuple(c) for c in cuts]

    def near_at(x):
        if players_at is None:
            return np.zeros((0, 2))
        return np.asarray(players_at(x, uv[int(np.argmin(np.abs(t - x)))])).reshape(-1, 2)

    # For every contact, solve the flights around it three ways and keep the cheapest story: no contact
    # at all (one flight with drag explains both sides), a bounce, or a hit.
    kinds, starts, c = ["end"], [], 1
    while c < len(cuts):
        a, b = cuts[c - 1], cuts[c]
        near = [near_at(t[a[0]]), near_at(0.5 * (t[a[1]] + t[b[0]])), near_at(t[b[1]])]
        cost, sol = _judge(t, uv_lin, a, b, P, near, sigma)
        if min(cost.values()) > 6.0 * (b[1] - a[0] + 1):  # poor fit: the boundary may be off by a frame or two
            for d in (-2, -1, 1, 2):
                a2, b2 = (a[0], a[1] + d), (b[0] + d, b[1])
                if a2[1] - a2[0] < 1 or b2[1] - b2[0] < 1:
                    continue
                c2, s2 = _judge(t, uv_lin, a2, b2, P, near, sigma)
                if min(c2.values()) < 0.7 * min(cost.values()):
                    cost, sol = c2, s2
                    cuts[c - 1], cuts[c] = a2, b2
            a, b = cuts[c - 1], cuts[c]
        cost["bounce"] += bounce_bias
        if t[b[1]] - t[a[0]] <= 2.5 and not (force and c in force):
            one = _Problem(t, uv_lin, [(a[0], b[1])], P, ["end", "end"], None, sigma).solve(nfev=25)[1]
            if one < min(cost.values()) + contact_cost:
                cuts[c - 1:c + 1] = [(a[0], b[1])]
                if c > 1:  # the flight before changed: judge the previous contact again
                    kinds.pop()
                    starts.pop()
                    c -= 1
                continue
        kinds.append(force[c] if force and c in force else min(cost, key=cost.get))
        starts.append(sol[kinds[-1]])
        c += 1
    K = len(cuts)
    kinds.append("end")
    tm = [t[cuts[0][0]]] + [0.5 * (t[a[1]] + t[b[0]]) for a, b in zip(cuts, cuts[1:])] + [t[cuts[-1][1]]]
    near = [near_at(x) for x in tm] if players_at is not None else None
    pr = _Problem(t, uv_lin, cuts, P, kinds, near, sigma)
    q0 = pr.start()
    if starts:  # every contact was already solved with its neighbours: start there, not from a guess
        warm = np.vstack([starts[0][0]] + [x[1] for x in starts] + [starts[-1][2]])
        q0[: warm.size] = warm.ravel()
    q, _ = pr.solve(q0, nfev=80)
    X, tc = pr.unpack(q)
    e = pr.reprojection(q)
    _, v0, v1 = _flight(X[:-1], X[1:], np.diff(tc), np.diff(tc))
    for c in range(1, K):  # spin bends a path without anyone touching the ball
        if kinds[c] == "hit" and np.linalg.norm(v0[c] - v1[c - 1]) < MIN_STROKE_FT_S:
            kinds[c] = "knot"
    return Chain([Contact(float(a), x.copy(), k) for a, x, k in zip(tc, X, kinds)], float(np.sqrt(np.mean(e**2))),
                 [float(np.median(e[pr.seg == k])) for k in range(K)])


MIN_STROKE_FT_S = 10.0  # a smaller change of velocity is not a stroke
MAX_FLIGHT_PX = 3.0  # a flight that typically misses its own detections by more than this is not shown


def in_flight(track: dict[int, tuple], live_px: float = 2.0, min_frames: int = 10) -> list[list[int]]:
    """Frames of a 2D track where the ball is flying, as runs. Rolling and carried balls are left out."""
    from .balltrack2d import liveness

    live = liveness(track)
    fs = sorted(track)
    runs: list[list[int]] = []
    for f in fs:
        if runs and f - runs[-1][-1] <= 8:
            runs[-1].append(f)
        else:
            runs.append([f])
    out = []
    for r in runs:
        dead = np.array([live[f] < live_px for f in r])
        edge = np.flatnonzero(np.diff(np.concatenate([[0], dead.astype(int), [0]])))
        for a, b in zip(edge[::2], edge[1::2]):
            if b - a < min_frames:  # a fast, flat shot bends little for a moment
                dead[a:b] = False
        edge = np.flatnonzero(np.diff(np.concatenate([[0], (~dead).astype(int), [0]])))
        out += [r[a:b] for a, b in zip(edge[::2], edge[1::2]) if b - a >= 8]
    return out


@dataclass
class BallPath3D:
    """The ball in court coordinates over a whole clip: chains of flights, with gaps where it was not flying."""

    chains: list[Chain]

    def __post_init__(self):
        self.chains.sort(key=lambda c: c.contacts[0].t)
        self._starts = [c.contacts[0].t for c in self.chains]

    def chain_at(self, t: float) -> Chain | None:
        k = int(np.searchsorted(self._starts, t + 1e-6, side="right")) - 1
        return self.chains[k] if k >= 0 and t <= self.chains[k].contacts[-1].t + 1e-6 else None

    def position(self, t: float) -> np.ndarray | None:
        c = self.chain_at(t)
        return c.position(t) if c else None

    def speed_kmh(self, t: float) -> float | None:
        c = self.chain_at(t)
        return c.speed_kmh(t) if c else None

    def returned(self, c: Contact, min_ft_s: float = 12.0) -> bool:
        """Whether the ball came in and went back out along the court at playing speed (a real stroke)."""
        dt = 0.05
        a, b, d = (self.position(c.t + x) for x in (-dt, 0.0, dt))
        if a is None or b is None or d is None:
            return False
        vin, vout = (b[1] - a[1]) / dt, (d[1] - b[1]) / dt
        return vin * vout < 0 and max(abs(vin), abs(vout)) >= min_ft_s

    @property
    def contacts(self) -> list[Contact]:
        return [k for c in self.chains for k in c.contacts if k.kind in ("bounce", "hit")]


def reachable(players: list[tuple[np.ndarray, np.ndarray]], ball_uv, reach: float = 0.45) -> np.ndarray:
    """Court positions of the players [(court_xy, box)] whose image box is within paddle reach of the ball."""
    out = []
    for xy, box in players:
        dx = max(box[0] - ball_uv[0], 0.0, ball_uv[0] - box[2])
        dy = max(box[1] - ball_uv[1], 0.0, ball_uv[1] - box[3])
        if np.hypot(dx, dy) <= reach * (box[3] - box[1]):
            out.append(np.asarray(xy, float)[:2])
    return np.array(out).reshape(-1, 2)


def solve_track(track: dict[int, tuple], fps: float, camera_at, players_at=None) -> BallPath3D:
    """3D path for a 2D track {frame: (u, v, ...)}. `camera_at(frame)` -> Camera3D or None.

    Flights that miss their own detections (a carried ball, a wrong object, a cut) are dropped and what
    lies on either side is solved again, so they cannot pull a good flight off its path.
    """
    todo: list[tuple[list[int], int]] = []
    for run in in_flight(track):
        a = 0
        for i in range(1, len(run) + 1):  # never solve across a camera change
            if i == len(run) or camera_at(run[i]) is not camera_at(run[a]):
                todo.append((run[a:i], 0))
                a = i
    chains = []
    while todo:
        run, depth = todo.pop()
        cam = camera_at(run[0])
        if cam is None or len(run) < 5:
            continue
        t = np.array(run) / fps
        ch = solve(t, np.array([track[f][:2] for f in run]), cam, players_at)
        if ch is None:
            continue
        bad = [k for k, e in enumerate(ch.seg_px) if e > MAX_FLIGHT_PX]
        if not bad:
            chains.append(ch)
            continue
        if depth >= 3:
            continue
        if len(bad) == len(ch.seg_px) and len(bad) <= 2:
            continue
        keep: list[int] = []
        for f, x in zip(run, t):
            k = min(max(int(np.searchsorted([c.t for c in ch.contacts], x, side="right")) - 1, 0), len(ch.seg_px) - 1)
            if k in bad:
                if keep:
                    todo.append((keep, depth + 1))
                keep = []
            else:
                keep.append(f)
        if keep:
            todo.append((keep, depth + 1))
    return BallPath3D(chains)
