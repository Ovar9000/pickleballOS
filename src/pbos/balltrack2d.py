"""Pick the ball's path through detector candidates with look-ahead (Viterbi over whole windows).

A frame-by-frame tracker has to commit to one blob immediately and can only undo that later. Here
every candidate of every frame is a node and the best-scoring *path* wins, so a brief false peak
or a ball on the next court loses to the path that explains the most evidence. Motion is judged by the
change of velocity, not by distance: a fast ball is fine, a jittering one is not. A paddle contact or
bounce costs a fixed amount, however sharp it is.
"""

from __future__ import annotations

import bisect

import numpy as np


def link(cands: dict[int, list], f0: int, f1: int, miss_cost: float = 1.0, max_gap: int = 8,
         max_speed_px: float = 95.0, accel_px: float = 5.0, break_cost: float = 2.2, start_cost: float = 3.5,
         p_floor: float = 0.05, scale=None) -> dict[int, tuple[float, float, float]]:
    """{frame: (u, v, p)} for the best ball path(s) over frames [f0, f1].

    `cands[frame]` is a list of (p, u, v). `scale(u, v)` optionally gives the local size of things in the
    image relative to mid-court, so near balls may move more pixels per frame than far ones.
    """
    nodes = []  # (frame, u, v, p)
    first = {}
    for f in range(f0, f1 + 1):
        first[f] = len(nodes)
        nodes += [(f, u, v, p) for p, u, v in cands.get(f, ())[:6] if p >= p_floor]
    first[f1 + 1] = len(nodes)
    if not nodes:
        return {}
    N = len(nodes)
    fr = np.array([n[0] for n in nodes])
    uv = np.array([n[1:3] for n in nodes])
    p = np.clip(np.array([n[3] for n in nodes]), 1e-3, 1 - 1e-3)
    # Evidence for "ball here" against "no ball / not seen": positive above p of about 0.27.
    gain = np.clip(np.log(p / (1 - p)) + 1.0, -2.5, 4.0)
    sc = np.ones(N) if scale is None else np.array([scale(u, v) for u, v in uv])
    sg = np.maximum(sc, 0.6)
    # Second-order state: the best score ending at node j having come from node i, for every edge (i, j).
    # Up to E edges are kept per node, in padded arrays; an empty slot scores -inf.
    E = 12
    best = gain - start_cost
    back = np.full(N, -1)
    e_from = np.full((N, E), -1)
    e_score = np.full((N, E), -np.inf)
    e_back = np.full((N, E), -1)
    e_vel = np.zeros((N, E, 2))
    # First frame and length of the path behind every edge, so that paths need not be traced to be compared.
    begin, size = fr.copy(), np.ones(N, int)
    e_begin, e_size = np.zeros((N, E), int), np.zeros((N, E), int)
    for j in range(N):
        f = fr[j]
        i0, i1 = first[max(f - max_gap - 1, f0)], first[f]
        if i1 <= i0:
            continue
        dt = (f - fr[i0:i1]).astype(float)
        d = uv[j] - uv[i0:i1]
        src = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) <= max_speed_px * dt * sg[i0:i1] + 6.0)
        if not len(src):
            continue
        vel = d[src] / dt[src, None]
        i = src + i0
        a2 = ((vel[:, None] - e_vel[i]) ** 2).sum(2) / (accel_px * sg[i, None]) ** 2
        c = e_score[i] - np.minimum(0.5 * a2, break_cost)
        bk = np.argmax(c, axis=1)
        score = c[np.arange(len(i)), bk]
        fresh = gain[i] - start_cost
        bk = np.where(score > fresh, bk, -1)
        bg = np.where(bk >= 0, e_begin[i, bk], fr[i])
        sz = np.where(bk >= 0, e_size[i, bk], 1) + 1
        score = np.maximum(score, fresh) + gain[j] - miss_cost * (dt[src] - 1)
        if len(src) > E:  # hopeless edges are never used later
            keep = np.argsort(-score)[:E]
            i, score, bk, vel, bg, sz = i[keep], score[keep], bk[keep], vel[keep], bg[keep], sz[keep]
        m = len(i)
        e_from[j, :m], e_score[j, :m], e_back[j, :m], e_vel[j, :m] = i, score, bk, vel
        e_begin[j, :m], e_size[j, :m] = bg, sz
        k = int(np.argmax(score))
        if score[k] > best[j]:
            best[j], back[j], begin[j], size[j] = score[k], k, bg[k], sz[k]

    # Paths do not overlap in time: choose the set of paths with the largest total score.
    def trace(j):
        path, k = [j], back[j]
        while k >= 0:
            i, b = int(e_from[j, k]), int(e_back[j, k])
            path.append(i)
            j, k = i, b
        return path[::-1]

    # Interval scheduling over candidate paths (best path ending at each node).
    paths = [(int(begin[j]), int(fr[j]), float(best[j]), j) for j in range(N) if best[j] > 2.0 and size[j] >= 4]
    paths.sort(key=lambda x: x[1])
    ends = [x[1] for x in paths]
    dp, take = [0.0], []
    for a, _, s, _ in paths:
        k = bisect.bisect_left(ends, a)
        if dp[k] + s > dp[-1]:
            take.append((True, k))
            dp.append(dp[k] + s)
        else:
            take.append((False, len(dp) - 1))
            dp.append(dp[-1])
    out, i = {}, len(paths)
    while i > 0:
        used, k = take[i - 1]
        if used:
            for j in trace(paths[i - 1][3]):
                out[int(fr[j])] = (float(uv[j, 0]), float(uv[j, 1]), float(p[j]))
            i = k
        else:
            i -= 1
    return out


def fill_gaps(track: dict[int, tuple], max_gap: int = 4) -> dict[int, tuple]:
    """Bridge short gaps (ball behind a post, net tape or player) by cubic interpolation. Added p = 0."""
    fs = sorted(track)
    out = dict(track)
    for a, b in zip(fs, fs[1:]):
        if 1 < b - a <= max_gap + 1:
            near = [f for f in fs if a - 3 <= f <= b + 3]
            if len([f for f in near if f <= a]) < 2 or len([f for f in near if f >= b]) < 2:
                continue
            deg = min(3, len(near) - 1)
            t = np.array(near) - a
            cu = np.polyfit(t, [track[f][0] for f in near], deg)
            cv = np.polyfit(t, [track[f][1] for f in near], deg)
            resid = np.hypot(np.polyval(cu, t) - [track[f][0] for f in near], np.polyval(cv, t) - [track[f][1] for f in near])
            if resid.max() > 4.0:  # the ball changed direction inside the gap: do not invent a path
                continue
            for f in range(a + 1, b):
                out[f] = (float(np.polyval(cu, f - a)), float(np.polyval(cv, f - a)), 0.0)
    return out


def drop_static(cands: dict[int, list], radius_px: float = 1.5, window: int = 45, share: float = 0.7) -> dict[int, list]:
    """Remove candidates that stay on the same pixel: printed logos, scoreboards, parked balls."""
    if not cands:
        return {}
    rows = np.array([(f, u, v) for f, cs in cands.items() for _, u, v in cs]).reshape(-1, 3)
    if not len(rows):
        return dict(cands)
    from scipy.spatial import cKDTree

    first, last = min(cands), max(cands)
    # Chebyshev ball in (time, u, v), each axis scaled so its tolerance is 1.
    scaled = rows / np.array([window, radius_px, radius_px])
    tree = cKDTree(scaled)
    out, n = {}, 0
    near = tree.query_ball_point(scaled, 1.0 + 1e-9, p=np.inf, return_length=True)
    for f, cs in cands.items():
        span = min(f + window, last) - max(f - window, first)
        limit = share * (span + 1)
        keep = []
        for c in cs:
            if near[n] < limit or span < 20:
                keep.append(c)
            n += 1
        out[f] = keep
    return out


def liveness(track: dict[int, tuple], half: int = 9) -> dict[int, float]:
    """How far the path bends within +-half frames (px rms from a straight line, per frame).

    Gravity bends a flight by tens of pixels in that time and contacts bend it more; a ball that rolls,
    lies still or is printed on a banner does not bend at all.
    """
    fs = np.array(sorted(track), dtype=float)
    if not len(fs):
        return {}
    uv = np.array([track[int(f)][:2] for f in fs])
    lo, hi = np.searchsorted(fs, fs - half), np.searchsorted(fs, fs + half + 1)

    def window(x):  # sums over each frame's window
        c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
        return c[hi] - c[lo]

    t = fs - fs[0]
    y = uv - uv.mean(0)
    n = (hi - lo).astype(float)
    mt, my = window(t) / n, window(y) / n[:, None]
    stt = window(t * t) / n - mt**2
    sty = window(t[:, None] * y) / n[:, None] - mt[:, None] * my
    syy = window(y * y) / n[:, None] - my**2
    var = (syy - sty**2 / np.maximum(stt, 1e-9)[:, None]).sum(1)
    out = np.where(n >= 4, np.sqrt(np.maximum(var, 0.0)), 0.0)
    return {int(f): float(x) for f, x in zip(fs, out)}


def track_ball(cands: dict[int, list], f0: int | None = None, f1: int | None = None, passes: int = 3,
               live_px: float = 2.5, scale=None, min_mean_p: float = 0.35) -> dict[int, tuple[float, float, float]]:
    """The ball in play, when several balls (or ball-like things) are visible at once.

    Finds up to `passes` separate paths, then keeps, at every moment, a path that moves like a ball in
    flight over one that does not. A dead ball is still reported when nothing livelier is visible.
    """
    f0 = min(cands) if f0 is None else f0
    f1 = max(cands) if f1 is None else f1
    pool = drop_static(cands)
    pieces = []
    for _ in range(passes):
        path = link(pool, f0, f1, scale=scale)
        if not path:
            break
        fs = sorted(path)
        cut = [0] + [i + 1 for i, (a, b) in enumerate(zip(fs, fs[1:])) if b - a > 6] + [len(fs)]
        for a, b in zip(cut, cut[1:]):
            q = {f: path[f] for f in fs[a:b]}
            if len(q) >= 4 and np.mean([x[2] for x in q.values()]) >= min_mean_p:
                pieces.append((q, liveness(q)))
        used = {(f, round(x[0], 2), round(x[1], 2)) for f, x in path.items()}
        pool = {f: [c for c in cs if (f, round(c[1], 2), round(c[2], 2)) not in used] for f, cs in pool.items()}
    if not pieces:
        return {}
    # One choice per frame, by dynamic programming: value of each piece, and a price for switching.
    out: dict[int, tuple] = {}
    score = {-1: (0.0, None)}
    hist: list[dict[int, int]] = []
    for f in range(f0, f1 + 1):
        now, frm = {}, {}
        top = max(score, key=lambda k: score[k][0])
        for k in [-1] + [i for i, (q, _) in enumerate(pieces) if min(q) <= f <= max(q)]:
            val = 0.0
            if k >= 0:
                q, lv = pieces[k]
                if f in q:
                    val = 0.25 + q[f][2] * 0.5 + min(lv[f] / live_px, 2.0)
            stay = score[k][0] if k in score else -np.inf
            sw = score[top][0] - (4.0 if top >= 0 and k >= 0 and top != k else 0.0)
            now[k], frm[k] = ((stay, None), k) if stay >= sw else ((sw, None), top)
            now[k] = (now[k][0] + val, None)
        score = now
        hist.append(frm)
    k = max(score, key=lambda x: score[x][0])
    for f in range(f1, f0 - 1, -1):
        if k >= 0 and f in pieces[k][0]:
            out[f] = pieces[k][0][f]
        k = hist[f - f0][k]
    return dict(sorted(out.items()))
