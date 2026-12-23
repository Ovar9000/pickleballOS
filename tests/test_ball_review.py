"""Look-ahead ball path, chained 3D flights, painted-line calibration and the review pass."""

import numpy as np
import pytest

from pbos import court
from pbos.ball import G_FT, BallEvent
from pbos.audio import Onset
from pbos.ballchain import BALL_R_FT, DRAG, BallPath3D, _flight, in_flight, reachable, solve, solve_track
from pbos.balltrack2d import drop_static, fill_gaps, link, liveness, track_ball
from pbos.calibration import Calibration
from pbos.camera3d import Camera3D
from pbos.fusion import ContactFusion, PlayerSnapshot
from pbos.linefit import STRIPES, line_errors, refine_with_lines
from pbos.review import CameraSpan, Review, _spans, decode, snap_to_lines

FPS = 30.0
SIZE = (1280, 720)


@pytest.fixture(scope="module")
def camera() -> Camera3D:
    """Behind the near baseline, 9 ft up, looking down the court."""
    import cv2

    centre, target = np.array([10.0, -12.0, 9.0]), np.array([10.0, 24.0, 0.0])
    fwd = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    assert np.isclose(abs(np.linalg.det(R)), 1.0) and cv2 is not None
    K = np.array([[820.0, 0, 640], [0, 820.0, 360], [0, 0, 1.0]])
    return Camera3D(K, R, -R @ centre, 0.0, SIZE)


@pytest.fixture(scope="module")
def calib(camera) -> Calibration:
    names = [n for n in court.KEYPOINTS]
    uv = camera.project([[*court.KEYPOINTS[n], 0.0] for n in names])
    pts = {n: tuple(p) for n, p in zip(names, uv) if 0 < p[0] < SIZE[0] and 0 < p[1] < SIZE[1]}
    return Calibration.from_points(pts, SIZE)


def fly(p, v, seconds, dt=1 / 3000.0):
    """Numerical flight with quadratic drag, sampled at dt."""
    p, v, out = np.array(p, float), np.array(v, float), []
    for _ in range(int(round(seconds / dt))):
        out.append(p.copy())
        v = v + (np.array([0, 0, -G_FT]) - DRAG * np.linalg.norm(v) * v) * dt
        p = p + v * dt
    return np.array(out), p, v


@pytest.fixture(scope="module")
def rally():
    """hit -> bounce -> hit -> end, with true contact times and points."""
    a, p, v = fly([6.0, 3.0, 3.0], [6.0, 34.0, 9.0], 3.0)
    n = int(np.argmax((a[:, 2] <= BALL_R_FT) & (np.arange(len(a)) > 100)))
    a, p, v = fly([6.0, 3.0, 3.0], [6.0, 34.0, 9.0], n / 3000.0)
    b, q, _ = fly(p, [v[0] * 0.75, v[1] * 0.75, -0.62 * v[2]], 0.3)
    c, _, _ = fly(q, [-4.0, -38.0, 9.0], 0.6)
    X = np.vstack([a, b, c])[::100]
    return X, [(len(a) / 3000.0, p, "bounce"), ((len(a) + len(b)) / 3000.0, q, "hit")]


# --- 3D chain ------------------------------------------------------------------------------


def test_flight_formula_matches_numerical_drag():
    for v in ([10, 60, 8.0], [5, 20, 15.0], [0, 0, 14.0]):
        path, end, vend = fly([5, 2, 3], v, 0.6)
        t = np.array([0.0, 0.2, 0.4, 0.55])
        X, v0, v1 = _flight(np.tile(path[0], (4, 1)), np.tile(end, (4, 1)), np.full(4, 0.6), t)
        np.testing.assert_allclose(X, path[np.round(t * 3000).astype(int)], atol=0.03)
        np.testing.assert_allclose(v0[0], v, atol=0.4)
        np.testing.assert_allclose(v1[0], vend, atol=0.2)


def test_chain_recovers_rally_in_3d(camera, rally):
    X, truth = rally
    t = np.arange(len(X)) / FPS
    uv = camera.project(X) + np.random.default_rng(0).normal(0, 0.4, (len(X), 2))
    ch = solve(t, uv, camera)
    got = [c for c in ch.contacts if c.kind != "end"]
    assert [c.kind for c in got] == ["bounce", "hit"]
    for c, (tt, p, _) in zip(got, truth):
        assert abs(c.t - tt) < 0.03
        assert np.linalg.norm(c.xyz[:2] - p[:2]) < 1.0
    err = [np.linalg.norm(ch.position(a)[:2] - x[:2]) for a, x in zip(t, X)]
    assert np.median(err) < 0.6
    # Continuous by construction: no jump at a contact.
    for c in got:
        assert np.linalg.norm(ch.position(c.t - 1e-4) - ch.position(c.t + 1e-4)) < 0.05


def test_solve_track_skips_rolling_ball(camera, rally):
    X, _ = rally
    fly_uv = camera.project(X)
    roll = camera.project([[4 + 0.05 * k, 8 + 0.02 * k, BALL_R_FT] for k in range(60)])
    track = {k: (*p, 0.9) for k, p in enumerate(fly_uv)}
    track |= {len(X) + 20 + k: (*p, 0.9) for k, p in enumerate(roll)}
    runs = in_flight(track)
    assert all(max(r) < len(X) + 20 for r in runs)
    path = solve_track(track, FPS, lambda f: camera)
    assert path.position(10 / FPS) is not None
    assert path.position((len(X) + 40) / FPS) is None
    hit = next(c for c in path.contacts if c.kind == "hit")
    assert path.returned(hit)


def test_reachable_uses_the_image_box():
    players = [(np.array([5.0, 8.0]), np.array([100, 100, 150, 250.0])), (np.array([15.0, 30.0]), np.array([800, 100, 830, 200.0]))]
    assert reachable(players, (170, 180)).tolist() == [[5.0, 8.0]]
    assert reachable(players, (500, 180)).shape == (0, 2)


# --- 2D path -------------------------------------------------------------------------------


def test_link_prefers_smooth_path_over_stronger_flicker():
    cands = {}
    rng = np.random.default_rng(1)
    for f in range(40):
        cands[f] = [(0.6, 100 + 12.0 * f, 300 - 8.0 * f + 0.3 * f * f)]
        if f % 3 == 0:
            cands[f].insert(0, (0.95, rng.uniform(0, 1280), rng.uniform(0, 700)))
    out = link(cands, 0, 39)
    assert len(out) >= 38
    assert all(abs(out[f][0] - (100 + 12.0 * f)) < 0.01 for f in out)


def test_track_ball_prefers_flying_over_rolling_and_printed():
    cands = {}
    for f in range(80):
        cands[f] = [(0.9, 900.0, 40.0), (0.9, 200 + 2.0 * f, 600.0)]  # logo; ball rolling next to the court
        tau = f % 25
        cands[f].append((0.7, 400 + 9.0 * tau * (1 if (f // 25) % 2 == 0 else -1), 300 - 10.0 * tau + 0.45 * tau * tau))
    out = track_ball(cands)
    good = sum(abs(out[f][1] - cands[f][2][2]) < 0.01 for f in out)
    assert good >= 70


def test_drop_static_liveness_and_gap_fill():
    cands = {f: [(0.9, 50.0, 50.0), (0.9, 100.0 + 5 * f, 200.0)] for f in range(100)}
    assert all(len(c) == 1 and c[0][2] == 200.0 for c in drop_static(cands).values())
    straight = {f: (3.0 * f, 100.0, 1.0) for f in range(30)}
    arc = {f: (3.0 * f, 100.0 + 0.5 * (f - 15) ** 2, 1.0) for f in range(30)}
    assert liveness(straight)[15] < 1e-3 < 5 < liveness(arc)[15]
    holed = {f: x for f, x in arc.items() if f not in (14, 15)}
    full = fill_gaps(holed)
    assert full[14][2] == 0.0 and abs(full[14][1] - arc[14][1]) < 0.5
    assert track_ball({0: []}) == {}


# --- painted lines --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def court_image(camera):
    import cv2

    img = np.full((SIZE[1], SIZE[0], 3), (120, 90, 60), np.uint8)
    for a, b in STRIPES.values():
        a, b = np.array(a), np.array(b)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]]) / 12.0
        s = np.linspace(0, 1, 60)[:, None]
        ring = np.vstack([a + s * (b - a) + n, (a + s * (b - a) - n)[::-1]])
        uv = camera.project(np.column_stack([ring, np.zeros(len(ring))]))
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], (245, 245, 245), cv2.LINE_AA, 4)
    return img


@pytest.fixture(scope="module")
def sloppy(calib) -> Calibration:
    rng = np.random.default_rng(3)
    pts = {n: (u + rng.normal(0, 4), v + rng.normal(0, 4)) for n, (u, v) in calib.image_points.items()}
    return Calibration.from_points(pts, SIZE)


def test_line_refinement_beats_sloppy_clicks(camera, sloppy, court_image):
    grid = np.array([(x, y) for x in (0.0, 10.0, 20.0) for y in (0.0, 15.0, 29.0, 44.0)])
    uv = camera.project(np.column_stack([grid, np.zeros(len(grid))]))
    good = refine_with_lines(sloppy, court_image)
    before = np.linalg.norm(sloppy.image_to_court(uv) - grid, axis=1)
    after = np.linalg.norm(good.image_to_court(uv) - grid, axis=1)
    assert after.max() < 0.15 < before.max()
    assert np.median(list(line_errors(good, court_image, 10.0).values())) < 0.5


def test_snap_keeps_the_calibration_when_there_are_no_lines(sloppy, court_image):
    same, err = snap_to_lines(sloppy, np.full_like(court_image, 90))
    assert same is sloppy and err is None
    moved, err = snap_to_lines(sloppy, court_image)
    assert moved is not sloppy and err < 0.6


# --- review pass ----------------------------------------------------------------------------


def test_decode_reads_subpixel_offsets():
    out = np.zeros((3, 40, 60), np.float32)
    out[:, 10, 20] = (0.9, 0.25, -0.5)
    out[0, 10, 21] = 0.5  # shoulder of the same peak
    out[0, 30, 5] = 0.4
    got = decode(out, 0.1)
    assert len(got) == 2
    np.testing.assert_allclose(got[0], (0.9, 41.0, 19.5), atol=1e-5)


def test_spans_split_on_a_real_move_only(calib):
    G = np.eye(3)
    G[0, 2] = 3.0
    near = calib.rebased(G)
    G[0, 2] = 60.0
    far = calib.rebased(G)
    spans = _spans(["steady"] * 5 + ["rebased"] * 5 + ["lost"] * 2 + ["rebased"] * 5,
                   [calib] * 5 + [near] * 7 + [far] * 5)
    assert [(s.first, s.last) for s in spans] == [(0, 11), (12, 16)]


def test_review_reports_ball_and_events_in_order(calib, camera, rally):
    X, truth = rally
    n = len(X)
    track = {k: (*p, 0.9) for k, p in enumerate(camera.project(X)) if k != 5}
    rev = Review(FPS, 0, ["steady"] * n, [calib] * n, {}, [], [CameraSpan(0, n - 1, calib)])
    rev.cameras[id(calib)] = camera
    rev.track, rev.path = track, solve_track(track, FPS, lambda i: camera)
    states = [rev.ball_state(i, 100.0 + i / FPS) for i in range(n)]
    assert states[5].uv is None and np.linalg.norm(states[5].predicted_uv - camera.project(X[5:6])[0]) < 3
    ev = [e for s in states for e in s.events]
    assert [e.kind for e in ev] == ["bounce", "hit"] and all(e.solved for e in ev)
    assert abs(ev[0].t - 100.0 - truth[0][0]) < 0.03
    assert BallPath3D([]).position(1.0) is None


def test_trail_does_not_bridge_a_jump(calib):
    rev = Review(FPS, 0, ["steady"] * 6, [calib] * 6, {}, [], [CameraSpan(0, 5, calib)])
    rev.track = {k: (100.0 + 20 * k if k < 4 else 900.0, 300.0, 0.9) for k in range(6)}
    assert [len(rev.ball_state(i, i / FPS).trail) for i in range(6)] == [1, 2, 3, 4, 1, 2]


def test_fusion_trusts_solved_contacts():
    snap = PlayerSnapshot(np.array([100, 100, 160, 300.0]), np.array([[150.0, 200.0]]), np.array([10.0, 10.0]))

    def run(kind, solved, pop):
        f = ContactFusion(require_audio=True)
        f.add_frame(1.0, np.array([155.0, 205.0]), {"P1": snap}, True, np.array([10.0, 11.0]))
        if pop:
            f.add_onsets([Onset(1.0, 20.0, 0.0)])
        f.add_vision([BallEvent(kind, 1.0, np.array([155.0, 205.0]), np.array([10.0, 11.0]), 30.0, solved)])
        return [c.kind for c in f.flush()]

    assert run("hit", True, False) == ["hit"]
    assert run("hit", False, False) == []
    assert run("bounce", True, True) == ["bounce"]  # half volley: the ball bounced at the player's feet
    assert run("hit", False, True) == ["hit"]
