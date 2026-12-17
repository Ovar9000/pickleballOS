import cv2
import numpy as np
import pytest

from pbos import court
from pbos.ball import (
    G_FT,
    BallCandidate,
    BallDetector,
    BallTracker,
    Flight,
    fit_ballistic,
    intersect_vertical_plane,
)
from pbos.calibration import Calibration
from pbos.camera3d import Camera3D, net_top_points

W, H = 1280, 720
FPS = 30.0


def true_camera(height=12.0, behind=14.0, f=900.0) -> Camera3D:
    """A pinhole camera behind the near baseline, looking down the court."""
    C = np.array([court.CENTER_X, -behind, height])
    target = np.array([court.CENTER_X, 26.0, 0.0])
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # world -> camera
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return Camera3D(K, R, -R @ C)


def calib_from(cam: Camera3D) -> Calibration:
    pts = {n: tuple(cam.project([[x, y, 0.0]])[0]) for n, (x, y) in court.KEYPOINTS.items()}
    return Calibration.from_points(pts, (W, H))


def test_camera_recovered_from_homography():
    truth = true_camera()
    cam = Camera3D.from_calibration(calib_from(truth))
    assert abs(cam.focal_px - 900) < 5
    np.testing.assert_allclose(cam.center, truth.center, atol=0.2)
    np.testing.assert_allclose(cam.project(net_top_points()), truth.project(net_top_points()), atol=1.0)


def simulate(cam, p0, v0, seconds, t0=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ts = t0 + np.arange(int(seconds * FPS)) / FPS
    f = Flight(t0, np.array(p0, float), np.array(v0, float), 0.0)
    uv = cam.project(np.array([f.position(t) for t in ts])) + rng.normal(0, noise, (len(ts), 2))
    return ts, uv


def test_ballistic_fit_recovers_3d_flight_from_one_view():
    cam = true_camera()
    p0, v0 = (12.0, 6.0, 3.0), (-2.0, 35.0, 9.0)  # a drive from the near baseline, ~39 km/h
    ts, uv = simulate(cam, p0, v0, 0.8, noise=0.7)
    fit = fit_ballistic(ts, uv, cam.P)
    assert fit.rms_px < 1.5
    np.testing.assert_allclose(fit.p0, p0, atol=1.0)
    assert abs(fit.horizontal_kmh - np.hypot(*v0[:2]) * 0.3048 * 3.6) < 3.0


def test_tracker_splits_flights_and_places_the_bounce():
    truth = true_camera()
    calib = calib_from(truth)
    cam = Camera3D.from_calibration(calib)
    # Serve-like ball from near side, bouncing deep in the far court, then rising again.
    p0, v0 = np.array([5.0, -1.0, 3.0]), np.array([3.0, 40.0, 10.0])
    a = Flight(0.0, p0, v0, 0.0)
    t_land = (v0[2] + np.sqrt(v0[2] ** 2 + 2 * G_FT * p0[2])) / G_FT
    land = a.position(t_land)
    vb = np.array([v0[0], v0[1], -(v0[2] - G_FT * t_land) * 0.6]) * [0.8, 0.8, 1]
    b = Flight(t_land, np.array([land[0], land[1], 0.0]), vb, 0.0)
    tracker = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    events = []
    for k in range(int((t_land + 0.4) * FPS)):
        t = k / FPS
        X = a.position(t) if t < t_land else b.position(t)
        st = tracker.update(t, [BallCandidate(truth.project(X)[0], 20.0)])
        events += st.events
    bounces = [e for e in events if e.kind == "bounce"]
    assert len(bounces) == 1
    assert abs(bounces[0].t - t_land) < 2.5 / FPS
    # Bounce position from the last pre-bounce frame: within the distance travelled in a frame.
    assert np.linalg.norm(bounces[0].court_xy - land[:2]) < 2.0
    assert abs(bounces[0].speed_kmh - np.hypot(*v0[:2]) * 0.3048 * 3.6) < 3.0


def test_track_survives_a_hit_and_a_short_occlusion():
    # A dink from the far side to the near side, a 5-frame occlusion mid-flight, then a volley
    # sends it back. The tracker must keep one continuous track: coast through the gap on the arc
    # and pick the ball up again after the hit, where it leaves the predicted arc.
    truth = true_camera()
    calib = calib_from(truth)
    cam = Camera3D.from_calibration(calib)
    a = Flight(0.0, np.array([10.0, 30.0, 2.5]), np.array([0.5, -14.0, 12.0]), 0.0)
    t_hit = 0.7
    hit_at = a.position(t_hit)
    b = Flight(t_hit, hit_at, np.array([-1.0, 18.0, 6.0]), 0.0)
    tracker = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    seen = coasting = 0
    events = []
    for k in range(int(1.3 * FPS)):
        t = k / FPS
        X = a.position(t) if t < t_hit else b.position(t)
        occluded = 10 <= k < 15
        st = tracker.update(t, [] if occluded else [BallCandidate(truth.project(X)[0], 20.0)])
        events += st.events
        seen += st.uv is not None
        coasting += occluded and st.predicted_uv is not None
    assert coasting == 5  # predicted through the whole occlusion
    assert seen == int(1.3 * FPS) - 5  # every visible frame was linked, including after the hit
    hits = [e for e in events if e.kind == "hit"]
    assert len(hits) == 1 and abs(hits[0].t - t_hit) < 2.5 / FPS


def test_relaxed_search_recovers_a_faint_ball_near_the_prediction():
    det = BallDetector()
    bg = np.full((H, W, 3), (120, 90, 60), np.uint8)
    faint = (95, 118, 125)  # blurred ball: washed-out, darker yellow than the global thresholds accept
    for k in range(3):
        f = bg.copy()
        cv2.circle(f, (400 + 30 * k, 300), 3, faint, -1)
        found = det(f)
    assert found == []  # too faint for the global thresholds
    near = det.search_near(np.array([462.0, 302.0]), 20)
    assert len(near) == 1
    np.testing.assert_allclose(near[0].uv, (460, 300), atol=1.5)


def test_detector_finds_a_moving_yellow_ball_not_a_static_one():
    det = BallDetector()
    bg = np.full((H, W, 3), (120, 90, 60), np.uint8)
    yellow = (60, 230, 230)  # BGR optic yellow
    static = bg.copy()
    cv2.circle(static, (100, 100), 4, yellow, -1)  # a yellow logo that never moves
    found = []
    for k in range(4):
        f = static.copy()
        cv2.circle(f, (400 + 30 * k, 300), 4, yellow, -1)
        found = det(f)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].uv, (490, 300), atol=1.0)


def test_tracker_leaves_a_blob_without_an_arc_for_the_ball():
    # A yellow shoe shuffles on the spot from the start; half a second later the real ball flies
    # across the court, well out of the shoe track's reach. The tracker must switch to the ball once
    # its arc is confirmed, and coast no longer than the arc was observed after the ball vanishes.
    truth = true_camera()
    calib = calib_from(truth)
    cam = Camera3D.from_calibration(calib)
    ball = Flight(0.5, np.array([4.0, 30.0, 3.0]), np.array([4.0, -20.0, 8.0]), 0.0)
    shoe = truth.project([[15.0, 8.0, 0.0]])[0]
    tracker = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    on_ball = coasting = 0
    for k in range(int(1.3 * FPS)):
        t = k / FPS
        cands = [BallCandidate(shoe + (8 * np.sin(3 * k), 3 * np.cos(5 * k)), 30.0)]
        if 0.5 <= t < 1.0:
            cands.append(BallCandidate(truth.project(ball.position(t))[0], 10.0))
        st = tracker.update(t, cands)
        if 0.5 + 6 / FPS <= t < 1.0:
            on_ball += st.uv is not None and np.linalg.norm(st.uv - truth.project(ball.position(t))[0]) < 1.0
        coasting += t >= 1.0 and st.predicted_uv is not None
    assert on_ball == len([k for k in range(int(1.3 * FPS)) if 0.5 + 6 / FPS <= k / FPS < 1.0])
    assert 0 < coasting <= 0.5 * FPS + 1


def test_anchored_fit_recovers_short_3_frame_flight_with_noise():
    cam = true_camera()
    p0, v0 = np.array([8.0, 28.0, 0.0]), np.array([2.0, -25.0, 14.0])
    ts, uv = simulate(cam, p0, v0, 0.12, noise=0.8)  # only 3 frames: unconstrained fit explodes
    assert len(ts) == 3
    truth_end = Flight(0.0, p0, v0, 0.0).position(ts[-1])
    unanchored = fit_ballistic(ts, uv, cam.P)
    anchor = (0.0, p0.copy(), np.array([0.3, 0.3, 0.15]))
    fit = fit_ballistic(ts, uv, cam.P, anchors=(anchor,))
    assert fit.rms_px < 2.0
    err_anchored = float(np.linalg.norm(fit.position(ts[-1]) - truth_end))
    err_unanchored = float(np.linalg.norm(unanchored.position(ts[-1]) - truth_end))
    assert err_anchored < 2.0 and err_anchored < err_unanchored * 0.25


def test_drag_aware_fit_recovers_decelerating_pickleball():
    cam = true_camera()
    p0, v0 = np.array([10.0, 4.0, 3.0]), np.array([1.0, 50.0, 8.0])
    true_f = Flight(0.0, p0, v0, 0.0, drag=0.015 * float(np.linalg.norm(v0)))
    ts = np.arange(20) / FPS
    uv = cam.project(np.array([true_f.position(t) for t in ts]))
    fit_drag = fit_ballistic(ts, uv, cam.P, drag_coeff=0.015)
    fit_nodrag = fit_ballistic(ts, uv, cam.P, drag_coeff=0.0)
    assert fit_drag.rms_px < 0.5
    assert fit_drag.rms_px < fit_nodrag.rms_px
    np.testing.assert_allclose(fit_drag.position(ts[-1]), true_f.position(ts[-1]), atol=0.5)


def test_vertical_flight_plane_fallback_maps_volley_ray():
    cam = true_camera()
    p_a, p_b = np.array([6.0, 14.0]), np.array([14.0, 30.0])
    mid = np.array([10.0, 22.0, 4.0])
    uv = cam.project([mid])[0]
    rec = intersect_vertical_plane(uv, cam, p_a, p_b)
    assert rec is not None
    np.testing.assert_allclose(rec, mid, atol=1e-4)


def test_detector_finds_neon_lime_ball_and_tracker_skips_head_box():
    det = BallDetector()
    bg = np.full((H, W, 3), (80, 60, 45), np.uint8)
    lime = (145, 244, 200)  # PPA stadium neon-lime Dura/Franklin ball
    found = []
    for k in range(4):
        f = bg.copy()
        cv2.circle(f, (400 + 25 * k, 300), 4, lime, -1)
        found = det(f)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].uv, (475, 300), atol=1.0)
    truth = true_camera()
    calib = calib_from(truth)
    tr = BallTracker(calib, Camera3D.from_calibration(calib), acquire_mask=np.full((H, W), 255, np.uint8))
    st = tr.update(0.0, found, avoid_boxes=[(450, 270, 500, 330)])
    assert st.uv is None  # candidate inside player head box does not seed a new track


def test_two_endpoint_anchor_stabilizes_short_flat_volley_in_tracker():
    # A bounce followed by a 4-frame fast flat kitchen volley to a receiver: two-endpoint
    # anchoring solves the 4-frame volley in 3D inside tracker.flights even though len < min_fit.
    truth = true_camera()
    calib = calib_from(truth)
    cam = Camera3D.from_calibration(calib)
    a = Flight(0.0, np.array([10.0, 32.0, 3.0]), np.array([0.0, -24.0, 7.0]), 0.0)
    t_hit1 = 0.6
    p_hit1 = a.position(t_hit1)
    b = Flight(t_hit1, p_hit1, np.array([2.0, 40.0, 2.0]), 0.0)
    t_hit2 = t_hit1 + 4 / FPS
    p_hit2 = b.position(t_hit2)
    c = Flight(t_hit2, p_hit2, np.array([-3.0, -28.0, 5.0]), 0.0)

    tr = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    volley_seg_id = None
    for k in range(int((t_hit2 + 0.35) * FPS)):
        t = k / FPS
        if t < t_hit1:
            X, pxy = a.position(t), None
        elif t < t_hit2:
            X, pxy = b.position(t), p_hit1[:2] if t < t_hit1 + 2 / FPS else p_hit2[:2]
        else:
            X, pxy = c.position(t), p_hit2[:2]
        uv = truth.project(X)[0]
        st = tr.update(t, [BallCandidate(uv, 80.0)], audio_pop=(abs(t - t_hit1) <= 0.05 or abs(t - t_hit2) <= 0.05),
                       player_xy=pxy)
        if t_hit1 + 0.5 / FPS < t < t_hit2 - 0.5 / FPS:
            volley_seg_id = st.seg_id
    assert volley_seg_id is not None and volley_seg_id in tr.flights
    mid_t = 0.5 * (t_hit1 + t_hit2)
    assert np.linalg.norm(tr.flights[volley_seg_id].position(mid_t) - b.position(mid_t)) < 3.5


def test_tracker_does_not_hijack_ball_after_hit_or_coast_underground():
    truth = true_camera()
    calib = calib_from(truth)
    cam = Camera3D.from_calibration(calib)
    # Main ball flies from near to far, then bounces/reverses; meanwhile a 6-frame decoy flies elsewhere.
    a = Flight(0.0, np.array([6.0, 8.0, 3.0]), np.array([0.0, 26.0, 7.0]), 0.0)
    t_hit = 0.45
    p_hit = a.position(t_hit)
    b = Flight(t_hit, p_hit, np.array([1.0, -24.0, 8.0]), 0.0)
    decoy = Flight(0.25, np.array([17.0, 35.0, 3.0]), np.array([-2.0, -18.0, 6.0]), 0.0)

    tr = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    for k in range(int(0.75 * FPS)):
        t = k / FPS
        real_X = a.position(t) if t < t_hit else b.position(t)
        real_uv = truth.project(real_X)[0]
        cands = [BallCandidate(real_uv, 80.0)]
        if t >= 0.25:
            cands.append(BallCandidate(truth.project(decoy.position(t))[0], 80.0))
        st = tr.update(t, cands)
        if t >= t_hit + 2 / FPS:
            assert st.uv is not None
            assert np.linalg.norm(st.uv - real_uv) < 5.0  # stayed on real ball, not hijacked by decoy!

    # Now make the ball disappear right as it plunges below the floor: coasting must stop at z < -0.15.
    tr2 = BallTracker(calib, cam, acquire_mask=np.full((H, W), 255, np.uint8))
    drop = Flight(0.0, np.array([10.0, 20.0, 6.0]), np.array([0.0, 10.0, -8.0]), 0.0)
    for k in range(10):
        t = k / FPS
        X = drop.position(t)
        if X[2] > 0.2:
            tr2.update(t, [BallCandidate(truth.project(X)[0], 80.0)])
    # Coast far past ground impact
    st_under = tr2.update(1.0, [])
    assert st_under.predicted_uv is None

