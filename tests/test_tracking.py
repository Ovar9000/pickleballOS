import numpy as np

from pbos.players import LEFT_ANKLE, RIGHT_ANKLE, PersonDetection
from pbos.tracking import CourtTracker, DistanceMeter, Measurement

FPS = 30.0


def m(x, y, sigma=0.3):
    return Measurement(np.array([x, y], dtype=float), sigma)


def run(tracker, positions_fn, seconds, det_every=2, drop=lambda i: False, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(int(seconds * FPS)):
        t = i / FPS
        if i % det_every == 0 and not drop(i):
            ms = [m(*(np.array(p) + rng.normal(0, noise, 2))) for p in positions_fn(t)]
            tracker.step(t, ms)
        else:
            tracker.step(t, None)
    return tracker


def doubles(t):
    # Near team at the kitchen line, far team at the baseline, all shuffling slowly sideways.
    s = np.sin(t)
    return [(5 + s, 14), (15 + s, 14), (5 - s, 42), (15 - s, 42)]


def test_four_players_get_four_slots_ordered_near_to_far():
    tr = run(CourtTracker(), doubles, 2.0)
    players = tr.players()
    assert sorted(players) == ["P1", "P2", "P3", "P4"]
    assert players["P1"].xy[1] < 22 and players["P2"].xy[1] < 22  # near side first
    assert players["P1"].xy[0] < players["P2"].xy[0]  # then left to right


def test_fifth_person_does_not_get_a_slot():
    tr = run(CourtTracker(), lambda t: doubles(t) + [(10, -8)], 2.0)
    assert len(tr.players()) == 4


def test_third_person_on_one_side_stays_unassigned():
    # A spectator standing behind the far baseline while one near player is still undetected.
    pts = lambda t: [doubles(t)[0]] + doubles(t)[2:] + [(10, 52)]
    tr = run(CourtTracker(), pts, 2.0)
    players = tr.players()
    assert len(players) == 3
    assert sum(p.xy[1] > 22 for p in players.values()) == 2


def test_short_occlusion_keeps_slot():
    # P2 disappears for 0.5 s (under the max age) and must come back as P2.
    first = run(CourtTracker(), doubles, 2.0)
    p2_id = first.players()["P2"].id
    tr = first
    for i in range(int(2.0 * FPS), int(3.0 * FPS)):
        t = i / FPS
        pts = doubles(t)
        if i < int(2.5 * FPS):
            pts = [pts[0]] + pts[2:]
        tr.step(t, [m(*p) for p in pts] if i % 2 == 0 else None)
    assert tr.players()["P2"].id == p2_id


def test_long_occlusion_reacquires_same_slot_by_position():
    tr = run(CourtTracker(), doubles, 2.0)
    for i in range(int(2.0 * FPS), int(6.0 * FPS)):
        t = i / FPS
        pts = doubles(t)
        if i < int(4.0 * FPS):  # P3 gone for 2 s: the track expires, the slot is released
            pts = pts[:2] + pts[3:]
        tr.step(t, [m(*p) for p in pts] if i % 2 == 0 else None)
    players = tr.players()
    assert sorted(players) == ["P1", "P2", "P3", "P4"]
    assert players["P3"].xy[1] > 30 and players["P3"].xy[0] < 10


def test_referee_beside_the_net_never_gets_a_slot():
    # Three players plus someone standing 2.5 ft outside the sideline at the net, all session long.
    tr = run(CourtTracker(), lambda t: doubles(t)[:3] + [(22.5, 22)], 3.0)
    assert len(tr.players()) == 3
    assert all(p.xy[0] < 20 for p in tr.players().values())


def test_reacquired_players_keep_their_end_of_the_court():
    # Everyone vanishes for 3 s (a cut-away), then reappears having drifted 9-10 ft. Without the
    # net-side penalty the greedy choice can hand a near player a far player's slot.
    tr = run(CourtTracker(), doubles, 2.0)
    before = {s: p.xy[1] < 22 for s, p in tr.players().items()}
    shifted = lambda t: [(5, 6), (15, 6), (12, 36), (6, 36)]
    for i in range(int(2.0 * FPS), int(5.0 * FPS)):
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    for i in range(int(5.0 * FPS), int(6.0 * FPS)):
        tr.step(i / FPS, [m(*p) for p in shifted(i / FPS)] if i % 2 == 0 else None)
    after = {s: p.xy[1] < 22 for s, p in tr.players().items()}
    assert after == before


def test_lone_far_player_reappearing_first_does_not_take_a_near_slot():
    tr = run(CourtTracker(), doubles, 2.0)
    for i in range(int(2.0 * FPS), int(5.0 * FPS)):
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    # Only one far player is visible again, 15 ft from where either far slot was last seen.
    for i in range(int(5.0 * FPS), int(5.5 * FPS)):
        tr.step(i / FPS, [m(10, 30)] if i % 2 == 0 else None)
    (slot, p), = tr.players().items()
    assert slot in ("P3", "P4")


def test_distance_meter_rejects_teleports():
    meter = DistanceMeter()
    for k in range(30):
        meter.add(np.array([5.0 + 0.1 * k, 10.0]), t=k / 30)
    before = meter.total_ft
    meter.add(np.array([18.0, 40.0]), t=1.0)  # 33 ft in 1/30 s: an identity swap, not running
    for k in range(1, 10):
        meter.add(np.array([18.0, 40.0]), t=1.0 + k / 30)
    assert meter.rejected_jumps == 1
    assert meter.total_ft - before < 0.5


def test_filter_tracks_a_running_player():
    # 15 ft/s sprint across the court must not break the track.
    tr = run(CourtTracker(), lambda t: [(2 + 15 * min(t, 1.0), 10)], 2.0)
    players = tr.players()
    assert list(players) == ["P1"]
    assert abs(players["P1"].xy[0] - 17) < 0.5


def test_distance_meter_ignores_jitter_but_counts_walking():
    rng = np.random.default_rng(1)
    still = DistanceMeter()
    for _ in range(300):
        still.add(np.array([10.0, 15.0]) + rng.normal(0, 0.08, 2))
    assert still.total_ft < 1.0

    walk = DistanceMeter()
    for x in np.linspace(0, 20, 600):  # 20 ft walk sampled at 30 Hz with jitter
        walk.add(np.array([x, 15.0]) + rng.normal(0, 0.08, 2))
    assert 19.0 < walk.total_ft < 21.5


def test_ground_point_prefers_ankles_then_box():
    box = np.array([100, 100, 140, 300], dtype=float)
    kps = np.zeros((17, 2))
    kps[LEFT_ANKLE], kps[RIGHT_ANKLE] = (110, 290), (130, 294)
    scores = np.zeros(17)
    scores[LEFT_ANKLE] = scores[RIGHT_ANKLE] = 0.9
    uv, cue = PersonDetection(box, kps, scores).ground_point()
    assert cue == "ankles" and np.allclose(uv, (120, 292))
    scores[RIGHT_ANKLE] = 0.1
    uv1, cue1 = PersonDetection(box, kps, scores).ground_point()
    assert cue1 == "ankle" and np.allclose(uv1, (120, 290))  # centred x, not pulled to one foot
    uv, cue = PersonDetection(box).ground_point()
    assert cue == "box" and np.allclose(uv, (120, 300))


def test_coasting_damps_velocity_and_never_crosses_net():
    # Sprint toward the net at 15 ft/s then vanish for 0.6 s: must damp out and stay on near side.
    tr = CourtTracker()
    for i in range(15):
        t = i / FPS
        tr.step(t, [m(10.0, 13.0 + 15.0 * t)] if i % 2 == 0 else None)
    assert "P1" in tr.players()
    y_before = tr.players()["P1"].xy[1]
    for i in range(15, 34):  # ~0.63 s coasting (< max_age_s = 0.8)
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    p1 = tr.players()["P1"]
    assert p1.xy[1] < 22.0  # never coasts through the net
    assert p1.xy[1] - y_before < 5.0  # damped, not 15 ft/s * 0.63 s = 9.5 ft
    # After max_age_s the ghost expires cleanly rather than blocking slot handover.
    for i in range(34, 45):
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    assert "P1" not in tr.players()


def test_coasting_track_reconnects_after_walking_during_short_occlusion():
    tr = run(CourtTracker(), lambda t: [(10.0, 14.0)], 1.0)
    p1_id = tr.players()["P1"].id
    # Occluded for 0.6 s while walking 9 ft back toward the baseline, then reappears.
    for i in range(30, 48):
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    for i in range(48, 54):
        tr.step(i / FPS, [m(10.0, 5.0)] if i % 2 == 0 else None)
    assert tr.players()["P1"].id == p1_id
    assert abs(tr.players()["P1"].xy[1] - 5.0) < 1.5


def test_bytetrack_low_score_keeps_confirmed_track_without_spawning_ghost():
    tr = run(CourtTracker(), lambda t: [(10.0, 10.0)], 1.0)
    assert list(tr.players()) == ["P1"]
    # Confirmed track matches a low-score detection (0.2), while an unmatched low-score elsewhere does not spawn.
    for i in range(30, 60):
        t = i / FPS
        if i % 2 == 0:
            tr.step(t, [Measurement(np.array([10.5, 10.2]), 0.3, det_score=0.2),
                        Measurement(np.array([5.0, 35.0]), 0.3, det_score=0.2)])
        else:
            tr.step(t, None)
    assert list(tr.players()) == ["P1"]
    assert abs(tr.players()["P1"].xy[0] - 10.5) < 0.3


def test_appearance_histogram_keeps_slot_on_reacquisition():
    tr = CourtTracker()
    h_red = np.zeros(128, dtype=np.float32)
    h_red[0] = 1.0
    h_blue = np.zeros(128, dtype=np.float32)
    h_blue[64] = 1.0
    for i in range(15):
        t = i / FPS
        tr.step(t, [Measurement(np.array([5.0, 14.0]), 0.3, hist=h_red),
                    Measurement(np.array([15.0, 14.0]), 0.3, hist=h_blue)] if i % 2 == 0 else None)
    # Both vanish long enough to expire, then reappear swapped in x (stacking).
    for i in range(15, 75):
        tr.step(i / FPS, [] if i % 2 == 0 else None)
    for i in range(75, 90):
        t = i / FPS
        tr.step(t, [Measurement(np.array([11.0, 14.0]), 0.3, hist=h_red),
                    Measurement(np.array([9.0, 14.0]), 0.3, hist=h_blue)] if i % 2 == 0 else None)
    players = tr.players()
    assert players["P1"].xy[0] > players["P2"].xy[0]  # P1 followed red hist to x=11, P2 followed blue to x=9


def test_personal_hip_height_calibration_removes_net_occlusion_jump():
    from pbos.calibration import Calibration
    from pbos.camera3d import Camera3D
    from pbos import court

    # Low camera behind near baseline (similar to dsrgtsdg): a 0.8 ft height error at far court
    # projects to ~4 ft of Y error unless personal z_hip is calibrated!
    C = np.array([court.CENTER_X, -10.0, 6.0])
    target = np.array([court.CENTER_X, 24.0, 0.0])
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    K = np.array([[750.0, 0, 640.0], [0, 750.0, 360.0], [0, 0, 1.0]])
    cam = Camera3D(K, R, -R @ C, image_size=(1280, 720))

    true_xy = np.array([10.0, 32.0])
    true_z_hip = 2.2  # crouched ready stance (default hip_height_ft is 3.0)
    hip_uv = cam.project([[true_xy[0], true_xy[1], true_z_hip]])[0]
    default_hip_xy = cam.image_to_plane([hip_uv], 3.0)[0]
    assert abs(default_hip_xy[1] - true_xy[1]) > 3.0  # naive z=3.0 jumps >3 ft!

    tr = CourtTracker()
    for i in range(16):
        t = i / FPS
        z_obs = cam.height_over_point(hip_uv, true_xy)
        assert z_obs is not None and abs(z_obs - true_z_hip) < 1e-4
        tr.step(t, [Measurement(true_xy.copy(), 0.3, cue="ankles", uv=hip_uv, z_hip_obs=z_obs)], camera3d=cam)
    # Now ankles disappear behind the net: measurement falls back to hips (naive default_hip_xy).
    for i in range(16, 26):
        t = i / FPS
        tr.step(t, [Measurement(default_hip_xy.copy(), 0.6, cue="hips", uv=hip_uv)], camera3d=cam)
    p = tr.players()["P3"]
    assert np.linalg.norm(p.xy - true_xy) < 0.25  # zero net-occlusion jump!


def test_fixed_lag_rts_smoother_reduces_jitter_and_bridges_occlusion():
    from pbos.tracking import FixedLagSmoother

    rng = np.random.default_rng(42)
    tr = CourtTracker()
    smoother = FixedLagSmoother()
    buf = []
    causal_err, smooth_err = [], []
    causal_seq, smooth_seq = [], []

    def true_pos(t):
        return np.array([10.0 + 4.0 * np.sin(2.5 * t), 14.0 + 1.5 * np.cos(2.0 * t)])

    for i in range(150):
        t = i / FPS
        p_true = true_pos(t)
        occluded = 60 <= i < 69  # 0.3 s occlusion mid-stride
        if i % 3 == 0 and not occluded:
            meas = [Measurement(p_true + rng.normal(0, 0.35, 2), 0.35)]
        elif i % 3 == 0:
            meas = []
        else:
            meas = None
        tr.step(t, meas)
        ps = tr.players()
        if "P1" in ps:
            p1 = ps["P1"]
            smoother.push("P1", p1)
            buf.append((t, p1.id, p1.xy.copy(), p_true))
        while buf and buf[0][0] <= t - 0.45:
            bt, tid, c_xy, gt = buf.pop(0)
            s_xy = smoother.smooth_at("P1", tid, bt, c_xy)
            causal_err.append(float(np.linalg.norm(c_xy - gt)))
            smooth_err.append(float(np.linalg.norm(s_xy - gt)))
            causal_seq.append(c_xy)
            smooth_seq.append(s_xy)

    c_arr, s_arr = np.array(causal_seq), np.array(smooth_seq)
    c_jit = float(np.mean(np.linalg.norm(c_arr[2:] - 2 * c_arr[1:-1] + c_arr[:-2], axis=1)))
    s_jit = float(np.mean(np.linalg.norm(s_arr[2:] - 2 * s_arr[1:-1] + s_arr[:-2], axis=1)))
    assert np.mean(smooth_err) < np.mean(causal_err) * 0.75
    assert s_jit < c_jit * 0.55


def test_far_players_confirming_first_still_get_canonical_p3_p4_slots():
    tr = CourtTracker()
    # Only far players appear first (y > 22); near players appear 0.5 s later.
    for i in range(12):
        t = i / FPS
        tr.step(t, [m(5.0, 35.0), m(15.0, 35.0)] if i % 2 == 0 else None)
    assert sorted(tr.players()) == ["P3", "P4"]
    assert tr.players()["P3"].xy[0] < tr.players()["P4"].xy[0]
    for i in range(12, 24):
        t = i / FPS
        tr.step(t, [m(5.0, 35.0), m(15.0, 35.0), m(4.0, 12.0), m(16.0, 12.0)] if i % 2 == 0 else None)
    ps = tr.players()
    assert sorted(ps) == ["P1", "P2", "P3", "P4"]
    assert ps["P1"].xy[1] < 22.0 and ps["P2"].xy[1] < 22.0
    assert ps["P3"].xy[1] > 22.0 and ps["P4"].xy[1] > 22.0


def test_distance_meter_effort_tracks_sprints_rally_distance_and_coverage():
    meter = DistanceMeter()
    # Stand still for 1 s, then sprint 14 ft across the court in 1.0 s (~4.27 m/s > 3.0 m/s sprint thr).
    for k in range(30):
        meter.add(np.array([4.0, 14.0]), t=k / 30.0, in_rally=False)
    for k in range(30, 61):
        dt = (k - 30) / 30.0
        meter.add(np.array([4.0 + 14.0 * dt, 14.0]), t=k / 30.0, in_rally=True)
    ef = meter.effort_summary(shots=2)
    assert ef["distance_m"] > 3.5
    assert ef["rally_distance_m"] > 3.0
    assert ef["peak_speed_kmh"] > 12.0
    assert ef["sprints"] >= 1
    assert ef["coverage_m2"] >= 2.0
    assert 0 < ef["effort_index"] <= 100


