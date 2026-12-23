"""Self-labelling, crop files and audited labels for the five-frame ball detector."""

import json

import cv2
import numpy as np
import pytest

from pbos.ball5train import STRIP, _Strips, cut_strips, mine
from pbos.balldata import BallLabel, load_labels, save_labels
from pbos.balleval import _score
from pbos.linefit import compare_to_paint

FPS = 30.0


def ball_at(f: int) -> tuple[float, float]:
    k = f % 50
    return 200.0 + 8 * k if (f // 50) % 2 == 0 else 592.0 - 8 * k, 300.0 - 9.0 * k + 0.2 * k * k


def test_mine_keeps_certain_balls_and_static_false_answers():
    cands = {f: [(0.9, *ball_at(f)), (0.4, 700.0, 50.0)] for f in range(300)}  # a printed dot that never moves
    labels = mine(cands, FPS, 100, 50, skip=[(5.0, 6.0)])
    balls, hard = [lb for lb in labels if lb.visible], [lb for lb in labels if not lb.visible]
    assert len(balls) == 100 and len(hard) == 50
    assert all(np.hypot(lb.u - ball_at(lb.frame)[0], lb.v - ball_at(lb.frame)[1]) < 1 for lb in balls)
    assert all((lb.u, lb.v) == (700.0, 50.0) for lb in hard)
    assert not any(4.0 <= lb.frame / FPS < 7.0 for lb in labels)  # evaluation seconds, with a margin


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("v") / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (800, 480))
    for f in range(60):
        img = np.full((480, 800, 3), 60, np.uint8)
        cv2.circle(img, (100 + 10 * f, 200), 5, (60, 255, 230), -1)
        out.write(img)
    out.release()
    return path


def test_strips_hold_the_ball_where_the_index_says(video, tmp_path):
    labels = [BallLabel(f, 100 + 10 * f, 200.0) for f in (0, 10, 20, 30, 59)] + [BallLabel(20, 700.0, 400.0, False, "hard")]
    n = cut_strips(video, labels, tmp_path / "s", skip=[(1.0, 1.2)], background_every=100)
    data = _Strips([tmp_path / "s"])
    # 0 and 59 have no full five frames, 30 is in the skipped second; one background crop is added.
    assert n == len(data.rows) == 4
    assert {r["frame"] for r in data.rows} == {10, 20}
    for r in data.rows:
        if r["visible"] and 10 < r["u"] < STRIP - 10 and 10 < r["v"] < STRIP - 10:
            blob = data.blobs[0][r["at"]:r["at"] + r["bytes"]]
            middle = cv2.imdecode(np.asarray(blob), 1)[:, 2 * STRIP:3 * STRIP]
            assert middle[int(r["v"]), int(r["u"]), 1] > 180
    x, _, vis = data.load(next(r for r in data.rows if r["source"] == "auto"), train=False)
    assert x.shape == (5, 256, 256, 3) and vis


def test_audited_labels_leave_out_unjudgeable_frames(tmp_path):
    p = tmp_path / "l.json"
    save_labels(p, "v.mp4", FPS, [BallLabel(1, 5, 6), BallLabel(2, 5, 6), BallLabel(3, -1, -1, False)])
    d = json.loads(p.read_text())
    d["labels"][0] |= {"status": "play", "area": 20}
    d["labels"][1] |= {"status": "held"}
    p.write_text(json.dumps(d))
    assert [lb.frame for lb in load_labels(p)[1]] == [1, 3]


def test_score_counts_a_wrong_place_as_false_alarm_and_miss():
    ball, none = BallLabel(1, 10.0, 10.0), BallLabel(2, -1, -1, False)
    assert _score(np.array([13.0, 14.0]), ball, 5.0) == (1, 0, 0, 5.0)
    assert _score(np.array([30.0, 10.0]), ball, 5.0) == (0, 1, 1, None)
    assert _score(None, ball, 5.0) == (0, 0, 1, None)
    assert _score(np.array([3.0, 3.0]), none, 5.0) == (0, 1, 0, None)
    assert _score(None, none, 5.0) == (0, 0, 0, None)


def test_training_runs_and_exports(video, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from pbos.ball5train import train
    from pbos.review import Ball5Detector, is_ball5

    cut_strips(video, [BallLabel(f, 100 + 10 * f, 200.0) for f in range(5, 45)], tmp_path / "s")
    rep = train([tmp_path / "s"], tmp_path / "m", ("v.mp4", 1.3, 1.5), epochs=1, iters=2, batch=4, log=lambda *_: None)
    assert len(rep["history"]) == 1 and "val_found" in rep["history"][0]
    assert is_ball5(str(tmp_path / "m" / "ballnet5.onnx"))
    det = Ball5Detector(str(tmp_path / "m" / "ballnet5.onnx"))
    got = [det.push(np.zeros((480, 800, 3), np.uint8)) for _ in range(5)]
    assert got[:2] == [None, None] and isinstance(got[2], list)


def test_compare_to_paint_measures_both_against_the_same_lines():
    import test_ball_review as T

    get = lambda f: getattr(f, "__wrapped__", None) or f._fixture_function  # noqa: E731
    camera = get(T.camera)()
    calib = get(T.calib)(camera)
    res = compare_to_paint(get(T.sloppy)(calib), calib, get(T.court_image)(camera))
    assert len(res) >= 6
    assert np.median([new for _, new, _ in res.values()]) < 0.6 < np.median([old for old, _, _ in res.values()])
