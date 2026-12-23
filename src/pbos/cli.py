"""Command-line entry point: `pbos <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import court
from .calibration import Calibration, CalibrationError, read_frame, verification_image


def _load_points(path: str) -> dict[str, tuple[float, float]]:
    d = json.loads(Path(path).read_text())
    d = d.get("image_points", d)  # accept a bare {name: [u, v]} file or a saved calibration
    return {k: (float(v[0]), float(v[1])) for k, v in d.items()}


def _write_image(path: str | Path, img) -> None:
    # cv2.imwrite returns False instead of raising when the folder is missing or the path is bad.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise ValueError(f"could not write image to {path}")


def _report(calib: Calibration) -> None:
    loo = calib.leave_one_out_ft()
    print(f"{'keypoint':<24}{'fit err (ft)':>14}{'held-out (ft)':>15}")
    for name, err in calib.residuals_ft().items():
        held = f"{loo[name]:.3f}" if name in loo else "-"
        print(f"{name:<24}{err:>14.3f}{held:>15}")
    rms, worst = calib.error_summary()
    print(f"\n{len(calib.image_points)} points  fit rms {rms:.3f} ft  max {worst:.3f} ft")
    summary = calib.loo_summary()
    if summary:
        print(f"leave-one-out rms {summary[0]:.3f} ft  max {summary[1]:.3f} ft  (accuracy estimate, no ruler needed)")
    else:
        print("note: with exactly 4 points the fit is exact and can't be checked; click 6+ for a real check")


def cmd_calibrate(args) -> int:
    frame = read_frame(args.video, args.at)
    if args.points:
        calib = Calibration.from_points(_load_points(args.points), (frame.shape[1], frame.shape[0]), args.court_id,
                                        fit_distortion=args.distort)
    else:
        from . import calibrate_ui  # imports HighGUI only when the window is needed

        calib = calibrate_ui.run(frame, args.court_id, fit_distortion=args.distort)
        if calib is None:
            print("calibration cancelled")
            return 1
    out = Path(args.out)
    calib.save(out)
    verify_out = Path(args.verify_out) if args.verify_out else out.with_name(out.stem + "_verify.png")
    _write_image(verify_out, verification_image(frame, calib))
    _report(calib)
    print(f"saved {out}\nsaved {verify_out}")
    return 0


def cmd_verify(args) -> int:
    calib = Calibration.load(args.calib)
    frame = read_frame(args.video, args.at)
    if (frame.shape[1], frame.shape[0]) != tuple(calib.image_size):
        print(f"warning: frame size {frame.shape[1]}x{frame.shape[0]} != calibrated {calib.image_size}")
    out = args.out or str(Path(args.calib).with_name(Path(args.calib).stem + f"_verify_{args.at:g}s.png"))
    _write_image(out, verification_image(frame, calib))
    _report(calib)
    print(f"saved {out}")
    return 0


def cmd_align(args) -> int:
    from .linefit import compare_to_paint, holdout_errors, median_background, refine_with_lines

    calib = Calibration.load(args.calib)
    ref = read_frame(args.video, args.start)
    img = median_background(args.video, args.start, args.end, ref=ref)
    new = refine_with_lines(calib, img)
    hidden = holdout_errors(calib, img)
    print(f"{'painted line':<14}{'before (px)':>12}{'after (px)':>12}{'map moved (ft)':>16}{'hidden (px)':>13}{'hidden (ft)':>13}")
    for name, (b, a, ft) in compare_to_paint(calib, new, img).items():
        h = (f"{hidden[name][0]:.1f}", f"{hidden[name][1]:.2f}") if name in hidden else ("-", "-")
        print(f"{name:<14}{b:>12.1f}{a:>12.1f}{ft:>16.2f}{h[0]:>13}{h[1]:>13}")
    print("map moved: largest correction of court positions along that line")
    print("hidden: the error on that line when the fit was not allowed to see it")
    out = Path(args.out or args.calib)
    new.save(out)
    verify_out = out.with_name(out.stem + "_verify.png")
    _write_image(verify_out, verification_image(img, new))
    print(f"saved {out}\nsaved {verify_out}")
    return 0


def cmd_track(args) -> int:
    from .pipeline import TrackConfig, run_track

    calib = Calibration.load(args.calib)
    stem = Path(args.video).stem
    out_video = None if args.no_video else (args.out or f"out/{stem}_track.mp4")
    db = args.db or f"out/{stem}.db"
    cfg = TrackConfig(det_every=args.det_every, mode=args.mode, device=args.device, threads=args.threads,
                      ball_model=args.ball_model, ball_threshold=args.ball_threshold, ball_hybrid=args.ball_hybrid,
                      ball_adaptive=not args.no_ball_adaptive, crop_det=args.crop_det, use_yuv=args.yuv,
                      snap_lines=not args.no_snap_lines)
    summary = run_track(args.video, calib, args.start, args.end, out_video, db, cfg)
    summary_path = Path(db).with_name(f"{stem}_track_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved {db}" + (f"\nsaved {out_video}" if out_video else "") + f"\nsaved {summary_path}")
    return 0


def cmd_stats(args) -> int:
    from .stats import analyze_db

    report = analyze_db(args.db, args.session, write_shots=not args.read_only)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"saved {args.out}")
    return 0


# Compute tiers measurable on one machine: (ONNX Runtime device, CPU thread cap).
TIERS = {"cuda": ("cuda", None), "dml": ("dml", None), "cpu": ("cpu", None),
         "cpu4": ("cpu", 4), "cpu2": ("cpu", 2), "cpu1": ("cpu", 1)}


def cmd_bench(args) -> int:
    from .pipeline import TrackConfig, run_track
    from .players import RtmlibDetector

    calib = Calibration.load(args.calib)
    frame = read_frame(args.video, args.start)
    default_cv_threads = cv2.getNumThreads()
    rows = []
    for tier in args.tiers.split(","):
        device, threads = TIERS[tier]
        try:
            from .players import court_player_roi

            det_roi = court_player_roi(calib) if args.crop_det else None
            detector = RtmlibDetector(args.mode, device, threads=threads, det_roi=det_roi)
        except Exception as e:  # provider not installed, no GPU, ...
            print(f"{tier}: unavailable ({e})")
            continue
        cv2.setNumThreads(threads or default_cv_threads)  # OpenCV work (ball, render) gets the same cap
        detector.warmup(frame)
        cfg = TrackConfig(det_every=args.det_every, mode=args.mode, device=device, threads=threads,
                          ball_model=args.ball_model, ball_threshold=args.ball_threshold,
                          ball_adaptive=not args.no_ball_adaptive, crop_det=args.crop_det, use_yuv=args.yuv)
        s = run_track(args.video, calib, args.start, args.start + args.seconds, None, None, cfg,
                      detector=detector, progress=False)
        ms = s["ms_per_frame"]
        rows.append({"tier": tier, "detector": s["detector"], "det_every": args.det_every,
                     "detect_ms": ms.get("detect"), "pose_ms": ms.get("pose"), "ball_ms": ms.get("ball"),
                     "analysis_fps": s["analysis_fps"], "video_fps": round(s["fps"], 2),
                     "realtime": bool(s["analysis_fps"] and s["analysis_fps"] >= s["fps"])})
    cv2.setNumThreads(default_cv_threads)

    print(f"\n| tier | detect ms | pose ms | ball ms | analysis fps | real time ({rows[0]['video_fps'] if rows else '?'} fps) |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['tier']} | {r['detect_ms']} | {r['pose_ms']} | {r['ball_ms']} | {r['analysis_fps']} | "
              f"{'yes' if r['realtime'] else 'no'} |")
    out = Path(args.out or f"out/bench_{Path(args.video).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"video": Path(args.video).name, "start": args.start, "seconds": args.seconds,
                               "rows": rows}, indent=2))
    print(f"saved {out}")
    return 0


def _parse_ranges(text: str) -> list[tuple[float, float]]:
    return [tuple(float(x) for x in part.split("-")) for part in text.split(",") if part]


def _ball_detector_factory(kind: str, calib: Calibration, model: str | None, device: str,
                           threshold: float | None = None, adaptive: bool = False):
    """A function returning a reset detector, reusing one instance (ONNX sessions are slow to build)."""
    from .ball import BallDetector, LearnedBallDetector, detection_roi

    if kind == "learned" and model and str(model).endswith(".pbm"):
        from .native import NativeMicroBallDetector

        det = NativeMicroBallDetector(
            model, threshold=0.65 if threshold is None else threshold, adaptive=adaptive
        )
    elif kind == "learned":
        det = LearnedBallDetector(model, device, threshold=0.7 if threshold is None else threshold)
    else:
        det = BallDetector()
    roi = detection_roi(calib)

    def make():
        det.set_roi(roi)
        det.reset()
        return det
    return make


def cmd_ball_train(args) -> int:
    from .balldata import autolabel, cache_frames, load_labels, merge_labels, save_labels, triplet_frames

    stem = Path(args.video).stem
    labels_path = Path(args.labels or f"out/ball_dataset/{stem}_auto.json")
    if not labels_path.exists():
        calib = Calibration.load(args.calib)
        fps, labels = autolabel(args.video, calib, _parse_ranges(args.ranges))
        save_labels(labels_path, args.video, fps, labels, {"ranges": args.ranges})
    meta, labels = load_labels(labels_path)
    fps = meta["fps"]
    n_auto = len(labels)
    human = []
    for path in filter(None, (args.extra_labels or "").split(",")):
        human += load_labels(path)[1]
    labels = merge_labels(labels, human, fps)
    (v0, v1), = _parse_ranges(args.val)
    gap = 2.0  # seconds kept out on both sides of the validation window: neighbouring frames look alike
    val = [lb for lb in labels if v0 <= lb.frame / fps < v1][:: args.stride]
    train = [lb for lb in labels if not (v0 - gap <= lb.frame / fps < v1 + gap)][:: args.stride]
    # Hand labels are few next to thousands of auto labels; repeat them so they actually shape the model.
    train += [lb for lb in train if lb.source == "human"] * (args.human_weight - 1)
    n_neg = sum(not lb.visible for lb in train)
    print(f"{n_auto} auto + {len(human)} human labels -> train {len(train)} ({n_neg} negatives), "
          f"val {len(val)} (every {args.stride}th)")
    frame_dir = cache_frames(args.video, triplet_frames(train + val), f"out/ball_dataset/frames_{stem}")
    from .ballnet import train as train_net

    report = train_net(train, val, frame_dir, args.out, epochs=args.epochs, batch=args.batch, workers=args.workers,
                       crop=args.crop)
    report.update({"labels": str(labels_path), "extra_labels": args.extra_labels, "human_labels": len(human),
                   "val_window_s": [v0, v1]})
    Path(args.out, "train_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("best_val_hit_rate", "train_labels", "val_labels", "device")}))
    if report.get("export_error"):
        print(f"saved {Path(args.out, 'ballnet.pt')} only: ONNX export failed (see the command above, or "
              f"`pip install onnx` in this environment and retrain)")
        return 1
    print(f"saved {Path(args.out, 'ballnet.onnx')}")
    return 0


def cmd_ball5_mine(args) -> int:
    from .ball5train import candidates, mine
    from .balldata import save_labels

    labels, fps, skip = [], 30.0, _parse_ranges(args.skip)
    ranges = _parse_ranges(args.ranges)
    for start, end in ranges:
        fps, cands = candidates(args.video, args.model, args.device, start, end)
        labels += mine(cands, fps, args.balls // len(ranges), args.hard // len(ranges), skip, args.one_court)
    out = args.out or f"out/ball_dataset/{Path(args.video).stem}_mined.json"
    save_labels(out, args.video, fps, labels, {"ranges": args.ranges, "skip": args.skip, "model": args.model})
    print(f"{sum(lb.visible for lb in labels)} balls and {sum(not lb.visible for lb in labels)} hard negatives in {out}")
    return 0


def cmd_ball5_train(args) -> int:
    from .ball5train import cut_strips, train
    from .balldata import load_labels

    skip: dict[str, list] = {}
    for item in args.skip:
        name, ranges = item.rsplit("=", 1)
        skip[Path(name).name] = _parse_ranges(ranges)
    strips = []
    for k, item in enumerate(args.data):
        video, paths = item.rsplit("=", 1)
        labels = [lb for p in paths.split(",") for lb in load_labels(p)[1]]
        out = Path(args.out) / "strips" / f"{k}_{Path(video).stem}"
        n = cut_strips(video, labels, out, skip.get(Path(video).name, ()))
        print(f"{Path(video).name}: {len(labels)} labels -> {n} crops")
        strips.append(out)
    val = None
    if args.val:
        name, r = args.val.rsplit("=", 1)
        (v0, v1), = _parse_ranges(r)
        val = (Path(name).name, v0, v1)
    train(strips, args.out, val, epochs=args.epochs, iters=args.iters, batch=args.batch, lr=args.lr, init=args.init)
    print(f"saved {Path(args.out, 'ballnet5.onnx')} and ballnet5_fp16.onnx (for GPUs)")
    return 0


def cmd_label(args) -> int:
    from . import label_ui

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    ranges = _parse_ranges(args.range)
    if args.review:
        from .balldata import load_labels

        frames = [lb.frame for lb in load_labels(args.out)[1]]
    elif args.mode == "hard":
        from .balldata import hard_frames, load_labels

        auto_path = args.auto_labels or f"out/ball_dataset/{Path(args.video).stem}_auto.json"
        frames = hard_frames(load_labels(auto_path)[1], fps, ranges, args.n, args.seed)
    else:
        per = -(-args.n // len(ranges))
        frames = sorted(f for r0, r1 in ranges for f in label_ui.sample_frames(fps, r0, r1, per, args.seed))
    print(f"{len(frames)} frames to label ({args.mode})")
    make = None
    if args.calib:
        kind = "learned" if args.ball_model else "classical"
        make = _ball_detector_factory(kind, Calibration.load(args.calib), args.ball_model, args.device)
    n = label_ui.run(args.video, args.out, frames, fps, make, review=args.review)
    print(f"{n} labels in {args.out}")
    return 0


def cmd_ball_eval(args) -> int:
    from .balldata import load_labels
    from .balleval import evaluate, evaluate_tracking

    meta, labels = load_labels(args.labels)
    if args.range:
        (r0, r1), = _parse_ranges(args.range)
        labels = [lb for lb in labels if r0 <= lb.frame / meta["fps"] < r1]
    if args.limit:
        labels = labels[:: max(1, len(labels) // args.limit)][: args.limit]
    calib = Calibration.load(args.calib)
    results = {"labels": args.labels, "source": sorted({lb.source for lb in labels})}
    from .review import is_ball5

    if is_ball5(args.ball_model):
        from .balleval import evaluate_review

        results |= evaluate_review(args.video, labels, args.ball_model, args.device)
        print(json.dumps(results, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2))
        return 0
    results["classical"] = evaluate(args.video, labels, _ball_detector_factory("classical", calib, None, "cpu"))
    if args.ball_model:
        results["learned"] = evaluate(args.video, labels,
                                      _ball_detector_factory("learned", calib, args.ball_model, args.device,
                                                             threshold=args.ball_threshold, adaptive=False))
    if args.tracking:
        results["classical_tracked"] = evaluate_tracking(args.video, labels, calib,
                                                         _ball_detector_factory("classical", calib, None, "cpu"))
        if args.ball_model:
            results["learned_tracked"] = evaluate_tracking(
                args.video, labels, calib,
                _ball_detector_factory("learned", calib, args.ball_model, args.device,
                                       threshold=args.ball_threshold, adaptive=args.ball_adaptive))
    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


def cmd_player_label(args) -> int:
    from . import label_ui, player_label_ui

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    if args.review:
        from .playereval import load_player_labels

        frames = [f.frame for f in load_player_labels(args.out)[1]]
    else:
        ranges = _parse_ranges(args.range)
        per = -(-args.n // len(ranges))
        frames = sorted(f for r0, r1 in ranges for f in label_ui.sample_frames(fps, r0, r1, per, args.seed))
    print(f"{len(frames)} frames to label")
    n = player_label_ui.run(args.video, args.out, frames, fps, review=args.review)
    print(f"{n} labelled frames in {args.out}")
    return 0


def cmd_player_eval(args) -> int:
    from .pipeline import TrackConfig, run_track
    from .playereval import PlayerScorer, load_player_labels

    meta, labels = load_player_labels(args.labels)
    if not labels:
        raise ValueError(f"no labelled frames in {args.labels}")
    fps = meta["fps"]
    scorer = PlayerScorer(labels, args.max_match_ft)
    # Start early enough for the tracker to confirm the players before the first labelled frame.
    start = max(min(f.frame for f in labels) / fps - args.lead, 0.0)
    end = max(f.frame for f in labels) / fps + 0.1
    cfg = TrackConfig(det_every=args.det_every, mode=args.mode, device=args.device)
    run_track(args.video, Calibration.load(args.calib), start, end, cfg=cfg, frame_hook=scorer.hook)
    results = {"labels": args.labels, "calib": args.calib, **scorer.summary()}
    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


def cmd_keypoints(_args) -> int:
    for name, (x, y) in court.KEYPOINTS.items():
        print(f"{name:<24} x={x:>5.1f} ft  y={y:>5.1f} ft")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pbos", description="pickleballOS tools")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("calibrate", help="click court keypoints and save the homography")
    c.add_argument("--video", required=True, help="video file (or image) from the fixed camera")
    c.add_argument("--at", type=float, default=0.0, help="timestamp in seconds of the frame to use")
    c.add_argument("--court-id", default="court1")
    c.add_argument("--out", default="calib/court1.json")
    c.add_argument("--points", help="skip the UI: JSON {keypoint_name: [u, v]} or an existing calibration")
    c.add_argument("--distort", action="store_true", help="jointly fit radial lens distortion k1 (needs >= 6 points)")
    c.add_argument("--verify-out", help="where to write the verification PNG (default: next to --out)")
    c.set_defaults(func=cmd_calibrate)

    v = sub.add_parser("verify", help="re-check a saved calibration on another frame (did the camera move?)")
    v.add_argument("--calib", required=True)
    v.add_argument("--video", required=True)
    v.add_argument("--at", type=float, default=0.0)
    v.add_argument("--out")
    v.set_defaults(func=cmd_verify)

    al = sub.add_parser("align", help="fit a saved calibration to the painted lines (sub-pixel, with lens distortion)")
    al.add_argument("--calib", required=True)
    al.add_argument("--video", required=True)
    al.add_argument("--start", type=float, default=0.0, help="seconds; the camera must stand still from here ...")
    al.add_argument("--end", type=float, default=60.0, help="... to here. Players are removed by a median over time")
    al.add_argument("--out", help="default: overwrite --calib")
    al.set_defaults(func=cmd_align)

    t = sub.add_parser("track", help="track players, log court positions, render the overlay video")
    t.add_argument("--video", required=True)
    t.add_argument("--calib", required=True, help="calibration JSON (valid at --start)")
    t.add_argument("--start", type=float, default=0.0, help="seconds")
    t.add_argument("--end", type=float, help="seconds (default: end of video)")
    t.add_argument("--out", help="overlay video path (default: out/<video>_track.mp4)")
    t.add_argument("--db", help="SQLite event log (default: out/<video>.db)")
    t.add_argument("--no-video", action="store_true", help="skip rendering; positions and stats only")
    t.add_argument("--det-every", type=int, default=2, help="run detector + pose every N frames")
    t.add_argument("--mode", default="lightweight", choices=["nano", "tiny", "lightweight", "balanced", "performance"])
    t.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"],
                   help="cuda needs onnxruntime-gpu, dml needs onnxruntime-directml")
    t.add_argument("--threads", type=int, help="cap CPU inference threads")
    t.add_argument("--ball-model", help="learned ball detector (.onnx or Rust MicroBallNet .pbm); default classical. "
                   "A BallNet5 .onnx analyses the whole clip first (recordings only, most accurate)")
    t.add_argument("--no-snap-lines", action="store_true",
                   help="do not align the calibration to the painted lines (at the start with a BallNet5 model, "
                        "after a camera move otherwise)")
    t.add_argument("--ball-threshold", type=float, default=None,
                   help="learned detector peak threshold (default 0.65 for .pbm, 0.7 for .onnx)")
    t.add_argument("--ball-hybrid", action="store_true",
                   help="classical global recall + fast 256x256 cropped BallNet precision around tracker hint")
    t.add_argument("--no-ball-adaptive", action="store_true",
                   help="for .pbm MicroBallNet, force full-court inference every frame instead of adaptive crop-first")
    t.add_argument("--crop-det", action="store_true", help="crop player detector input to calibrated court ROI")
    t.add_argument("--yuv", action="store_true", help="decode directly to YUV420p via ffmpeg pipe")
    t.set_defaults(func=cmd_track)

    st = sub.add_parser("stats", help="derive shots and match stats from an event-log SQLite file")
    st.add_argument("--db", required=True, help="SQLite event log from pbos track")
    st.add_argument("--session", help="session UUID (default: latest session in --db)")
    st.add_argument("--read-only", action="store_true", help="do not write/update the shots table")
    st.add_argument("--out", help="optional JSON output path")
    st.set_defaults(func=cmd_stats)

    b = sub.add_parser("bench", help="measure analysis speed per compute tier (no video output)")
    b.add_argument("--video", required=True)
    b.add_argument("--calib", required=True)
    b.add_argument("--start", type=float, default=0.0)
    b.add_argument("--seconds", type=float, default=20.0)
    b.add_argument("--tiers", default="cuda,cpu,cpu4,cpu2", help=f"comma list from {sorted(TIERS)}")
    b.add_argument("--det-every", type=int, default=2)
    b.add_argument("--mode", default="lightweight", choices=["nano", "tiny", "lightweight", "balanced", "performance"])
    b.add_argument("--ball-model", help="benchmark with the learned ball detector (.onnx or .pbm)")
    b.add_argument("--ball-threshold", type=float, default=None)
    b.add_argument("--no-ball-adaptive", action="store_true")
    b.add_argument("--crop-det", action="store_true")
    b.add_argument("--yuv", action="store_true")
    b.add_argument("--out")
    b.set_defaults(func=cmd_bench)

    bt = sub.add_parser("ball-train", help="auto-label the ball with the classical tracker and train the learned detector")
    bt.add_argument("--video", required=True)
    bt.add_argument("--calib", required=True)
    bt.add_argument("--ranges", default="20-460,480-699", help="seconds to auto-label, e.g. 20-460,480-699")
    bt.add_argument("--val", default="380-460", help="validation window in seconds (kept out of training)")
    bt.add_argument("--labels", help="existing labels JSON (skips auto-labelling)")
    bt.add_argument("--extra-labels", help="human labels from pbos label, comma-separated; override auto labels, "
                    "'not visible' answers become negatives. Labels inside the --val window are never trained on")
    bt.add_argument("--stride", type=int, default=1, help="use every Nth label")
    bt.add_argument("--human-weight", type=int, default=5, help="repeat each human label this many times per epoch")
    bt.add_argument("--epochs", type=int, default=12)
    bt.add_argument("--batch", type=int, default=32)
    bt.add_argument("--workers", type=int, default=4)
    bt.add_argument("--crop", type=int, default=256, help="training crop size in px (multiple of 8)")
    bt.add_argument("--out", default="models/ballnet")
    bt.set_defaults(func=cmd_ball_train)

    bm = sub.add_parser("ball5-mine", help="label footage with a BallNet5 and its look-ahead path, for retraining")
    bm.add_argument("--video", required=True)
    bm.add_argument("--model", required=True, help="existing ballnet5 .onnx")
    bm.add_argument("--ranges", required=True, help="seconds to use, e.g. 45-298")
    bm.add_argument("--skip", default="", help="seconds never to label (evaluation windows)")
    bm.add_argument("--balls", type=int, default=0,
                    help="also keep this many of its own ball positions. Off by default: training on them made the "
                         "model worse, because its mistakes come back as labels. Check them with `pbos label --review`")
    bm.add_argument("--hard", type=int, default=1500, help="number of hard negatives")
    bm.add_argument("--one-court", action="store_true",
                    help="only one ball can be in view, so moving false answers are safe negatives too")
    bm.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    bm.add_argument("--out")
    bm.set_defaults(func=cmd_ball5_mine)

    b5 = sub.add_parser("ball5-train", help="train the five-frame ball detector (needs torch)")
    b5.add_argument("--data", action="append", required=True, metavar="VIDEO=LABELS.json[,MORE.json]")
    b5.add_argument("--skip", action="append", default=[], metavar="VIDEO=A-B[,C-D]", help="seconds kept out of training")
    b5.add_argument("--val", metavar="VIDEO=A-B", help="validation seconds (kept out of training)")
    b5.add_argument("--init", help="start from this ballnet5.pt")
    b5.add_argument("--epochs", type=int, default=14)
    b5.add_argument("--iters", type=int, default=350, help="batches per epoch")
    b5.add_argument("--batch", type=int, default=24)
    b5.add_argument("--lr", type=float, default=1.2e-3)
    b5.add_argument("--out", default="models/ballnet5")
    b5.set_defaults(func=cmd_ball5_train)

    lb = sub.add_parser("label", help="click the ball (or mark it hidden) on random frames: ground truth")
    lb.add_argument("--video", required=True)
    lb.add_argument("--out", required=True, help="labels JSON (created or resumed)")
    lb.add_argument("--range", default="380-460", help="seconds to sample from, e.g. 380-460 or 20-378,480-699")
    lb.add_argument("--mode", default="random", choices=["random", "hard"],
                    help="random: unbiased frames (for evaluation); hard: frames inside gaps where the classical "
                         "tracker lost a ball in play (for training)")
    lb.add_argument("--auto-labels", help="auto labels used by --mode hard (default out/ball_dataset/<video>_auto.json)")
    lb.add_argument("--review", action="store_true", help="walk the labels already in --out to confirm or fix them")
    lb.add_argument("--n", type=int, default=200)
    lb.add_argument("--seed", type=int, default=0)
    lb.add_argument("--calib", help="show a detector suggestion ring (needs the calibration)")
    lb.add_argument("--ball-model", help="suggest with the learned detector instead of the classical one")
    lb.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    lb.set_defaults(func=cmd_label)

    be = sub.add_parser("ball-eval", help="precision/recall of ball detectors against labels")
    be.add_argument("--video", required=True)
    be.add_argument("--calib", required=True)
    be.add_argument("--labels", required=True)
    be.add_argument("--ball-model")
    be.add_argument("--ball-threshold", type=float, help="override learned detector threshold")
    be.add_argument("--ball-adaptive", action="store_true", help="evaluate .pbm model in adaptive crop-first mode")
    be.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    be.add_argument("--limit", type=int, help="evaluate an evenly spaced subset of this size")
    be.add_argument("--range", help="only labels in this time window, e.g. 380-460 (the held-out window)")
    be.add_argument("--tracking", action="store_true",
                    help="also score the full tracker (frames played in order) on the same labels")
    be.add_argument("--out")
    be.set_defaults(func=cmd_ball_eval)

    pl = sub.add_parser("player-label", help="click where each player stands (in/out) on random frames: ground truth")
    pl.add_argument("--video", required=True)
    pl.add_argument("--out", required=True, help="labels JSON (created or resumed)")
    pl.add_argument("--range", default="380-460", help="seconds to sample from, e.g. 380-460 or 20-200,480-699")
    pl.add_argument("--review", action="store_true", help="walk the frames already in --out to confirm or fix them")
    pl.add_argument("--n", type=int, default=100)
    pl.add_argument("--seed", type=int, default=0)
    pl.set_defaults(func=cmd_player_label)

    pe = sub.add_parser("player-eval", help="score the court map's player positions against labels")
    pe.add_argument("--video", required=True)
    pe.add_argument("--calib", required=True, help="calibration to evaluate (labels are pixels, so any calibration works)")
    pe.add_argument("--labels", required=True)
    pe.add_argument("--det-every", type=int, default=2)
    pe.add_argument("--mode", default="lightweight", choices=["nano", "tiny", "lightweight", "balanced", "performance"])
    pe.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    pe.add_argument("--lead", type=float, default=3.0, help="seconds of tracking before the first labelled frame")
    pe.add_argument("--max-match-ft", type=float, default=6.0, help="a map position further away counts as a miss")
    pe.add_argument("--out")
    pe.set_defaults(func=cmd_player_eval)

    k = sub.add_parser("keypoints", help="list the court keypoint names and their court coordinates")
    k.set_defaults(func=cmd_keypoints)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CalibrationError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
