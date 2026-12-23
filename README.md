# pickleballOS

Low-cost, privacy-first pickleball analytics and ranking from one fixed camera. Thesis project.
Architecture, decisions, risks and evaluation plan: **[DESIGN.md](DESIGN.md)**.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,cpu]"  # Windows; use .venv/bin/python on Linux/macOS
.venv/Scripts/python -m pip install --no-deps rtmlib  # its opencv-contrib dep clashes with opencv-python
.venv/Scripts/python -m pytest
```

**NVIDIA GPU (optional):** use `.[dev,gpu]` instead of `.[dev,cpu]` (uninstall `onnxruntime` first; the
two builds overwrite each other). CUDA and cuDNN come as pip wheels, so only the NVIDIA driver is
needed. Then add `--device cuda` to `pbos track`. The CPU path stays the reference; the GPU is an
optional speed tier.

Sample videos are not in the repo (third-party footage, and raw video never goes in git). Put them
in the project root or `samples/`.

## Phase 2 — court calibration

The camera is fixed, so the court is calibrated once by clicking painted line intersections.
Any **4 or more** of the 12 keypoints work; click **6+** so the tool can report a real error.

```bash
pbos keypoints                                             # list keypoint names and court coordinates
pbos calibrate --video dsrgtsdg.mp4 --at 200 --out calib/court1.json
```

In the window: click the keypoint highlighted in the mini court (camera side is at the bottom),
`s` skip a point you can't see, `u` undo, `Enter` fit and review, `q` quit. The loupe in the corner
magnifies the area under the cursor. The review screen shows the court re-projected on the frame
(with per-point error in feet) next to a top-down warp; `Enter` saves.

Outputs: `calib/court1.json` (homography image px → court ft, clicked points, rms/max error) and
`calib/court1_verify.png`.

Check that the camera hasn't moved, on any later frame:

```bash
pbos verify --calib calib/court1.json --video dsrgtsdg.mp4 --at 600
```

Scripted / reproducible calibration (no window): `--points file.json` with `{"keypoint_name": [u, v]}`.
**Accuracy without a tape measure.** The report shows two errors per keypoint. *Fit error* is how
well the fitted court matches the clicks, which flatters the fit. *Held-out* error re-fits without that
point and predicts it, using the painted lines as the ruler; that one is the honest accuracy estimate.
Click as many of the 12 points as you can see: held-out error shrinks and becomes more stable with
more points.

`calib/samples/dsrgtsdg_points.json` is a 5-point example for the corner camera in `dsrgtsdg.mp4`
(fit 0.09 ft, held-out ~0.6 ft, because only 5 points on one half are visible; the re-projected net,
which was not clicked, lands on the real net). It is valid for
~20–460 s of that video only: the camera is re-aimed at ~460 s, which `pbos verify --at 600` shows.

**Fit it to the painted lines.** Hand clicks are a few pixels off, and a homography cannot describe a
wide lens, which bends lines most where the players stand. `pbos align` fixes both: it averages the players
away, finds the painted lines to a fraction of a pixel and fits a full camera with lens distortion to them.

```bash
pbos align --calib calib/samples/dsrgtsdg.json --video dsrgtsdg.mp4 --start 20 --end 440
```

It prints the distance to every painted line before and after, plus the error on each line when that line was
hidden from the fit. Results for the two sample calibrations (both are saved aligned):

| | Clicked | Aligned | A hidden line (honest estimate) |
|---|---|---|---|
| `dsrgtsdg`, distance to the paint | 0.7–15 px | 0.1–1.9 px | 0.6–31 px |
| `dsrgtsdg`, on the court | up to **3.8 ft** off (far right corner) | | 0.2–1.2 ft |
| `todd`, distance to the paint | 0.2–3.7 px | 0.1–3.3 px | 0.3–7.2 px |
| `todd`, on the court | up to 0.34 ft off | | 0.05–0.4 ft |

`pbos track` does the same by itself (switch off with `--no-snap-lines`) and keeps the original
calibration when the lines cannot be found.

**Naming for side/corner cameras:** "near" is the half the camera looks into most directly, "left"
is the sideline closest to the camera. Any consistent choice works; it only fixes which way the court
map is drawn.

## Phase 3 — player tracking, distance, court map

```bash
pbos track --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --start 420 --end 500
```

What it does per frame: YOLOX person detection (every `--det-every` frames) → drop people outside
the court → RTMPose ankles for the rest → ankle midpoint through the homography → Kalman tracker in
court feet → P1–P4 slots → distance covered. A camera-move check (a cheap per-frame scene-change test,
plus an ORB check each second) re-aligns the calibration when the camera is re-aimed and pauses
tracking during cut-aways. Models download to `~/.cache/rtmlib` on first run.

Outputs in `out/` (git-ignored): `<video>_track.mp4` (overlay with source audio), `<video>.db`
(SQLite: session, 10 Hz positions, camera events) and `<video>_track_summary.json` (distances in metres,
camera events, ms per stage, FPS).

Measured on the sample (420–500 s, CPU only, Ryzen 7 5800H, 1280×720, detector every 2nd frame):
**34.5 fps analysis** (decode 2.7, camera 1.9, detect 10.7, pose 13.0, track 0.6 ms/frame), 26 fps
including overlay render + H.264 encode. It caught the 10 s cut-away at 430 s and the camera
re-aim at 475 s.

The sample calibration used to have only near-half points, which put far-court positions up to 3.8 ft off.
It is now fitted to all painted lines (`pbos align`, above).

### Checking player positions (human labels)

Is a player really where the map puts them? Label random frames, then score the map against them:

```bash
.venv/Scripts/pbos player-label --video dsrgtsdg.mp4 --range 380-460 --n 100 --out out/player_dataset/dsrgtsdg_players.json
.venv/Scripts/pbos player-eval --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json     --labels out/player_dataset/dsrgtsdg_players.json --device cuda
```

For every player of this court (not other courts or spectators), click the floor **midway between
their feet**. **Left-click** if that point is inside the painted lines (on a line counts as in),
**right-click** if it is outside. **Shift+click** when the feet are hidden (net post, another player):
it is a best guess, counted for "was the player found" but not for position error. **u** undoes the last
point, **Enter** finishes the frame, **s** skips a cut-away or unclear frame, **b** goes back, **q** quits.
Answers are saved after every frame and a rerun resumes; `--review` walks the labelled frames again.
About 100 frames take 15–20 minutes.

`player-eval` runs the real pipeline over the labelled window and reports:

- **found / recall** and **extra tracks**: players the map missed or invented;
- **position error** in feet (median and 90th percentile, near and far half): map position against the
  clicked point mapped through the same calibration, so this measures the ground point and tracker,
  *not* the calibration;
- **in/out agreement**: your in/out calls come from the painted lines, so they do catch calibration
  errors. *Calibration agrees* checks the clicked point through the calibration alone; *map agrees*
  checks the map position. Every disagreement is listed with its time.

Labels are image pixels, so the same labels score any later calibration (e.g. one re-clicked with
far-court points) or ground-point change.

## Phase 4 (part 1) — ball, bounces, speed

Runs inside `pbos track`. The ball is found with classical vision (moving + optic-yellow + ball-sized
blobs, no training data). The court homography can't place a ball that is in the air, so the
tool recovers the full 3D camera from the calibration and fits each flight with a gravity arc.
That gives the ball's ground track on the court map and its horizontal speed. Bounces are placed
exactly through the homography at touchdown and logged with the hits in the `events` table.

On the sample (420–500 s, including dead time and a 10 s cut-away): ball found in 53% of frames,
3D arc in 41%, 16 bounces and 24 hits logged. The recovered camera is about 5 ft high, 7 ft outside
the near sideline, with a ~660 px focal length (≈ 88° wide lens); the projected net tape lands on the
real one. Dink speeds read 11–32 km/h horizontal. CPU cost: 6 ms/frame; the whole pipeline analyses
at 25.5 fps on CPU. Speeds are estimates (drag is ignored) and haven't been checked against ground
truth yet.

**Temporal tracking.** The fitted arc predicts where the ball goes next. The track coasts through
short occlusions (drawn as a thin, dim ring), picks the ball up again after hits, and runs a
relaxed second detection near the prediction for motion-blurred frames. On a 10 s rally that took
the track from 20 fragments to one continuous track (detections 228 → 252 of 299 frames). Over the
whole 80 s sample, ball detection went from 53% to 65% of frames, and 76% of frames are tracked
(the rest is mostly dead time and the cut-away).

**Locking onto the right ball.** Scored as a whole (detector + tracker, frames played in order) on the
216 hand-labelled frames, the tracker used to do *worse* than the bare detector: F1 0.46 against
0.70. It latched onto blobs that are not the ball in play (shoes, shirts, balls on the next court)
and never let go, and it coasted short arcs far off-screen. Three changes fix that:

- candidates the main track doesn't take feed side tracks, and the tracker switches to one whose
  points fit a ballistic arc when the main track has no arc or has lost the ball;
- a main track with 8 points and still no arc is retired; it keeps absorbing its blob, so the blob
  isn't picked up again;
- coasting on an arc lasts at most as long as the arc was observed (0.15–0.5 s) and stops when the
  prediction leaves the picture.

| Classical detector, 380–460 s, human labels | Precision | Recall | F1 |
|---|---|---|---|
| Detector alone (strongest blob, 5 px) | 0.73 | 0.67 | 0.70 |
| Tracker before (8 px) | 0.47 | 0.46 | 0.46 |
| **Tracker now** (8 px) | **0.76** | **0.73** | **0.74** |

Most of the remaining misses are frames where the detector has no candidate on the ball at all.
Reproduce with `pbos ball-eval ... --tracking`. Ball cost stays ~5 ms/frame.

**Court map.** Top-down, camera side at the bottom, with the kitchens shaded and 3–5 ft of run-off
around the court. Players are slot-coloured dots with their last 2 s of movement; the ball's ground
track (from the 3D arc) is a yellow dot that grows with height, with its recent path; bounces are
fading rings. Ball speed is shown in km/h and distance covered in metres (court geometry stays in
feet internally, since the court is specified in feet).
## Phase 4 (part 2) — audio contacts, fusion, rallies

Also inside `pbos track`. The soundtrack is scanned for paddle pops: sharp 1.5–6 kHz bursts at
least 12 dB above the past second's background. Pops are fused with the ball track's direction
changes and the players' wrists from pose:

- **hit**: a pop plus a direction change at a wrist, or a pop while a ball in flight reaches a wrist
  (the contact itself hidden from the camera). Credited to that player.
- **bounce**: a low, falling direction change away from the players; placed exactly on the court.
- dropped: pops from other courts, a dead ball rolling or being caught.

Hits group into rallies (gaps under 3 s). The overlay gets a **RALLY TOTAL · OBSERVED CONTACTS**
card, and the log gets `contact` / `bounce` events (with their source: `audio+vision` or `audio`),
raw `ball_break` events for evaluation, and a `rallies` table.

On the sample (420–500 s): 241 audio onsets → 60 hits and 10 bounces in 5 rallies. Without fusion,
vision alone had logged 85 "hits". One 17 s dink rally was checked frame by frame and is real. Exact
hit precision and recall still need labelled events.

## Learned ball detector (experimental)

A small U-Net (0.48M parameters, our own code; the idea comes from TrackNet) looks at frames t-2,
t-1 and t at full resolution and outputs a heatmap of where the ball is at t. Its peaks feed the
same tracker, so the arcs, coasting and fusion all still apply.

```bash
# needs PyTorch: CUDA build for GPU training, or the CPU build (slower)
pbos ball-train --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json            # -> models/ballnet/ballnet.onnx
pbos track --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --start 380 --end 460 \
    --device cuda --ball-model models/ballnet/ballnet.onnx
```

`ball-train` first **auto-labels** the video with the classical tracker. It keeps only detections
within 3 px of a fitted 3D arc, which gives 5,474 precise labels on the sample. It holds out
380–460 s for validation, caches the frames it needs (`out/ball_dataset/`, about 1.9 GB, git-ignored)
and trains. The weights are written to `models/`, also git-ignored because they derive from
third-party footage.

**Results so far** (held-out window 380–460 s, threshold 0.7):

| | Classical | Learned, CPU-trained (128 px crops, 10 epochs, ~30 min) | Learned, GPU-trained (256 px crops, 12 epochs, ~10 min) |
|---|---|---|---|
| Precision / recall vs held-out auto-labels | 0.86 / 0.82 | 0.85 / 0.84 | **0.87** / 0.74 |
| Median error | (label source) | 0.69 px | **0.34 px** |
| Ball detected (pipeline) | 69.5% of frames | **78.9%** | 63.3% |
| On a fitted 3D arc (speed, court map) | 44.5% | 36.2% | **55.2%** |
| Detector cost, RTX 3060 | 5 ms | 33 ms | 31 ms (CPU: ~310 ms) |

The GPU-trained model gives the most usable output: more of its detections land on physically
consistent arcs, so more frames get a ball speed and a court-map position. It finds the ball in
fewer frames, though. Lowering its threshold to 0.5 barely changes that (66.8% detected, 54.8% on
arcs). Both models learned from auto-labels, which only contain frames the classical tracker
already handled. The hard frames (blur, occlusion, slow balls) are what's missing, and the
auto-label precision/recall rows are biased for the same reason.

**Against human labels** (the fair test: 250 random frames from 380–460 s labelled by hand,
216 with the ball visible; 5 px tolerance):

| | Precision | Recall | F1 |
|---|---|---|---|
| Classical | 0.73 | 0.67 | 0.70 |
| Learned v1 (auto labels), threshold 0.4 | 0.77 | 0.69 | **0.73** |
| Learned v2 (+500 hand-labelled hard frames), threshold 0.4 | 0.77 | 0.66 | 0.71 |

- **Auto labels inflated the earlier scores.** On human labels, classical drops from 0.84 to 0.70.
- **The detectors fail on the same frames.** Taking classical *or* learned only raises the share
  with the ball among the candidates from 70% to 71%.
- **Most shared misses aren't detector failures.** Both miss 62 of the 216 visible frames, and
  inspecting them shows mostly balls hidden behind a player (labelled where the ball should be),
  balls held in a hand between points, and small balls in the far half (50 of the 62).
- **v2 didn't improve yet**, for two fixable reasons: guessed positions of hidden balls teach the
  model to fire on shirts, and 384 human positives are swamped by 5,474 auto labels (`--human-weight`,
  default 5, now repeats them).
- **Caveat:** the best thresholds were picked on this same test set, so the learned rows are slightly
  optimistic. At the default 0.7, v1 scores F1 0.69 and v2 0.58: hand labels made v2 less confident
  overall.

The classical detector stays the default. The learned one isn't yet worth its ~30 ms per frame.

**Training environment.** Training doesn't need the project's ONNX Runtime environment, just
PyTorch. If PyTorch with CUDA is already installed in another Python, reuse it instead of
downloading it again:

```bash
py -3.13 -m venv --system-site-packages .venv-gpu-train   # sees the system torch
.venv-gpu-train/Scripts/python -m pip install opencv-python onnx
.venv-gpu-train/Scripts/python -m pip install --no-deps -e .
.venv-gpu-train/Scripts/pbos ball-train --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --out models/ballnet_gpu
```

### Labelling the ball (human labels)

Two kinds of labels, kept apart in time so the test stays fair:

| | Test set | Training set |
|---|---|---|
| Purpose | Honest precision/recall for any detector | Teach the model what the classical detector misses |
| Frames | Random, from the held-out window 380–460 s | "Hard": inside short gaps where the tracker lost a ball in play |
| Command | `--mode random --range 380-460` | `--mode hard --range 20-378,480-699` |
| How many | 200–300 | 300–1000 (more is better) |

```bash
# 1. test set (random frames, held-out window)
.venv/Scripts/pbos label --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json     --mode random --range 380-460 --n 250 --out out/ball_dataset/dsrgtsdg_test.json

# 2. training set (hard frames, training ranges); the learned model draws the suggestion ring
.venv/Scripts/pbos label --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json     --mode hard --range 20-378,480-699 --n 500 --out out/ball_dataset/dsrgtsdg_hard.json     --ball-model models/ballnet_gpu/ballnet.onnx --device cuda

# 3. retrain with them, then compare on the test set
.venv-gpu-train/Scripts/pbos ball-train --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json     --extra-labels out/ball_dataset/dsrgtsdg_hard.json --out models/ballnet_v2
.venv/Scripts/pbos ball-eval --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json     --labels out/ball_dataset/dsrgtsdg_test.json --ball-model models/ballnet_v2/ballnet.onnx --device cuda
```

**What counts as visible:** you can see at least part of the ball (a blurred streak counts; click
its middle). Press **n** when it is hidden behind a player or paddle, held in a hand or pocket between
points, or out of frame. Never click where you *think* the ball is: guessed positions teach the model
to fire on shirts. To fix labels already made, add `--review`: it walks the existing labels in `--out`,
showing each answer as the ring (or "NOT VISIBLE"). Enter keeps it, a click moves it, n marks it hidden.

In the window: **left-click** on the ball's centre (the loupe in the corner magnifies the area under
the cursor). Press **Enter/Space** if the yellow suggestion ring is already right, **n** if the ball isn't
visible (see above), **s** to skip a frame you're unsure about, **b** to go
back, and **q** to stop. Every answer is saved immediately; running the same command again resumes
where you left off. Click the ball itself, not its shadow, and use **n** freely: "not visible" frames
teach the model when *not* to fire.

Next steps, in order of impact:
1. **Human labels**, as above: a random test set for honest numbers and hard frames for training.
2. FP16 inference to bring the ~31 ms down.
3. Use both detectors: classical candidates for recall and learned ones for precision, letting the
   tracker's arc check pick between them.

The auto-label F1 for the classical detector is below 1.0 because the frame-level test runs it
without the tracker (fresh state, strongest blob). It is still a biased comparison; only human
labels settle it.

## BallNet5: the accurate path for recordings

```bash
pbos track --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --start 410 --end 428 \
    --device cuda --ball-model models/r1_future/ballnet5_fp16.onnx
```

With a BallNet5 model, `pbos track` goes through the clip twice. The first pass collects ball candidates,
player detections and camera checks for every frame. Only then does it choose the ball's path, using what
comes *after* each frame as well as before, and solve it in 3D as a chain of flights that share their
bounces and hits. It is for recordings and wants a GPU; the older models stay for live use.

**Ball in the image.** Held-out window 380–460 s, 230 frames (177 with a visible ball), 5 px tolerance, on
*audited* labels (see below):

| | Precision | Recall | F1 | Median error |
|---|---|---|---|---|
| Classical + tracker | 0.840 | 0.859 | 0.849 | 1.08 px |
| BallNet (GPU) + tracker | 0.949 | 0.944 | 0.946 | 0.90 px |
| MicroBallNet v2 + tracker (previous best) | 0.972 | 0.966 | 0.969 | 1.03 px |
| **BallNet5 + path** | **0.978** | **0.989** | **0.983** | **0.19 px** |

Only four balls out of 177 separate the last two rows, so on this camera the real gain is the sub-pixel
position, which the 3D fit depends on. The gap is wider on another venue. Balls found in sampled
frames, judged by eye (small samples; "all" means balls found by at least one system):

| | Todd | Gold medal match |
|---|---|---|
| BallNet5 + path | **42 of 44**, 7 wrong | 34 of 36, **1 wrong** |
| MicroBallNet v2 | 29 of 44, 5 wrong | **35 of 36**, 3 wrong |
| BallNet (GPU) | 10 of 44, 3 wrong | 23 of 36, 16 wrong |

**Ball on the court.** 379–460 s, against the previous tracker with MicroBallNet v2:

| | Before | Now |
|---|---|---|
| Frames with a 3D position | 1,296 | **1,700** |
| Jumps on the map of more than 4 ft in one frame | 24 | **0** |
| Height at bounces, 90th percentile (should be near 0) | 2.4 ft | **0.7 ft** |
| Ball to nearest player at hits, median | 6.9 ft | **4.3 ft** |
| Median error on simulated rallies, two cameras | 1.0 ft | **0.1–0.2 ft** |
| 90th percentile on simulated rallies | 7–11 ft | **0.4–1.0 ft** |

No sample video has measured ball positions, so the real-footage rows are consistency checks and
only the simulated rows are true errors. The solver is told that hits happen within a player's reach, so
the ball-to-player row partly measures its own input; without that hint it is 5.3 ft.

**The old test labels were wrong in places.** Of 220 frames marked "ball visible", about 30 show no ball
(most of them inside an advert) and 18 show it in a hand. `labels/dsrgtsdg_test_audited.json` is the
corrected set. Frames marked `held` or `ignore` are left out of the score. The tables further up used the old labels.

```bash
pbos ball-eval --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --device cuda \
    --labels labels/dsrgtsdg_test_audited.json --ball-model models/r1_future/ballnet5_fp16.onnx
```

**Training more on its own output did not help.** Two further rounds, scored on the same frames:

| | F1, held-out window | Other two venues, by eye |
|---|---|---|
| **Round 1**: classical, hand-made and first self-made labels (kept) | **0.983** | see above |
| Round 2: plus 12,500 of its own ball positions and 5,700 hard negatives | 0.934 | a few more balls, more shoes, knees and shirt logos |
| Round 3: plus the hard negatives only | 0.961 | no longer fooled by the scoreboard dot, a few more balls, some new false hits |

What would help is a person's labels: frames without a ball, and more venues. Label them with `pbos label`, then:

```bash
pbos ball5-mine --video other.mp4 --model models/r1_future/ballnet5.onnx --ranges 45-298 --device cuda   # hard negatives
pbos ball5-train --data other.mp4=labels/other.json,out/ball_dataset/other_mined.json \
    --init models/r1_future/ballnet5.pt --val other.mp4=200-230 --out models/ballnet5_new           # needs PyTorch
```

Known limits: the scoreboard's serve dot on the Todd video, a shoe or a cap can still be taken for the ball when no
ball is in play. A cut to another moment from the same camera is not noticed, so rallies on either side are joined.
The court cannot be aligned while the camera is actually swinging (about a second in the sample).

## Compute tiers

```bash
pbos bench --video dsrgtsdg.mp4 --calib calib/samples/dsrgtsdg.json --start 420 --seconds 20
```

Runs the analysis (no video output) on each available tier: `cuda`, `cpu` (all threads), `cpu4`, `cpu2`
(thread-capped to stand in for smaller machines). Prints a table and saves `out/bench_<video>.json`.

| Tier | Analysis fps (30 fps video) |
|---|---|
| CUDA, RTX 3060 Laptop | **40.1** (real time) |
| CPU, Ryzen 7 5800H, all threads | 25.3 |
| CPU, 4 threads | 23.4 |
| CPU, 2 threads | 18.6 |

Two fixes made the GPU pay off. The detector's built-in NMS is cut out and done on the CPU (it
took 6 ms on the GPU). Pose runs as one batched call with float32 preprocessing.

## Status

| Phase | | |
|---|---|---|
| 1 | DESIGN.md | done (v0.2, decisions folded in) |
| 2 | Calibration tool + leave-one-out accuracy | done |
| 3 | Player tracking → positions → distance, court map, camera-move check | done |
| 4 | Ball tracking, 3D arcs, bounces, speed, audio contacts, rallies | done (classical ball detector) |
| 4b | Learned ball detector: auto-labels, training, ONNX, labelling and eval tools | done; beats the classical detector on audited labels |
| 4c | Accurate path for recordings: BallNet5, look-ahead ball path, chained 3D flights, calibration fitted to painted lines | done; needs human labels from more venues |

License: [MIT](LICENSE).
