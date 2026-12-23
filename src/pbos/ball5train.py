"""Training data and training loop for BallNet5 (ballnet5.py).

Three steps, all local:

1. `mine` runs an existing BallNet5 plus the look-ahead path over footage and keeps two kinds of labels:
   - hard negatives: spots it answers with again and again that never move (a scoreboard dot, a shoe
     logo). Moving false answers are not used unless asked for, because on footage with several
     courts they are often real balls;
   - if asked for, frames where the path looks certain. Have a person check these first: used unchecked they
     brought the model's own mistakes back as labels and it began to fire on shoes and knees.
2. `cut_strips` stores a five-frame crop around each label in one file, so training never decodes video.
3. `train` fits the network. Every video gets the same say, however many labels it has.

Never mine or train on seconds that are used for evaluation: pass them in `skip`.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .balldata import BallLabel

STRIP = 320  # stored crop size; training takes a random 256 px window from it
CROP = 256


def _inside(frame: int, fps: float, ranges, margin_s: float = 0.0) -> bool:
    return any(a - margin_s <= frame / fps < b + margin_s for a, b in ranges)


def candidates(video: str, model_path: str, device: str, start: float, end: float, progress: bool = True):
    """(fps, {frame: [(p, u, v), ...]}) from a BallNet5 over [start, end) seconds."""
    from .review import LAG, Ball5Detector

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    f0, f1 = int(start * fps), min(int(end * fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    det, out = Ball5Detector(model_path, device), {}
    it = range(f0, f1)
    if progress:
        from tqdm import tqdm

        it = tqdm(it, unit="f", desc=f"{Path(video).name} {start:.0f}-{end:.0f}s")
    for f in it:
        ok, frame = cap.read()
        if not ok:
            break
        got = det.push(frame)
        if got is not None:
            out[f - LAG] = got
    cap.release()
    return fps, out


def mine(cands: dict[int, list], fps: float, n_ball: int = 0, n_hard: int = 1500, skip=(), one_court: bool = False,
         seed: int = 0) -> list[BallLabel]:
    """Labels from a model's own candidates, using the path before and after each frame to judge them."""
    from .balltrack2d import liveness, track_ball

    track = track_ball(cands)
    live = liveness(track)
    rng = np.random.default_rng(seed)
    pos, weight = [], []
    for f, (u, v, p) in track.items():
        near = [g for g in range(f - 3, f + 4) if g in track]
        if _inside(f, fps, skip, 1.0) or len(near) < 5 or p < 0.25 or live[f] < 1.5 \
                or np.mean([track[g][2] for g in near]) < 0.5:
            continue
        pos.append(BallLabel(f, u, v, True, "path"))
        weight.append(3.0 if p < 0.75 else 1.0)
    cell = Counter((int(u // 4), int(v // 4)) for cs in cands.values() for p, u, v in cs if p > 0.1)
    often = max(60, 0.02 * len(cands))
    neg, nweight = [], []
    for f, cs in cands.items():
        if _inside(f, fps, skip, 1.0):
            continue
        ball = track.get(f)
        for p, u, v in cs:
            if p < 0.12 or (ball and np.hypot(u - ball[0], v - ball[1]) < 40):
                continue
            a, b = int(u // 4), int(v // 4)
            static = sum(cell[a + i, b + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) > often
            moving = one_court and ball is not None and ball[2] > 0.7 and live[f] > 3
            if static or moving:
                neg.append(BallLabel(f, u, v, False, "hard"))
                nweight.append(p * (1 if static else 2))

    def pick(items, w, n):
        if not items:
            return []
        w = np.array(w) / np.sum(w)
        return [items[i] for i in rng.choice(len(items), min(n, len(items)), replace=False, p=w)]

    return sorted(pick(pos, weight, n_ball) + pick(neg, nweight, n_hard), key=lambda x: x.frame)


def cut_strips(video: str, labels: list[BallLabel], out: str | Path, skip=(), background_every: int = 3,
               seed: int = 1) -> int:
    """Write five-frame JPEG crops around the labels to `out`.bin and their index to `out`.json."""
    rng, out, half = random.Random(seed), Path(out), 2
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    by: dict[int, list[BallLabel]] = {}
    for lb in labels:
        if half <= lb.frame < n - half and not _inside(lb.frame, fps, skip):
            by.setdefault(lb.frame, []).append(lb)
    index, offset, at, buf = [], 0, -1, {}
    with open(out.with_suffix(".bin"), "wb") as blob, ThreadPoolExecutor(4) as pool:
        pending = []

        def write(keep: int):
            nonlocal offset
            while len(pending) > keep:
                job, meta = pending.pop(0)
                data = job.result()
                blob.write(data)
                index.append({**meta, "at": offset, "bytes": len(data)})
                offset += len(data)

        for k, f in enumerate(sorted(by)):
            if f - half > at + 60 or at < 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f - half)
                at, buf = f - half - 1, {}
            while at < f + half:
                ok, img = cap.read()
                at += 1
                if not ok:
                    break
                buf[at] = img
                for old in [x for x in buf if x < f - half]:
                    del buf[old]
            if any(f + d not in buf for d in range(-half, half + 1)):
                continue
            five = [buf[f + d] for d in range(-half, half + 1)]
            h, w = five[0].shape[:2]
            ball = next((lb for lb in by[f] if lb.visible), None)
            spots = [(lb.u, lb.v, lb.source) for lb in by[f] if lb.u >= 0]
            if k % background_every == 0:
                spots.append((rng.uniform(0, w), rng.uniform(0, h), "background"))
            for u, v, source in spots:
                x0 = int(np.clip(u - rng.uniform(40, STRIP - 40), 0, w - STRIP))
                y0 = int(np.clip(v - rng.uniform(40, STRIP - 40), 0, h - STRIP))
                seen = ball is not None and -8 < ball.u - x0 < STRIP + 8 and -8 < ball.v - y0 < STRIP + 8
                meta = {"frame": f, "source": source, "visible": seen,
                        "u": ball.u - x0 if seen else -1.0, "v": ball.v - y0 if seen else -1.0}
                pending.append((pool.submit(_encode, five, x0, y0), meta))
            write(30)
        write(0)
    cap.release()
    out.with_suffix(".json").write_text(json.dumps({"video": Path(video).name, "fps": fps, "strips": index}))
    return len(index)


def _encode(frames, x0: int, y0: int) -> bytes:
    strip = np.hstack([f[y0:y0 + STRIP, x0:x0 + STRIP] for f in frames])
    return cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()


class _Strips:
    def __init__(self, paths):
        self.rows, self.blobs = [], []
        for k, p in enumerate(paths):
            d = json.loads(Path(p).with_suffix(".json").read_text())
            self.blobs.append(np.memmap(Path(p).with_suffix(".bin"), np.uint8, "r"))
            self.rows += [{**r, "blob": k, "video": d["video"], "t": r["frame"] / d["fps"]} for r in d["strips"]]

    def load(self, r, train: bool):
        im = cv2.imdecode(np.asarray(self.blobs[r["blob"]][r["at"]:r["at"] + r["bytes"]]), 1)
        m = STRIP - CROP
        if train or not r["visible"]:
            x0, y0 = random.randint(0, m), random.randint(0, m)
        else:
            x0, y0 = (int(np.clip(r[c] - CROP / 2, 0, m)) for c in ("u", "v"))
        x = np.stack([im[y0:y0 + CROP, k * STRIP + x0:k * STRIP + x0 + CROP] for k in range(5)])
        u, v = r["u"] - x0, r["v"] - y0
        return x, (u, v), bool(r["visible"]) and 0 <= u < CROP and 0 <= v < CROP


def _batches(data: _Strips, rows, batch: int, train: bool, pool):
    """Batches prepared one ahead in the background."""
    import torch

    def make(part):
        z = list(pool.map(lambda r: data.load(r, train), part))
        return (torch.from_numpy(np.stack([a[0] for a in z])), torch.tensor([a[1] for a in z], dtype=torch.float32),
                torch.tensor([a[2] for a in z]))

    parts = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    with ThreadPoolExecutor(3) as ahead:
        jobs = [ahead.submit(make, p) for p in parts[:4]]
        for k in range(len(parts)):
            yield jobs.pop(0).result()
            if k + 4 < len(parts):
                jobs.append(ahead.submit(make, parts[k + 4]))


def _augment(x, uv, vis):
    """Same change for all five frames: mirror, reversed time, light, colour, size."""
    import torch
    from torch.nn import functional as F

    n, dev = len(x), x.device

    def r(lo, hi, *shape):
        return torch.empty(n, *shape, device=dev).uniform_(lo, hi)

    if random.random() < 0.5:
        x, uv = x.flip(-1), torch.stack([CROP - 1 - uv[:, 0], uv[:, 1]], 1)
    if random.random() < 0.5:
        x = x.flip(1)  # a ball flight played backwards is still a ball flight
    x = x * r(0.88, 1.12, 1, 3, 1, 1) * r(0.7, 1.3, 1, 1, 1, 1) + r(-0.08, 0.08, 1, 1, 1, 1)
    grey = x.mean(2, keepdim=True)
    x = grey + (x - grey) * r(0.55, 1.25, 1, 1, 1, 1)
    x = (x + torch.randn_like(x) * 0.02 * random.random()).clamp(0, 1)
    z = random.choice([1, 1, 1, 0.75, 1.3, 1.6])
    if z != 1:
        k = int(round(CROP * z / 16)) * 16
        x = F.interpolate(x.flatten(0, 1), size=(k, k), mode="bilinear", align_corners=False, antialias=z < 1)
        x, uv = x.view(n, 5, 3, k, k), (uv + 0.5) * (k / CROP) - 0.5
        if k > CROP:
            a, b = random.randint(0, k - CROP), random.randint(0, k - CROP)
            x, uv = x[..., b:b + CROP, a:a + CROP], uv - torch.tensor([a, b], device=dev, dtype=torch.float32)
        s = x.shape[-1]
        vis = vis & (uv >= 0).all(1) & (uv < s).all(1)
    return x, uv, vis


def train(strips, out_dir: str | Path, val: tuple[str, float, float] | None = None, epochs: int = 14, iters: int = 350,
          batch: int = 24, lr: float = 1.2e-3, init: str | None = None, seed: int = 0, log=print) -> dict:
    """Train on strip files. `val` = (video name, start s, end s) is kept out of training and scored."""
    import torch

    from .ballnet5 import BallNet5, export_onnx, loss_fn

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = _Strips(strips)
    held = [bool(val) and r["video"] == val[0] and val[1] - 1 <= r["t"] < val[2] + 1 for r in data.rows]
    rows = [r for r, h in zip(data.rows, held) if not h]
    vrows = [r for r, h in zip(data.rows, held) if h and r["visible"]][:600]
    if len(rows) < batch:
        raise ValueError(f"only {len(rows)} training crops")
    w = np.array([3.0 if r["source"] == "human" else 1.0 for r in rows])
    videos = np.array([r["video"] for r in rows])
    for name in set(videos):
        w[videos == name] /= w[videos == name].sum()
    w /= w.sum()
    ck = torch.load(init, map_location="cpu") if init else None
    net = BallNet5(ck["c"] if ck else (32, 64, 96, 128)).to(dev)
    if ck:
        net.load_state_dict(ck["sd"])
    ema = BallNet5(net.c).to(dev)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * iters + 1, pct_start=0.15)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"{len(rows)} training crops from {len(set(videos))} videos, {len(vrows)} validation crops, {dev.type}")
    history, step = [], 0
    with ThreadPoolExecutor(8) as pool:
        for ep in range(epochs):
            net.train()
            t0, total = time.time(), 0.0
            order = [rows[i] for i in np.random.choice(len(rows), iters * batch, p=w)]
            for x, uv, vis in _batches(data, order, batch, True, pool):
                x, uv, vis = x.to(dev).permute(0, 1, 4, 2, 3).float() / 255.0, uv.to(dev), vis.to(dev)
                x, uv, vis = _augment(x, uv, vis)
                with torch.autocast(dev.type, enabled=amp):
                    y = net(x.flatten(1, 2))
                loss = loss_fn(y, uv, vis)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                total += float(loss.detach())
                decay = min(0.998, (1 + step) / (10 + step))
                with torch.no_grad():
                    for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                        a.lerp_(b, 1 - decay) if a.dtype.is_floating_point else a.copy_(b)
            history.append({"epoch": ep + 1, "loss": round(total / iters, 4), **_validate(ema, data, vrows, batch, pool, dev),
                            "seconds": round(time.time() - t0, 1)})
            log(history[-1])
            torch.save({"sd": ema.state_dict(), "c": net.c, "future": True}, out_dir / "ballnet5.pt")
    report = {"crops": len(rows), "videos": sorted(set(videos)), "val": val, "history": history}
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2))
    for name, half in (("ballnet5.onnx", False), ("ballnet5_fp16.onnx", True)):
        copy = BallNet5(net.c)
        copy.load_state_dict({k: v.cpu() for k, v in ema.state_dict().items()})
        export_onnx(copy, out_dir / name, fp16=half)
    return report


def _validate(net, data: _Strips, rows, batch: int, pool, dev) -> dict:
    """Share of validation balls found within 5 px, share answered wrongly, and the median error."""
    import torch

    if not rows:
        return {}
    net.eval()
    hit = wrong = 0
    err: list[float] = []
    with torch.no_grad():
        for x, uv, _ in _batches(data, rows, batch, False, pool):
            y = net((x.to(dev).permute(0, 1, 4, 2, 3).float() / 255.0).flatten(1, 2)).float().cpu()
            p = torch.sigmoid(y[:, 0])
            w = p.shape[2]
            top, i = p.flatten(1).max(1)
            iy, ix, k = i // w, i % w, torch.arange(len(p))
            d = torch.hypot((ix + 0.5 + y[k, 1, iy, ix]) * 2 - 0.5 - uv[:, 0], (iy + 0.5 + y[k, 2, iy, ix]) * 2 - 0.5 - uv[:, 1])
            sure = top > 0.3
            hit += int((sure & (d < 5)).sum())
            wrong += int((sure & (d >= 5)).sum())
            err += d[sure & (d < 5)].tolist()
    return {"val_found": round(hit / len(rows), 4), "val_wrong": round(wrong / len(rows), 4),
            "val_median_px": round(float(np.median(err)), 2) if err else None}
