"""MicroBallNet: ultra-lightweight (~17K-44K params) motion-aware ball detector for pure-CPU inference.

Architecture is co-designed 1:1 with `crates/pbos-core/src/micro_cnn.rs` (AVX2+FMA3 NHWC engine):
- Input: 9-channel half-res tensor `(9, H/2, W/2)` produced by `YuvFrontend`:
    ch 0..3: exact 2x2 sub-pixels of BT.601 studio-range `Y_t` (`/ 255`)
    ch 4..5: native half-res `U_t, V_t` (`(x - 128) / 128`)
    ch 6:    signed max-abs 2x2 of `Y_t - Y_{t-1}` (`/ 128`)
    ch 7:    signed max-abs 2x2 of `Y_{t-1} - Y_{t-2}` (`/ 128`)
    ch 8:    signed max-abs 2x2 of `Y_t - BG_y` (or `Y_t - Y_{t-2}` on cold start) (`/ 128`)
- Backbone: 4-stage depthwise-separable FPN with ReLU6 and hidden widths `(c1, c2, c3, c4)` (multiples of 8).
- Head: 3 channels at `(H/2, W/2)`: `[presence_logit, dx_logit, dy_logit]`, where exact full-res
  coordinates are `(2*hx + 2*sigmoid(dx_logit), 2*hy + 2*sigmoid(dy_logit))`.
"""

from __future__ import annotations

import math
import random
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .balldata import BallLabel

MAGIC = b"PBM1"


# ============================================================================
# Exact BT.601 YUV420p + 9-ch feature extractor (matches Rust yuv_frontend.rs)
# ============================================================================

def bgr_to_bt601_yuv420(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert HxWx3 uint8 BGR to BT.601 studio-range Y (H,W) and half-res U,V (H/2,W/2)."""
    h, w = bgr.shape[:2]
    h = (h // 2) * 2
    w = (w // 2) * 2
    img = bgr[:h, :w].astype(np.int32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    y = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).astype(np.uint8)
    # 2x2 box average matching Rust `bgr_two_rows_to_yuv420`
    r2 = (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2] + 2) >> 2
    g2 = (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2] + 2) >> 2
    b2 = (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2] + 2) >> 2
    u = (((-38 * r2 - 74 * g2 + 112 * b2 + 128) >> 8) + 128).astype(np.uint8)
    v = (((112 * r2 - 94 * g2 - 18 * b2 + 128) >> 8) + 128).astype(np.uint8)
    return y, u, v


def signed_max_2x2(diff: np.ndarray) -> np.ndarray:
    """Pick the element of each 2x2 block with largest |diff|, keeping its sign (matches Rust)."""
    d00 = diff[0::2, 0::2]
    d01 = diff[0::2, 1::2]
    d10 = diff[1::2, 0::2]
    d11 = diff[1::2, 1::2]
    best = d00.copy()
    best_abs = np.abs(best)
    for d in (d01, d10, d11):
        a = np.abs(d)
        m = a > best_abs
        best = np.where(m, d, best)
        best_abs = np.where(m, a, best_abs)
    return best


def triplet_to_9ch_nchw(
    y0: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    u2: np.ndarray,
    v2: np.ndarray,
    y_ref: np.ndarray,
) -> np.ndarray:
    """Build `(9, H/2, W/2)` float32 tensor from `(y_{t-2}, y_{t-1}, y_t, u_t, v_t, y_ref)`."""
    i2 = y2.astype(np.int16)
    i1 = y1.astype(np.int16)
    i0 = y0.astype(np.int16)
    ir = y_ref.astype(np.int16)

    d1 = signed_max_2x2(i2 - i1).astype(np.float32) * (1.0 / 128.0)
    d2 = signed_max_2x2(i1 - i0).astype(np.float32) * (1.0 / 128.0)
    dbg = signed_max_2x2(i2 - ir).astype(np.float32) * (1.0 / 128.0)

    inv255 = np.float32(1.0 / 255.0)
    inv128 = np.float32(1.0 / 128.0)
    return np.stack([
        y2[0::2, 0::2].astype(np.float32) * inv255,
        y2[0::2, 1::2].astype(np.float32) * inv255,
        y2[1::2, 0::2].astype(np.float32) * inv255,
        y2[1::2, 1::2].astype(np.float32) * inv255,
        (u2.astype(np.float32) - 128.0) * inv128,
        (v2.astype(np.float32) - 128.0) * inv128,
        d1,
        d2,
        dbg,
    ], axis=0)


# ============================================================================
# MicroBallNet Model
# ============================================================================

class _DwPwBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, residual: bool = False):
        super().__init__()
        self.residual = residual
        assert not residual or (cin == cout and stride == 1)
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.dw_bn = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.pw_bn = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu6(self.dw_bn(self.dw(x)), inplace=True)
        y = self.pw_bn(self.pw(y))
        if self.residual:
            y = y + x
        return F.relu6(y, inplace=True)


class MicroBallNet(nn.Module):
    """Depthwise-separable 4-stage FPN ball detector (17K-44K params, 1:1 with Rust AVX2)."""

    def __init__(self, in_ch: int = 9, channels: tuple[int, int, int, int] = (16, 24, 32, 48)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.in_ch = in_ch
        self.channels = channels

        self.stem = nn.Conv2d(in_ch, c1, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c1)
        self.s1 = _DwPwBlock(c1, c1, stride=1, residual=True)

        self.s2_down = _DwPwBlock(c1, c2, stride=2, residual=False)
        self.s2_res = _DwPwBlock(c2, c2, stride=1, residual=True)

        self.s3_down = _DwPwBlock(c2, c3, stride=2, residual=False)
        self.s3_res = _DwPwBlock(c3, c3, stride=1, residual=True)

        self.s4_down = _DwPwBlock(c3, c4, stride=2, residual=False)
        self.s4_res1 = _DwPwBlock(c4, c4, stride=1, residual=True)
        self.s4_res2 = _DwPwBlock(c4, c4, stride=1, residual=True)

        self.up3_lat = nn.Conv2d(c4, c3, 1, bias=False)
        self.up3_lat_bn = nn.BatchNorm2d(c3)
        self.up3_ref = _DwPwBlock(c3, c3, stride=1, residual=True)

        self.up2_lat = nn.Conv2d(c3, c2, 1, bias=False)
        self.up2_lat_bn = nn.BatchNorm2d(c2)
        self.up2_ref = _DwPwBlock(c2, c2, stride=1, residual=True)

        self.up1_lat = nn.Conv2d(c2, c1, 1, bias=False)
        self.up1_lat_bn = nn.BatchNorm2d(c1)
        self.up1_ref = _DwPwBlock(c1, c1, stride=1, residual=True)

        self.head = nn.Conv2d(c1, 3, 1, bias=True)
        nn.init.constant_(self.head.bias[0], -4.6)
        nn.init.constant_(self.head.bias[1], 0.0)
        nn.init.constant_(self.head.bias[2], 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = F.relu6(self.stem_bn(self.stem(x)), inplace=True)
        f1 = self.s1(f1)

        f2 = self.s2_res(self.s2_down(f1))
        f3 = self.s3_res(self.s3_down(f2))
        f4 = self.s4_res2(self.s4_res1(self.s4_down(f3)))

        l3 = self.up3_lat_bn(self.up3_lat(f4))
        p3 = self.up3_ref(F.interpolate(l3, scale_factor=2, mode="nearest") + f3)

        l2 = self.up2_lat_bn(self.up2_lat(p3))
        p2 = self.up2_ref(F.interpolate(l2, scale_factor=2, mode="nearest") + f2)

        l1 = self.up1_lat_bn(self.up1_lat(p2))
        p1 = self.up1_ref(F.interpolate(l1, scale_factor=2, mode="nearest") + f1)

        return self.head(p1)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().float()
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    wf = w * scale.view(-1, 1, 1, 1)
    bf = beta - mean * scale
    return wf.numpy().astype(np.float32), bf.numpy().astype(np.float32)


def export_pbm(model: MicroBallNet, path: str | Path) -> Path:
    """Export BN-folded weights to `.pbm` binary format for `crates/pbos-core/src/micro_cnn.rs`."""
    model = model.eval().cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c1, c2, c3, c4 = model.channels

    def write_pw(buf: bytearray, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        w, b = _fold_conv_bn(conv, bn)
        # w shape: [cout, cin, 1, 1] -> [cout, cin]
        buf.extend(np.ascontiguousarray(w.reshape(w.shape[0], w.shape[1]), dtype="<f4").tobytes())
        buf.extend(np.ascontiguousarray(b, dtype="<f4").tobytes())

    def write_dwpw(buf: bytearray, blk: _DwPwBlock):
        dw, db = _fold_conv_bn(blk.dw, blk.dw_bn)
        # dw shape: [c, 1, 3, 3] -> [c, 9]
        buf.extend(np.ascontiguousarray(dw.reshape(dw.shape[0], 9), dtype="<f4").tobytes())
        buf.extend(np.ascontiguousarray(db, dtype="<f4").tobytes())
        write_pw(buf, blk.pw, blk.pw_bn)

    buf = bytearray()
    buf.extend(MAGIC)
    buf.extend(struct.pack("<5I", model.in_ch, c1, c2, c3, c4))

    write_pw(buf, model.stem, model.stem_bn)
    write_dwpw(buf, model.s1)
    write_dwpw(buf, model.s2_down)
    write_dwpw(buf, model.s2_res)
    write_dwpw(buf, model.s3_down)
    write_dwpw(buf, model.s3_res)
    write_dwpw(buf, model.s4_down)
    write_dwpw(buf, model.s4_res1)
    write_dwpw(buf, model.s4_res2)

    write_pw(buf, model.up3_lat, model.up3_lat_bn)
    write_dwpw(buf, model.up3_ref)
    write_pw(buf, model.up2_lat, model.up2_lat_bn)
    write_dwpw(buf, model.up2_ref)
    write_pw(buf, model.up1_lat, model.up1_lat_bn)
    write_dwpw(buf, model.up1_ref)

    hw = model.head.weight.detach().cpu().float().numpy().reshape(3, c1)
    hb = model.head.bias.detach().cpu().float().numpy().reshape(3)
    buf.extend(np.ascontiguousarray(hw, dtype="<f4").tobytes())
    buf.extend(np.ascontiguousarray(hb, dtype="<f4").tobytes())

    path.write_bytes(bytes(buf))
    return path


def export_onnx(model: MicroBallNet, path: str | Path) -> Path:
    """Export ONNX `(1, 9, H, W) -> (1, 3, H, W)` for direct Rust vs ONNX Runtime benchmarking."""
    model = model.eval().cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, model.in_ch, 128, 128, dtype=torch.float32)
    kwargs = dict(
        input_names=["feat_9ch"],
        output_names=["pred_3ch"],
        opset_version=17,
        dynamic_axes={"feat_9ch": {2: "h", 3: "w"}, "pred_3ch": {2: "h", 3: "w"}},
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)
    return path


# ============================================================================
# Background estimation + Synthetic motion-blur ball bank
# ============================================================================

def compute_segment_backgrounds(
    video: str | Path,
    segments: list[tuple[float, float]],
    cache_dir: str | Path,
    samples_per_seg: int = 35,
) -> list[tuple[int, int, np.ndarray]]:
    """Compute (and cache) clean temporal-median luma backgrounds per fixed-camera segment."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stem = Path(video).stem
    out = []
    for idx, (s0, s1) in enumerate(segments):
        f0, f1 = int(round(s0 * fps)), int(round(s1 * fps))
        npy = cache_dir / f"bg_{stem}_{f0}_{f1}.npy"
        if npy.exists():
            bg_y = np.load(npy)
        else:
            ys = []
            for f in np.linspace(f0, f1 - 1, samples_per_seg, dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, img = cap.read()
                if ok:
                    y, _, _ = bgr_to_bt601_yuv420(img)
                    ys.append(y)
            bg_y = np.median(np.stack(ys, axis=0), axis=0).astype(np.uint8)
            np.save(npy, bg_y)
        out.append((f0, f1, bg_y))
    cap.release()
    return out


def extract_ball_templates(
    labels: list[BallLabel],
    frame_dir: str | Path,
    bgs: list[tuple[int, int, np.ndarray]],
    max_templates: int = 240,
    radius: int = 6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Harvest clean real `(bgr_patch, soft_alpha)` pickleball templates across court scales."""
    fdir = Path(frame_dir)
    rng = random.Random(42)
    pool = [lb for lb in labels if lb.visible and lb.source in ("auto", "auto3d", "auto2d")]
    rng.shuffle(pool)
    templates: list[tuple[np.ndarray, np.ndarray]] = []
    sz = 2 * radius + 1
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    radial = np.hypot(xx, yy)

    for lb in pool:
        if len(templates) >= max_templates:
            break
        bg_y = None
        for f0, f1, bg in bgs:
            if f0 <= lb.frame < f1:
                bg_y = bg
                break
        if bg_y is None:
            continue
        p = fdir / f"{lb.frame:06d}.jpg"
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        iu, iv = int(round(lb.u)), int(round(lb.v))
        if iu < radius + 2 or iu >= w - radius - 2 or iv < radius + 2 or iv >= h - radius - 2:
            continue
        patch = img[iv - radius:iv + radius + 1, iu - radius:iu + radius + 1].astype(np.float32)
        py = ((66 * patch[:, :, 2] + 129 * patch[:, :, 1] + 25 * patch[:, :, 0] + 128) / 256.0) + 16.0
        by = bg_y[iv - radius:iv + radius + 1, iu - radius:iu + radius + 1].astype(np.float32)
        diff = np.abs(py - by)
        if diff[radius, radius] < 22.0:
            continue
        # Soft alpha mask driven by background contrast & radial falloff
        alpha = np.clip((diff - 10.0) / 35.0, 0.0, 1.0) * np.clip(1.0 - (radial - 2.0) / (radius - 1.0), 0.0, 1.0)
        if alpha.sum() < 3.0 or alpha.sum() > 55.0:
            continue
        templates.append((patch.astype(np.uint8), alpha.astype(np.float32)))
    return templates


def _paste_blurred_ball(
    frame: np.ndarray,
    patch: np.ndarray,
    alpha: np.ndarray,
    u: float,
    v: float,
    vx: float,
    vy: float,
    shutter: float = 0.65,
    steps: int = 9,
    gain: float = 1.0,
    desat: float = 0.0,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    net_mesh: bool = False,
    partial_side: int = -1,
    partial_frac: float = 0.35,
) -> None:
    """Composite a velocity-blurred (and optionally partially/net-occluded) real ball patch."""
    h, w = frame.shape[:2]
    ph, pw = patch.shape[:2]
    pr = ph // 2
    p = patch.astype(np.float32) * gain
    p[:, :, 0] *= tint[0]
    p[:, :, 1] *= tint[1]
    p[:, :, 2] *= tint[2]
    if desat > 0.0:
        gray = p.mean(axis=2, keepdims=True)
        p = p * (1.0 - desat) + gray * desat
    p = np.clip(p, 0.0, 255.0)
    a_use = alpha.copy()
    if partial_side == 0:  # hide left edge
        a_use[:, : max(1, int(pw * partial_frac))] = 0.0
    elif partial_side == 1:  # hide right edge
        a_use[:, max(0, pw - max(1, int(pw * partial_frac))) :] = 0.0
    elif partial_side == 2:  # hide top edge
        a_use[: max(1, int(ph * partial_frac)), :] = 0.0
    elif partial_side == 3:  # hide bottom edge (e.g. net tape!)
        a_use[max(0, ph - max(1, int(ph * partial_frac))) :, :] = 0.0
    if net_mesh:
        # Subtle dark semi-transparent net mesh stripes over the ball patch
        a_use[0::3, :] *= 0.45
        a_use[:, 0::3] *= 0.55
    a_step = a_use / float(steps)

    # Integrate over shutter exposure interval centered at (u, v)
    ts = np.linspace(-0.5 * shutter, 0.5 * shutter, steps) if steps > 1 else [0.0]
    for tau in ts:
        cu = int(round(u + vx * tau))
        cv = int(round(v + vy * tau))
        x0, y0 = cu - pr, cv - pr
        x1, y1 = x0 + pw, y0 + ph
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        cw = min(x1, w) - dx0
        ch = min(y1, h) - dy0
        if cw <= 0 or ch <= 0:
            continue
        a = a_step[sy0:sy0 + ch, sx0:sx0 + cw, None]
        roi = frame[dy0:dy0 + ch, dx0:dx0 + cw].astype(np.float32)
        frame[dy0:dy0 + ch, dx0:dx0 + cw] = np.clip(roi * (1.0 - a) + p[sy0:sy0 + ch, sx0:sx0 + cw] * a, 0, 255).astype(np.uint8)


# ============================================================================
# Dataset + Loss + Training Loop
# ============================================================================

def _target_heatmap_and_offset(hh: int, hw: int, u_full: float, v_full: float, sigma_half: float = 1.25):
    """Build cell-centered half-res target heatmap (hh, hw), exact positive index, and offset in [0, 2)."""
    hx = int(math.floor(u_full * 0.5))
    hy = int(math.floor(v_full * 0.5))
    if not (0 <= hx < hw and 0 <= hy < hh):
        return np.zeros((hh, hw), np.float32), -1, -1, 0.0, 0.0
    # Half-res cell hx spans full-res [2*hx, 2*hx + 2), whose midpoint is 2*hx + 1.0 -> ux = hx.
    ux = u_full * 0.5 - 0.5
    vy = v_full * 0.5 - 0.5
    ys, xs = np.mgrid[0:hh, 0:hw].astype(np.float32)
    g = np.exp(-((xs - ux) ** 2 + (ys - vy) ** 2) / (2.0 * sigma_half ** 2))
    g[hy, hx] = 1.0
    dx = float(np.clip(u_full - 2.0 * hx, 0.0, 1.999))
    dy = float(np.clip(v_full - 2.0 * hy, 0.0, 1.999))
    return g.astype(np.float32), hx, hy, dx, dy


def micro_ball_loss(
    pred: torch.Tensor,
    target_hm: torch.Tensor,
    pos_idx: torch.Tensor,
    pos_off: torch.Tensor,
    pos_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CenterNet focal loss on ch 0 + 3x3 neighborhood sub-pixel Smooth-L1 offset loss on ch 1:3."""
    logits = pred[:, 0].float()
    p = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos = target_hm.ge(0.999).float()
    pos_loss = torch.log(p) * (1.0 - p) ** 2 * pos
    neg_loss = torch.log(1.0 - p) * (p ** 2) * (1.0 - target_hm) ** 4 * (1.0 - pos)
    hm_loss = -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)

    # Sub-pixel offset loss at valid positive peaks AND their 3x3 neighbors so cell-boundary flips
    # still decode exact sub-pixel coordinates (< 0.1 px instead of defaulting to +1.0 px).
    off_pred = 2.0 * torch.sigmoid(pred[:, 1:3].float())  # (B, 2, H, W) in (0, 2)
    _, _, hh, hw = off_pred.shape
    b_idx = torch.nonzero(pos_valid, as_tuple=False).squeeze(1)
    if b_idx.numel() > 0:
        hx0 = pos_idx[b_idx, 0]
        hy0 = pos_idx[b_idx, 1]
        tgt0 = pos_off[b_idx]  # (M, 2)
        tot_off = torch.zeros((), device=pred.device)
        tot_w = 0.0
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                w_nb = 1.0 if (ox == 0 and oy == 0) else (0.35 if abs(ox) + abs(oy) == 1 else 0.15)
                nx = hx0 + ox
                ny = hy0 + oy
                ok = (nx >= 0) & (nx < hw) & (ny >= 0) & (ny < hh)
                if not bool(ok.any()):
                    continue
                bi = b_idx[ok]
                pred_xy = off_pred[bi, :, ny[ok], nx[ok]]
                shift = torch.tensor([2.0 * ox, 2.0 * oy], device=pred.device, dtype=tgt0.dtype)
                tgt_nb = (tgt0[ok] - shift).clamp(0.0, 2.0)
                tot_off = tot_off + w_nb * F.smooth_l1_loss(pred_xy, tgt_nb, beta=0.15)
                tot_w += w_nb
        off_loss = tot_off / max(tot_w, 1e-6)
    else:
        off_loss = torch.zeros((), device=pred.device)
    return hm_loss + 1.5 * off_loss, hm_loss, off_loss


class MicroTripletDataset(Dataset):
    def __init__(
        self,
        labels: list[BallLabel] | None = None,
        frame_dir: str | Path | None = None,
        bgs: list[tuple[int, int, np.ndarray]] | None = None,
        templates: list[tuple[np.ndarray, np.ndarray]] | None = None,
        crop: int = 256,
        train: bool = True,
        synth_prob: float = 0.65,
        neg_prob: float = 0.30,
        bg_drop_prob: float = 0.25,
        image_size: tuple[int, int] = (1280, 720),
        sources: list[dict] | None = None,
    ):
        # Support either single-video legacy args OR multi-court `sources=[{"labels", "frame_dir", "bgs", "image_size"}]`
        if sources is None:
            sources = [{
                "labels": list(labels or []),
                "frame_dir": Path(frame_dir),
                "bgs": bgs or [],
                "image_size": image_size,
            }]
        self.samples: list[tuple[BallLabel, Path, list[tuple[int, int, np.ndarray]], int, int]] = []
        for src in sources:
            fdir = Path(src["frame_dir"])
            sbgs = src.get("bgs") or []
            sw, sh = src.get("image_size", image_size)
            for lb in src["labels"]:
                if train or lb.visible:
                    self.samples.append((lb, fdir, sbgs, sw, sh))
        self.templates = templates or []
        self.crop = (crop // 16) * 16
        self.train = train
        self.synth_prob = synth_prob if train and self.templates else 0.0
        self.neg_prob = neg_prob if train else 0.0
        self.bg_drop_prob = bg_drop_prob if train else 0.0

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _bg_for(bgs: list[tuple[int, int, np.ndarray]], frame: int) -> np.ndarray | None:
        for f0, f1, bg in bgs:
            if f0 <= frame < f1:
                return bg
        return bgs[0][2] if bgs else None

    def __getitem__(self, i: int):
        lb, fdir, bgs, w_img, h_img = self.samples[i]
        c = self.crop
        rng = random if self.train else random.Random(i)

        # Optionally sample a random crop away from the real ball: either keep as a pure
        # distractor negative (35%) or inject a synthetic blurred/fast/occluded ball (65%).
        # Never overwrite real human "not visible" frames with synthetic balls.
        make_neg = self.train and lb.visible and (rng.random() < self.neg_prob)
        make_synth = make_neg and (rng.random() < self.synth_prob)

        if make_neg:
            for _ in range(8):
                x0 = (rng.randint(0, w_img - c) // 2) * 2
                y0 = (rng.randint(min(80, h_img - c), h_img - c) // 2) * 2
                if not (x0 - 20 <= lb.u <= x0 + c + 20 and y0 - 20 <= lb.v <= y0 + c + 20):
                    break
            vis = False
            u, v = -1.0, -1.0
        else:
            cu = lb.u if lb.u >= 0 else rng.uniform(c / 2, w_img - c / 2)
            cv = lb.v if lb.v >= 0 else rng.uniform(max(100.0, c / 2), h_img - c / 2)
            x0 = int(np.clip(cu - rng.uniform(20, c - 20), 0, w_img - c)) // 2 * 2
            y0 = int(np.clip(cv - rng.uniform(20, c - 20), 0, h_img - c)) // 2 * 2
            vis = lb.visible
            u, v = lb.u - x0, lb.v - y0

        frames = [cv2.imread(str(fdir / f"{lb.frame - k:06d}.jpg"))[y0:y0 + c, x0:x0 + c].copy() for k in (2, 1, 0)]

        # Synthetic blurred/fast/occluded/re-emerging ball injection on clean negative crops!
        if make_synth:
            patch, alpha = rng.choice(self.templates)
            sc = rng.uniform(0.55, 1.35)
            if abs(sc - 1.0) > 0.08:
                ns = max(5, int(round(patch.shape[0] * sc)) | 1)
                patch = cv2.resize(patch, (ns, ns), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
                alpha = cv2.resize(alpha, (ns, ns), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            su = rng.uniform(24.0, c - 24.0)
            sv = rng.uniform(24.0, c - 24.0)
            speed = rng.uniform(1.0, 10.0) if rng.random() < 0.28 else rng.uniform(10.0, 54.0)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            vx, vy = speed * math.cos(ang), speed * math.sin(ang)
            ay = rng.uniform(0.15, 1.2)
            shutter = rng.uniform(0.30, 0.92)
            gain = rng.uniform(0.72, 1.28)
            desat = rng.uniform(0.0, 0.48)
            tint = (rng.uniform(0.88, 1.12), rng.uniform(0.90, 1.12), rng.uniform(0.88, 1.12))

            # Occasionally simulate 1-frame occlusion in t-1 or t-2 (ball emerging behind player/net!)
            occ_roll = rng.random()
            skip_t1 = occ_roll < 0.15
            skip_t2 = 0.15 <= occ_roll < 0.25
            # Occasionally simulate a sharp bounce/paddle hit at t-1
            kink = rng.random() < 0.20
            if kink:
                sp_p = rng.uniform(6.0, 40.0)
                ang_p = rng.uniform(0.0, 2.0 * math.pi)
                vx_p, vy_p = sp_p * math.cos(ang_p), sp_p * math.sin(ang_p)
            else:
                vx_p, vy_p = vx, vy

            net_mesh = rng.random() < 0.25
            partial_side = rng.randint(0, 3) if rng.random() < 0.20 else -1
            partial_frac = rng.uniform(0.25, 0.45)

            # t = 0 (current), t = -1, t = -2 positions
            p1_u, p1_v = su - vx, sv - vy + 0.5 * ay
            p2_u, p2_v = p1_u - vx_p, p1_v - vy_p + 0.5 * ay
            if not skip_t2:
                _paste_blurred_ball(frames[0], patch, alpha, p2_u, p2_v, vx_p, vy_p,
                                    shutter=shutter, steps=9, gain=gain, desat=desat, tint=tint)
            if not skip_t1:
                _paste_blurred_ball(frames[1], patch, alpha, p1_u, p1_v, vx, vy - ay,
                                    shutter=shutter, steps=9, gain=gain, desat=desat, tint=tint)
            _paste_blurred_ball(frames[2], patch, alpha, su, sv, vx, vy,
                                shutter=shutter, steps=9, gain=gain, desat=desat, tint=tint,
                                net_mesh=net_mesh, partial_side=partial_side, partial_frac=partial_frac)
            vis = True
            u, v = su, sv

        bg_full = self._bg_for(bgs, lb.frame)
        bg_crop = bg_full[y0:y0 + c, x0:x0 + c].copy() if bg_full is not None else None

        # Photometric + channel tint jitter (consistent across the 3 frames + bg)
        if self.train:
            gain_f = rng.uniform(0.80, 1.20)
            bias_f = rng.uniform(-16.0, 16.0)
            ch_tint = np.array([rng.uniform(0.93, 1.07), rng.uniform(0.94, 1.06), rng.uniform(0.93, 1.07)], dtype=np.float32)
            frames = [np.clip(f.astype(np.float32) * (gain_f * ch_tint) + bias_f, 0, 255).astype(np.uint8) for f in frames]
            if bg_crop is not None:
                bg_crop = np.clip(
                    bg_crop.astype(np.float32) * gain_f + bias_f + rng.uniform(-6.0, 6.0), 0, 255
                ).astype(np.uint8)
            if rng.random() < 0.5:
                frames = [np.ascontiguousarray(f[:, ::-1]) for f in frames]
                if bg_crop is not None:
                    bg_crop = np.ascontiguousarray(bg_crop[:, ::-1])
                if vis:
                    u = c - 1.0 - u

        y0_u8, _, _ = bgr_to_bt601_yuv420(frames[0])
        y1_u8, _, _ = bgr_to_bt601_yuv420(frames[1])
        y2_u8, u2_u8, v2_u8 = bgr_to_bt601_yuv420(frames[2])

        use_bg = bg_crop is not None and (not self.train or rng.random() >= self.bg_drop_prob)
        if use_bg:
            if self.train and rng.random() < 0.30:
                # Simulate live causal EMA background ghosting from recent motion
                ema_mix = rng.uniform(0.05, 0.25)
                y_ref = np.clip((1.0 - ema_mix) * bg_crop.astype(np.float32) + ema_mix * y0_u8.astype(np.float32), 0, 255).astype(np.uint8)
            else:
                y_ref = bg_crop
        else:
            y_ref = y0_u8

        x = triplet_to_9ch_nchw(y0_u8, y1_u8, y2_u8, u2_u8, v2_u8, y_ref)
        hh, hw = c // 2, c // 2
        if vis:
            hm, hx, hy, dx, dy = _target_heatmap_and_offset(hh, hw, u, v, sigma_half=1.25)
            valid = hx >= 0
        else:
            hm = np.zeros((hh, hw), np.float32)
            hx, hy, dx, dy, valid = 0, 0, 0.0, 0.0, False

        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(hm),
            torch.tensor([hx, hy], dtype=torch.long),
            torch.tensor([dx, dy], dtype=torch.float32),
            torch.tensor(valid, dtype=torch.bool),
        )


def _val_hit_rate(pred: torch.Tensor, pos_idx: torch.Tensor, pos_off: torch.Tensor,
                  pos_valid: torch.Tensor, thr: float = 0.4, tol_full_px: float = 4.0) -> tuple[int, int, list[float]]:
    prob = torch.sigmoid(pred[:, 0].float())
    off = 2.0 * torch.sigmoid(pred[:, 1:3].float())
    b, h, w = prob.shape
    hits = total = 0
    errs = []
    for k in range(b):
        if not bool(pos_valid[k]):
            continue
        total += 1
        pv, pi = prob[k].flatten().max(0)
        py, px = int(pi) // w, int(pi) % w
        pu = 2.0 * px + float(off[k, 0, py, px])
        pv_y = 2.0 * py + float(off[k, 1, py, px])
        tu = 2.0 * float(pos_idx[k, 0]) + float(pos_off[k, 0])
        tv = 2.0 * float(pos_idx[k, 1]) + float(pos_off[k, 1])
        d = math.hypot(pu - tu, pv_y - tv)
        if float(pv) >= thr and d <= tol_full_px:
            hits += 1
            errs.append(d)
    return hits, total, errs


def train_microball_multicourt(
    train_sources: list[dict],
    val_sources: list[dict],
    out_dir: str | Path,
    channels: tuple[int, int, int, int] = (16, 32, 48, 64),
    epochs: int = 24,
    batch: int = 48,
    lr: float = 3e-3,
    workers: int = 4,
    crop: int = 256,
    max_templates_per_source: int = 120,
    log=print,
) -> dict:
    """Train MicroBallNet across multiple courts/venues with shared real-ball template bank."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    templates: list[tuple[np.ndarray, np.ndarray]] = []
    for src in train_sources:
        ts = extract_ball_templates(src["labels"], src["frame_dir"], src.get("bgs") or [], max_templates=max_templates_per_source)
        templates.extend(ts)
        log(f"  source {Path(src['frame_dir']).name}: {len(src['labels'])} labels, {len(ts)} templates")
    log(f"Total templates harvested across {len(train_sources)} venues: {len(templates)}")

    model = MicroBallNet(in_ch=9, channels=channels).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"MicroBallNet channels={channels} params={n_params:,}")

    tds = MicroTripletDataset(sources=train_sources, templates=templates, crop=crop, train=True)
    vds = MicroTripletDataset(sources=val_sources, templates=None, crop=crop, train=False)
    tl = DataLoader(tds, batch_size=batch, shuffle=True, num_workers=workers,
                    persistent_workers=workers > 0, pin_memory=dev.type == "cuda", drop_last=True)
    vl = DataLoader(vds, batch_size=batch, shuffle=False, num_workers=workers,
                    persistent_workers=workers > 0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, history = -1.0, []
    for ep in range(epochs):
        model.train()
        t0, tot_l, tot_hm, tot_off = time.time(), 0.0, 0.0, 0.0
        for x, hm, pidx, poff, pval in tl:
            x = x.to(dev, non_blocking=True)
            hm = hm.to(dev, non_blocking=True)
            pidx = pidx.to(dev, non_blocking=True)
            poff = poff.to(dev, non_blocking=True)
            pval = pval.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                pred = model(x)
            loss, hl, ol = micro_ball_loss(pred, hm, pidx, poff, pval)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_l += float(loss)
            tot_hm += float(hl)
            tot_off += float(ol)

        model.eval()
        hits = total = 0
        errs: list[float] = []
        with torch.no_grad():
            for x, hm, pidx, poff, pval in vl:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    pred = model(x.to(dev))
                h_k, n_k, e_k = _val_hit_rate(pred, pidx, poff, pval)
                hits += h_k
                total += n_k
                errs.extend(e_k)
        acc = hits / max(total, 1)
        med = round(float(np.median(errs)), 2) if errs else None
        # Prefer high hit rate AND tight sub-pixel accuracy on tie-breaks
        score = acc - 0.015 * (med if med is not None else 5.0)
        row = {
            "epoch": ep + 1,
            "loss": round(tot_l / len(tl), 4),
            "hm_loss": round(tot_hm / len(tl), 4),
            "off_loss": round(tot_off / len(tl), 4),
            "val_hit_rate": round(acc, 4),
            "val_med_px": med,
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        log(row)
        if score >= best:
            best = score
            torch.save({"channels": channels, "state_dict": model.state_dict()}, out_dir / "microball.pt")

    ckpt = torch.load(out_dir / "microball.pt", map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["state_dict"])
    model.eval()
    pbm_path = export_pbm(model, out_dir / "microball.pbm")
    onnx_err = None
    try:
        export_onnx(model, out_dir / "microball.onnx")
    except Exception as e:
        onnx_err = f"{type(e).__name__}: {e}"
    return {
        "channels": list(channels),
        "params": n_params,
        "pbm_bytes": pbm_path.stat().st_size,
        "onnx_error": onnx_err,
        "best_val_score": round(best, 4),
        "history": history,
        "device": dev.type,
        "train_labels": len(tds),
        "val_labels": len(vds),
    }


def train_microball(
    train_labels: list[BallLabel],
    val_labels: list[BallLabel],
    frame_dir: str | Path,
    video: str | Path,
    out_dir: str | Path,
    channels: tuple[int, int, int, int] = (16, 24, 32, 48),
    epochs: int = 20,
    batch: int = 48,
    lr: float = 3e-3,
    workers: int = 4,
    crop: int = 256,
    segments: list[tuple[float, float]] | None = None,
    log=print,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    segs = segments or [(20.0, 460.0), (480.0, 699.0)]
    bgs = compute_segment_backgrounds(video, segs, Path(frame_dir).parent)
    templates = extract_ball_templates(train_labels, frame_dir, bgs, max_templates=240)
    log(f"Loaded {len(bgs)} segment backgrounds, harvested {len(templates)} real ball templates")

    model = MicroBallNet(in_ch=9, channels=channels).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"MicroBallNet channels={channels} params={n_params:,}")

    tds = MicroTripletDataset(train_labels, frame_dir, bgs, templates=templates, crop=crop, train=True)
    vds = MicroTripletDataset(val_labels, frame_dir, bgs, templates=None, crop=crop, train=False)
    tl = DataLoader(tds, batch_size=batch, shuffle=True, num_workers=workers,
                    persistent_workers=workers > 0, pin_memory=dev.type == "cuda", drop_last=True)
    vl = DataLoader(vds, batch_size=batch, shuffle=False, num_workers=workers,
                    persistent_workers=workers > 0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, history = -1.0, []
    for ep in range(epochs):
        model.train()
        t0, tot_l, tot_hm, tot_off = time.time(), 0.0, 0.0, 0.0
        for x, hm, pidx, poff, pval in tl:
            x = x.to(dev, non_blocking=True)
            hm = hm.to(dev, non_blocking=True)
            pidx = pidx.to(dev, non_blocking=True)
            poff = poff.to(dev, non_blocking=True)
            pval = pval.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                pred = model(x)
            loss, hl, ol = micro_ball_loss(pred, hm, pidx, poff, pval)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_l += float(loss)
            tot_hm += float(hl)
            tot_off += float(ol)

        model.eval()
        hits = total = 0
        errs: list[float] = []
        with torch.no_grad():
            for x, hm, pidx, poff, pval in vl:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    pred = model(x.to(dev))
                h_k, n_k, e_k = _val_hit_rate(pred, pidx, poff, pval)
                hits += h_k
                total += n_k
                errs.extend(e_k)
        acc = hits / max(total, 1)
        med = round(float(np.median(errs)), 2) if errs else None
        row = {
            "epoch": ep + 1,
            "loss": round(tot_l / len(tl), 4),
            "hm_loss": round(tot_hm / len(tl), 4),
            "off_loss": round(tot_off / len(tl), 4),
            "val_hit_rate": round(acc, 4),
            "val_med_px": med,
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        log(row)
        if acc >= best:
            best = acc
            torch.save({"channels": channels, "state_dict": model.state_dict()}, out_dir / "microball.pt")

    ckpt = torch.load(out_dir / "microball.pt", map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["state_dict"])
    model.eval()
    pbm_path = export_pbm(model, out_dir / "microball.pbm")
    onnx_err = None
    try:
        export_onnx(model, out_dir / "microball.onnx")
    except Exception as e:
        onnx_err = f"{type(e).__name__}: {e}"
    return {
        "channels": list(channels),
        "params": n_params,
        "pbm_bytes": pbm_path.stat().st_size,
        "onnx_error": onnx_err,
        "best_val_hit_rate": best,
        "history": history,
        "device": dev.type,
        "train_labels": len(train_labels),
        "val_labels": len(val_labels),
    }
