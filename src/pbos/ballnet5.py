"""BallNet5: ball detector that also looks two frames ahead.

The court map and overlay are already drawn with a fixed delay, so there is no reason for the detector
to use past frames only. Seeing t-2..t+2 lets it tell a ball from a shoe or a paddle edge by how
it moves on both sides of the moment, which is what a person does when labelling.

The five BGR frames are folded 2x2 into channels (no pixel is lost, unlike resizing) and a small
residual U-Net works at half resolution. Output per half-res cell: ball probability and the
sub-pixel offset of the ball centre inside the cell.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FRAMES = 5  # t-2 .. t+2
LAG = 2  # frames of look-ahead


class _Res(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=False)
        self.an = nn.BatchNorm2d(c)
        self.b = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.bn(self.b(F.relu(self.an(self.a(x))))))


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class BallNet5(nn.Module):
    """Input (N, 15, H, W) in [0, 1], H and W multiples of 16. Output (N, 3, H/2, W/2)."""

    def __init__(self, c: tuple[int, ...] = (32, 64, 96, 128)):
        super().__init__()
        self.c = tuple(c)
        self.stem = _conv(FRAMES * 3 * 4, c[0])
        self.e1 = _Res(c[0])
        self.d2, self.e2 = _conv(c[0], c[1], 2), nn.Sequential(_Res(c[1]), _Res(c[1]))
        self.d3, self.e3 = _conv(c[1], c[2], 2), nn.Sequential(_Res(c[2]), _Res(c[2]))
        self.d4, self.e4 = _conv(c[2], c[3], 2), nn.Sequential(_Res(c[3]), _Res(c[3], 2), _Res(c[3], 4))
        self.l3, self.u3 = nn.Conv2d(c[3], c[2], 1), _Res(c[2])
        self.l2, self.u2 = nn.Conv2d(c[2], c[1], 1), _Res(c[1])
        self.l1, self.u1 = nn.Conv2d(c[1], c[0], 1), _Res(c[0])
        self.head = nn.Conv2d(c[0], 3, 1)
        with torch.no_grad():
            self.head.bias[0] = -4.6

    def forward(self, x):
        x1 = self.e1(self.stem(F.pixel_unshuffle(x, 2)))
        x2 = self.e2(self.d2(x1))
        x3 = self.e3(self.d3(x2))
        y = self.e4(self.d4(x3))
        y = self.u3(F.interpolate(self.l3(y), scale_factor=2.0, mode="nearest") + x3)
        y = self.u2(F.interpolate(self.l2(y), scale_factor=2.0, mode="nearest") + x2)
        y = self.u1(F.interpolate(self.l1(y), scale_factor=2.0, mode="nearest") + x1)
        return self.head(y)


def targets(uv: torch.Tensor, vis: torch.Tensor, h: int, w: int, sigma: float = 1.1):
    """Heatmap (N, h, w) with peak 1 in the ball's cell, for ball centres uv in full-res pixels."""
    dev = uv.device
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    cx, cy = (uv[:, 0] + 0.5) / 2 - 0.5, (uv[:, 1] + 0.5) / 2 - 0.5
    g = torch.exp(-((xs[None] - cx[:, None, None]) ** 2 + (ys[None] - cy[:, None, None]) ** 2) / (2 * sigma**2))
    ix, iy = ((uv[:, 0] + 0.5) / 2).floor().long(), ((uv[:, 1] + 0.5) / 2).floor().long()
    ok = vis & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    g = g * ok[:, None, None]
    n = torch.nonzero(ok).squeeze(1)
    g[n, iy[n], ix[n]] = 1.0
    return g, ok, ix, iy


def loss_fn(pred: torch.Tensor, uv: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    pred = pred.float()
    n, _, h, w = pred.shape
    g, ok, ix, iy = targets(uv, vis, h, w)
    p = torch.sigmoid(pred[:, 0]).clamp(1e-5, 1 - 1e-5)
    pos = g.ge(0.999)
    hm = -(torch.log(p) * (1 - p) ** 2 * pos).sum() - (torch.log(1 - p) * p**2 * (1 - g) ** 4 * ~pos).sum()
    hm = hm / ok.sum().clamp(min=1)
    k = torch.nonzero(ok).squeeze(1)
    off = pred[:, 1:3]
    tot = 0.0
    for dy in (-1, 0, 1):  # neighbours learn the same centre, so a one-cell peak shift costs nothing
        for dx in (-1, 0, 1):
            x, y = (ix[k] + dx).clamp(0, w - 1), (iy[k] + dy).clamp(0, h - 1)
            t = torch.stack([(uv[k, 0] + 0.5) / 2 - x - 0.5, (uv[k, 1] + 0.5) / 2 - y - 0.5], 1)
            tot = tot + F.smooth_l1_loss(off[k, :, y, x], t, beta=0.1, reduction="sum")
    return hm + tot / (9 * ok.sum().clamp(min=1))


class Deployable(nn.Module):
    """uint8 (1, H, W, 15) in; float32 (1, 3, H/2, W/2) out: probability and the offsets dx, dy
    of the ball centre inside each half-resolution cell (review.decode turns them into pixels)."""

    def __init__(self, net: nn.Module, fp16: bool):
        super().__init__()
        self.net, self.fp16 = (net.half() if fp16 else net.float()), fp16

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).to(torch.float16 if self.fp16 else torch.float32) / 255.0
        y = self.net(x).float()
        return torch.cat([torch.sigmoid(y[:, :1]), y[:, 1:]], 1)


def export_onnx(net: BallNet5, path: str | Path, fp16: bool = False) -> None:
    dummy = torch.zeros(1, 256, 256, FRAMES * 3, dtype=torch.uint8)
    dev = "cuda" if fp16 and torch.cuda.is_available() else "cpu"
    torch.onnx.export(Deployable(net.eval(), fp16).to(dev), dummy.to(dev), str(path), dynamo=False, opset_version=17,
                      input_names=["frames5_u8"], output_names=["ball"],
                      dynamic_axes={"frames5_u8": {1: "h", 2: "w"}, "ball": {2: "h", 3: "w"}})
