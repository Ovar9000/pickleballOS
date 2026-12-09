"""Player detection + pose behind a small interface, so detectors can be swapped and benchmarked.

The pipeline only needs two things from a backend: person boxes for a frame, and COCO-17 keypoints
for a chosen subset of those boxes. Pose runs only on boxes that pass court gating, so bystanders
on other courts cost a detector pass but no pose pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


@dataclass
class PersonDetection:
    box: np.ndarray  # (4,) x1, y1, x2, y2 in pixels
    keypoints: np.ndarray | None = None  # (17, 2) COCO order
    kp_scores: np.ndarray | None = None  # (17,)
    det_score: float = 1.0

    def box_bottom(self) -> np.ndarray:
        x1, _, x2, y2 = self.box
        return np.array([(x1 + x2) / 2.0, y2])

    def _pair_mid(self, i: int, j: int, kp_thr: float) -> np.ndarray | None:
        if self.keypoints is None or self.kp_scores is None:
            return None
        if self.kp_scores[i] >= kp_thr and self.kp_scores[j] >= kp_thr:
            return self.keypoints[[i, j]].mean(axis=0)
        return None

    def upper_body_point(self, kp_thr: float = 0.4) -> tuple[np.ndarray, str] | None:
        """Hip or shoulder midpoint for fallback when the net or another player hides the feet."""
        hips = self._pair_mid(LEFT_HIP, RIGHT_HIP, kp_thr)
        if hips is not None:
            return hips, "hips"
        shoulders = self._pair_mid(LEFT_SHOULDER, RIGHT_SHOULDER, kp_thr)
        if shoulders is not None:
            return shoulders, "shoulders"
        return None

    def ground_point(self, kp_thr: float = 0.3) -> tuple[np.ndarray, str]:
        """Image point where the player stands, and which cue produced it.

        Uses the ankle midpoint when both ankles are confident and anatomically below the knees.
        When only one ankle is confident, pairs its vertical position with the hip/box centre x so
        wide stances don't jerk sideways. Falls back to upper-body keypoints (projected onto their
        3D height plane by the caller) if ankles are collapsed onto the knees/net, else box bottom.
        """
        if self.keypoints is not None and self.kp_scores is not None:
            ok = [i for i in (LEFT_ANKLE, RIGHT_ANKLE) if self.kp_scores[i] >= kp_thr]
            hips = self._pair_mid(LEFT_HIP, RIGHT_HIP, kp_thr)
            knees = self._pair_mid(LEFT_KNEE, RIGHT_KNEE, kp_thr)
            if len(ok) == 2:
                ank = self.keypoints[ok].mean(axis=0)
                if knees is not None:
                    # Ankles above knees or collapsed onto them -> net/body occlusion.
                    shin = ank[1] - knees[1]
                    thigh = (knees[1] - hips[1]) if hips is not None else 0.0
                    if shin <= 2.0 or (thigh > 6.0 and shin < 0.3 * thigh):
                        upper = self.upper_body_point(kp_thr)
                        if upper is not None:
                            return upper
                return ank, "ankles"
            if len(ok) == 1:
                ank = self.keypoints[ok[0]]
                cx = float(hips[0]) if hips is not None else float((self.box[0] + self.box[2]) / 2.0)
                if knees is not None and ank[1] - knees[1] <= 2.0:
                    upper = self.upper_body_point(kp_thr)
                    if upper is not None:
                        return upper
                return np.array([cx, float(ank[1])]), "ankle"
            upper = self.upper_body_point(kp_thr)
            if upper is not None:
                return upper
        return self.box_bottom(), "box"

    def body_histogram(self, frame: np.ndarray) -> np.ndarray | None:
        """In-session HSV torso/shorts colour histogram for occlusion disambiguation (never persisted)."""
        import cv2

        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = self.box
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 16:
            return None
        a0 = max(0, int(round(x1 + 0.2 * bw)))
        a1 = min(w_img, int(round(x2 - 0.2 * bw)))
        b0 = max(0, int(round(y1 + 0.18 * bh)))
        b1 = min(h_img, int(round(y1 + 0.72 * bh)))
        if a1 - a0 < 4 or b1 - b0 < 4:
            return None
        hsv = cv2.cvtColor(frame[b0:b1, a0:a1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 25, 30), (180, 255, 245))
        if int(mask.sum()) < 255 * 12:
            mask = None
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel().astype(np.float32)
        s = float(hist.sum())
        return hist / s if s > 0 else None


class PlayerDetector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Person boxes, (N, 4) x1, y1, x2, y2."""

    def pose(self, frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keypoints (N, 17, 2) and scores (N, 17) for the given boxes."""


PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],  # NVIDIA, onnxruntime-gpu
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],  # any DirectX 12 GPU, onnxruntime-directml
}


def ort_session(model_path: str, device: str = "cpu", threads: int | None = None):
    """An ONNX Runtime session on the requested device. Fails loudly instead of silently using CPU."""
    import onnxruntime as ort

    if device not in PROVIDERS:
        raise ValueError(f"device must be one of {sorted(PROVIDERS)}, got {device!r}")
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # CUDA + cuDNN from the nvidia-* pip wheels, no system CUDA install needed
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    if threads:
        opts.intra_op_num_threads = threads
    session = ort.InferenceSession(model_path, sess_options=opts, providers=PROVIDERS[device])
    if device != "cpu" and session.get_providers()[0] != PROVIDERS[device][0]:
        raise RuntimeError(f"{device} requested but ONNX Runtime only has {ort.get_available_providers()}")
    return session


def strip_nms(onnx_path: str) -> str:
    """Copy of a detector ONNX that stops right before its NonMaxSuppression node.

    rtmlib's YOLOX files end in a built-in NMS. ONNX Runtime's CUDA NMS kernel was measured at
    ~6 ms per call on an RTX 3060 laptop, more than all the convolutions together. Cutting it out
    and doing NMS on the CPU (microseconds for a few boxes) makes the GPU tier pay off.
    Outputs: boxes (1, N, 4) x1 y1 x2 y2 in model-input pixels, scores (1, classes, N).
    """
    import os

    out = onnx_path[: -len(".onnx")] + ".prenms.onnx"
    if not os.path.exists(out):
        import onnx
        import onnx.utils

        graph = onnx.load(onnx_path).graph
        nms = next(n for n in graph.node if n.op_type == "NonMaxSuppression")
        onnx.utils.extract_model(onnx_path, out, [graph.input[0].name], [nms.input[0], nms.input[1]])
    return out


RTMPOSE_TINY_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip"
)
YOLOX_NANO_URL = "https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_nano.onnx"


def _yolox_grids(input_size: tuple[int, int] = (416, 416), strides=(8, 16, 32)) -> tuple[np.ndarray, np.ndarray]:
    grids, exp_strides = [], []
    for s in strides:
        hs, ws = input_size[0] // s, input_size[1] // s
        xv, yv = np.meshgrid(np.arange(ws, dtype=np.float32), np.arange(hs, dtype=np.float32))
        g = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(g)
        exp_strides.append(np.full((len(g), 1), float(s), dtype=np.float32))
    return np.concatenate(grids, axis=0), np.concatenate(exp_strides, axis=0)


def _ensure_yolox_nano() -> str:
    from pathlib import Path
    import urllib.request

    local = Path("models/yolox_nano.onnx")
    if local.exists():
        return str(local)
    cache = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints" / "yolox_nano.onnx"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YOLOX_NANO_URL, cache)
    return str(cache)


def court_player_roi(calib, side_margin_ft: float = 6.0, end_margin_ft: float = 14.0,
                     head_lift_px: int = 190, pad_px: int = 24) -> tuple[int, int, int, int]:
    """Tight even-aligned image bounding box covering all on-court players (including heads)."""
    mask = calib.court_mask(side_margin=side_margin_ft, end_margin=end_margin_ft)
    ys, xs = np.nonzero(mask)
    w, h = calib.image_size
    if len(xs) == 0:
        return (0, 0, w, h)
    x0 = max(int(xs.min()) - pad_px, 0) // 2 * 2
    y0 = max(int(ys.min()) - head_lift_px, 0) // 2 * 2
    x1 = min(int(xs.max()) + pad_px, w) // 2 * 2
    y1 = min(int(ys.max()) + pad_px, h) // 2 * 2
    if x1 - x0 < 64 or y1 - y0 < 64:
        return (0, 0, w, h)
    return (x0, y0, x1, y1)


class RtmlibDetector:
    """YOLOX person detector + RTMPose (rtmlib, ONNX Runtime, Apache-2.0).

    Models download on first use to ~/.cache/rtmlib. `nano` = YOLOX-nano (0.91M, 1.08 GFLOPs) +
    RTMPose-t (3.3M, 0.36 GFLOPs), `tiny` = YOLOX-tiny + RTMPose-t, `lightweight` = YOLOX-tiny +
    RTMPose-s, `balanced` = YOLOX-m + RTMPose-m. `device` is cpu | cuda | dml.
    """

    def __init__(self, mode: str = "lightweight", device: str = "cpu", score_thr: float = 0.3,
                 threads: int | None = None, nms_thr: float = 0.65,
                 det_roi: tuple[int, int, int, int] | None = None):
        # Defaults match what rtmlib's YOLOX files do with their built-in NMS (IoU 0.65, score 0.3).
        from rtmlib import YOLOX, RTMPose
        from rtmlib.tools.solution.body import Body

        self._raw_yolox = False
        self._grids = self._strides = None
        if mode == "nano":
            self._raw_yolox = True
            nano_path = _ensure_yolox_nano()
            cfg = {"det": nano_path, "det_input_size": (416, 416),
                   "pose": RTMPOSE_TINY_URL, "pose_input_size": (192, 256)}
            self._grids, self._strides = _yolox_grids((416, 416))
        elif mode == "tiny":
            lw = Body.MODE["lightweight"]
            cfg = {"det": lw["det"], "det_input_size": lw["det_input_size"],
                   "pose": RTMPOSE_TINY_URL, "pose_input_size": (192, 256)}
        else:
            cfg = Body.MODE[mode]
        self.name = f"rtmlib-{mode}-{device}" + (f"-{threads}t" if threads else "")
        self.score_thr, self.nms_thr = score_thr, nms_thr
        self.det_roi = det_roi
        self._det = YOLOX(cfg["det"], model_input_size=cfg["det_input_size"], score_thr=score_thr,
                          backend="onnxruntime", device="cpu")
        self._pose = RTMPose(cfg["pose"], model_input_size=cfg["pose_input_size"],
                             backend="onnxruntime", device="cpu")
        # rtmlib builds plain CPU sessions; rebuild them with our device and thread settings, and
        # run the detector without its built-in NMS (see strip_nms) when it has one.
        det_onnx = self._det.onnx_model if self._raw_yolox else strip_nms(self._det.onnx_model)
        self._det.session = ort_session(det_onnx, device, threads)
        self._pose.session = ort_session(self._pose.onnx_model, device, threads)

    def warmup(self, frame: np.ndarray, n: int = 3) -> None:
        """GPU providers tune kernels on the first runs; keep that out of timings."""
        for _ in range(n):
            self.pose(frame, self.detect(frame)[:4])

    def detect_scored(self, frame: np.ndarray, score_thr: float | None = None,
                      roi: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Person boxes (N, 4) and confidence scores (N,) above score_thr."""
        import cv2

        thr = self.score_thr if score_thr is None else score_thr
        r = self.det_roi if roi is None else roi
        ox = oy = 0.0
        src = frame
        if r is not None:
            x0, y0, x1, y1 = r
            src = frame[y0:y1, x0:x1]
            ox, oy = float(x0), float(y0)
        img, ratio = self._det.preprocess(src)
        if self._raw_yolox:
            inp = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
            out = self._det.session.run(None, {self._det.session.get_inputs()[0].name: inp})[0][0]
            person = out[:, 4] * out[:, 5]  # obj * COCO class 0 (person)
            keep = person > thr
            if not np.any(keep):
                return np.zeros((0, 4)), np.zeros((0,), dtype=np.float64)
            sel = out[keep]
            s = person[keep]
            g = self._grids[keep]
            st = self._strides[keep]
            xy = (sel[:, :2] + g) * st
            wh = np.exp(sel[:, 2:4]) * st
            b = np.empty((len(sel), 4), dtype=np.float32)
            b[:, 0] = (xy[:, 0] - 0.5 * wh[:, 0]) / ratio
            b[:, 1] = (xy[:, 1] - 0.5 * wh[:, 1]) / ratio
            b[:, 2] = (xy[:, 0] + 0.5 * wh[:, 0]) / ratio
            b[:, 3] = (xy[:, 1] + 0.5 * wh[:, 1]) / ratio
        else:
            boxes, scores = self._det.inference(img)
            person = scores[0, 0]  # COCO class 0
            keep = person > thr
            b, s = boxes[0][keep] / ratio, person[keep]
            if len(b) == 0:
                return np.zeros((0, 4)), np.zeros((0,), dtype=np.float64)
        if ox != 0.0 or oy != 0.0:
            b = b.copy()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
        xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b]
        idx = np.asarray(cv2.dnn.NMSBoxes(xywh, s.astype(float).tolist(), thr, self.nms_thr)).reshape(-1)
        return b[idx].astype(np.float64), s[idx].astype(np.float64)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        return self.detect_scored(frame)[0]

    def pose(self, frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(boxes) == 0:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine

        # One batched model call for all players (rtmlib runs one call per box), and the same
        # normalisation as rtmlib in float32 (its float64 version cost ~1.5 ms per player).
        mean = np.asarray(self._pose.mean, dtype=np.float32)
        inv_std = 1.0 / np.asarray(self._pose.std, dtype=np.float32)
        crops, meta = [], []
        for b in boxes:
            center, scale = bbox_xyxy2cs(np.asarray(b), padding=1.25)
            img, scale = top_down_affine(self._pose.model_input_size, scale, center, frame)
            crops.append(((img.astype(np.float32) - mean) * inv_std).transpose(2, 0, 1))
            meta.append((center, scale))
        session = self._pose.session
        outputs = session.run(None, {session.get_inputs()[0].name: np.ascontiguousarray(crops, dtype=np.float32)})
        kps, scores = [], []
        for i, (center, scale) in enumerate(meta):
            k, s = self._pose.postprocess([o[i:i + 1] for o in outputs], center, scale)
            kps.append(k)
            scores.append(s)
        return np.concatenate(kps).astype(np.float64), np.concatenate(scores).astype(np.float64)
