"""Minimal DeepSort-style tracker: Kalman-filter motion prediction + a
cosine-distance appearance metric (via a ReID feature extractor loaded from
a `ckpt.t7` checkpoint) + Hungarian assignment, with an IoU fallback for
detections/tracks that don't have a strong appearance match yet.

This is a self-contained reimplementation (no `deep_sort_pytorch`/`lap`
dependency is available in this project), following the same algorithm as
the original DeepSort paper/reference implementation, simplified to a single
appearance-matching stage instead of the full per-track-age cascade.
"""
from collections import deque
import threading
from typing import Dict, List, Optional

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.linalg
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# ReID feature extractor — architecture matches the widely-distributed
# deep_sort_pytorch `ckpt.t7` checkpoint layout (small ResNet-style backbone
# trained for person re-identification). If a given ckpt.t7 was exported from
# a differently-shaped network, `load_state_dict` below will raise and the
# caller (ModelLoader) will surface that as a load failure.
# ---------------------------------------------------------------------------

class _BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, is_downsample: bool = False):
        super().__init__()
        stride = 2 if is_downsample else 1
        self.is_downsample = is_downsample
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

        self.downsample = None
        if is_downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=2, bias=False),
                nn.BatchNorm2d(c_out),
            )
        elif c_in != c_out:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=1, bias=False),
                nn.BatchNorm2d(c_out),
            )
            self.is_downsample = True

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.is_downsample:
            x = self.downsample(x)
        return F.relu(x + y, True)


def _make_layers(c_in: int, c_out: int, repeat: int, is_downsample: bool = False) -> nn.Sequential:
    layers = [_BasicBlock(c_in, c_out, is_downsample=is_downsample)]
    for _ in range(repeat - 1):
        layers.append(_BasicBlock(c_out, c_out))
    return nn.Sequential(*layers)


class _ReidNet(nn.Module):
    def __init__(self, num_classes: int = 751, reid: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, padding=1),
        )
        self.layer1 = _make_layers(64, 64, 2, False)
        self.layer2 = _make_layers(64, 128, 2, True)
        self.layer3 = _make_layers(128, 256, 2, True)
        self.layer4 = _make_layers(256, 512, 2, True)
        self.avgpool = nn.AvgPool2d((8, 4), 1)
        self.reid = reid
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self.reid:
            return x.div(x.norm(p=2, dim=1, keepdim=True))
        return self.classifier(x)


class Extractor:
    """Loads a ckpt.t7 ReID checkpoint and extracts L2-normalized appearance
    embeddings for a batch of BGR image crops."""

    INPUT_SIZE = (64, 128)  # (w, h), matches the ReID net's expected input

    def __init__(self, weight_path: str, device: str = 'cpu'):
        self.device = torch.device('cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu')
        self.use_fp16 = self.device.type == 'cuda'
        self.net = _ReidNet(reid=True)
        state = torch.load(weight_path, map_location=self.device, weights_only=False)
        state_dict = state['net_dict'] if isinstance(state, dict) and 'net_dict' in state else state
        self.net.load_state_dict(state_dict)
        self.net.to(self.device).eval()
        # Jetson Tensor Core 对 FP16 卷积吞吐更高；仅 CUDA 路径启用，CPU 仍保持
        # FP32，避免部分 ARM CPU 算子不支持 Half。最终特征转回 float32 给 NumPy
        # 余弦距离使用，跟原来的 tracker 数据类型兼容。
        if self.use_fp16:
            self.net.half()
        # 同一个 Extractor 可能被多个检测线程共享（ModelLoader 全局缓存）；
        # 在 Jetson + CUDA 场景并发前向偶发触发底层段错误，这里串行化 net() 调用。
        self._infer_lock = threading.Lock()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        img = cv2.resize(crop, self.INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return img.transpose(2, 0, 1)

    @torch.no_grad()
    def extract(self, crops: List[Optional[np.ndarray]]) -> np.ndarray:
        valid_idx = [i for i, c in enumerate(crops) if c is not None and c.size > 0]
        feature_dim = 512
        out = np.zeros((len(crops), feature_dim), dtype=np.float32)
        if not valid_idx:
            return out

        batch = np.stack([self._preprocess(crops[i]) for i in valid_idx])
        tensor = torch.from_numpy(batch).float().to(self.device)
        if self.use_fp16:
            tensor = tensor.half()
        with self._infer_lock:
            feats = self.net(tensor).float().cpu().numpy()
        for out_i, valid_i in enumerate(valid_idx):
            out[valid_i] = feats[out_i]
        return out


# ---------------------------------------------------------------------------
# Kalman filter — standard SORT/DeepSort 8-D constant-velocity formulation.
# State: (cx, cy, aspect_ratio, height, vcx, vcy, va, vh).
# ---------------------------------------------------------------------------

class KalmanFilter:
    chi2inv95 = {1: 3.8415, 2: 5.9915, 3: 7.8147, 4: 9.4877}

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)

        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray):
        mean = np.r_[measurement, np.zeros_like(measurement)]
        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, covariance: np.ndarray):
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray):
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        mean = self._update_mat @ mean
        covariance = self._update_mat @ covariance @ self._update_mat.T
        return mean, covariance + innovation_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), (covariance @ self._update_mat.T).T, check_finite=False
        ).T
        innovation = measurement - projected_mean

        new_mean = mean + innovation @ kalman_gain.T
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance

    def gating_distance(self, mean: np.ndarray, covariance: np.ndarray, measurements: np.ndarray) -> np.ndarray:
        mean, covariance = self.project(mean, covariance)
        d = measurements - mean
        cholesky_factor = np.linalg.cholesky(covariance)
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False, overwrite_b=True
        )
        return np.sum(z * z, axis=0)


# ---------------------------------------------------------------------------
# Track bookkeeping + top-level tracker
# ---------------------------------------------------------------------------

class _TrackState:
    TENTATIVE = 1
    CONFIRMED = 2
    DELETED = 3


class _Track:
    def __init__(self, mean, covariance, track_id: int, n_init: int, max_age: int, feature: np.ndarray,
                 trail_length: int = 30):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.time_since_update = 0
        self.state = _TrackState.TENTATIVE
        self.features = [feature]
        self._n_init = n_init
        self._max_age = max_age
        # 只在 update()（真正被检测匹配到）时追加中心点，predict() 的遮挡帧不记录，
        # 避免目标短暂消失又重新匹配时画出一条跨越遮挡期间的"鬼影"跳跃线
        self.trail = deque(maxlen=trail_length)

    def to_tlbr(self) -> np.ndarray:
        cx, cy, a, h = self.mean[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self, kf: KalmanFilter):
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.time_since_update += 1

    def update(self, kf: KalmanFilter, measurement: np.ndarray, feature: np.ndarray):
        self.mean, self.covariance = kf.update(self.mean, self.covariance, measurement)
        self.features.append(feature)
        if len(self.features) > 100:
            self.features.pop(0)
        self.trail.append((int(self.mean[0]), int(self.mean[1])))
        self.hits += 1
        self.time_since_update = 0
        if self.state == _TrackState.TENTATIVE and self.hits >= self._n_init:
            self.state = _TrackState.CONFIRMED

    def mark_missed(self):
        if self.state == _TrackState.TENTATIVE or self.time_since_update > self._max_age:
            self.state = _TrackState.DELETED

    def is_confirmed(self) -> bool:
        return self.state == _TrackState.CONFIRMED

    def is_deleted(self) -> bool:
        return self.state == _TrackState.DELETED


def _cosine_distance(gallery: np.ndarray, queries: np.ndarray) -> np.ndarray:
    g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-10)
    q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-10)
    return 1.0 - g @ q.T


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class DeepSortTracker:
    """Per-algorithm tracker instance — holds mutable track state, so unlike
    the (stateless, cacheable) `Extractor`, a fresh instance must be created
    per running detection/algorithm rather than shared via ModelLoader."""

    def __init__(self, max_age: int = 30, n_init: int = 3,
                 max_cosine_distance: float = 0.3, max_iou_distance: float = 0.7,
                 trail_length: int = 30):
        self.kf = KalmanFilter()
        self.tracks: List[_Track] = []
        self._next_id = 1
        self.max_age = max_age
        self.n_init = n_init
        self.max_cosine_distance = max_cosine_distance
        self.max_iou_distance = max_iou_distance
        self.trail_length = trail_length

    @staticmethod
    def _to_xyah(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box
        w, h = float(x2 - x1), float(y2 - y1)
        cx, cy = x1 + w / 2, y1 + h / 2
        a = w / h if h > 0 else 1.0
        return np.array([cx, cy, a, h], dtype=np.float64)

    def update(self, boxes: List[np.ndarray], features: np.ndarray) -> List[int]:
        """Advance all tracks by one frame and assign a stable track_id to
        each of the given detections (1:1, in the same order as `boxes`)."""
        for track in self.tracks:
            track.predict(self.kf)

        n_det = len(boxes)
        track_ids_out: List[Optional[int]] = [None] * n_det
        unmatched_dets = set(range(n_det))
        matches: List[tuple] = []

        confirmed_idx = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]

        # Stage 1: appearance metric gated by Kalman motion, for confirmed tracks
        if confirmed_idx and n_det:
            det_xyah = np.array([self._to_xyah(b) for b in boxes])
            cost = np.ones((len(confirmed_idx), n_det))
            for row, ti in enumerate(confirmed_idx):
                track = self.tracks[ti]
                gallery = np.array(track.features)
                dist = _cosine_distance(gallery, features).min(axis=0)
                gating = self.kf.gating_distance(track.mean, track.covariance, det_xyah)
                dist[gating > self.kf.chi2inv95[4]] = 1.0
                cost[row] = dist

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.max_cosine_distance:
                    matches.append((confirmed_idx[r], c))
                    unmatched_dets.discard(c)

        matched_track_idx = {m[0] for m in matches}
        leftover_tracks = [i for i in range(len(self.tracks)) if i not in matched_track_idx]
        leftover_dets = sorted(unmatched_dets)

        # Stage 2: IoU fallback — covers unconfirmed tracks and anything
        # appearance matching missed (e.g. no gallery yet, weak embedding).
        if leftover_tracks and leftover_dets:
            iou_cost = np.ones((len(leftover_tracks), len(leftover_dets)))
            for row, ti in enumerate(leftover_tracks):
                tb = self.tracks[ti].to_tlbr()
                for col, di in enumerate(leftover_dets):
                    iou_cost[row, col] = 1.0 - _iou(tb, boxes[di])

            rows, cols = linear_sum_assignment(iou_cost)
            for r, c in zip(rows, cols):
                if iou_cost[r, c] <= self.max_iou_distance:
                    matches.append((leftover_tracks[r], leftover_dets[c]))
                    unmatched_dets.discard(leftover_dets[c])

        matched_track_idx = {m[0] for m in matches}

        for ti, di in matches:
            measurement = self._to_xyah(boxes[di])
            self.tracks[ti].update(self.kf, measurement, features[di])
            track_ids_out[di] = self.tracks[ti].track_id

        for ti in range(len(self.tracks)):
            if ti not in matched_track_idx:
                self.tracks[ti].mark_missed()

        for di in sorted(unmatched_dets):
            mean, covariance = self.kf.initiate(self._to_xyah(boxes[di]))
            track = _Track(mean, covariance, self._next_id, self.n_init, self.max_age, features[di],
                            trail_length=self.trail_length)
            self._next_id += 1
            self.tracks.append(track)
            track_ids_out[di] = track.track_id

        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        return track_ids_out
