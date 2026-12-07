"""Huawei Ascend (CANN / OM) inference backend for the `detection` step.

Unlike the OpenVINO branch in `_models.py`, Ultralytics has no native Ascend/OM
backend to hook into — there's no `format='ascend'` export target and no way
to hand a compiled OM model to `YOLO()` and get its own pre/post-processing
for free. So this module does raw inference itself and packages the result
into a tiny shim that mimics just enough of ultralytics' `Results` interface
(`results[0].boxes.xyxy/.conf/.cls`, `results[0].names`) that `_detect_step`
in `_advanced.py` needs zero changes regardless of which engine ran inference.

NOT verified against real Ascend hardware or a CANN toolkit — neither is
available in this environment. This targets `ais_bench.infer.interface.
InferSession`, the tool Huawei's own CANN documentation currently points to
for running a compiled `.om` model from Python. If your CANN version ships a
different inference API (raw pyACL, MindX SDK, acl.mdl, etc.), this loader's
`InferSession` usage will need to be swapped out to match — the pre/post
processing below (letterbox resize, NMS via ultralytics' own util) should
still be reusable as-is since that part doesn't depend on the Ascend runtime
API, only on the shape of the raw output tensor.
"""
from typing import Dict, List, Optional

import numpy as np
import cv2
import torch

from ultralytics.utils.ops import non_max_suppression, scale_boxes

from . import _utils


class _BoxesShim:
    """Mimics ultralytics' `Boxes` object closely enough for `_detect_step`'s
    `.boxes.xyxy` / `.boxes.conf` / `.boxes.cls` / `len(.boxes)` access."""

    def __init__(self, xyxy: torch.Tensor, conf: torch.Tensor, cls: torch.Tensor):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self):
        return self.xyxy.shape[0]


class _ResultShim:
    def __init__(self, boxes: _BoxesShim, names: Dict[int, str]):
        self.boxes = boxes
        self.names = names


class AscendYOLO:
    """Loads a YOLO model exported to Ascend OM format and runs inference via
    ais_bench's InferSession, decoding the raw output the same way ultralytics
    does internally (reusing its own NMS utility) so the result matches what
    `_detect_step` already expects from the pytorch/openvino/tensorrt engines.
    """

    def __init__(self, om_path: str, device_id: int = 0, names: Optional[List[str]] = None):
        try:
            from ais_bench.infer.interface import InferSession
        except ImportError as e:
            raise ImportError(
                "engine=ascend 需要先安装 CANN 工具链自带的 ais_bench 推理接口"
                "（Ascend Inference Service Benchmark tool）。这个包不在常规 pip 源上，"
                "随 CANN 一起安装/编译，具体路径因 CANN 版本而异。"
            ) from e

        self.session = InferSession(device_id, om_path)
        # OM 模型本身不带类别名，用 detection step 配置的 labels 按下标对应；
        # 不传就退化成 class_0/class_1/...，等真的有检测结果时再按需生成
        self.names = {i: n for i, n in enumerate(names)} if names else None

    def predict(self, frame: np.ndarray, conf: float = 0.5, imgsz=640,
               iou: float = 0.5, verbose: bool = False, device=None) -> List[_ResultShim]:
        if isinstance(imgsz, (tuple, list)):
            h, w = imgsz
        else:
            h = w = imgsz

        img0_h, img0_w = frame.shape[:2]
        # 必须做等比例 letterbox（而不是直接拉伸 resize）：下面的 scale_boxes 默认按
        # letterbox 的缩放+居中留白规则把框映射回原图坐标，如果预处理用的是非等比例的
        # 直接 resize，两边的假设对不上，算出来的框坐标会是错的（已用假数据验证过这个
        # 不一致会导致坐标偏差）。
        img, gain, pad = _letterbox(frame, (h, w))
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        img = img[np.newaxis, :]  # add batch dim

        outputs = self.session.infer([img])
        pred = torch.from_numpy(outputs[0])

        pred = non_max_suppression(pred, conf_thres=conf, iou_thres=iou)[0]

        if pred is None or len(pred) == 0:
            boxes = _BoxesShim(torch.empty((0, 4)), torch.empty((0,)), torch.empty((0,)))
            return [_ResultShim(boxes, self.names or {})]

        pred[:, :4] = scale_boxes((h, w), pred[:, :4], (img0_h, img0_w), ratio_pad=((gain, gain), pad)).round()
        boxes = _BoxesShim(pred[:, :4], pred[:, 4], pred[:, 5])
        names = self.names or {i: f"class_{i}" for i in range(int(pred[:, 5].max().item()) + 1)}
        return [_ResultShim(boxes, names)]


def _letterbox(frame: np.ndarray, new_shape, color=(114, 114, 114)):
    """Resize+pad to new_shape while preserving aspect ratio, matching the
    preprocessing YOLO models are trained/exported with. Returns the padded
    image plus (gain, (pad_w, pad_h)) so scale_boxes can invert it exactly."""
    h0, w0 = frame.shape[:2]
    new_h, new_w = new_shape
    gain = min(new_h / h0, new_w / w0)
    resized_w, resized_h = int(round(w0 * gain)), int(round(h0 * gain))
    pad_w, pad_h = (new_w - resized_w) / 2, (new_h - resized_h) / 2

    resized = _utils.resize_frame(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, gain, (pad_w, pad_h)
