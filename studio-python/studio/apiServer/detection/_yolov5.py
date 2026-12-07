"""原生 YOLOv5（framework=yolov5）加载器。

跟 ultralytics.YOLO() 是两套完全不同的东西：ultralytics.YOLO() 只认自己 v8~v11(~v26)
那套 checkpoint 格式，加载不了 ultralytics/yolov5 仓库自己训练导出的旧版 anchor-based
.pt（models.yolo.DetectionModel + Detect 检测头，pickle 里引用的类路径也不一样）。
所以 framework=yolov5 不能走 _models.py 里通用的 YOLO(weight_path) 分支，需要单独
用 vendor 进来的 yolov5 源码（studio/yolov5/，已经精简到只剩推理需要的文件）加载。

复用 yolov5 官方的 torch.hub 本地加载入口（yolov5/hubconf.py 的 custom()），而不是自己
手写 letterbox/NMS/坐标还原——那一套预处理/后处理细节多且容易出错，hubconf 走的
AutoShape 是官方维护、已经验证过的路径。
"""
import torch

from pathlib import Path

_YOLOV5_ROOT = Path(__file__).resolve().parents[2] / 'yolov5'


class _Boxes:
    """极简 duck-type 对象，模拟 ultralytics Results.boxes 的字段。

    xyxy/conf/cls 必须保持 torch.Tensor（不能提前转 numpy）——调用方
    _advanced.py::_detect_step 拿到 model.predict(...) 的返回值后会自己做
    .cpu().numpy()，这是 ultralytics.YOLO 原本的返回契约，这里要原样保持一致，
    否则 _detect_step 不用改代码就没法通用处理这两种 framework。
    """

    def __init__(self, xyxy: torch.Tensor, conf: torch.Tensor, cls: torch.Tensor):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self):
        return len(self.xyxy)


class _Result:
    """极简 duck-type 对象，模拟 ultralytics Results 的字段。

    obb/keypoints 固定给 None：原生 yolov5（vendor 进来的这份精简版）只保留了
    plain detection 用得到的代码，没有 obb/pose 检测头，_detect_step 里对应的
    if 分支天然不会走到。
    """

    def __init__(self, boxes: _Boxes, names: dict):
        self.boxes = boxes
        self.names = names
        self.obb = None
        self.keypoints = None


class Yolov5Detector:
    """包装原生 yolov5 .pt 权重，对外暴露跟 ultralytics.YOLO(...).predict() 一样的
    调用方式（predict(frame, conf=, iou=, imgsz=, device=) -> [Result]），这样
    _detect_step 不需要区分 framework=yolov8/v11 还是 yolov5，直接复用同一套
    结果解析逻辑。
    """

    def __init__(self, weight_path: str, device: str = 'cpu'):
        hub_device = 'cpu' if str(device).lower() == 'cpu' else '0'
        self.model = torch.hub.load(str(_YOLOV5_ROOT), 'custom', path=weight_path,
                                    source='local', device=hub_device)
        self.names = self.model.names

    def predict(self, frame, conf: float = 0.5, iou: float = 0.5, imgsz=640,
                device: str = 'cpu', verbose: bool = False):
        self.model.conf = conf
        self.model.iou = iou
        size = imgsz if isinstance(imgsz, int) else max(imgsz)

        # AutoShape 约定输入是 RGB（官方示例：cv2.imread(...)[..., ::-1]），而
        # _detect_step 传进来的 frame 是 cv2/ffmpeg 读出来的 BGR，这里转一下，
        # 不然预测结果会因为通道顺序错误而不准
        results = self.model(frame[..., ::-1], size=size)
        det = results.pred[0]  # (N,6): x1,y1,x2,y2,conf,cls，已经还原到原图尺寸

        boxes = _Boxes(det[:, :4], det[:, 4], det[:, 5].to(torch.int64))
        return [_Result(boxes, self.names)]
