import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchvision.models as tv_models
from ultralytics import YOLO
import openvino as ov

from ._constants import STEP_DETECTION, STEP_CLASSIFY, STEP_FEATURE
from ._deepsort import Extractor
from ._state import _cuda_infer_lock
from ._utils import parse_params_string


def _disable_tensorrt_cuda_graph():
    """全局关闭 ultralytics TensorRT 后端的 CUDA Graph 推理路径。

    背景：ultralytics 的 TRT 后端在第一次 predict() 时 lazy capture 一张
    torch.cuda.CUDAGraph，之后每帧 graph.replay()。图的内存池偏移状态和 capture
    时的线程/分配上下文绑定，而本项目的模型实例经 ModelLoader 全局缓存后被多个
    线程共享——布控检测线程建的图，在 /v1/detect/test 的 Flask 请求线程（或另一
    个 worker 线程）里 replay 时，CUDACachingAllocator 会报
    "Offset increment outside graph capture encountered unexpectedly."。
    _cuda_infer_lock 只能串行化调用，改变不了这种跨线程上下文不一致。

    关闭后 TRT 走常规 context infer_v2 路径，结果与精度不变，仅每帧少了 graph
    replay 的一点加速；单卡推理本就被全局锁串行化，实际吞吐损失很小。

    新版 TensorRTBackend 在 load_model() 内直接捕获，必须在构造实例前禁用；
    旧版保留实例级兼容处理，部分版本还支持 predict 的显式开关。
    """
    patched = []

    def _patch_class(cls):
        if cls is None or not hasattr(cls, '__init__'):
            return
        orig_init = cls.__init__

        def _patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            # use_cuda_graph 是各版本里控制 forward() 是否走 capture/replay 分支
            # 的统一开关；graph 句柄也清掉，避免实例上残留已捕获的图。
            if hasattr(self, 'use_cuda_graph'):
                self.use_cuda_graph = False
            if hasattr(self, 'graph'):
                self.graph = None

        cls.__init__ = _patched_init
        patched.append(cls.__module__ + '.' + cls.__name__)

    try:
        from ultralytics.nn.backends import tensorrt as trt_backend
    except ImportError as e:  # 旧版 ultralytics 没有这个模块，走下面的兜底
        print(f"[WARN] patch TensorRTBackend skipped ({e})，尝试 AutoBackend 兜底")
    else:
        # 此模块的 TORCH_1_10 仅用于静态 engine 的捕获条件。只改该模块
        # 的局部标志，不改 torch_utils 的版本标志或 PyTorch 的 CUDA API。
        if hasattr(trt_backend, 'TORCH_1_10'):
            trt_backend.TORCH_1_10 = False
            print("[INFO] TensorRTBackend 加载阶段的 CUDA Graph 捕获已禁用")
            return
        _patch_class(trt_backend.TensorRTBackend)

    try:
        # 旧版 ultralytics（TRT 逻辑还在 autobackend.py 里的版本）。
        # 注意 use_cuda_graph 是 __init__ 里赋的实例属性，不能用类级 hasattr 判断，
        # 直接包装 __init__、在实例上按需置位即可；非 TRT 引擎本来就没有这个属性，
        # 实例级 hasattr 守卫保证对它们是 no-op。
        from ultralytics.nn.autobackend import AutoBackend
        _patch_class(AutoBackend)
    except ImportError as e:
        print(f"[WARN] patch AutoBackend skipped ({e})")

    if patched:
        print(f"[INFO] TensorRT CUDA Graph 旧版兼容补丁已安装（patched: {', '.join(patched)}）")


_disable_tensorrt_cuda_graph()


class ModelLoader:
    """Lazy load and cache models for detection and classification."""

    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_device(device: Any) -> str:
        return str(device if device is not None else 'cpu').strip().lower()

    def _resolve_torch_device(self, device: str) -> str:
        """Resolve configured device to a torch device string with safe fallback."""
        requested = self._normalize_device(device)
        if requested in ('cpu',):
            return 'cpu'
        if torch.cuda.is_available():
            # Accept values like "gpu", "cuda", "cuda:0", or numeric index "0".
            if requested in ('gpu', 'cuda'):
                return 'cuda'
            if requested.startswith('cuda:'):
                return requested
            if requested.isdigit():
                return f'cuda:{requested}'
            return 'cuda'
        print(f"[WARN] device={device} 需要 CUDA 但当前不可用，已退回 CPU")
        return 'cpu'

    def _resolve_openvino_device(self, device: str) -> str:
        """Resolve configured device to an OpenVINO target with fallback."""
        requested = self._normalize_device(device)
        if requested in ('cpu',):
            return 'CPU'
        if requested in ('gpu', 'cuda') or requested.startswith('cuda:') or requested.isdigit():
            return 'GPU'
        if requested in ('auto',):
            return 'AUTO'
        # Allow power users to pass raw OpenVINO target strings, e.g. "NPU" or "GPU.0".
        return requested.upper()

    def _build_model_key(self, step_config: Dict[str, Any]) -> str:
        """Include runtime-critical knobs in cache key to avoid cross-config reuse."""
        step_type = step_config.get('type', '')
        weight = step_config.get('weight', '')
        framework = str(step_config.get('framework', 'yolov11')).lower()
        engine = str(step_config.get('engine', 'pytorch')).lower()
        device = self._normalize_device(step_config.get('device', 'cpu'))
        labels = tuple(step_config.get('labels', []) or [])
        # imgsz（params 里的 width/height）也必须进 key：_detect_step/_classify_step 每帧
        # 把 imgsz 透传给 model.predict，而缓存命中时两个布控会拿到同一个 YOLO 实例（同一个
        # predictor）。不同 imgsz 复用同一 predictor 会触发 predictor 重新 setup_source，
        # 在 TensorRT CUDAGraph 捕获区域之外产生新的显存分配，replay 旧 graph 时抛
        # "Offset increment outside graph capture encountered unexpectedly."。
        params = parse_params_string(step_config.get('params', {}))
        input_size = (params.get('width'), params.get('height'), params.get('imgsz'))
        return f"{step_type}|{weight}|{framework}|{engine}|{device}|{labels}|{input_size}"

    def get_model(self, step_config: Dict[str, Any]) -> Any:
        model_key = self._build_model_key(step_config)

        with self._lock:
            if model_key in self._models:
                return self._models[model_key]

            weight_path = step_config.get('weight', '')
            device = self._normalize_device(step_config.get('device', 'cpu'))
            framework = step_config.get('framework', 'yolov11')
            engine = step_config.get('engine', 'pytorch').lower()
            thres = step_config.get('thres', 0.5)

            # CUDA 模型的加载必须在 _cuda_infer_lock 下进行，跟 _advanced.py 的推理路径
            # 共享同一把锁。原因：ultralytics TensorRT 后端是 lazy 的——YOLO(engine_path)
            # 不会立刻 capture CUDAGraph，真正的 graph capture 发生在第一次 predict()
            # 调 setup_model -> AutoBackend -> tensorrt.load_model ->
            # torch.cuda.graph(...) 时（本文件里 _load_detect_model 返回的 YOLO 对象
            # 在第一次 predict 时才会真正建图）。所以"加载"和"首帧推理"在 allocator 的
            # capture 跟踪上不是线程安全的，并发会触发 "captures_underway.empty()"
            # 断言把进程崩掉。这里在加载前就上 _cuda_infer_lock，保证后续首帧 predict
            # 也在同一把锁里排队，彻底串行化 capture 跟踪。
            #
            # 锁顺序：先 self._lock（缓存锁）再 _cuda_infer_lock——推理路径（_advanced.py）
            # 只拿 _cuda_infer_lock、不拿 self._lock，所以不会跟这里形成死锁环。
            # 在 self._lock 里套 _cuda_infer_lock 会让一个 CUDA 模型加载期间阻塞其它
            # get_model 调用，但模型加载只在启动期发生、不是逐帧热路径，可接受。
            needs_cuda_lock = self._needs_cuda_serialization(device, framework, engine)
            if needs_cuda_lock:
                with _cuda_infer_lock:
                    model = self._instantiate_model(step_config, weight_path, device,
                                                    framework, engine, thres)
            else:
                model = self._instantiate_model(step_config, weight_path, device,
                                                framework, engine, thres)

            self._models[model_key] = model
            return model

    @staticmethod
    def _needs_cuda_serialization(device: str, framework: str, engine: str) -> bool:
        """判断这个模型的加载/推理路径是否会触及 CUDACachingAllocator 的非线程安全
        capture 跟踪，需要在 _cuda_infer_lock 下串行化。

        触发条件：用 CUDA 且走 PyTorch 的分配器（TensorRT 引擎的 CUDAGraph capture、
        PyTorch GPU 模型的 forward 都会动 capture 跟踪）。Ascend NPU 走华为自己的
        ACL/GE 运行时，不经 PyTorch CUDA allocator，不需要这把锁；OpenVINO 走自己的
        推理引擎同理；CPU 当然不需要。保守起见，只要不是 cpu/ascend/openvino 就当
        需要（pytorch-gpu / tensorrt 都落在这一类）。
        """
        dev = str(device).strip().lower()
        eng = str(engine).strip().lower()
        fw = str(framework).strip().lower()
        if dev in ('cpu', ''):
            return False
        if eng == 'ascend':
            return False
        if eng == 'openvino':
            # OpenVINO 即使配 device=gpu，走的是 OpenVINO 自己的 GPU 后端，不经 PyTorch
            # CUDA allocator，不在本锁保护范围内。
            return False
        # pytorch / tensorrt + GPU 设备：需要串行化。
        # framework=insightface 走 onnxruntime（ctx_id != -1 时），不经 PyTorch
        # allocator，但保守地也归入此列——onnxruntime CUDA 路径偶发也有并发稳定性
        # 问题，串行化加载代价只在启动期，可接受。
        return True

    def _instantiate_model(self, step_config: Dict[str, Any], weight_path: str,
                           device: str, framework: str, engine: str, thres: float):
        """真正调用各 _load_* 构造模型实例，逻辑从 get_model 里拆出来，让 get_model
        专注缓存+锁编排。这里不加任何锁——加锁由 get_model 在调用前决定。"""
        if step_config['type'] == STEP_DETECTION:
            return self._load_detect_model(weight_path, device, engine,
                                           step_config.get('labels', []), framework)
        elif step_config['type'] == STEP_CLASSIFY:
            return self._load_classify_model(weight_path, device, framework, engine, thres,
                                             step_config.get('labels', []))
        elif step_config['type'] == STEP_FEATURE:
            if str(framework).lower() == 'paddleocr':
                return self._load_paddleocr_model(weight_path, device, step_config.get('params', {}), thres)
            else:
                # framework == "deepsort"（默认，向后兼容）
                return self._load_feature_model(weight_path, device)
        return None

    def _load_detect_model(self, weight_path: str, device: str, engine: str,
                           labels: Optional[List[str]] = None, framework: str = 'yolov11'):
        # 人脸识别用的是 insightface（检测+关键点对齐+ArcFace 特征提取一体化），跟
        # YOLO 系检测完全是两套不同的加载/推理方式，不能走下面通用的 YOLO(...) 分支，
        # 所以在最前面单独分流
        if str(framework).lower() == 'insightface':
            return self._load_insightface_model(weight_path, device)

        # framework=yolov5：原生 yolov5（vendor 进 studio/yolov5/ 的精简版）用的是
        # 旧版 anchor-based checkpoint 格式，ultralytics.YOLO() 加载不了，必须走
        # 单独的 Yolov5Detector（见 _yolov5.py）。跟 insightface 一样在最前面单独
        # 分流，不进入下面 pose/seg/obb 的 task 判断和通用 YOLO(...) 分支。
        if str(framework).lower() == 'yolov5':
            if engine not in ('pytorch', ''):
                # 目前只有 pytorch 引擎接了原生 yolov5 的加载路径；tensorrt/openvino/
                # ascend 都需要先把 yolov5 权重转换成对应格式的独立导出流程，还没有
                # 做，宁可在这里报清晰的错，也不要让它悄悄走进下面的 YOLO(...)
                # 分支——那样会因为权重格式不兼容抛出一个很难看懂的底层异常
                raise ValueError(
                    f"framework=yolov5 目前只支持 engine=pytorch，收到 engine={engine}")
            from ._yolov5 import Yolov5Detector
            model_device = self._resolve_torch_device(device)
            return Yolov5Detector(weight_path, device=model_device)

        IR_MODEL_PATH = Path(weight_path)
        model_device = self._resolve_torch_device(device)
        # framework 里带 "pose"/"seg"/"obb"（如 yolov11-pose/yolov11-seg/yolov11-obb）就
        # 分别用姿态/分割/旋转框检测头加载：
        # - pose：_detect_step 会提取 results[0].keypoints，在标注画面上绘制 COCO-17
        #   骨架，也供 FALL/CLIMB/FIGHT/MOTION/SLEEP 做更精确的姿态判断
        # - segment：模型头不一样，但输出里仍然带 results[0].boxes（跟 detect 一样的
        #   xyxy/conf/cls），_detect_step 不用改就能直接工作，只是不会用到
        #   results[0].masks 这部分分割结果（下游没有基于掩膜的逻辑，暂不处理）
        # - obb（旋转框）：输出在 results[0].obb 而不是 results[0].boxes，_detect_step
        #   需要单独分支处理，见那边的注释
        # 都不匹配则保持原来的检测头（task="detect"）
        framework_lower = str(framework).lower()
        if "pose" in framework_lower:
            task = "pose"
        elif "seg" in framework_lower:
            task = "segment"
        elif "obb" in framework_lower:
            task = "obb"
        else:
            task = "detect"

        if engine == "tensorrt":
            return YOLO(IR_MODEL_PATH, task=task)
        elif engine == "ascend":
            # 华为昇腾（Ascend）NPU：ultralytics 没有原生的 Ascend/OM 后端可以直接接，
            # 只能自己跑推理再手动解码，详见 _ascend.py 顶部的说明和风险标注。pose/
            # segment/obb 的原始输出张量形状都跟纯检测输出不一样，AscendYOLO 目前只按
            # 检测输出解码，暂不支持这几种——强行按检测输出解码会得到看似正常但完全
            # 错误的框，所以这里直接退回检测头并明确报警告，而不是静默出错
            if task != "detect":
                print(f"[WARN] engine=ascend 暂不支持 task={task} 任务，已退回 task=detect 加载"
                      "（原始输出解码只针对检测头实现，其它头的输出格式不同，需要额外开发）")
                task = "detect"
            if "yolov26" in framework_lower or "yolo26" in framework_lower:
                # yolov26（Ultralytics YOLO26）是 NMS-free 的端到端架构，去掉了
                # yolov8~v11 那一套 DFL 边框回归头，原始输出张量的形状/含义因此跟
                # AscendYOLO 目前手写的解码逻辑（_ascend.py 显式调用了 ultralytics
                # 的 non_max_suppression 后处理）完全对不上——这跟 pose/seg/obb 那种
                # "换个 task 就能退回检测头"不是一回事，退不回去，因为导出的 OM
                # 模型文件本身架构就不兼容，不是随便切一下 task 参数就能修的。这里
                # 没有强行拦截（没有真实 Ascend + YOLO26 环境验证过，不能 100% 确定
                # 一定跑不出正确结果），只给出明确警告，跑出来的框如果看着不对，先
                # 从这里查起
                print(f"[WARN] engine=ascend 加载 framework={framework} 未经验证：YOLO26 是 "
                      "NMS-free 架构，取消了 DFL 边框回归头，原始输出格式大概率跟 AscendYOLO "
                      "现有的手写解码逻辑（按 yolov8~v11 的 DFL 输出格式 + 手动 NMS 后处理）不兼容，"
                      "解码出来的框可能是错的——这个组合目前没有真实硬件验证过，慎用")
            from ._ascend import AscendYOLO
            try:
                device_id = int(device)
            except ValueError:
                device_id = 0
            return AscendYOLO(weight_path, device_id=device_id, names=labels)
        elif engine == "openvino":
            wdir = weight_path.rsplit('/', 1)[0]
            IR_MODEL_DIR = Path(wdir)
            core = ov.Core()
            ir_model = core.read_model(IR_MODEL_PATH)
            ov_device = self._resolve_openvino_device(device)
            try:
                compiled_fp_model = core.compile_model(ir_model, ov_device)
            except Exception as e:
                if ov_device != 'CPU':
                    print(f"[WARN] OpenVINO 编译设备 {ov_device} 失败（{e}），已退回 CPU")
                    compiled_fp_model = core.compile_model(ir_model, 'CPU')
                else:
                    raise
            det_model = YOLO(IR_MODEL_DIR, task=task)
            if det_model.predictor is None:
                config = {"conf": 0.25, "batch": 1, "save": True, "mode": "predict"}
                args = {**det_model.overrides, **config}
                det_model.predictor = det_model._smart_load("predictor")(
                    overrides=args, _callbacks=det_model.callbacks)
                det_model.predictor.setup_model(model=det_model.model)
            det_model.predictor.model.ov_compiled_model = compiled_fp_model
            return det_model
        else:
            # engine == "pytorch" (default)
            return YOLO(IR_MODEL_PATH, task=task).to(model_device)

    def _load_insightface_model(self, weight_path: str, device: str) -> Optional[Dict[str, Any]]:
        """加载 insightface 的 FaceAnalysis：一个调用里同时完成人脸检测、关键点
        对齐、ArcFace 特征提取，是人脸识别的业界标准组合，比自己拼 YOLO-face 检测 +
        单独的 embedding 模型准确率更高（有正确的关键点对齐）、开发量更小。

        延迟导入：insightface（以及它依赖的 onnxruntime）不在项目基础依赖里，只有
        真的配置了 framework=insightface 才需要装，装不上就跳过这个 step 并打印一次性
        警告（_load_steps 外层的 try/except 会接住这里的 ImportError），不影响其它算法。

        weight_path 指向本地已经下载好的 insightface 模型包目录（比如 buffalo_l），
        不配置就用 insightface 默认的 name='buffalo_l' + 默认缓存目录（需要能联网自动
        下载）——边缘部署大概率没有外网，应该配置 weight_path 指向预先拷贝好的模型包，
        避免运行时依赖外网。
        """
        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:
            raise ImportError(
                "framework=insightface 需要先安装 insightface 和 onnxruntime"
                "（或 onnxruntime-gpu）"
            ) from e

        kwargs = {'name': 'buffalo_l'}
        if weight_path:
            # insightface 期望 root 目录下有 models/<name>/ 结构；weight_path 直接
            # 当作 root 传入，由部署时预先准备好的目录结构负责匹配这个约定
            kwargs['root'] = weight_path

        app = FaceAnalysis(**kwargs)
        ctx_id = 0 if device != 'cpu' and torch.cuda.is_available() else -1
        app.prepare(ctx_id=ctx_id)
        return {"model": app, "type": "insightface"}

    def _load_feature_model(self, weight_path: str, device: str) -> Extractor:
        # DeepSort ReID feature extractor (ckpt.t7). 实例会被全局缓存并跨检测线程
        # 复用；Extractor.extract 内部已做前向互斥，避免同一 CUDA 模型并发调用触发
        # 底层不稳定问题。DeepSortTracker 仍是每算法独立实例（持有可变状态）。
          extractor = Extractor(weight_path, device)
          print(f"[INFO] DeepSort ReID device={extractor.device}, fp16={extractor.use_fp16}, "
              f"configured_device={device!r}")
          return extractor

    def _load_paddleocr_model(self, weight_path: str, device: str, params, thres: float) -> Dict[str, Any]:
        """加载 PaddleOCR 引擎，用于 feature 步骤里 framework=paddleocr 的场景（识别裁剪框
        里的文字，比如车牌号），跟 deepsort 走的是同一个 STEP_FEATURE 位置、不同 framework。

        延迟导入 paddleocr：这个包（以及它依赖的 paddlepaddle）目前不在项目依赖里，且和
        项目其余部分完全是另一套深度学习框架——只有真的配置了 framework=paddleocr 才需要
        装它，不能放在模块顶层 import，否则没装这个包的人加载 _models.py 就会直接报错。

        weight_path 指向上传的自训练车牌号 rec 模型解压目录（inference.pdmodel/.pdiparams/...）。
        如果自训练模型用了跟默认 ppocr_keys_v1.txt 不同的字符集（车牌号常见：省份汉字+字母+
        数字），还需要在这里把 rec_char_dict_path 换成对应的字典文件，不然识别出来的字符会
        跟训练时对不上——目前没有真实的自训练模型文件可以确认字典是否一致，先按"字符集不变"
        处理。

        只用 rec 模型做识别，不碰 PaddleOCR 的文字检测(det)/方向分类(cls)：直接用 paddleocr
        包内部更底层的 TextRecognizer（paddleocr.tools.infer.predict_rec），而不是顶层的
        PaddleOCR() 封装类。这不是简单传 det=False/use_angle_cls=False 就够了——实测验证过，
        PaddleOCR() 这个封装类不管这两个开关传什么，构造的时候都会无条件把 det/cls 模型也
        一起初始化（本地没有就从 https://paddleocr.bj.bcebos.com 下载 ch_PP-OCRv4_det_infer.tar
        等文件），det/cls 开关只影响 .ocr() 调用时跑不跑这两步，不影响加载/下载。TextRecognizer
        这个底层类才是真正只加载 rec 一个模型，不会碰 det/cls，也就不会有多余的下载。

        这要求调用方（_ocr_step）传进来的必须已经是紧贴车牌本身的裁剪图，而不是更大范围的框
        （比如车辆整体的检测框）——rec 模型会把整张输入图片当成一整行文字去识别，喂一张完整
        车辆图片基本不可能识别出正确结果。参考 CarPlateDetection 项目（YOLO 精确定位车牌后
        再喂给只做识别的 PaddleOCR rec 模型）就是这个用法。

        依赖 paddleocr 2.x（pip 装的时候需要锁死 <3.0，见 requirements.txt 里的注释）：
        paddleocr 3.x 把 pipeline 架构完全重写了，这里用到的
        paddleocr.tools.infer.predict_rec/utility 这些内部模块在 3.x 里已经不存在了（3.x 换成
        了 paddlex 的 pipeline 架构），而且自训练/第三方模型目录（经典 PaddleOCR 2.x
        export_model.py 或官方发布页下载的格式，只有 inference.pdmodel/.pdiparams）在 3.x 下
        还会因为缺 inference.yml 元数据文件加载失败。所以这里锁定用 2.x。
        """
        try:
            import paddleocr
            from paddleocr.tools.infer.predict_rec import TextRecognizer
            from paddleocr.tools.infer import utility
        except ImportError as e:
            raise ImportError(
                "framework=paddleocr 需要先安装 paddleocr 和 paddlepaddle（或 paddlepaddle-gpu）"
            ) from e

        ocr_params = parse_params_string(params)
        lang = ocr_params.get('lang', 'ch')
        use_gpu = device != 'cpu'

        # 兼容 Go 端 baseAlgorithm 测试接口当前只下发 params、不下发 thres 的场景：
        # 允许在 params 里配置 score_threshold 来覆盖默认 thres（0.5）。这样不需要
        # 改 Go 的 DetectStep 结构也能调 OCR 置信度门槛。
        params_score_thres = ocr_params.get('score_threshold', None)
        if isinstance(params_score_thres, (int, float)) and 0.0 <= params_score_thres <= 1.0:
            thres = float(params_score_thres)
        elif params_score_thres is not None:
            print(f"[WARN] paddleocr params.score_threshold={params_score_thres} 超出合法范围 [0,1]，"
                  f"已忽略并使用 thres={thres}")

        # utility.init_args() 是 paddleocr 内部所有 predict_* 脚本共用的 argparse 定义，
        # parse_args([]) 显式传空列表跳过 sys.argv 解析——不然会去解析我们服务进程自己的
        # 命令行参数，遇到不认识的 flag 直接报错退出。
        parser = utility.init_args()
        args = parser.parse_args([])
        args.use_gpu = use_gpu
        if weight_path:
            args.rec_model_dir = weight_path
        # 自训练 OCR 模型如果用了自定义字符集，必须显式传 rec_char_dict_path，
        # 否则会按默认字典解码，输出就会出现“识别到了但文字不对”的问题。
        custom_dict_path = ocr_params.get('rec_char_dict_path', '')
        if custom_dict_path:
            args.rec_char_dict_path = custom_dict_path
        elif lang == 'ch':
            # 默认的 rec_char_dict_path 是给"从 PaddleOCR 源码仓库根目录运行 CLI 脚本"用的
            # 相对路径（./ppocr/utils/ppocr_keys_v1.txt），从我们服务进程实际的工作目录解析
            # 大概率是错的；换成 PaddleOCR() 内部对 lang="ch" 用的同一份绝对路径（装在
            # paddleocr 包自己的安装目录下，不受调用方 cwd 影响）
            args.rec_char_dict_path = os.path.join(
                os.path.dirname(paddleocr.__file__), 'ppocr', 'utils', 'ppocr_keys_v1.txt')

        try:
            recognizer = TextRecognizer(args)
        except Exception as e:
            # 配置 device=gpu 但装的 paddlepaddle 其实不支持 CUDA（比如 Jetson/Tegra 这类
            # 特殊架构设备，标准 pip 装的 paddlepaddle-gpu 跟它们的 CUDA ABI 不匹配，只能装
            # CPU 版）时，这里会直接抛异常——之前会导致整个 feature 模型加载失败（外层
            # _load_steps 的 try/except 接住，model 变成 None，OCR 全程跳过），哪怕 CPU
            # 完全能正常跑车牌识别这种小图 OCR。这里退一步用 CPU 重试一次，而不是直接放弃：
            # 真的是别的原因导致的失败（比如 rec_model_dir 路径下缺文件），CPU 模式下大概率
            # 还是会报同样的错，那就让它按原来的方式往外抛，交给外层日志。
            if use_gpu:
                print(f"[WARN] _load_paddleocr_model: use_gpu=True 初始化失败（{e}），"
                      f"可能是这台机器的 paddlepaddle 不支持 CUDA（比如 Jetson/Tegra 等特殊"
                      f"架构设备装的是 CPU 版），退回 CPU 模式重试一次")
                args.use_gpu = False
                recognizer = TextRecognizer(args)
            else:
                raise

        return {"model": recognizer, "thres": thres, "type": "paddleocr"}

    def _load_classify_model(self, weight_path: str, device: str, framework: str, engine: str,
                             thres: float, labels: Optional[List[str]] = None):
        # framework 判断必须放在 engine=="openvino" 之前：resnet50 需要 ImageNet 均值/方差
        # 归一化 + BGR->RGB 的专用预处理，跟通用 openvino 分支（只做 /255 缩放）不一样。
        # 如果 engine 判断在前面，resnet50 权重导出成 openvino IR 后会被通用分支接管，
        # 用错误的预处理跑出语法上不报错、但结果完全是垃圾的预测——比直接崩溃更难发现。
        if str(framework).lower() == 'resnet50':
            if engine == "openvino":
                return self._load_resnet50_openvino_model(weight_path, device, thres)
            return self._load_resnet50_classify_model(weight_path, device, labels, thres)
        else:
            # engine == "pytorch" or "tensorrt" (default)：Ultralytics 训练导出的 YOLO classify 模型
            model = YOLO(weight_path, task="classify")
            if engine in ('pytorch', ''):
                model = model.to(self._resolve_torch_device(device))
            # engine 原样带出去：_classify_step 需要据此给 TensorRT 后端传 use_cuda_graph=False
            return {"model": model, "thres": thres, "type": "yolo", "engine": engine}

    def _load_resnet50_classify_model(self, weight_path: str, device: str,
                                      labels: Optional[List[str]], thres: float):
        """加载 resnet50.pth 分类模型权重（torchvision.models.resnet50 架构，pytorch 引擎）。

        权重文件可能是两种格式之一：
        - 完整 pickle 的 nn.Module（torch.save(model, path)）——直接可用；
        - 仅 state_dict（torch.save(model.state_dict(), path)，更常见）——需要先按 labels
          数量重建对应架构（把最后的全连接层换成 num_classes 输出）再加载权重。

        这里假设的是最常见的迁移学习套路：训练前把 fc 换成 nn.Linear(in_features, num_classes)
        再微调。如果实际训练脚本用了不同的结构（比如自定义 wrapper class），这里会在
        load_state_dict 时报错——和 DeepSort 的 ckpt.t7 一样，无法在没有真实权重文件的情况下
        提前验证，需要用真实文件跑一次确认。

        重建架构时优先用 checkpoint 自己 fc 层的实际输出维度，而不是无条件相信 len(labels)：
        如果两者对不上（常见于 labels 没配全，或者权重实际上还是没微调过的标准 ImageNet
        1000 类模型），按 len(labels) 强行建架构会导致 load_state_dict 直接报 size mismatch，
        让这一个 classify 权重的问题拖垮整个 /v1/detect 请求里的其它算法。按权重自身维度重建
        至少能保证权重正常加载、不影响其它算法；如果两者确实不一致，说明这个模型大概率还没有
        针对目标任务微调过，分类结果不会是配置的 labels 对应的类别，需要检查模型文件本身。
        """
        model_device = self._resolve_torch_device(device)

        checkpoint = torch.load(weight_path, map_location=model_device, weights_only=False)

        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint
        else:
            state_dict = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
            fc_weight_key = next((k for k in state_dict if k.endswith('fc.weight')), None)
            checkpoint_num_classes = state_dict[fc_weight_key].shape[0] if fc_weight_key else None
            num_classes = checkpoint_num_classes or (len(labels) if labels else 1000)

            if labels and checkpoint_num_classes and checkpoint_num_classes != len(labels):
                print(f"[WARN] resnet50 权重 fc 输出维度为 {checkpoint_num_classes}，"
                      f"和配置的 labels 数量 {len(labels)}（{labels}）不一致——这个权重大概率还是"
                      f"没有针对目标任务微调过的通用模型（标准 ImageNet 是 1000 类），分类结果"
                      f"不会对应 labels 里的类别，仅代表权重能正常加载")

            model = tv_models.resnet50(weights=None, num_classes=num_classes)
            model.load_state_dict(state_dict)

        model.to(model_device).eval()
        return {"model": model, "thres": thres, "type": "torch", "device": model_device}

    def _load_resnet50_openvino_model(self, weight_path: str, device: str, thres: float):
        """加载导出成 OpenVINO IR 格式的 resnet50 分类模型。

        权重加载方式和通用 openvino 分支一样（读 IR、编译），但返回的 type 是
        "resnet50_openvino" 而不是 "openvino"——让 _classify_step 走 resnet50 专用的
        ImageNet 归一化预处理，而不是通用 openvino 分支那套 /255 缩放。
        """
        core = ov.Core()
        model = core.read_model(weight_path)
        ov_device = self._resolve_openvino_device(device)
        try:
            compiled_model = core.compile_model(model, ov_device)
        except Exception as e:
            if ov_device != 'CPU':
                print(f"[WARN] OpenVINO 编译设备 {ov_device} 失败（{e}），已退回 CPU")
                compiled_model = core.compile_model(model, 'CPU')
            else:
                raise
        return {"model": compiled_model, "thres": thres, "type": "resnet50_openvino"}


model_loader = ModelLoader()
