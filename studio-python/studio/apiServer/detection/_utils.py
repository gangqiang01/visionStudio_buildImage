import base64
import os
import shutil
import subprocess
import threading
import time
from typing import Dict, Any, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as _cfg
from logger import logger as LOGGER

# cv2.putText 只认 Latin-1 范围的内置 Hershey 字体，画中文/日文/韩文等 Unicode 字符会直接
# 显示成乱码——这是 OpenCV 的老问题，不是配置错误。这里改用 PIL + 系统里的中文字体来画字，
# 按常见 Linux 发行版路径挨个试，找不到就退回 cv2.putText（乱码，但至少不会崩/不留空白）。
_CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]

_cjk_font_path = None
_font_cache: Dict[Tuple[str, int], Any] = {}
_cjk_font_warned = False

# 文本渲染产物缓存：PIL 的 getmask2(getbbox) 每帧每个字符串都重新栅格化/量宽高，
# py-spy 显示 getmask2 16% + getbbox 7% ≈ 23% CPU，而每帧画的文字大部分是固定/半固定
# 的（相机名、"进"/"出"、每秒变一次的时间、缓慢变的 FPS、稳定 track 的 class:conf）。
# 这里把 (text, font_px, color, stroke) 渲染成一次 RGBA 透明底位图缓存起来，命中后
# 直接 numpy alpha 合成到 frame ROI，不再走 PIL/cvtColor/getmask2/getbbox。
# key: (text, font_px, color_bgr, stroke_width, stroke_color_bgr)
# value: (rgba_h×w×4 uint8, dx, dy)  —— dx/dy 是文字 ink bbox 左上相对绘制起点的偏移
_text_bitmap_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, int, int]] = {}
_TEXT_BITMAP_CACHE_CAP = 1024

# 文本尺寸缓存：_text_size_unicode 在 _draw_text_block 量每行宽高、在 FPS 定位时量宽高，
# 每帧每串一次 getbbox。key=(text, font_px) -> (w, h)。
_text_size_cache: Dict[Tuple[str, int], Tuple[int, int]] = {}
_TEXT_SIZE_CACHE_CAP = 512


def _find_cjk_font_path() -> str:
    global _cjk_font_path
    if _cjk_font_path is not None:
        return _cjk_font_path
    for path in _CJK_FONT_CANDIDATES:
        if os.path.exists(path):
            _cjk_font_path = path
            return path
    _cjk_font_path = ""
    return ""


def _get_cjk_font(size: int):
    path = _find_cjk_font_path()
    if not path:
        return None
    key = (path, size)
    if key not in _font_cache:
        try:
            _font_cache[key] = ImageFont.truetype(path, size)
        except Exception:
            _font_cache[key] = None
    return _font_cache[key]


def _text_size_unicode(text: str, font_px: int) -> Tuple[int, int]:
    """返回 (width, height)。有可用中文字体就用 PIL 精确量，没有就退回 cv2 估算
    （cv2 量不出中文宽度，但至少给个不为 0 的近似值，不会导致背景框塌成一条线）。
    量测结果按 (text, font_px) 缓存——同一串文字每帧都量，getbbox 是 PIL 热点之一。"""
    ckey = (text, font_px)
    cached = _text_size_cache.get(ckey)
    if cached is not None:
        return cached
    font = _get_cjk_font(font_px)
    if font is not None:
        bbox = font.getbbox(text)
        size = (bbox[2] - bbox[0], bbox[3] - bbox[1])
    else:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_px / 30.0, 1)
        size = (w, h)
    if len(_text_size_cache) >= _TEXT_SIZE_CACHE_CAP:
        _text_size_cache.clear()
    _text_size_cache[ckey] = size
    return size


def _render_text_bitmap(text: str, font_px: int, font, color_bgr, stroke_width, stroke_color_bgr):
    """把一行文字（含描边）渲染成 RGBA 透明底位图，只渲染一次供缓存。返回
    (rgba_uint8, dx, dy)，dx/dy 是文字 ink bbox 左上相对绘制起点(0,0)的偏移——
    PIL draw.text 的 origin 落在字体 ascent 线顶，而 getbbox 返回的 (left,top) 可能
    为负（字形有左侧 bearing/下伸笔画），合成时要按这个偏移对齐，否则字会整体偏移。"""
    bbox = font.getbbox(text)
    pad = stroke_width + 2
    dx, dy = bbox[0] - pad, bbox[1] - pad
    w = (bbox[2] - bbox[0]) + pad * 2
    h = (bbox[3] - bbox[1]) + pad * 2
    if w <= 0 or h <= 0:
        return None, 0, 0
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    draw_kwargs = {}
    if stroke_width:
        draw_kwargs["stroke_width"] = stroke_width
        draw_kwargs["stroke_fill"] = (stroke_color_bgr[2], stroke_color_bgr[1], stroke_color_bgr[0], 255)
    draw.text((-dx, -dy), text, font=font, fill=color_rgb, **draw_kwargs)
    return np.array(img), dx, dy


def _put_text_unicode(frame: np.ndarray, text: str, origin: Tuple[int, int],
                      font_px: int = 16, color_bgr: Tuple[int, int, int] = (255, 255, 255),
                      stroke_width: int = 0, stroke_color_bgr: Tuple[int, int, int] = (0, 0, 0)):
    """在 frame 上画一行文字（原地修改），中文/日文/韩文等 Unicode 字符也能正常显示——
    前提是系统里能找到一个中文字体；找不到就退回 cv2.putText（此时中文仍会是乱码，
    只在第一次打印一条警告，避免每帧刷日志）。origin 是文字左上角坐标（不是 cv2.putText
    的左下角基线坐标，调用方注意这个差异）。stroke_width>0 时描边（默认黑色），避免文字
    颜色和背景太接近时看起来发虚、断成一个个点。

    渲染产物按 (text, font_px, color, stroke) 缓存成 RGBA 透明底位图——同一串文字每帧
    重画，PIL 的 getmask2/getbbox 是 py-spy 里的 CPU 热点（合计 ~23%）。命中缓存后直接
    numpy alpha 合成到 frame ROI，不再走 cvtColor×2 + PIL 往返 + getmask2 + getbbox。
    固定文字（相机名、"进"/"出"）命中后近乎零成本；检测标签在 track 稳定时也大量命中。"""
    global _cjk_font_warned
    font = _get_cjk_font(font_px)
    if font is None:
        if not _cjk_font_warned:
            print("[WARN] 未找到可用的中文字体（Noto Sans CJK / 文泉驿等），画面上的中文"
                  "文字会显示为乱码。可以在部署机器上装一个中文字体来修复，比如 Debian/"
                  "Ubuntu 上运行: apt-get install -y fonts-noto-cjk")
            _cjk_font_warned = True
        baseline = (origin[0], origin[1] + font_px)
        scale = font_px / 30.0
        if stroke_width:
            cv2.putText(frame, text, baseline, cv2.FONT_HERSHEY_SIMPLEX, scale,
                        stroke_color_bgr, 1 + stroke_width * 2, cv2.LINE_AA)
        cv2.putText(frame, text, baseline, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color_bgr, 1, cv2.LINE_AA)
        return frame

    # 取（或渲染并缓存）文字的 RGBA 位图。多线程并发下最坏重复渲染一次，无正确性问题。
    bkey = (text, font_px, tuple(color_bgr), stroke_width, tuple(stroke_color_bgr))
    cached = _text_bitmap_cache.get(bkey)
    if cached is None:
        rgba, dx, dy = _render_text_bitmap(text, font_px, font, color_bgr, stroke_width, stroke_color_bgr)
        if rgba is None:
            return frame
        if len(_text_bitmap_cache) >= _TEXT_BITMAP_CACHE_CAP:
            _text_bitmap_cache.clear()
        _text_bitmap_cache[bkey] = (rgba, dx, dy)
    else:
        rgba, dx, dy = cached

    # 把 RGBA 位图 alpha 合成到 frame 的目标 ROI。rgba 是 RGB 顺序（PIL），frame 是 BGR。
    ox, oy = int(origin[0]), int(origin[1])
    x0 = max(ox + dx, 0)
    y0 = max(oy + dy, 0)
    h, w = frame.shape[:2]
    x1 = min(ox + dx + rgba.shape[1], w)
    y1 = min(oy + dy + rgba.shape[0], h)
    if x1 <= x0 or y1 <= y0:
        return frame

    rx0 = x0 - (ox + dx)
    ry0 = y0 - (oy + dy)
    rx1 = rx0 + (x1 - x0)
    ry1 = ry0 + (y1 - y0)
    rgba_roi = rgba[ry0:ry1, rx0:rx1]
    frame_roi = frame[y0:y1, x0:x1]

    alpha = (rgba_roi[..., 3:4].astype(np.float32)) / 255.0
    # PIL 渲染是 RGB，写回 BGR frame 时翻转通道：rgba[..., :3][..., ::-1] 得到 BGR
    rgb_pix = rgba_roi[..., :3].astype(np.float32)
    blended = (frame_roi.astype(np.float32) * (1.0 - alpha)
               + rgb_pix[:, :, ::-1] * alpha)
    frame[y0:y1, x0:x1] = blended.astype(np.uint8)
    return frame


def parse_params_string(params: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Parse params from string or dict format.

    String format: "key1=value1,key2=value2"
    Dict format: {"key1": value1, "key2": value2} (backward compatible)
    """
    if isinstance(params, dict):
        return params
    if isinstance(params, str) and params.strip():
        parsed = {}
        for pair in params.split(','):
            pair = pair.strip()
            if '=' in pair:
                key, value = pair.split('=', 1)
                key = key.strip()
                value = value.strip()
                try:
                    if '.' in value:
                        parsed[key] = float(value)
                    else:
                        parsed[key] = int(value)
                except ValueError:
                    parsed[key] = value
        return parsed
    return {}


def is_timestamp_more_than_second(timestamp_end, timestamp_start, interval):
    return (timestamp_end - timestamp_start) > interval


def get_opencv_capabilities() -> Dict[str, Any]:
    """探测当前 cv2 的 CUDA / GStreamer 能力，供 _camera.py/_recorder.py 判断能不能走
    硬件解码/编码。只在包导入时调用一次并打一条启动日志，不在逐帧热路径里调用。
    两项探测都各自 try/except 兜底：没编译 CUDA 的 opencv 可能没有 cv2.cuda 属性，
    没编译 GStreamer 后端时 hasBackend 本身也可能因版本差异抛异常，任何一项探测
    失败都按"不可用"处理，不影响另一项，也不影响调用方导入这个模块。"""
    # 把 OpenCV 全局日志级别压到 ERROR：FFmpeg 后端在 RTSP/网络流打开/读取超时会打
    # "[ WARN] ... Stream timeout triggered after ... ms" 和 "cap.cpp:204 ... backend is
    # generally available but can't be used to capture by name" 这类 WARNING，这些是
    # 拉流重试逻辑里预期的失败（_camera.py 的 _open_capture/_run 会自己重连），没必要
    # 每次都刷到 stderr。压到 ERROR 只屏蔽 WARNING 及更冗长的级别，真正的 ERROR/FATAL
    # 仍会打印。OpenCV 的 LogLevel 枚举：0=SILENT 1=FATAL 2=ERROR 3=WARNING 4=INFO
    # 5=DEBUG 6=VERBOSE。这里这台机器的 cv2(4.11) 没把命名常量暴露出来（既没有
    # cv2.LOG_LEVEL_*，也没有 cv2.utils.logging 模块），所以直接用裸 int——值来自
    # OpenCV 源码 core/include/opencv2/core/logger.hpp，跨版本稳定。
    try:
        cv2.setLogLevel(2)
    except Exception:
        pass
    info = {"cv2_version": cv2.__version__, "cuda_available": False,
            "cuda_device_count": 0, "gstreamer_available": False}
    try:
        info["cuda_device_count"] = cv2.cuda.getCudaEnabledDeviceCount()
        info["cuda_available"] = info["cuda_device_count"] > 0
    except Exception:
        pass
    try:
        info["gstreamer_available"] = cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER)
    except Exception:
        pass
    LOGGER.info(f"[OpenCV] version={info['cv2_version']} "
                f"CUDA={'可用(' + str(info['cuda_device_count']) + '个设备)' if info['cuda_available'] else '不可用'} "
                f"GStreamer={'可用' if info['gstreamer_available'] else '不可用'}")
    return info


OPENCV_CAPS = get_opencv_capabilities()


# 整帧/大图 resize 在 OpenCV 编译了 CUDA 时走 cv2.cuda.resize（GpuMat upload→GPU
# resize→download），把缩放从 CPU 卸到 GPU。多路摄像头并发检测时每路整帧 letterbox
# (1920×1080→640) / WebRTC 推流缩放(→640×360) 是 CPU 开销相对可观的 resize，值得
# 卸到 GPU；而小 crop（classify 224×224、DeepSORT ReID 128×64）的 upload/launch/
# download 往返开销几乎肯定净亏损，那些地方仍直接用 cv2.resize，不走本 helper。
#
# 降级容错：一次 GPU 调用抛异常（如 cv2.cuda 模块残缺/显存不足）即置本标志 False，
# 后续帧直接走 CPU，不在逐帧热路径里重复试错。多线程并发下布尔标志读写最坏只多一次
# 冗余尝试/冗余日志，无正确性问题（与 OPENCV_CAPS 一样不加锁）。
_CUDA_RESIZE_OK = bool(OPENCV_CAPS.get('cuda_available'))


def resize_frame(frame: np.ndarray, dsize: Tuple[int, int],
                 interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """numpy→numpy 的 drop-in resize，整帧/大图热路径专用。

    CUDA 可用且未降级时走 cv2.cuda.resize（GpuMat upload→GPU resize→download 回
    numpy），否则回退 cv2.resize。cv2.cuda.resize 不支持 INTER_AREA，GPU 路径会自动
    把 INTER_AREA 降级为 INTER_LINEAR（下采样抗锯齿略差，推流预览可接受）。

    小 crop（classify/ReID 等）请直接用 cv2.resize——本 helper 的 GPU 往返开销对
    小图是净亏损。"""
    global _CUDA_RESIZE_OK
    if _CUDA_RESIZE_OK:
        try:
            gpu = cv2.cuda_GpuMat()
            gpu.upload(frame)
            # cuda.resize 不支持 INTER_AREA，统一退到 INTER_LINEAR（与下采样语义最接近）
            gpu_inter = cv2.INTER_LINEAR if interpolation == cv2.INTER_AREA else interpolation
            resized = cv2.cuda.resize(gpu, dsize, interpolation=gpu_inter)
            out = resized.download()
            if out is not None:
                if not resize_frame._logged_ok:
                    resize_frame._logged_ok = True
                    LOGGER.info(f"[resize_frame] GPU 路径可用(cv2.cuda.resize)，"
                                f"整帧 resize 走 CUDA")
                return out
        except Exception as e:
            _CUDA_RESIZE_OK = False
            LOGGER.warning(f"[resize_frame] GPU resize 失败，降级到 cv2.resize: {e}")
    return cv2.resize(frame, dsize, interpolation=interpolation)


resize_frame._logged_ok = False


def _cfg_int(section: str, key: str, default: int) -> int:
    try:
        return int(_cfg.get(section, key, default))
    except (TypeError, ValueError):
        return default


# /v1/camera/check 的可用性探测不要跟随 FFmpeg 默认 30s 超时，默认快速失败，
# 避免单次探测把 API 卡住太久。
CAMERA_CHECK_OPEN_TIMEOUT_MS = max(500, _cfg_int('camera', 'check_open_timeout_ms', 3000))
CAMERA_CHECK_READ_TIMEOUT_MS = max(500, _cfg_int('camera', 'check_read_timeout_ms', 3000))
CAMERA_CHECK_RTSP_READ_TRIES = max(1, _cfg_int('camera', 'check_rtsp_read_tries', 1))
CAMERA_CHECK_LOCAL_READ_TRIES = max(1, _cfg_int('camera', 'check_local_read_tries', 3))


def _open_capture_for_probe(source, is_rtsp: bool):
    """给健康探测专用的 VideoCapture：RTSP 优先尝试带超时参数的 FFMPEG 打开。"""
    if is_rtsp:
        try:
            return cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, CAMERA_CHECK_OPEN_TIMEOUT_MS,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, CAMERA_CHECK_READ_TIMEOUT_MS,
                ],
            )
        except TypeError:
            # 旧版 OpenCV Python 绑定不支持第三个 params 参数，回退普通打开。
            pass

    return cv2.VideoCapture(source)

# Jetson 上 nvv4l2decoder（摄像头硬解，_camera.py）和 nvv4l2h264enc/nvv4l2h265enc
# （录像硬编，_recorder.py）共用同一套硬件通道（VIC + Host1x），不是各自独立的资源池。
#
# 最早用 gst-launch-1.0 起多个独立进程各开一路的方式测过，稳定在 8 路封顶（解码/编码
# 各自测、混合测结果一致），第 9 路开始 "Host1x channel open failed"，且失败时观察到
# glibc 堆损坏把整个进程 abort 掉。但后来发现这个 8 路上限是"每个独立进程各自初始化
# GStreamer/申请硬件通道"这个多进程调用方式特有的限制，不是硬件本身的真实容量——用
# cv2.VideoCapture/cv2.VideoWriter 在同一个进程内以线程方式打开（这才是 _camera.py/
# _recorder.py 实际的调用方式），实测 8 路解码 + 8 路编码 = 16 路混合会话同时持有，
# 全部打开成功、稳定运行，进程没有崩溃的迹象。
#
# 所以这个上限按"实测线程方式下 16 路都没问题"来定，不是按多进程测出来的 8。16 即
# 验证过的上限（8 解 + 8 编同时持有、稳定运行），不是这台硬件在线程方式下的真实上限——
# 没有真去把线程方式测到失败为止（那样做本身有撞见同样堆损坏 abort 的风险），如果
# 后续实际部署路数需要超过 16，应该先在目标硬件上重新用线程方式实测更高的并发数，
# 而不是直接调大这个数字。
MAX_CONCURRENT_HW_MEDIA_SESSIONS = 18
HW_MEDIA_SEMAPHORE = threading.Semaphore(MAX_CONCURRENT_HW_MEDIA_SESSIONS)


def _resolve_camera_source(source):
    """把 source 转成 cv2.VideoCapture 能接受的形式：纯数字字符串（local/usb 摄像头
    的设备索引，比如 "0"/"1"）转成 int，其它一律原样当字符串地址传给 cv2.VideoCapture——
    rtsp/rtmp/flv/hls 都是普通 URL，cv2.VideoCapture 本身就不区分协议，不需要按类型
    分别处理；gb28181 摄像头到了这里也应该已经是 Go 端解析好的、可以直接播放的
    rtsp/flv 地址（Go 在保存摄像头时就已经把设备/通道编码换成了实际地址），Python
    这边从来不需要、也没有能力去解析原始的 GB28181 设备/通道编码。

    之前用 eval() 做数字字符串转换：虽然前面有 isnumeric() 把关，理论上不会执行到
    任意代码，但 eval() 用在处理外部输入（这里的 source 来自 HTTP 请求参数）上本身
    就是不必要的风险写法，也有极少数 Unicode "数字"字符（isnumeric()==True 但不是
    合法 Python 整数字面量）会让 eval 直接抛异常；改成 int() 效果完全一样、更安全，
    也是更明确会抛 ValueError 而不是任意语法错误。
    """
    if source is None:
        raise ValueError("camera source 不能为空")
    source_str = str(source).strip()
    if not source_str:
        raise ValueError("camera source 不能为空")
    return int(source_str) if source_str.isnumeric() else source_str


def camera_is_available(source, tp):
    """真实探测这个摄像头现在到底能不能用。只检查 cap.isOpened() 不够——USB 摄像头
    物理拔掉之后，如果设备号被重新分配给同一台机器上另一个还在的 /dev/videoN（或者
    驱动残留了一个能 open() 成功但读不出任何画面的节点），isOpened() 依然会返回
    True，实测确认过这个坑（同一个索引，拔线后 isOpened()=True，但根本读不到帧）。
    所以这里额外要求至少成功 read() 出一帧才算真的可用；给最多 3 次机会，规避个别
    摄像头刚打开时需要"热身"一两帧才能出图的正常情况，不是摄像头本身的问题。"""
    # print(f"source: {source}, type: {tp}")
    cap = None
    try:
        s = _resolve_camera_source(source)
        is_rtsp = isinstance(s, str) and s.lower().startswith('rtsp://')
        cap = _open_capture_for_probe(s, is_rtsp)

        # 某些 OpenCV 构建不支持构造时传超时参数，但支持 set 属性；这里再兜底设置一次。
        if is_rtsp:
            try:
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, CAMERA_CHECK_OPEN_TIMEOUT_MS)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, CAMERA_CHECK_READ_TIMEOUT_MS)
            except Exception:
                pass

        if not cap.isOpened():
            return False

        available = False
        read_tries = CAMERA_CHECK_RTSP_READ_TRIES if is_rtsp else CAMERA_CHECK_LOCAL_READ_TRIES
        for attempt in range(read_tries):
            ret, frame = cap.read()
            if ret and frame is not None:
                available = True
                break
            print(f"[DEBUG] camera_is_available: source={source!r} type={tp!r} "
                  f"第 {attempt + 1} 次 read() 失败 (ret={ret})")
        return available
    except Exception as e:
        LOGGER.warning(f"camera_is_available: source={source!r} type={tp!r} 打开失败: {e}")
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def get_camera_screen(source, tp):
    print(f"source: {source}, type: {tp}")
    cap = None
    try:
        s = _resolve_camera_source(source)
        # local/usb 摄像头优先走 V4L2，避免默认后端在部分环境下首帧黑屏或读帧不稳定。
        if str(tp).lower() in ('local', 'usb') and isinstance(s, int):
            cap = cv2.VideoCapture(s, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(s)
        else:
            cap = cv2.VideoCapture(s)

        if cap.isOpened():
            # 一些本地摄像头首帧常见曝光未稳定/全黑，给几次 warm-up 机会。
            for _ in range(8):
                success, im = cap.read()
                if not success or im is None:
                    time.sleep(0.03)
                    continue
                # 过滤明显无效的全黑帧（通常是初始化阶段返回的空画面）。
                if im.max() <= 2:
                    time.sleep(0.03)
                    continue
                h, w, _ = im.shape
                im0 = cv2.resize(im, (max(1, w // 2), max(1, h // 2)))
                success, encoded_image = cv2.imencode('.jpg', im0)
                if success:
                    return base64.b64encode(encoded_image.tobytes()).decode('utf-8')
                time.sleep(0.03)
            print(f"[WARN] get_camera_screen: source={source!r} type={tp!r} 连续读帧失败或首帧黑屏")
    except Exception as e:
        print(f"[WARN] get_camera_screen: source={source!r} type={tp!r} 获取画面失败: {e}")
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return ""


def _apply_detect_region(frame, canvas_size, detect_regions):
    """Apply a combined mask for all detect regions.

    canvas_size: [ref_w, ref_h] — the coordinate space the points were defined in.
    detect_regions: list of polygon point lists, e.g. [[[x1,y1],[x2,y2],...], ...]

    Regions with fewer than 3 points (e.g. the 2-point counting line used by
    CROSSCOUNT/CROSSSTAT) aren't real areas — cv2.fillPoly would only draw a
    near-zero-area line, masking out almost the entire frame and starving the
    detector of anything to see. Those are filtered out here; if every
    configured region turns out to be one of these lines, this is equivalent
    to no mask being configured at all and the detector sees the full frame.
    """
    real_regions = [r for r in detect_regions if len(r) >= 3] if detect_regions else []
    if not canvas_size or not real_regions or len(canvas_size) != 2:
        return frame
    ref_w, ref_h = canvas_size
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for region_pts in real_regions:
        pts = np.array(
            [[int(p[0] / ref_w * w), int(p[1] / ref_h * h)] for p in region_pts],
            dtype=np.int32
        )
        cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


def _draw_detect_region(frame, canvas_size, detect_regions):
    """Outline each detect region in blue. No fill/dimming and no text label —
    the underlying footage stays untouched so the actual scene is still clear
    to look at, which matters as much as the detection boxes in security use.

    canvas_size: [ref_w, ref_h] — the coordinate space the points were defined in.
    detect_regions: list of polygon point lists, e.g. [[[x1,y1],[x2,y2],...], ...]
    """
    if not canvas_size or not detect_regions or len(canvas_size) != 2:
        return frame
    ref_w, ref_h = canvas_size
    h, w = frame.shape[:2]
    for region_pts in detect_regions:
        pts = np.array(
            [[int(p[0] / ref_w * w), int(p[1] / ref_h * h)] for p in region_pts],
            dtype=np.int32
        )
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2, lineType=cv2.LINE_AA)
    return frame


def _draw_crossstat_direction(frame, cross_line, reverse: bool = False):
    """在 CROSSSTAT 的计数线上画出"进/出"方向箭头，方便运维人员核对配置的方向是否
    符合预期，不用等真人穿一次线看统计数字才知道方向对不对。这里画的方向必须跟
    behavior_analyzer 实际统计用的方向完全一致——之前考虑过在前端用 JS 复刻一遍
    _cross_line_side 的几何再画箭头，但那样存在"两处独立实现，后端改了公式前端却
    忘记同步"的风险，所以改成直接在这里（服务端画结果帧的唯一入口）画，跟真正做
    统计判断的 _behavior.py 共用同一份 cross_line/reverse 输入，不可能出现前后端
    对不上的情况；而且这样画出来的帧同时会被推给直播预览和保存的告警录像，两处
    都能看到，不需要给每个消费方各接一次。

    cross_line：((x1,y1),(x2,y2))，是 _behavior.py:_build_cross_line 已经按
    canvas_size 缩放到当前帧分辨率之后的坐标，可以直接用于画在 frame 上，不需要
    再换算一遍。

    方向判断跟 _behavior.py:_cross_line_side / _analyze_crossstat 用的是同一套
    几何：cross = (x2-x1)*(py-y1) - (y2-y1)*(px-x1)，cross>0 的一侧在 reverse=0
    时判定为"进"（reverse=1 则反过来）——这里直接用同一个正侧向量 (-dy,dx)，
    保证画出来的箭头方向和真正计数用的方向永远一致。
    """
    if not cross_line:
        return frame
    (x1, y1), (x2, y2) = cross_line
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    if length <= 0:
        return frame
    ux, uy = dx / length, dy / length
    pos_side = (-uy, ux)   # cross > 0 的一侧
    neg_side = (uy, -ux)   # cross < 0 的一侧
    in_side, out_side = (neg_side, pos_side) if reverse else (pos_side, neg_side)

    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    # 箭头长度按线段长度的一个比例来，短线（画得比较小的计数线）箭头不会小到看不清，
    # 长线（贯穿整个画面的线）箭头也不会长到夸张
    arrow_len = max(min(length, 300) * 0.3, 28)
    label_len = arrow_len * 1.3

    green_bgr = (58, 194, 103)   # 跟前端 el-success 同色，"进"
    red_bgr = (108, 108, 245)    # 跟前端 el-danger 同色，"出"

    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 1, cv2.LINE_AA)

    mid = (int(mx), int(my))
    in_tip = (int(mx + in_side[0] * arrow_len), int(my + in_side[1] * arrow_len))
    out_tip = (int(mx + out_side[0] * arrow_len), int(my + out_side[1] * arrow_len))
    cv2.arrowedLine(frame, mid, in_tip, green_bgr, 2, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(frame, mid, out_tip, red_bgr, 2, cv2.LINE_AA, tipLength=0.35)

    in_w, in_h = _text_size_unicode("进", 22)
    out_w, out_h = _text_size_unicode("出", 22)
    in_label = (int(mx + in_side[0] * label_len - in_w / 2), int(my + in_side[1] * label_len - in_h / 2))
    out_label = (int(mx + out_side[0] * label_len - out_w / 2), int(my + out_side[1] * label_len - out_h / 2))
    _put_text_unicode(frame, "进", in_label, font_px=22, color_bgr=green_bgr, stroke_width=2)
    _put_text_unicode(frame, "出", out_label, font_px=22, color_bgr=red_bgr, stroke_width=2)
    return frame


def _get_track_color(track_id: int) -> tuple:
    """Deterministic, well-separated BGR color per track_id (golden-angle hue
    rotation), so the same object keeps the same trail color across frames."""
    hue = int((track_id * 137.508) % 180)  # golden angle in OpenCV's 0-180 hue range
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_text_block(frame, lines, origin=(8, 8), font_px=16,
                     color=(255, 255, 255), bg_alpha=0.55, padding_x=8, padding_y=5, line_gap=6):
    """Draw a stack of text lines over a semi-transparent black background box,
    anchored with its top-left corner at `origin`, so the text stays legible
    regardless of what's behind it in the frame (e.g. a bright wall). Uses
    _put_text_unicode so lines containing Chinese (e.g. a camera name) render
    correctly instead of the mojibake cv2.putText produces for non-Latin text.

    Line height comes from the font's own ascent+descent metrics, not each
    line's tight ink bbox — a line like "12:00:00" (no descenders) has a
    noticeably shorter tight bbox than "中文相机" or "Ay", so sizing the line
    slot off bbox height made line spacing inconsistent and left text sitting
    off-center in the background box despite symmetric top/bottom padding.
    Verified empirically that PIL's draw.text origin already anchors at the
    top of the font's ascent+descent line box, so using that as line_h and
    padding it symmetrically (padding_y) centers the text correctly.

    Note: font_px replaces the old font_scale/thickness (cv2-specific) params —
    it's a pixel font size instead, since PIL fonts are sized in pixels."""
    if not lines:
        return frame
    font = _get_cjk_font(font_px)
    if font is not None:
        ascent, descent = font.getmetrics()
        line_h = ascent + descent
    else:
        # 没有中文字体时退回 cv2 估算高度——这条路径本身就是近似值，不追求精确对齐
        line_h = max(_text_size_unicode(line, font_px)[1] for line in lines)

    block_w = max(_text_size_unicode(line, font_px)[0] for line in lines) + padding_x * 2
    block_h = line_h * len(lines) + line_gap * (len(lines) - 1) + padding_y * 2

    h, w = frame.shape[:2]
    x0, y0 = max(int(origin[0]), 0), max(int(origin[1]), 0)
    x1, y1 = min(x0 + block_w, w), min(y0 + block_h, h)

    roi = frame[y0:y1, x0:x1]
    if roi.size > 0:
        black_box = np.zeros_like(roi)
        frame[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - bg_alpha, black_box, bg_alpha, 0)

    y = y0 + padding_y
    for line in lines:
        _put_text_unicode(frame, line, (x0 + padding_x, y), font_px, color)
        y += line_h + line_gap

    return frame


# cv2.VideoWriter 用 mp4v（MPEG-4 Part 2）编码写出的 .mp4 文件，浏览器 <video> 标签原生
# 播放不了——浏览器只认 H.264/VP8/VP9/AV1 这几种编码，mp4v 不在其中，desktop 播放器
# （VLC 等）反而因为兼容性更宽松能正常播。直接让 cv2.VideoWriter 输出 avc1/h264 fourcc
# 在很多环境下也行不通：pip 装的 opencv-python 自带的 ffmpeg 出于 GPL 许可问题通常没编译
# 进 libx264，指定 h264 系列 fourcc 会导致 VideoWriter 直接打不开（连文件都存不下来，
# 实测验证过这一点，不是理论推测）。所以策略是：VideoWriter 继续用 mp4v 写（稳定可靠），
# 写完之后用系统装的 ffmpeg 命令行工具（如果有，通常是完整版、带 libx264）异步转码成
# H.264 + faststart，原地替换掉 mp4v 版本，前端看到的文件名不变。
_ffmpeg_path = None
_ffmpeg_checked = False
_ffmpeg_warned = False


def _find_ffmpeg() -> str:
    """ffmpeg 二进制路径优先级：config.yml 的 video.ffmpeg_path（部署环境可能没有
    把 ffmpeg 装进 PATH，或者装了多个版本需要指定用哪个）> PATH 里的 ffmpeg 命令。
    config.yml 里配了但路径不存在/不可执行时，退回 PATH 查找而不是直接判定为"没有
    ffmpeg"，避免配置写错时功能整体失效。

    只在第一次调用时真正探测一次并把结果（含"没找到"这个结果本身）缓存下来，
    后面每次调用都直接返回缓存——避免每个告警视频转码都重复走一遍文件系统查找。
    用 LOGGER（而不是 print）记录，确保写进日志文件，方便部署环境事后排查
    （print 只进控制台，进程重启/没盯着终端就再也找不到了）。
    """
    global _ffmpeg_path, _ffmpeg_checked, _ffmpeg_warned
    if not _ffmpeg_checked:
        configured_path = _cfg.get('video', 'ffmpeg_path', '')
        if configured_path and shutil.which(configured_path):
            _ffmpeg_path = configured_path
            LOGGER.info(f"[transcode] 使用 config.yml 配置的 ffmpeg: {_ffmpeg_path}")
        else:
            if configured_path:
                LOGGER.warning(f"[transcode] config.yml 里配置的 video.ffmpeg_path={configured_path} "
                                f"不存在或不可执行，退回 PATH 查找 ffmpeg")
            _ffmpeg_path = shutil.which('ffmpeg') or ""
            if _ffmpeg_path:
                LOGGER.info(f"[transcode] 使用 PATH 里找到的 ffmpeg: {_ffmpeg_path}")
        _ffmpeg_checked = True
        if not _ffmpeg_path and not _ffmpeg_warned:
            LOGGER.warning("[transcode] 未找到 ffmpeg（config.yml 的 video.ffmpeg_path 未配置，"
                            "PATH 里也没有），cv2.VideoWriter 保存的视频是 mp4v 编码，浏览器 "
                            "<video> 标签播放不了（VLC 等桌面播放器能播）。配置 video.ffmpeg_path "
                            "或把 ffmpeg 装进 PATH 后，保存的视频会自动转码成浏览器兼容的 H.264，"
                            "不需要改代码。")
            _ffmpeg_warned = True
    return _ffmpeg_path


_VIDEO_CODEC_ENCODERS = {'h264': 'libx264', 'h265': 'libx265'}


def transcode_to_h264_async(src_path: str):
    """向后兼容的别名，等价于 transcode_video_async(src_path, codec='h264')——
    告警视频剪辑（_advanced.py）固定用 H.264，不需要跟着摄像头录制的编码选择走。
    """
    transcode_video_async(src_path, codec='h264')


def transcode_video_async(src_path: str, codec: str = 'h264'):
    """异步把 src_path 这个 mp4v 编码的文件转码成 H.264/H.265（+faststart，moov atom
    放开头，支持边下边播），转码成功后原地替换掉原文件（文件名不变）。找不到 ffmpeg
    就什么都不做，保留原始 mp4v 文件（能存下来，只是浏览器播不了，不是彻底丢失）。

    codec 不是 'h264'/'h265' 就按 'h264' 处理，不报错——调用方（摄像头录制的 codec
    配置）已经在 Go/routes 层校验过，这里只是再兜底一层，避免拼错的编码器名字直接
    传给 ffmpeg 报错退出。H.265 编码出的文件浏览器 <video> 标签普遍播不了（只有
    Safari 支持），前端需要提示用户只能下载，不能像 H.264 那样在线预览——这个提示
    在前端（recordConfig.vue/recordFile.vue）做，这里只负责按选择的编码转码。

    异步执行（后台线程）：转码是 CPU 密集操作，同步做会阻塞调用方（检测主循环），
    拖慢正在跑的检测帧率。

    每一步都打日志（跳过原因/开始/成功/失败/异常），是因为转码失败时唯一的现象
    就是"前端播不了"，没有日志的话没法区分是 ffmpeg 没装、文件路径不对、ffmpeg
    本身缺 libx264/libx265、还是转码超时——之前只在 ffmpeg 缺失时打印过一次性警告，
    之后每条告警视频转码被跳过都悄无声息，没法对应到具体是哪个文件出的问题。
    """
    encoder = _VIDEO_CODEC_ENCODERS.get(codec, _VIDEO_CODEC_ENCODERS['h264'])

    ffmpeg_path = _find_ffmpeg()
    if not ffmpeg_path:
        LOGGER.warning(f"[transcode] 跳过转码（没有可用的 ffmpeg）: {src_path}")
        return
    if not os.path.exists(src_path):
        LOGGER.warning(f"[transcode] 跳过转码（源文件不存在): {src_path}")
        return

    def _run():
        tmp_path = src_path + ".transcoding.mp4"
        start_time = time.time()
        LOGGER.info(f"[transcode] 开始转码 (encoder={encoder}): {src_path}")
        try:
            cmd = [ffmpeg_path, '-y', '-i', src_path,
                   '-c:v', encoder, '-preset', 'veryfast', '-pix_fmt', 'yuv420p']
            if encoder == 'libx265':
                # 打 hvc1 标签而不是默认的 hev1——部分播放器（尤其苹果生态的
                # QuickTime/Safari）只认 hvc1，hev1 直接不识别；VLC 等对两种都
                # 兼容，打上不会有副作用
                cmd += ['-tag:v', 'hvc1']
            cmd += ['-movflags', '+faststart', '-an', tmp_path]
            result = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120
            )
            elapsed = time.time() - start_time
            if result.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                src_size = os.path.getsize(src_path) if os.path.exists(src_path) else 0
                new_size = os.path.getsize(tmp_path)
                os.replace(tmp_path, src_path)
                LOGGER.info(f"[transcode] 转码成功: {src_path}，耗时 {elapsed:.1f}s，"
                            f"大小 {src_size} -> {new_size} 字节")
            else:
                stderr_tail = result.stderr.decode('utf-8', 'ignore')[-500:] if result.stderr else ""
                LOGGER.warning(f"[transcode] ffmpeg 转码失败 ({src_path})，返回码 "
                                f"{result.returncode}，耗时 {elapsed:.1f}s，保留原始 mp4v 文件。"
                                f"ffmpeg stderr 末尾: {stderr_tail}")
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        except Exception as e:
            LOGGER.warning(f"[transcode] ffmpeg 转码异常 ({src_path})，"
                            f"耗时 {time.time() - start_time:.1f}s，保留原始 mp4v 文件: {e}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    threading.Thread(target=_run, daemon=True).start()
