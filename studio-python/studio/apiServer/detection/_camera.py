import threading
import time
import queue
import subprocess
import sys
from pathlib import Path

import cv2
import requests

from logger import logger as LOGGER
import config as _cfg
from apiServer.auth import service_token_header
from apiServer.transport import notify as _notify

from ._constants import VID_FORMATS
from ._state import camera_readers, camera_readers_lock, camera_live_streams, camera_live_streams_lock
from ._utils import (
    _resolve_camera_source,
    OPENCV_CAPS,
    HW_MEDIA_SEMAPHORE,
    MAX_CONCURRENT_HW_MEDIA_SESSIONS,
)


def _camera_source_key(source) -> str:
    """Build a stable key for camera_readers map from source value.

    Use the same normalization for reader creation and heartbeat lookup, so
    values like 0 / "0" / " 0 " map to the same key.
    """
    if source is None:
        return ""
    try:
        normalized = _resolve_camera_source(str(source).strip())
    except Exception:
        normalized = source
    return str(normalized)


def _as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return value != 0
    return default


def _as_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


_CAM_HEARTBEAT_ENABLED = _as_bool(_cfg.get('camera', 'heartbeat_enabled', True), True)
_CAM_HEARTBEAT_INTERVAL_SEC = max(1.0, _as_float(_cfg.get('camera', 'heartbeat_interval_sec', 5), 5.0))
_CAM_HEARTBEAT_HTTP_TIMEOUT_SEC = max(1.0, _as_float(_cfg.get('camera', 'heartbeat_http_timeout_sec', 3), 3.0))
_CAM_HEARTBEAT_STALE_AFTER_SEC = max(1.0, _as_float(_cfg.get('camera', 'heartbeat_stale_after_sec', 10), 10.0))
# 拉取清单和上报状态必须指向同一个 Go 服务。notify 模块已经处理了
# NOTIFY_URL 环境变量优先级，这里直接复用，避免环境变量覆盖时从 A 服务拉清单、
# 却向 B 服务上报状态。
_CAM_HEARTBEAT_SOURCE_URL = str(_notify.notify_url).rstrip('/')

# USB/本地摄像头在 V4L2 下默认常被选成 YUYV 原生格式——不经 MJPG 压缩，在 USB2
# 带宽下高分辨率（1080p/720p）只能跑到 4~10fps，而摄像头标称的 30fps 通常是 MJPG
# 模式下的能力。这里给本地相机显式请求 MJPG + 目标帧率 + 单帧缓冲，把采集侧拉到
# 摄像头真正能给的帧率。RTSP/文件流不走这套（RTSP 编码由源端决定，文件按自身 FPS
# 节流）。摄像头不支持某项时 set 会被 OpenCV/V4L2 静默忽略，不会让打开失败。
_CAM_LOCAL_FOURCC = str(_cfg.get('camera', 'local_fourcc', 'MJPG')).strip().upper()
_CAM_LOCAL_TARGET_FPS = max(1.0, _as_float(_cfg.get('camera', 'local_target_fps', 30), 30.0))
_CAM_LOCAL_BUFFERSIZE = max(1, int(_as_float(_cfg.get('camera', 'local_buffersize', 1), 1.0)))
# Jetson 上 USB 相机走硬件 MJPEG 解码时，v4l2src 需要用 image/jpeg caps 显式协商
# 摄像头的 MJPG 输出能力——分辨率/帧率写死在 caps 里。默认 1080p@30 匹配主流 USB
# 摄像头的 MJPG 上限；相机不支持该 caps 时 pipeline 打不开，自动回退软解。
_CAM_LOCAL_WIDTH = max(1, int(_as_float(_cfg.get('camera', 'local_width', 1920), 1920.0)))
_CAM_LOCAL_HEIGHT = max(1, int(_as_float(_cfg.get('camera', 'local_height', 1080), 1080.0)))

_synced_cameras_lock = threading.Lock()
_synced_cameras_by_id = {}

_camera_probe_queues = {"quick": queue.Queue(maxsize=32), "native": queue.Queue(maxsize=16)}
_camera_probe_lock = threading.Lock()
_camera_probe_pending = {}
_camera_probe_cursor = {"quick": 0, "native": 0}
_camera_probe_last_warning = 0.0
_CAM_NATIVE_PROBE_TIMEOUT_SEC = 10


def _open_rtsp_hw(url: str):
    """用 GStreamer + nvv4l2decoder（Jetson 硬件解码单元）打开 rtsp 流，把 H.264/H.265
    解码从 CPU 卸到独立硬件解码 ASIC——多路摄像头场景下，真正吃满 CPU 的就是软解本身。

    显式写 rtspsrc ! rtph264depay ! h264parse ! nvv4l2decoder，而不是 rtspsrc ! decodebin：
    decodebin 不能可靠地对 rtspsrc 输出的 application/x-rtp 做 depayload（它本身不内置 RTP
    解包），这条链路在实践中常起不来导致回退软解；显式 depay+parse 才是 Jetson 上 RTSP 硬件
    解码的标准链路。多数 IP 相机是 H.264，先试 H.264，失败再试 H.265；都不行返回 None，交由
    调用方回退软解。tail（nvv4l2decoder ! nvvidconv ! BGRx ! videoconvert ! BGR ! appsink）
    与 _open_usb_hw 一致，已在该 Jetson 上验证可用。

    这台机器的 opencv 没编译 GStreamer 后端、没有 nvv4l2decoder（非 Jetson 环境），或流
    本身有问题时都会打开失败，返回 None，调用方无缝回退到现有的软解路径。调用方必须先
    拿到 HW_MEDIA_SEMAPHORE（_utils.py，硬解/硬编共用同一个信号量——见那边的注释）的
    一个名额再调用这个函数——这个函数本身不检查并发数，只负责实际打开 pipeline。"""
    tail = (
        'nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
        'videoconvert ! video/x-raw,format=BGR ! '
        'appsink drop=true sync=false max-buffers=1'
    )
    # (depay, parse) —— 先 H.264（绝大多数 IP 相机），再 H.265。试错的代价是一次失败的
    # isOpened()（rtspsrc 自带连接超时，不会无限挂），失败后落到下一个 codec 或软解。
    for depay, parse in (('rtph264depay', 'h264parse'), ('rtph265depay', 'h265parse')):
        pipeline = (
            f'rtspsrc location="{url}" latency=200 protocols=tcp ! '
            f'{depay} ! {parse} ! {tail}'
        )
        try:
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        except Exception:
            continue
        if cap.isOpened():
            return cap
        cap.release()
    return None


def _usb_device_path(s):
    """把 _resolve_camera_source 解析后的 s 转成 v4l2src 用的 /dev/videoN 设备路径。
    纯数字（local/usb 摄像头的设备索引，如 4）→ /dev/video4；已经是 /dev/video*
    路径 → 原样；其它（URL 等）→ None，表示不是本地 USB 设备，调用方回退软解。"""
    if isinstance(s, int) or (isinstance(s, str) and s.isnumeric()):
        return f"/dev/video{int(s)}"
    if isinstance(s, str) and s.startswith('/dev/video'):
        return s
    return None


def _local_camera_device_present(source) -> bool:
    """快速判断本地摄像头设备节点是否存在，不尝试独占打开设备。

    心跳线程不能用 VideoCapture 探测空闲 USB 相机：V4L2 打开在驱动异常、设备被其它
    会话占用时可能阻塞两分钟以上；Go 端状态心跳只保留 20 秒，这会让同一批里已经
    正确判定在线的 RTSP/USB 状态在下一批到达前过期。Linux USB 摄像头拔出时对应的
    /dev/videoN 会由 udev 移除，因此设备节点存在性适合作为无活动 reader 时的快速
    在线信号；有活动 reader 时仍优先使用最近成功读帧时间，准确性更高。
    """
    try:
        resolved = _resolve_camera_source(source)
    except Exception:
        return False
    device = _usb_device_path(resolved)
    return bool(device and Path(device).exists())


def _isolated_camera_probe(source) -> bool:
    """运行独立进程读取一帧；无法超时的原生解码器不能阻塞心跳或崩溃主进程。"""
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name('_camera_probe.py'))],
            input=str(source), text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=_CAM_NATIVE_PROBE_TIMEOUT_SEC, check=False,
        )
    except subprocess.TimeoutExpired:
        LOGGER.warning("Camera heartbeat frame probe timed out")
        return False
    except OSError:
        LOGGER.exception("Camera heartbeat probe process could not start")
        raise
    if result.returncode not in (0, 1):
        LOGGER.error(f"Camera heartbeat probe process failed: exit code={result.returncode}")
        return False
    return result.returncode == 0


def _open_usb_hw(device: str, width: int, height: int, fps: float):
    """Jetson 上用 GStreamer + nvv4l2decoder（硬件 MJPEG 解码单元）打开 USB/本地
    摄像头：v4l2src 以 image/jpeg caps 协商，让相机走 MJPG 输出（USB 带宽友好，
    这也正是相机能跑 30fps 的模式），再由 nvv4l2decoder mjpeg=true 在硬件解码
    ASIC 上解成 NVMM NV12，nvvidconv 转出来给 appsink 拿 BGR 帧。把 MJPEG 解码
    从 CPU 卸到硬件单元——多路 USB 摄像头场景下，真正吃满 CPU 的就是软解本身。

    这台机器的 opencv 没编译 GStreamer 后端、没有 nvv4l2decoder（非 Jetson 环境），
    或相机不支持指定 caps 的 MJPG 输出时，pipeline 都会打开失败，返回 None，调用
    方无缝回退到现有软解路径。调用方必须先拿到 HW_MEDIA_SEMAPHORE（跟 _open_rtsp_hw
    /硬编共用，见 _utils.py 注释）的一个名额再调用——这个函数本身不检查并发数。"""
    fps_int = max(1, int(round(fps)))
    pipeline = (
        f'v4l2src device={device} do-timestamp=true ! '
        f'image/jpeg,width={width},height={height},framerate={fps_int}/1 ! '
        'nvv4l2decoder mjpeg=true ! '
        'nvvidconv ! video/x-raw,format=BGRx ! '
        'videoconvert ! video/x-raw,format=BGR ! '
        'appsink drop=true sync=false max-buffers=1'
    )
    try:
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    except Exception:
        return None
    if cap.isOpened():
        return cap
    cap.release()
    return None


def _is_file_source(src) -> bool:
    if not isinstance(src, str):
        return False
    try:
        return Path(src).suffix[1:].lower() in VID_FORMATS
    except Exception:
        return False


def _configure_local_capture(cap):
    """对 USB/本地摄像头显式设置 MJPG + 目标帧率 + 单帧缓冲。

    只在 _open_capture 里对本地源（非 RTSP、非视频文件）调用。set 失败会被
    OpenCV/V4L2 静默忽略（返回 False 但不抛异常），所以可以无条件尝试而不影响
    打开成功率；摄像头若不支持 MJPG，则维持其默认格式，至少 BUFFERSIZE=1 仍能
    降低采集延迟。"""
    if not cap.isOpened():
        return
    try:
        fourcc_int = cv2.VideoWriter_fourcc(*_CAM_LOCAL_FOURCC[:4])
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_int)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FPS, float(_CAM_LOCAL_TARGET_FPS))
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, _CAM_LOCAL_BUFFERSIZE)
    except Exception:
        pass


class CameraReader:
    """Manages a single camera source and distributes frames to multiple detection subscribers."""

    def __init__(self, source):
        self.source = source
        self._subscribers = {}
        self._lock = threading.Lock()
        self._thread = None
        self._active = False
        # 最近一次成功 cap.read() 的时间戳，供 is_healthy() 判断这个 reader 是不是
        # 已经拿不到新画面了（摄像头断线/被拔出后，_run 循环不会退出、也不会把自己
        # 从 camera_readers 里摘掉——见 unsubscribe，摘除只跟"还有没有订阅者"挂钩，
        # 跟"读不读得到画面"完全无关），None 表示还没成功读到过第一帧
        self._last_frame_time = None
        # 这个 reader 当前持有的 cap 是不是硬解打开的——只有这种情况才需要在
        # cap.release() 的同时把 HW_MEDIA_SEMAPHORE（跟 _recorder.py 的硬编共用，
        # 见 _utils.py 里的注释）的名额还回去，避免并发数只增不减，最终把并发上限
        # 用尽（哪怕摄像头早就断线重连过好几轮）。
        self._hw_slot_held = False
        # 当前持有的 VideoCapture 仅用于观察生命周期。它只能由 _run 所在线程调用
        # read/release；其它线程并发 release 会破坏 OpenCV/GStreamer/FFmpeg 原生堆。
        self._cap = None
        # 仅打印一次当前 reader 的解码路径（硬解/软解），避免频繁重连时刷屏。
        self._decode_path_logged = False

    def is_healthy(self, stale_after: float = 10.0) -> bool:
        """最近 stale_after 秒内有没有成功读到过帧。/v1/camera/check 用这个来判断
        "reader 存在于 camera_readers 里"是否还等于"摄像头真的在线"——修复摄像头
        物理拔出后，只要还有一个检测/录制/直播会话在订阅，check 接口会一直无条件
        报 available=True 的问题（reader 不会因为 cap.read() 持续失败而消失）。"""
        with self._lock:
            last = self._last_frame_time
        if last is None:
            return False
        return (time.time() - last) < stale_after

    def subscribe(self, detect_id):
        q = queue.Queue(maxsize=2)
        with self._lock:
            self._subscribers[detect_id] = q
            self._ensure_started()
        return q

    def unsubscribe(self, detect_id):
        with self._lock:
            self._subscribers.pop(detect_id, None)
            remaining = len(self._subscribers)
            if remaining == 0:
                self._active = False
        if remaining == 0:
            self._join_reader_thread()
            self._remove_from_registry_if_idle()

    def stop(self):
        """请求停止并等待所有者线程清理；阻塞 read 必须先返回，不能跨线程 release。"""
        with self._lock:
            self._active = False
        self._join_reader_thread()

    def _join_reader_thread(self):
        """等待所有者线程自行退出，不从当前线程强制 release VideoCapture。

        现场崩溃时 unsubscribe 线程正在 _release_cap，而 _run 同时在同一个 cap.read；
        这会触发 double free/corrupted double-linked list。即使原生 read 暂时阻塞，也必须
        让 _run 返回后自行 release，不能跨线程强行打断。
        """
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)

    def _remove_from_registry_if_idle(self):
        """仅在线程已退出且仍无订阅者时移除自己，防止同一 source 出现两个 reader。"""
        source_key = _camera_source_key(self.source)
        with camera_readers_lock:
            with self._lock:
                if self._subscribers or self._thread is not None:
                    return
                if camera_readers.get(source_key) is self:
                    camera_readers.pop(source_key, None)

    def _ensure_started(self):
        """调用方持有 _lock；_thread 在所有者完成 release 后才清空。"""
        self._active = True
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            try:
                self._thread.start()
            except Exception:
                self._thread = None
                self._active = False
                LOGGER.exception(f"CameraReader: 启动读取线程失败 source={self.source!r}")
                raise

    # 打开失败后的重试节奏：前几次按 5 秒快速重试，覆盖网络抖动/摄像头刚重启还没
    # 就绪这种短暂失败，尽快恢复；超过这个次数还打不开，大概率是本地摄像头索引
    # 根本不存在/被物理拔出这种不会自愈的情况（RTSP 网络中断一般也不会秒恢复），
    # 退避到更长的重试间隔，并且不再每次都打日志——不然一个永久失效的摄像头会让
    # opencv 自己在 cv2.VideoCapture() 内部打的 GStreamer/V4L2 探测警告（原生 C++
    # 层直接写 stderr，不受我们的 LOGGER 控制，每次尝试打开都会重新触发一遍）跟着
    # 我们的重试节奏一起无限刷屏。退避阶段仍然每隔 _RETRY_LOG_EVERY 次失败打一条
    # 日志，留一个"还在重试、还没恢复"的痕迹，而不是彻底沉默。
    _RETRY_INTERVAL_INITIAL = 5.0
    # RTSP 链路抖动后如果退避过长，会表现成 WebRTC 长时间卡住甚至触发断开。
    # 缩短退避窗口，优先尽快恢复画面。
    _RETRY_INTERVAL_BACKOFF = 10.0
    _RETRY_QUICK_ATTEMPTS = 3
    _RETRY_LOG_EVERY = 10

    def _open_capture(self, src):
        """反复尝试打开 src，直到成功或者所有订阅者都取消订阅（self._active 变
        False）为止；成功返回 cap，因 self._active 变 False 而放弃则返回 None。
        供首次打开和断线重连共用——避免两处各维护一份几乎一样的重试逻辑。"""
        consecutive_failures = 0
        while self._active:
            try:
                s = _resolve_camera_source(src)
                candidate = None
                is_rtsp = isinstance(s, str) and s.startswith('rtsp://')
                is_file = _is_file_source(s)
                is_local_usb = not is_rtsp and not is_file and _usb_device_path(s) is not None
                if is_rtsp and OPENCV_CAPS['gstreamer_available']:
                    if HW_MEDIA_SEMAPHORE.acquire(blocking=False):
                        candidate = _open_rtsp_hw(s)
                        if candidate is not None:
                            self._hw_slot_held = True
                            width = int(candidate.get(cv2.CAP_PROP_FRAME_WIDTH))
                            height = int(candidate.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            fps = candidate.get(cv2.CAP_PROP_FPS)
                            # HW_MEDIA_SEMAPHORE._value 是 CPython 实现细节（threading.Semaphore
                            # 没有公开的"剩余名额"查询接口），只用来打日志辅助排查并发占用情况，
                            # 不参与任何并发控制逻辑本身——真正的名额控制仍然是上面的 acquire/release
                            remaining = getattr(HW_MEDIA_SEMAPHORE, '_value', '?')
                            LOGGER.info(f"CameraReader: source={src!r} 使用 GStreamer/nvv4l2decoder 硬件解码 "
                                        f"分辨率={width}x{height} fps={fps:.1f} "
                                        f"硬解/硬编剩余名额={remaining}/{MAX_CONCURRENT_HW_MEDIA_SESSIONS}")
                        else:
                            # pipeline 没打开成功，名额没真正用上，还回去给别的摄像头/录像用
                            HW_MEDIA_SEMAPHORE.release()
                    else:
                        LOGGER.warning(f"CameraReader: source={src!r} 硬件解码/编码并发数已达上限"
                                       f"（{MAX_CONCURRENT_HW_MEDIA_SESSIONS} 路，跟录像硬编共用），改用软解（FFMPEG）")
                elif is_local_usb and OPENCV_CAPS['gstreamer_available']:
                    # USB/本地摄像头在 Jetson 上优先走硬件 MJPEG 解码（v4l2src 协商 MJPG +
                    # nvv4l2decoder mjpeg=true），把 MJPEG 软解从 CPU 卸到硬件解码单元。
                    usb_device = _usb_device_path(s)
                    if HW_MEDIA_SEMAPHORE.acquire(blocking=False):
                        candidate = _open_usb_hw(usb_device, _CAM_LOCAL_WIDTH, _CAM_LOCAL_HEIGHT, _CAM_LOCAL_TARGET_FPS)
                        if candidate is not None:
                            self._hw_slot_held = True
                            remaining = getattr(HW_MEDIA_SEMAPHORE, '_value', '?')
                            LOGGER.info(f"CameraReader: source={src!r} 使用 GStreamer/nvv4l2decoder 硬件MJPEG解码 "
                                        f"设备={usb_device} 分辨率={_CAM_LOCAL_WIDTH}x{_CAM_LOCAL_HEIGHT} "
                                        f"fps={int(round(_CAM_LOCAL_TARGET_FPS))} "
                                        f"硬解/硬编剩余名额={remaining}/{MAX_CONCURRENT_HW_MEDIA_SESSIONS}")
                        else:
                            # pipeline 没打开成功（非 Jetson、无 nvv4l2decoder、或相机不支持该 MJPG caps），
                            # 名额没真正用上，还回去，落到下面的软解路径。
                            HW_MEDIA_SEMAPHORE.release()
                    else:
                        LOGGER.warning(f"CameraReader: source={src!r} 硬件解码/编码并发数已达上限"
                                       f"（{MAX_CONCURRENT_HW_MEDIA_SESSIONS} 路，跟录像硬编共用），改用软解（FFMPEG/V4L2）")
                if candidate is None:
                    candidate = cv2.VideoCapture(s)
                    if is_rtsp:
                        LOGGER.warning(f"CameraReader: source={src!r} 硬件解码不可用，回退软解（FFMPEG）")
                    elif is_local_usb:
                        LOGGER.warning(f"CameraReader: source={src!r} 硬件MJPEG解码不可用，回退软解（FFMPEG/V4L2）")
                if candidate.isOpened():
                    if is_local_usb and not self._hw_slot_held:
                        # 仅软解路径需要在这里设 FOURCC/FPS/缓冲；硬解 pipeline 已在 caps 里
                        # 固定了格式/帧率/分辨率，对 GStreamer 后端 cap 做 V4L2 层 set 既无效也可能
                        # 干扰协商，跳过。
                        _configure_local_capture(candidate)
                        actual_fps = candidate.get(cv2.CAP_PROP_FPS)
                        actual_fourcc = int(candidate.get(cv2.CAP_PROP_FOURCC) or 0)
                        actual_fourcc_str = ''.join(chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4))
                        LOGGER.info(
                            f"CameraReader: source={src!r} 本地相机配置: fourcc={actual_fourcc_str}, "
                            f"fps={actual_fps}, target_fps={_CAM_LOCAL_TARGET_FPS}, "
                            f"buffersize={_CAM_LOCAL_BUFFERSIZE}"
                        )
                    if not self._decode_path_logged:
                        decode_path = "hardware" if self._hw_slot_held else "software"
                        LOGGER.info(
                            f"CameraReader: source={src!r} decode_path={decode_path}, "
                            f"is_rtsp={is_rtsp}, gstreamer_available={OPENCV_CAPS.get('gstreamer_available')}"
                        )
                        self._decode_path_logged = True
                    return candidate
                self._release_cap(candidate)
                consecutive_failures += 1
                retry_interval, should_log = self._next_retry(consecutive_failures)
                if should_log:
                    LOGGER.warning(f"CameraReader: 打开摄像头失败 source={src!r}"
                                    f"（连续第 {consecutive_failures} 次），{retry_interval:.0f} 秒后重试")
            except Exception as e:
                consecutive_failures += 1
                retry_interval, should_log = self._next_retry(consecutive_failures)
                if should_log:
                    LOGGER.warning(f"CameraReader: 打开摄像头异常 source={src!r}: {e}"
                                    f"（连续第 {consecutive_failures} 次），{retry_interval:.0f} 秒后重试")
            time.sleep(retry_interval)
        return None

    @classmethod
    def _next_retry(cls, consecutive_failures: int):
        """返回 (本次重试前应该 sleep 的秒数, 这次失败要不要打日志)。"""
        if consecutive_failures <= cls._RETRY_QUICK_ATTEMPTS:
            return cls._RETRY_INTERVAL_INITIAL, True
        backoff_round = consecutive_failures - cls._RETRY_QUICK_ATTEMPTS
        return cls._RETRY_INTERVAL_BACKOFF, backoff_round % cls._RETRY_LOG_EVERY == 1

    def _release_cap(self, cap):
        """release 一个 cap，同时归还它可能占用的硬解并发名额（如果不是硬解打开的，
        _hw_slot_held 本来就是 False，这里只是个 no-op）。_run 里所有 cap.release()
        都要走这里，不能直接调 cap.release()，否则硬解名额只借不还，用几轮断线重连
        就会把 HW_MEDIA_SEMAPHORE 耗尽，导致后面这个摄像头/录像明明有名额可用却
        一直走软解/软编。"""
        if cap is None:
            return
        try:
            cap.release()
        except Exception:
            LOGGER.exception(f"CameraReader: 释放摄像头失败 source={self.source!r}")
            raise
        if self._hw_slot_held:
            HW_MEDIA_SEMAPHORE.release()
            self._hw_slot_held = False

    def _run(self):
        completed = False
        try:
            self._read_frames()
            completed = True
        except Exception:
            LOGGER.exception(f"CameraReader: 读取线程异常退出 source={self.source!r}")
            raise
        finally:
            # 原生资源始终由创建/读取它的线程释放，且释放完成前不交接所有权。
            try:
                with self._lock:
                    cap = self._cap
                    self._cap = None
                self._release_cap(cap)
            except Exception:
                completed = False
                raise
            finally:
                source_key = _camera_source_key(self.source)
                with camera_readers_lock:
                    with self._lock:
                        self._thread = None
                        if not completed:
                            self._active = False
                        if self._active and self._subscribers:
                            # 新订阅到达时旧线程可能已经进入 release，不能只置 active；
                            # 必须在清理结束后启动下一位所有者。
                            self._ensure_started()
                        elif not self._subscribers and camera_readers.get(source_key) is self:
                            camera_readers.pop(source_key, None)

    def _read_frames(self):
        src = self.source
        is_file = isinstance(src, str) and Path(src).suffix[1:].lower() in VID_FORMATS

        # 摄像头类型现在已经扩展到 rtsp/rtmp/flv/hls/gb28181/local/usb/video——但不管
        # 是哪种，到这里 source 都应该已经是 cv2.VideoCapture 能直接打开的东西了（纯数字
        # 字符串是 local/usb 的设备索引；其它一律是可以直接播放的 URL，gb28181 摄像头
        # 也是 Go 端保存摄像头时就已经把设备/通道编码解析成实际地址存进了 Camera.Address，
        # 到 Python 这一层永远看不到原始的 GB28181 编码）。_resolve_camera_source 复用
        # _utils.py 里那份实现（原本这里跟 _utils.py 各自维护一份几乎一样的 eval() 转换
        # 逻辑，容易改一处忘另一处），同时把之前 eval() 换成更安全的 int()。
        #
        # 摄像头打开失败（比如 rtsp 摄像头暂时断线、GB28181 网关还没就绪）不再直接让
        # 这个读取线程默默退出——那样的话这个摄像头就再也不会有画面了，且没有任何
        # 报错信号能让人发现，只能等下次有人重新订阅才会再试一次。改成每 5 秒重试一次，
        # 直到打开成功或者所有订阅者都取消订阅（self._active 变 False）。
        cap = self._open_capture(src)
        with self._lock:
            self._cap = cap

        if cap is None:
            # 还没打开成功就已经没有订阅者了（self._active 已经是 False），直接退出，
            # 不需要 release 一个从来没成功打开过的 cap
            return

        # 真实摄像头/RTSP 流的 cap.read() 天然受硬件采集/网络到达速度限制，读多快
        # 就是多快，不需要额外节流；本地视频文件解码起来 CPU 能读多快就多快，不加
        # 节流的话下游（检测/录制/webrtc）会用远超文件原始帧率的速度消费，表现出来
        # 就是"播放明显变快"。所以只对文件按其自身 FPS 人为节流，贴近真实播放速度；
        # FPS 读不出来（0/NaN，编码信息缺失）就放弃节流，不强行假设一个默认值。
        frame_interval = 0.0
        if is_file:
            file_fps = cap.get(cv2.CAP_PROP_FPS)
            if file_fps and file_fps > 0:
                frame_interval = 1.0 / file_fps
        next_frame_time = time.time()
        # 直播/rtsp 源连续读取失败达到这个次数后，认为底层连接已经死掉（网络抖动、
        # 摄像头掉线等），主动 release 旧的 cap 并重新打开，而不是在同一个已经废掉
        # 的 handle 上无限 sleep+重试——旧代码正是卡在这里：即使摄像头之后恢复在线，
        # 同一个死掉的 VideoCapture 对象也永远不会自己恢复读到画面。
        CONSECUTIVE_FAILURE_RECONNECT_THRESHOLD = 3
        consecutive_failures = 0

        while self._active:
            try:
                ret, frame = cap.read()
            except Exception as e:
                LOGGER.warning(f"CameraReader: cap.read() 异常 source={src!r}: {e}，1 秒后重试")
                ret = False

            if not ret:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    next_frame_time = time.time()
                    continue

                consecutive_failures += 1
                if consecutive_failures < CONSECUTIVE_FAILURE_RECONNECT_THRESHOLD:
                    time.sleep(1)
                    continue

                LOGGER.warning(f"CameraReader: source={src!r} 连续 {consecutive_failures} 次读取失败，"
                               f"重新打开摄像头连接")
                with self._lock:
                    self._cap = None
                self._release_cap(cap)
                cap = self._open_capture(src)
                with self._lock:
                    self._cap = cap
                if cap is None:
                    # 重连期间订阅者已经清零，self._active 变 False，直接退出
                    return
                consecutive_failures = 0
                next_frame_time = time.time()
                continue

            consecutive_failures = 0

            with self._lock:
                self._last_frame_time = time.time()

            if frame_interval > 0:
                next_frame_time += frame_interval
                sleep_time = next_frame_time - time.time()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    # 已经落后于应有的播放进度（比如某一帧处理卡顿），不再攒帧硬追赶
                    # 到理论进度——那样反而会在卡顿后突然密集吐好几帧，看起来像瞬间
                    # 快进；直接从当前时刻重新计时，让节奏重新贴合，代价只是这次卡顿
                    # 本身造成的延迟不追回
                    next_frame_time = time.time()

            with self._lock:
                for q in list(self._subscribers.values()):
                    if q.full():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        # 消费侧会自行 copy/只读处理，这里不再为每个订阅者做一遍深拷贝，
                        # 避免多布控并发时 CPU 被重复内存复制吃满。
                        q.put_nowait(frame)
                    except queue.Full:
                        pass


def get_or_create_camera_reader(source):
    src_key = _camera_source_key(source)
    with camera_readers_lock:
        if src_key not in camera_readers:
            camera_readers[src_key] = CameraReader(source)
        return camera_readers[src_key]


def subscribe_camera_reader(source, subscriber_id):
    """查找与订阅共用注册表锁，避免中间被旧线程移除后创建重复 reader。"""
    src_key = _camera_source_key(source)
    with camera_readers_lock:
        reader = camera_readers.get(src_key)
        if reader is None:
            reader = CameraReader(source)
            camera_readers[src_key] = reader
        return reader, reader.subscribe(subscriber_id)


def _fetch_cameras_for_heartbeat():
    api_url = f"{_CAM_HEARTBEAT_SOURCE_URL}/v1/aiStudio/cameras"
    resp = requests.get(api_url, headers=service_token_header(), timeout=_CAM_HEARTBEAT_HTTP_TIMEOUT_SEC)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        raise ValueError("Go camera list response does not contain a camera list")
    return payload['data']


def _sync_cameras_from_go(cameras):
    """Sync Go camera snapshot into local Python cache and cleanup removed entries.

    Add/update: refresh local camera metadata cache.
    Delete: cleanup camera live streams by cameraId and idle readers by source key.
    """
    normalized = {}
    for cam in cameras:
        if not isinstance(cam, dict):
            continue
        cam_id = str(cam.get('id', '')).strip()
        if not cam_id:
            continue
        normalized[cam_id] = {
            'id': cam_id,
            'address': cam.get('address'),
            'type': str(cam.get('type', '')).strip().lower(),
            'status': str(cam.get('status', '')).strip().lower(),
        }

    with _synced_cameras_lock:
        old_by_id = dict(_synced_cameras_by_id)
        _synced_cameras_by_id.clear()
        _synced_cameras_by_id.update(normalized)

    removed_ids = set(old_by_id.keys()) - set(normalized.keys())
    if not removed_ids:
        return

    # 删除摄像头后，回收 cameraId 同名实时流（camera webrtc start 的 stream_id 就是 cameraId）。
    for cam_id in removed_ids:
        with camera_live_streams_lock:
            stream = camera_live_streams.pop(cam_id, None)
        if stream is not None:
            try:
                stream.stop()
                LOGGER.info(f"Camera sync: stop removed camera live stream, camera_id={cam_id}")
            except Exception:
                pass

    removed_source_keys = {
        _camera_source_key(old_by_id[cam_id].get('address'))
        for cam_id in removed_ids
    }
    removed_source_keys.discard('')

    # 对被删除摄像头：仅回收空闲 reader（无订阅者），避免误伤仍被其它业务占用的 source。
    for source_key in removed_source_keys:
        try:
            with camera_readers_lock:
                reader = camera_readers.get(source_key)
                if reader is None:
                    continue
                with reader._lock:
                    if reader._subscribers:
                        continue
                    reader._active = False
            reader._remove_from_registry_if_idle()
            LOGGER.info(f"Camera sync: requested cleanup of removed idle reader, source_key={source_key}")
        except Exception:
            LOGGER.exception(f"Camera sync: cleanup idle reader failed, source_key={source_key}")
            continue


def _build_camera_status_item(cam):
    if not isinstance(cam, dict):
        return None
    cam_id = str(cam.get('id', '')).strip()
    source = cam.get('address')
    ctype = str(cam.get('type', '')).strip().lower()
    if not cam_id:
        return None

    if ctype == 'video':
        path = Path(str(source)) if source else None
        online = bool(path and path.is_file())
        reason = 'file_exists' if online else 'file_missing'
    else:
        source_key = _camera_source_key(source)
        with camera_readers_lock:
            reader = camera_readers.get(source_key)
        if ctype in {'local', 'usb'} and reader is None:
            online = _local_camera_device_present(source)
            reason = 'device_present' if online else 'device_missing'
        elif reader is None:
            if ctype == 'rtsp':
                online = bool(source_key) and _isolated_camera_probe(source)
                reason = 'rtsp_frame_available' if online else 'rtsp_frame_unavailable'
            else:
                online = bool(source_key) and _isolated_camera_probe(source)
                reason = 'probe_available' if online else 'no_reader'
        else:
            online = reader.is_healthy(stale_after=_CAM_HEARTBEAT_STALE_AFTER_SEC)
            if online:
                reason = 'reader_healthy'
            elif ctype in {'local', 'usb'}:
                # 不为已被 reader 占用的 V4L2 设备再开第二个 VideoCapture。设备节点仍在
                # 说明 USB 设备没有拔出；reader 自己正在重连时不应因此拖死整批心跳。
                online = _local_camera_device_present(source)
                reason = 'device_present' if online else 'reader_stale_device_missing'
            else:
                if ctype == 'rtsp':
                    online = bool(source_key) and _isolated_camera_probe(source)
                    reason = 'rtsp_frame_available' if online else 'rtsp_frame_unavailable'
                else:
                    online = bool(source_key) and _isolated_camera_probe(source)
                    reason = 'probe_available' if online else 'reader_stale'

    return {
        'cameraId': cam_id,
        'source': source,
        'type': ctype,
        'online': bool(online),
        'ts': int(time.time() * 1000),
        'reason': reason,
    }


def _schedule_camera_status_probes(cameras):
    groups = {"quick": [], "native": []}
    for camera in cameras:
        if not isinstance(camera, dict) or not str(camera.get('id', '')).strip():
            continue
        kind = str(camera.get('type', '')).strip().lower()
        groups["quick" if kind in {'rtsp', 'local', 'usb', 'video'} else "native"].append(camera)

    with _camera_probe_lock:
        for kind, entries in groups.items():
            if not entries:
                continue
            start = _camera_probe_cursor[kind] % len(entries)
            for offset in range(len(entries)):
                index = (start + offset) % len(entries)
                camera = entries[index]
                camera_id = str(camera['id']).strip()
                if camera_id in _camera_probe_pending:
                    continue
                try:
                    _camera_probe_queues[kind].put_nowait(camera)
                except queue.Full:
                    _camera_probe_cursor[kind] = index
                    LOGGER.warning(f"Camera heartbeat {kind} probe queue full; remaining cameras will be retried")
                    break
                _camera_probe_pending[camera_id] = time.monotonic()
            else:
                _camera_probe_cursor[kind] = (start + 1) % len(entries)


def _camera_status_probe_worker(kind):
    probe_queue = _camera_probe_queues[kind]
    while True:
        camera = probe_queue.get()
        camera_id = str(camera['id']).strip()
        try:
            item = _build_camera_status_item(camera)
            with _synced_cameras_lock:
                current = _synced_cameras_by_id.get(camera_id)
                unchanged = current is not None and (
                    current.get('address') == camera.get('address')
                    and current.get('type') == str(camera.get('type', '')).strip().lower()
                )
            if item is not None and unchanged:
                _notify.push_camera_status_heartbeat_msg([item])
        except Exception:
            LOGGER.exception(f"Camera heartbeat probe failed: camera_id={camera_id}")
        finally:
            with _camera_probe_lock:
                _camera_probe_pending.pop(camera_id, None)
            probe_queue.task_done()


def _warn_delayed_camera_probes():
    global _camera_probe_last_warning
    now = time.monotonic()
    if now - _camera_probe_last_warning < 30:
        return
    with _camera_probe_lock:
        delayed = [camera_id for camera_id, since in _camera_probe_pending.items()
                   if now - since >= 20]
    if delayed:
        LOGGER.warning(f"Camera heartbeat probes delayed >=20s: count={len(delayed)}, "
                       f"camera_ids={delayed[:20]}")
        _camera_probe_last_warning = now


def _camera_status_heartbeat_loop():
    while True:
        cycle_started = time.monotonic()
        try:
            cameras = _fetch_cameras_for_heartbeat()
            _sync_cameras_from_go(cameras)
            _schedule_camera_status_probes(cameras)
            _warn_delayed_camera_probes()
        except Exception as e:
            LOGGER.warning(f"Camera status heartbeat failed: {e}")
        # 周期从本轮开始计算，避免把探测耗时再叠加到 heartbeat_interval_sec 上。
        elapsed = time.monotonic() - cycle_started
        time.sleep(max(0.1, _CAM_HEARTBEAT_INTERVAL_SEC - elapsed))


if _CAM_HEARTBEAT_ENABLED:
    # 原生解码探测在子进程中限时运行，不与本进程的取流线程共享 OpenCV 状态。
    for _kind, _count in (("quick", 8), ("native", 4)):
        for _ in range(_count):
            threading.Thread(target=_camera_status_probe_worker, args=(_kind,), daemon=True).start()
    _camera_status_heartbeat_thread = threading.Thread(target=_camera_status_heartbeat_loop, daemon=True)
    _camera_status_heartbeat_thread.start()
    LOGGER.info(
        f"Camera status heartbeat started: interval={_CAM_HEARTBEAT_INTERVAL_SEC:.1f}s, "
        f"source_url={_CAM_HEARTBEAT_SOURCE_URL}"
    )
