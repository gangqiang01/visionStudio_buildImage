import asyncio
import json
import os
import resource
import threading
import queue
import time
import numpy as np
import av
from logger import logger
from apiServer.utils import response
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.codecs import get_capabilities

import config as _cfg

from apiServer.transport import webrtc_gst as _gst

ROOT = os.path.dirname(__file__)
pcs = set()

# GStreamer webrtcbin 后端（Jetson 硬编优先，软编 x264enc 兜底）开关：
# auto=探测到 gi/webrtcbin/编码器即启用；true 强制启用；false 强制走 aiortc。
# 探测失败时 webrtc_gst 优雅置 GST_BACKEND_READY=False、不启动 GLib MainLoop、
# 不抛异常，dev 机无 gi 也能安全 import 本模块。
def _gst_mode() -> str:
    mode = str(_cfg.get('webrtc', 'use_gstreamer', 'auto')).strip().lower()
    return mode if mode in ('auto', 'true', 'false') else 'auto'


def _gst_backend_enabled() -> bool:
    mode = _gst_mode()
    if mode == 'false':
        return False
    if mode == 'true':
        return _gst.GST_BACKEND_READY
    return _gst.GST_BACKEND_READY


tracks_lock = threading.Lock()
tracks_map = {}     # detect_id -> set[CameraVideoTrack]
offer_locks_lock = threading.Lock()
offer_locks = {}    # detect_id -> asyncio.Lock

# 全局串行化 GStreamer peer 创建：Jetson 的 NVENC session + nvvidconv dmabuf
# 申请在并发 create_peer 时会互相踩踏（NVMAP_IOC_GET_FD failed: Bad address
# → NvBufSurfTransform Failed → 段错误）。不同 detect_id 的 offer 也必须排队，
# 一次只建一个 peer，建好（ICE 通了或超时）再接下一个。
_gst_offer_global_lock = asyncio.Lock() if _cfg.get('webrtc', 'offer_serialized', True) else None


def _get_offer_lock(detect_id: str) -> asyncio.Lock:
    with offer_locks_lock:
        lock = offer_locks.get(detect_id)
        if lock is None:
            lock = asyncio.Lock()
            offer_locks[detect_id] = lock
        return lock


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


MAX_TOTAL_PEERS = max(1, _as_int(_cfg.get('webrtc', 'max_total_peers', 64), 64))
MAX_PEERS_PER_ID = max(1, _as_int(_cfg.get('webrtc', 'max_peers_per_id', 4), 4))
DISCONNECTED_TIMEOUT_SEC = max(1.0, _as_float(_cfg.get('webrtc', 'disconnected_timeout_sec', 15), 15.0))


def _pc_dead(pc) -> bool:
    """aiortc 的 RTCPeerConnection 是否已失效（failed/closed）。"""
    try:
        state = str(pc.connectionState).lower()
    except Exception:
        return False
    return state in ('failed', 'closed')


def _gst_peer_live_count() -> int:
    """gst 后端存活 peer 数：丢弃 _closed 的僵尸。GST_BACKEND_READY 才调用。"""
    if not _gst.GST_BACKEND_READY:
        return 0
    try:
        with _gst._peers_lock:
            return sum(1 for p in _gst._peers if not p._closed)
    except Exception:
        try:
            return _gst.peer_count()
        except Exception:
            return 0


def _reap_dead_tracks():
    """周期清理入口（也在每次 offer 计数前调用一次）：把 pc 已 failed/closed
    或 track.dead() 的僵尸条目从 tracks_map 摘除并 stop()，避免登记表脏数据
    导致 429 误拒。对 gst 后端的 track（GstVideoTrack 无 _pc）靠 track.dead()
    判死；gst peer 的 _on_close 回调负责 _peers 侧清理，这里只兜底 tracks_map。
    """
    dead_tracks = []
    with tracks_lock:
        for did, tracks in list(tracks_map.items()):
            for t in list(tracks):
                if t.dead():
                    tracks.discard(t)
                    dead_tracks.append((did, t))
            if not tracks:
                tracks_map.pop(did, None)
    for did, t in dead_tracks:
        try:
            t.stop()
        except Exception:
            pass
        logger.info(f"回收僵尸轨道: detect_id={did}")


def _raise_fd_limit():
    """把进程 fd 上限拉高，避免多路 WebRTC + NVENC dmabuf fd 把 1024 默认
    上限打穿。每个 GstPeer 约占 30~60 个 fd（NVENC session + dmabuf +
    GStreamer element + ICE socket），9 路并发就 ~500 个，加上检测/摄像头
    侧的 V4L2/RTSP/解码 fd，默认 1024 分分钟 Too many open files →
    GLib-ERROR "Creating pipes for GWakeup" 直接 trap。"""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        # 目标 1<<20（1M），受 hard 限制封顶。
        target = min(1 << 20, max(hard, soft))
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        logger.info(f"fd 上限: soft={soft} -> {target}, hard={hard}")
    except Exception as e:
        logger.warning(f"提升 fd 上限失败（沿用默认）: {e}")


_raise_fd_limit()

def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def put_msg_to_tracks(detect_id, frame):
    """Called from detection thread: push a BGR frame to all WebRTC tracks for this id."""
    with tracks_lock:
        tracks = list(tracks_map.get(detect_id, set()))
    for track in tracks:
        try:
            track.push_frame(frame)
        except Exception as e:
            logger.error(f"向轨道 {detect_id} 推送帧失败: {e}")


def has_tracks(detect_id) -> bool:
    """Whether this detect_id currently has any active WebRTC track subscribers."""
    with tracks_lock:
        return bool(tracks_map.get(detect_id))


def delete_tracks(detect_id):
    """Remove and stop all tracks for the given detect_id."""
    if _gst.GST_BACKEND_READY:
        try:
            _gst.close_for_id(detect_id)
        except Exception:
            pass
    with tracks_lock:
        tracks = tracks_map.pop(detect_id, set())
    for track in tracks:
        try:
            track.stop()
        except Exception:
            pass


class CameraVideoTrack(VideoStreamTrack):
    """Video track backed by a thread-safe queue; frames are pushed from the detection thread."""

    kind = "video"

    def __init__(self, detect_id, width=640, height=360):
        super().__init__()
        self.detect_id = detect_id
        self.width = width
        self.height = height
        # 直播场景保最新帧优先：小队列可减少编码积压带来的拖影/马赛克放大。
        self._queue = queue.Queue(maxsize=2)   # threading.Queue — safe to push from sync thread
        self._loop = None
        self._last_frame = None
        self._last_push_ts = time.time()
        # 持有对应的 RTCPeerConnection，供 reaper/计数按真实 connectionState 判断
        # 本轨道是否仍存活，而不依赖 tracks_map 登记是否被回调及时摘除。
        self._pc = None

    def push_frame(self, frame: np.ndarray):
        """Sync-safe push called from detection thread.  Drops the oldest frame when full."""
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            return

        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8, copy=False)

        # H.264 常见实现对 4:2:0 色度采样更偏好偶数宽高；奇数尺寸在某些端侧会出现
        # 运动时块状失真，裁到偶数可提升兼容性。
        h, w = frame.shape[:2]
        even_h = h - (h % 2)
        even_w = w - (w % 2)
        if even_h <= 0 or even_w <= 0:
            return
        if even_h != h or even_w != w:
            frame = frame[:even_h, :even_w, :]

        self.width = frame.shape[1]
        self.height = frame.shape[0]
        self._last_push_ts = time.time()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            # 防止上游复用同一块底层缓冲区导致异步编码阶段读到被覆盖的内容（运动时
            # 更容易表现为花屏/撕裂），这里入队一份独立连续内存快照。
            self._queue.put_nowait(np.ascontiguousarray(frame).copy())
        except queue.Full:
            pass

    def frame_idle_seconds(self) -> float:
        return max(0.0, time.time() - self._last_push_ts)

    def dead(self) -> bool:
        """按真实连接状态判断本轨道是否已失效。aiortc 路径靠 pc.connectionState：
        failed/closed 即死；disconnected 暂不判死（宽限任务会兜底回收）。
        没绑定 pc 时退化为只看 _last_push_ts——长时间无帧视为源已停，也判死。
        """
        pc = self._pc
        if pc is not None:
            try:
                state = str(pc.connectionState).lower()
            except Exception:
                state = ''
            if state in ('failed', 'closed'):
                return True
            return False
        # 无 pc（理论上不应出现）：源长期无帧也视作死，避免永久占位。
        return self.frame_idle_seconds() > DISCONNECTED_TIMEOUT_SEC * 6

    async def recv(self):
        """Called by the WebRTC engine on the asyncio event loop.

        Polls the thread-safe queue without blocking the event loop.
        Returns a blank frame if no frame arrives within 3 seconds.
        """
        pts, time_base = await self.next_timestamp()

        try:
            raw = self._queue.get_nowait()
            # 如果生产端短时抖动积压了多帧，只保留最新一帧，避免发送过时画面。
            while not self._queue.empty():
                raw = self._queue.get_nowait()
        except queue.Empty:
            raw = self._last_frame
            if raw is None:
                raw = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        self._last_frame = raw

        try:
            # 直接用 bgr24 构造帧，避免每帧做一次 BGR->RGB 颜色转换。
            av_frame = av.VideoFrame.from_ndarray(raw, format="bgr24")
            av_frame.pts = pts
            av_frame.time_base = time_base
            return av_frame
        except Exception:
            # 极端情况下帧内容异常时，回退为空白帧，避免整个轨道异常中断。
            blank = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            av_frame = av.VideoFrame.from_ndarray(blank, format="bgr24")
            av_frame.pts = pts
            av_frame.time_base = time_base
            return av_frame

    def stop(self):
        logger.info(f"停止轨道: detect_id={self.detect_id}")
        with tracks_lock:
            if self.detect_id in tracks_map:
                tracks_map[self.detect_id].discard(self)
        super().stop()


async def offer(request):
    try:
        params = await request.json()
        sdp_offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        detect_id = params.get("id")

        if not detect_id:
            return web.Response(
                status=400,
                text=json.dumps(response.result(400, "missing id")),
                content_type="application/json",
            )

        # 计数用真实连接状态过滤，而非裸 tracks_map 登记数。僵尸 track（pc 已
        # failed/closed 但 stop() 回调未及时摘除）会被过滤掉，避免"实际没人看
        # 却报已达到上限 8"的误拒。_reap_dead_tracks 会先做一遍清理。
        _reap_dead_tracks()
        live_pcs = [p for p in pcs if not _pc_dead(p)]
        total_peers = len(live_pcs) + (_gst_peer_live_count() if _gst.GST_BACKEND_READY else 0)
        with tracks_lock:
            live_tracks_for_id = [
                t for t in tracks_map.get(detect_id, set())
                if not t.dead()
            ]
        peers_for_id = len(live_tracks_for_id)
        if total_peers >= MAX_TOTAL_PEERS:
            logger.warning(f"WebRTC连接被拒绝: total_peers={total_peers} 已达到上限 {MAX_TOTAL_PEERS}")
            return web.Response(
                status=429,
                text=json.dumps(response.result(429, "too many total peers")),
                content_type="application/json",
            )
        if peers_for_id >= MAX_PEERS_PER_ID:
            logger.warning(f"WebRTC连接被拒绝: detect_id={detect_id} peers={peers_for_id} 已达到上限 {MAX_PEERS_PER_ID}")
            return web.Response(
                status=429,
                text=json.dumps(response.result(429, "too many peers for id")),
                content_type="application/json",
            )

        if _gst_backend_enabled():
            # 全局串行化：不同 detect_id 的 offer 也排队，一次只建一个 GstPeer。
            # Jetson 上并发 create_peer 会踩 NVENC/dmabuf，直接段错误。
            if _gst_offer_global_lock is not None:
                async with _gst_offer_global_lock:
                    lock = _get_offer_lock(detect_id)
                    async with lock:
                        return await _handle_offer_gstreamer(request, params, sdp_offer, detect_id, total_peers)
            else:
                lock = _get_offer_lock(detect_id)
                async with lock:
                    return await _handle_offer_gstreamer(request, params, sdp_offer, detect_id, total_peers)

        pc = RTCPeerConnection()
        pcs.add(pc)
        logger.info(f"WebRTC连接创建, detect_id={detect_id}")

        track = CameraVideoTrack(detect_id)
        track._pc = pc
        # addTransceiver(track, ...) 同时绑定轨道并设置方向，避免产生第二条空 transceiver
        transceiver = pc.addTransceiver(track, direction="sendonly")
        codec_hint = params.get("codec")
        logger.info(
            f"WebRTC编码路径: detect_id={detect_id}, encoder=aiortc(software), "
            f"codec_hint={codec_hint!r}, config_preferred={_cfg.get('webrtc', 'preferred_codec', 'h264')!r}"
        )
        transceiver.setCodecPreferences(_preferred_video_codecs(codec_hint))
        with tracks_lock:
            tracks_map.setdefault(detect_id, set()).add(track)

        disconnect_close_task = None

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            nonlocal disconnect_close_task
            logger.info(f"连接状态: {pc.connectionState}, detect_id={detect_id}")
            if pc.connectionState == "disconnected":
                if disconnect_close_task is None or disconnect_close_task.done():
                    async def close_if_still_disconnected():
                        # RTSP 源偶发抖动时，ICE 可能短时进入 disconnected 后又恢复。
                        # 只有在长时间 disconnected 且上游也长期无新帧时才强制回收，
                        # 避免“源短抖动 -> WebRTC 被提前关掉”。
                        wait_sec = DISCONNECTED_TIMEOUT_SEC
                        max_wait_sec = max(DISCONNECTED_TIMEOUT_SEC * 6, 90.0)
                        waited = 0.0
                        while waited < max_wait_sec:
                            await asyncio.sleep(wait_sec)
                            waited += wait_sec
                            if pc.connectionState != "disconnected":
                                return

                            idle = track.frame_idle_seconds()
                            if idle <= DISCONNECTED_TIMEOUT_SEC * 2:
                                logger.warning(
                                    f"WebRTC仍处于disconnected但检测到上游仍在推帧，继续等待恢复: "
                                    f"detect_id={detect_id}, waited={waited:.0f}s, frame_idle={idle:.1f}s"
                                )
                                continue
                            break

                        if pc.connectionState == "disconnected":
                            logger.warning(
                                f"WebRTC连接超时回收: detect_id={detect_id}, "
                                f"state=disconnected 持续约 {waited:.0f}s"
                            )
                            track.stop()
                            await pc.close()
                            pcs.discard(pc)

                    disconnect_close_task = asyncio.create_task(close_if_still_disconnected())
            elif disconnect_close_task is not None and not disconnect_close_task.done():
                disconnect_close_task.cancel()

            if pc.connectionState in ("failed", "closed"):
                if disconnect_close_task is not None and not disconnect_close_task.done():
                    disconnect_close_task.cancel()
                track.stop()
                await pc.close()
                pcs.discard(pc)

        await pc.setRemoteDescription(sdp_offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            }),
            headers={
                "Access-Control-Allow-Origin": request.headers.get("Origin", "*"),
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
            },
        )
    except Exception as e:
        logger.error(f"处理offer请求出错: {e}")
        return web.Response(status=500, text=f"服务器内部错误: {e}")


async def _handle_offer_gstreamer(request, params, sdp_offer, detect_id, total_peers):
    """GStreamer webrtcbin 硬编路径：nvv4l2h264enc 编码，CPU 占用远低于软编。"""
    last_error = None

    for attempt in (1, 2):
        peer = None
        try:
            peer = await asyncio.get_event_loop().run_in_executor(None, _gst.create_peer, detect_id)
            track = peer.track
            peer._on_close = _on_gst_peer_closed

            with tracks_lock:
                tracks_map.setdefault(detect_id, set()).add(track)
            _gst.register_peer(peer)

            answer_sdp = await asyncio.get_event_loop().run_in_executor(
                None, peer.handle_offer, params["sdp"]
            )

            encoder = _gst.GST_HW_ENCODER or 'x264enc(gst软件兜底)'
            logger.info(
                f"WebRTC编码路径: detect_id={detect_id}, encoder=gstreamer({encoder}), "
                f"codec_hint={params.get('codec')!r}, total_peers={total_peers + 1}, attempt={attempt}"
            )

            return web.Response(
                content_type="application/json",
                text=json.dumps({"sdp": answer_sdp, "type": "answer"}),
                headers={
                    "Access-Control-Allow-Origin": request.headers.get("Origin", "*"),
                    "Access-Control-Allow-Methods": "POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, Authorization",
                },
            )
        except Exception as e:
            last_error = e
            logger.error(
                f"GStreamer WebRTC处理offer失败 detect_id={detect_id}, attempt={attempt}: {e}"
            )
            if peer is not None:
                _on_gst_peer_closed(peer)

            message = str(e).lower()
            if attempt == 1 and 'webrtcbin is closed' in message:
                logger.warning(
                    f"检测到 webrtcbin 已关闭，自动重建 peer 后重试: detect_id={detect_id}"
                )
                try:
                    _gst.close_for_id(detect_id)
                except Exception:
                    pass
                continue
            break

    return web.Response(status=500, text=f"GStreamer WebRTC错误: {last_error}")


def _on_gst_peer_closed(peer):
    """peer 关闭时清理 tracks_map 登记（由 GstPeer.close 回调触发）。"""
    track = peer.track
    if track is not None:
        with tracks_lock:
            if peer.detect_id in tracks_map:
                tracks_map[peer.detect_id].discard(track)
    _gst.unregister_peer(peer)


def _preferred_video_codecs(codec_hint=None):
    preferred_codec = str(codec_hint or _cfg.get('webrtc', 'preferred_codec', 'h264')).strip().lower()
    enable_vp9 = _as_bool(_cfg.get('webrtc', 'enable_vp9', False))

    caps = get_capabilities("video")
    groups = {'h264': [], 'vp8': [], 'vp9': [], 'other': []}

    for codec in caps.codecs:
        name = codec.name.lower()
        if name == 'h264':
            # 优先 constrained-baseline（42e0xx），兼容性最好。
            profile = str(codec.parameters.get('profile-level-id', '')).lower()
            score = 0 if profile.startswith('42e0') else 1
            groups['h264'].append((score, codec))
        elif name == 'vp8':
            groups['vp8'].append(codec)
        elif name == 'vp9':
            groups['vp9'].append(codec)
        else:
            groups['other'].append(codec)

    h264 = [c for _, c in sorted(groups['h264'], key=lambda x: x[0])]
    vp8 = groups['vp8']
    vp9 = groups['vp9'] if enable_vp9 else []

    # Jetson 边缘场景默认优先 h264，其次 vp8。vp9 压缩率更高但编码更吃 CPU，默认关闭。
    if preferred_codec == 'vp9' and vp9:
        ordered = vp9 + h264 + vp8 + groups['other']
    elif preferred_codec == 'vp8' and vp8:
        ordered = vp8 + h264 + vp9 + groups['other']
    else:
        ordered = h264 + vp8 + vp9 + groups['other']

    return ordered if ordered else caps.codecs


async def on_shutdown(app):
    # 延迟到函数体内 import，避免在模块加载期引入循环导入（_advanced.py 顶层
    # import 了本模块）；同时这是 aiohttp 在 Ctrl+C/SIGTERM 时唯一保证会调用的
    # 钩子，借这里把所有还在跑的摄像头读取/检测/直播/录制/推流后台线程（daemon
    # 线程，里面全是 OpenCV/PyAV 等原生阻塞调用）都先喊停，让它们有机会在解释器
    # 真正开始收尾之前 release 掉原生资源——否则这些线程会在解释器收尾期间还卡在
    # 原生调用里，就是"FATAL: exception not rethrown"那次卡死不退出的根因之一。
    from apiServer.detection._state import shutdown_all
    shutdown_all()

    logger.info("关闭所有WebRTC连接...")
    with tracks_lock:
        all_tracks = [t for ts in tracks_map.values() for t in ts]
        tracks_map.clear()
    for t in all_tracks:
        try:
            t.stop()
        except Exception:
            pass
    coros = [pc.close() for pc in pcs]
    if coros:
        # pc.close() 在远端连接已经断开/无响应时可能一直卡住 ICE/DTLS 收尾，之前这里
        # 没有超时，一旦有这种情况 on_shutdown 就永远返回不了，导致 web.run_app 的整个
        # 退出流程被卡住——这正是 Ctrl+C 按了之后进程一直不退出的根因。加超时保证关闭
        # 流程总能在有限时间内结束；单个 pc.close() 报错也不应该影响其它连接正常关闭，
        # 所以用 return_exceptions=True。
        try:
            await asyncio.wait_for(
                asyncio.gather(*coros, return_exceptions=True), timeout=5.0
            )
        except asyncio.TimeoutError:
            logger.warning("关闭 WebRTC 连接超时，强制继续退出流程")
    pcs.clear()

    if _gst.GST_BACKEND_READY:
        try:
            _gst.close_all()
        except Exception as e:
            logger.warning(f"关闭 GStreamer WebRTC 管线出错: {e}")


async def options_handler(request):
    resp = web.Response()
    resp.headers["Access-Control-Allow-Origin"] = request.headers.get("Origin", "*")
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Max-Age"] = "3600"
    return resp


# 周期清理僵尸 track 的后台协程：回调漏触发 / asyncio 任务被吞掉时兜底，
# 保证 tracks_map 与真实连接状态一致，避免误拒。每 30s 跑一次。
async def _reaper_loop():
    while True:
        try:
            await asyncio.sleep(30)
            _reap_dead_tracks()
            # 兜底清 aiortc pcs 里 failed/closed 的条目（on_connectionstatechange
            # 理论上会 pcs.discard，但若回调卡住/任务被取消，这里再扫一遍）。
            for pc in [p for p in list(pcs) if _pc_dead(p)]:
                try:
                    await pc.close()
                except Exception:
                    pass
                pcs.discard(pc)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"reaper 循环异常: {e}")


async def _on_startup(app):
    app["_reaper_task"] = asyncio.create_task(_reaper_loop())


async def _on_cleanup_reaper(app):
    task = app.pop("_reaper_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except Exception:
            pass


def run_webrtc_server():
    """Start the aiohttp WebRTC signalling server (blocking call)."""
    app = web.Application()
    app.on_startup.append(_on_startup)
    app.on_shutdown.append(_on_cleanup_reaper)
    app.on_shutdown.append(on_shutdown)
    app.router.add_post("/v1/offer", offer)
    app.router.add_options("/v1/offer", options_handler)
    port = _cfg.get('server', 'webrtc_port', 8001)
    logger.info(f"WebRTC服务器启动，监听端口{port}...")
    web.run_app(app, port=port)
