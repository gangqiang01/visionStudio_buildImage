# webrtc_gst.py - GStreamer webrtcbin 后端（Jetson 硬编码优先）。
#
# 多路 WebRTC 并发时 aiortc/ffmpeg 软编会把 CPU 打满；探测到 GStreamer 环境
# （PyGObject + webrtcbin + Jetson nvv4l2h264enc）时改走本模块的硬件编码管线，
# 否则由 webrtc.py 回退到原有 aiortc 路径。
import json
import queue
import re
import threading
import time

import cv2
import numpy as np

from logger import logger
import config as _cfg

from apiServer.detection._utils import resize_frame as _resize_frame


def _resize_to(frame, w, h):
    """把 BGR 帧缩放到固定 (w, h)，供 appsrc 以恒定 caps 推送。整帧缩放走
    resize_frame：CUDA 可用时卸到 cv2.cuda.resize，否则回退 cv2.resize。"""
    fh, fw = frame.shape[:2]
    if fw == w and fh == h:
        return frame
    return _resize_frame(frame, (w, h), interpolation=cv2.INTER_AREA)


# appsrc 稳态推帧节流到 15fps（与 appsrc caps 的 framerate=15/1 对齐）。原来靠
# need-data 回调推帧，block=false 时该信号被高频触发，多路并发会把 GLib 线程池
# 打满并与 NVENC dmabuf 生命周期赛跑导致段错误；改为定时器主动推帧后，推帧天然
# 串行在 gst-mainloop 单线程上，不再并发。周期 ≈66ms。
_PUSH_FPS = 15

# 探测结果（模块加载时确定）。
GST_BACKEND_READY = False
GST_BACKEND_REASON = "not probed"
GST_HW_ENCODER = None          # 'nvv4l2h264enc' / 'x264enc' / None
GST_SOFTWARE_FALLBACK_OK = True

# 硬编候选按优先级排列；x264enc 是 GStreamer 软编兜底（仍比 aiortc 便宜）。
HW_ENCODER_CANDIDATES = ('nvv4l2h264enc',)


def _probe_backend() -> bool:
    """探测 gi/GStreamer/webrtcbin/硬件编码器是否可用。失败只降级不抛异常。"""
    global GST_BACKEND_READY, GST_BACKEND_REASON, GST_HW_ENCODER

    try:
        import gi
        gi.require_version('Gst', '1.0')
        gi.require_version('GstSdp', '1.0')
        gi.require_version('GstWebRTC', '1.0')
        from gi.repository import Gst, GstSdp, GstWebRTC  # noqa: F401
    except Exception as e:
        GST_BACKEND_REASON = f"gi/gstreamer 不可用: {e}"
        return False

    try:
        Gst.init(None)
    except Exception as e:
        GST_BACKEND_REASON = f"Gst.init 失败: {e}"
        return False

    if Gst.ElementFactory.find('webrtcbin') is None:
        GST_BACKEND_REASON = "缺少 webrtcbin 插件"
        return False

    for name in HW_ENCODER_CANDIDATES:
        if Gst.ElementFactory.find(name) is not None:
            GST_HW_ENCODER = name
            break

    if GST_HW_ENCODER is None and not GST_SOFTWARE_FALLBACK_OK:
        GST_BACKEND_REASON = "未找到硬件编码器且禁止软编兜底"
        return False

    GST_BACKEND_REASON = "ok"
    return True


GST_BACKEND_READY = _probe_backend()

if GST_BACKEND_READY:
    logger.info(
        f"GStreamer WebRTC 后端可用: hw_encoder={GST_HW_ENCODER!r} "
        f"(软件兜底={'开' if GST_SOFTWARE_FALLBACK_OK else '关'})"
    )
else:
    logger.info(f"GStreamer WebRTC 后端不可用，将使用 aiortc: {GST_BACKEND_REASON}")


if GST_BACKEND_READY:
    import gi
    gi.require_version('Gst', '1.0')
    gi.require_version('GstSdp', '1.0')
    gi.require_version('GstWebRTC', '1.0')
    from gi.repository import Gst, GstSdp, GstWebRTC

    GstWebRTC  # noqa: B018  保持引用，防止被误判未使用

    # webrtcbin 的 bus 消息 / Promise 回调依赖某个线程在跑 GMainContext。
    from gi.repository import GLib
    _glib_loop = GLib.MainLoop.new(None, False)
    threading.Thread(target=_glib_loop.run, name="gst-mainloop", daemon=True).start()


# ICE disconnected 后回收 peer 的宽限期（秒）。与 webrtc.py 的
# DISCONNECTED_TIMEOUT_SEC 读同一个配置键，保持两条路径一致。
def _disconnected_timeout_sec() -> float:
    try:
        return max(1.0, float(_cfg.get('webrtc', 'disconnected_timeout_sec', 15)))
    except (TypeError, ValueError):
        return 15.0


class GstVideoTrack:
    """与 aiortc 路径的 CameraVideoTrack 同接口（push_frame/stop/frame_idle_seconds）。

    帧由检测线程推入线程安全队列，GStreamer appsrc 的 need-data 回调从队列取最新帧。
    """

    kind = "video"

    def __init__(self, detect_id, width=640, height=360, appsrc=None):
        self.detect_id = detect_id
        self.width = width
        self.height = height
        # appsrc 声明的固定输出尺寸；源帧在 on_need_data 先缩放到这里再推送，
        # 使 appsrc caps 全程恒定，不触发下游硬件链 reconfigure。
        self.out_w = 640
        self.out_h = 360
        self._queue = queue.Queue(maxsize=2)
        self._last_push_ts = time.time()
        self._appsrc = appsrc
        # 回引所属 GstPeer，供 dead() 按 ICE 状态判断存活。由 GstPeer._build_pipeline
        # 在创建 track 后立即赋值。
        self._peer = None

    def push_frame(self, frame: np.ndarray):
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            return
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8, copy=False)
        # appsrc 声明的是 BGR（每像素 3 字节）。检测链有时会传入 BGRA；若把
        # 四通道 buffer 按 BGR 解释，每行都会错位，表现为白线和局部画面。
        if frame.shape[2] != 3:
            frame = frame[:, :, :3]
        h, w = frame.shape[:2]
        even_h, even_w = h - (h % 2), w - (w % 2)
        if even_h <= 0 or even_w <= 0:
            return
        if even_h != h or even_w != w:
            frame = frame[:even_h, :even_w, :]
        self.width, self.height = frame.shape[1], frame.shape[0]
        self._last_push_ts = time.time()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(np.ascontiguousarray(frame).copy())
        except queue.Full:
            pass

    def pull_latest(self):
        """appsrc need-data 回调取帧；无新帧时重复上一帧/黑帧维持码流。"""
        try:
            raw = self._queue.get_nowait()
            while not self._queue.empty():
                raw = self._queue.get_nowait()
            self._last_raw = raw
        except queue.Empty:
            raw = getattr(self, '_last_raw', None)
            if raw is None:
                raw = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return raw

    def frame_idle_seconds(self) -> float:
        return max(0.0, time.time() - self._last_push_ts)

    def dead(self) -> bool:
        """按所属 GstPeer 的真实状态判断本轨道是否已失效。GstVideoTrack 本身
        不持有 webrtcbin，通过 _peer 回查 ICE 连接状态与 _closed 标志。
        failed/closed 即死；disconnected 由 peer 的回收定时器处理，这里不判死，
        与 aiortc 路径 CameraVideoTrack.dead() 的口径一致。无 _peer 回引时退化
        为帧空闲判断。"""
        peer = getattr(self, '_peer', None)
        if peer is None:
            return self.frame_idle_seconds() > _disconnected_timeout_sec() * 6
        if peer._closed:
            return True
        try:
            state = str(peer.webrtcbin.get_property('ice-connection-state')).lower()
            if state in ('failed', 'closed'):
                return True
        except Exception:
            pass
        return False

    def stop(self):
        logger.info(f"停止GStreamer轨道: detect_id={self.detect_id}")
        # 释放队列里积压的 numpy buffer，并断掉对 appsrc 的引用——appsrc 是
        # pipeline 的子 element，track 持 appsrc 会间接挂住整条 pipeline，
        # 导致 close() 里 object_unref 之后 native 资源仍不归零（NVENC session、
        # dmabuf fd 全留着，最终 Too many open files + 段错误）。
        try:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        except Exception:
            pass
        self._appsrc = None


class GstPeer:
    """一个 webrtcbin 连接：管线 + appsrc 源 + answer SDP 生成。"""

    def __init__(self, detect_id):
        self.detect_id = detect_id
        self.track = None
        self.pipeline = None
        self.webrtcbin = None
        self.transceiver = None
        self.webrtc_sink_pad = None
        self._answer_sdp = None
        self._gather_done = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._closing = False
        self._on_close = None   # 由信令层注册，用于清理 tracks_map 等登记信息
        self._negotiating = False
        self._close_requested = False
        self._remote_set_ok = False
        self._answer_created_ok = False
        self._local_set_ok = False
        self._last_gather_state = None
        self._answer_retry_count = 0
        self._remote_ready_retry_count = 0
        self._negotiation_error = None
        self._h264_payload_type = None
        self._pay = None
        self._pay_caps_retry_count = 0
        # 15fps 定时推帧的 GLib source id；0 表示未挂载。close() 时据此移除。
        self._push_timer_id = 0
        # ICE disconnected 后回收 peer 的一次性定时器 id；0 表示未挂载。
        # 浏览器关页面时 ICE 先进 disconnected，旧实现不处理 → 僵尸 peer 堆积
        # 触发 429"已达到上限 8"。close() 时据此移除。
        self._reclaim_timer_id = 0
        # 第一次定时器触发前，appsrc 尚未 prime 过任何帧；need-data 会在 pipeline
        # 进入 PLAYING 的瞬间补推一帧，让编码器尽快协商出 caps。之后 need-data 不再
        # 被触发（appsrc 缓冲未空）。
        self._primed = False
        # ICE 是否已进入 connected/completed。协商阶段（answer 生成、local
        # description 设置、caps 协商）不推帧，避免与 nvvidconv/NVENC dmabuf
        # 生命周期竞争导致段错误。只有 _ice_connected=True 后才挂推帧定时器。
        self._ice_connected = False

    # ---------- 管线 ----------

    def _build_pipeline(self):
        encoder = GST_HW_ENCODER or 'x264enc'
        if encoder == 'nvv4l2h264enc':
            # nvv4l2h264enc 只接受 NVMM 内存；videoconvert(BGR->NV12, CPU) 之后
                        # 由 nvvidconv 用 VIC 硬件上传 NVMM，并统一缩放到 WebRTC 输出尺寸。
                        enc = (f"nvvidconv ! video/x-raw(memory:NVMM),format=NV12,"
                                     f"width=640,height=360 "
                   f"! {encoder} preset-level=1 insert-sps-pps=true "
                   f"iframeinterval=30 control-rate=1 bitrate=2000000")
        else:
            enc = f"{encoder} tune=zerolatency bitrate=2000 speed-preset=ultrafast"

        # appsrc caps 固定 640x360，全程不动态改写：尺寸归一在 on_need_data 的 CPU
        # resize（_resize_to）完成。这样 caps/reconfigure 事件不会向下游传播，
        # nvvidconv/nvv4l2h264enc 全程不重协商、NVENC 不重建，create-answer 时
        # sender caps 稳定，answer 为 a=sendonly 而非 a=inactive。
        desc = (
            "appsrc name=source is-live=true block=false format=time "
            "do-timestamp=true caps=video/x-raw,format=BGR,width=640,height=360,framerate=15/1 "
            "! videoconvert ! video/x-raw,format=NV12 "
            f"! {enc} "
            "! h264parse config-interval=-1 "
            "! rtph264pay name=pay mtu=1200"
        )
        self.pipeline = Gst.parse_launch(desc)
        self.webrtcbin = Gst.ElementFactory.make('webrtcbin', 'webrtcbin')
        if self.webrtcbin is None:
            raise RuntimeError("创建 webrtcbin 失败")
        self.pipeline.add(self.webrtcbin)
        appsrc = self.pipeline.get_by_name('source')
        self.track = GstVideoTrack(self.detect_id, appsrc=appsrc)
        self.track._peer = self

        def _push_one():
            """在 gst-mainloop 线程上以 ~15fps 定时推一帧。天然串行，替代原来
            need-data 高频回调造成的多线程并发推帧。close() 时通过 source_remove
            停止。返回 True 让 GLib 周期性继续调用。"""
            if self._closed or self._closing:
                self._push_timer_id = 0
                return False
            try:
                frame = self.track.pull_latest()
                frame = _resize_to(frame, self.track.out_w, self.track.out_h)
                data = frame.tobytes()
                buf = Gst.Buffer.new_wrapped(data)
                # do-timestamp=true 会自动打时间戳，这里不需要手动设 pts/dts。
                appsrc.emit('push-buffer', buf)
            except Exception as e:
                logger.error(f"appsrc 推帧失败 detect_id={self.detect_id}: {e}")
            return True

        def on_need_data(src, length):
            # 首帧补推仅在 ICE 连通后才执行：协商阶段推帧会和 set-local-description
            # / caps 协商竞争，触发 nvvidconv dmabuf 映射失败段错误。ICE 连通
            # 说明数据面已就绪，此时补一帧让编码器 caps 稳定，之后由 _push_one
            # 定时器接管。_primed 置位后即使 need-data 再触发也直接返回。
            if self._primed or not self._ice_connected:
                return
            self._primed = True
            try:
                frame = self.track.pull_latest()
                frame = _resize_to(frame, self.track.out_w, self.track.out_h)
                src.emit('push-buffer', Gst.Buffer.new_wrapped(frame.tobytes()))
            except Exception as e:
                logger.error(f"appsrc 首帧补推失败 detect_id={self.detect_id}: {e}")

        self._push_one = _push_one
        appsrc.connect('need-data', on_need_data)

        self.webrtcbin.connect('on-ice-candidate', self._on_ice_candidate)
        self.webrtcbin.connect('notify::ice-connection-state', self._on_ice_state)
        self.webrtcbin.connect('notify::ice-gathering-state', self._on_ice_gathering_state)
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect('message::error', self._on_bus_error)
        bus.connect('message::warning', self._on_bus_warning)

        logger.info(
            f"GStreamer pipeline 已创建，等待 offer 后绑定 WebRTC sender: "
            f"detect_id={self.detect_id}"
        )

    def _setup_webrtc_transceiver(self):
        if self.webrtcbin is None or self.pipeline is None:
            raise RuntimeError("webrtcbin/pipeline 尚未创建")

        if self.webrtc_sink_pad is not None:
            return

        pay = self.pipeline.get_by_name('pay')
        if pay is None:
            raise RuntimeError("找不到 rtph264pay/pay")
        self._pay = pay

        if self._h264_payload_type is None:
            raise RuntimeError("offer 中没有可用的 H264 payload type")

        # webrtcbin 不会替 rtph264pay 重写 RTP 包头中的 payload type。
        # 必须让 payloader 实际发送的 PT 与 answer SDP 中协商的 PT 完全一致；
        # 否则浏览器虽然能收到 RTP 字节，但无法送入 H264 解码器。
        pay.set_property('pt', self._h264_payload_type)
        logger.info(
            f"已设置 rtph264pay payload type: detect_id={self.detect_id}, "
            f"pt={self._h264_payload_type}"
        )

        pay_src = pay.get_static_pad('src')
        if pay_src is None:
            raise RuntimeError("找不到 rtph264pay src pad")

        sink_pad = None
        try:
            request_pad_simple = getattr(self.webrtcbin, 'request_pad_simple', None)
            if request_pad_simple is not None:
                # 本后端固定只有一条视频 m-line。显式申请 sink_0，使发送轨道与浏览器
                # offer 的第 0 条 media section 对齐；使用 sink_%u 在部分旧版
                # webrtcbin 上会创建一个未关联 m-line 的 transceiver，answer 变成 inactive。
                sink_pad = request_pad_simple('sink_0')
        except Exception as e:
            logger.warning(f"request_pad_simple(sink_0) 失败 detect_id={self.detect_id}: {e}")

        if sink_pad is None:
            try:
                sink_pad = self.webrtcbin.get_request_pad('sink_0')
            except Exception as e:
                raise RuntimeError(f"无法申请 webrtcbin sink_0: {e}")

        if sink_pad is None:
            raise RuntimeError("webrtcbin sink_0 申请失败")

        self.webrtc_sink_pad = sink_pad
        logger.info(
            f"WebRTC sink pad 创建成功: detect_id={self.detect_id}, pad={sink_pad.get_name()}"
        )

        try:
            transceiver = sink_pad.get_property('transceiver')
        except Exception as e:
            raise RuntimeError(f"获取 sink pad transceiver 失败: {e}")

        if transceiver is None:
            raise RuntimeError("sink pad 没有关联 transceiver")

        self.transceiver = transceiver
        try:
            # 此时 remote offer 已建立并关联第 0 条 recvonly m-line；将同一个
            # transceiver 设置为发送端，create-answer 才会生成 sendonly。
            transceiver.set_property(
                'direction',
                GstWebRTC.WebRTCRTPTransceiverDirection.SENDONLY
            )
        except Exception as e:
            raise RuntimeError(f"设置 transceiver SENDONLY 失败: {e}")

        # 没有首帧时，webrtcbin 可能拿不到自动探测的编码能力，导致 create-answer 为空。
        # 显式声明 H264 RTP 能力，确保 offer/answer 在低帧或首帧延迟场景也可协商。
        try:
            codec_caps = Gst.Caps.from_string(
                "application/x-rtp,media=video,encoding-name=H264,clock-rate=90000,"
                f"payload=(int){self._h264_payload_type},packetization-mode=(string)1"
            )
            transceiver.set_property('codec-preferences', codec_caps)
            logger.info(
                f"已设置 transceiver codec-preferences=H264/PT{self._h264_payload_type} "
                f"detect_id={self.detect_id}"
            )
        except Exception as e:
            logger.warning(f"设置 transceiver codec-preferences 失败 detect_id={self.detect_id}: {e}")

        # 幂等保护：同一 peer 在重入或重复协商时，pay_src 可能已经完成过链接。
        if pay_src.is_linked():
            peer_pad = pay_src.get_peer()
            if peer_pad is not None:
                self.webrtc_sink_pad = peer_pad
                logger.info(
                    f"RTP -> WebRTC 已存在链接，复用: detect_id={self.detect_id}, "
                    f"{pay_src.get_name()} -> {peer_pad.get_name()}"
                )
            else:
                logger.info(
                    f"RTP src 已链接(对端未知): detect_id={self.detect_id}, pad={pay_src.get_name()}"
                )
        else:
            link_result = pay_src.link(sink_pad)
            if link_result != Gst.PadLinkReturn.OK:
                raise RuntimeError(f"rtph264pay -> webrtcbin link 失败: {link_result}")

            logger.info(
                f"RTP -> WebRTC link 成功: detect_id={self.detect_id}, {pay_src.get_name()} -> {sink_pad.get_name()}"
            )
        self._log_webrtc_transceiver()

    def _log_webrtc_transceiver(self):
        try:
            if self.transceiver is not None:
                direction = self.transceiver.get_property('direction')
                current_direction = None
                mid = None
                mlineindex = None
                try:
                    current_direction = self.transceiver.get_property('current-direction')
                except Exception:
                    pass
                try:
                    mid = self.transceiver.get_property('mid')
                except Exception:
                    pass
                try:
                    mlineindex = self.transceiver.get_property('mlineindex')
                except Exception:
                    pass
                logger.info(
                    f"WebRTC Transceiver: detect_id={self.detect_id}, "
                    f"direction={direction}, current-direction={current_direction}, "
                    f"mid={mid}, mlineindex={mlineindex}"
                )

            if self.webrtc_sink_pad is not None:
                logger.info(
                    f"WebRTC sink pad: detect_id={self.detect_id}, "
                    f"pad={self.webrtc_sink_pad.get_name()}, linked={self.webrtc_sink_pad.is_linked()}"
                )
        except Exception as e:
            logger.warning(f"打印 WebRTC transceiver 状态失败 detect_id={self.detect_id}: {e}")

    def _on_bus_error(self, bus, msg):
        err, dbg = msg.parse_error()
        logger.error(f"GStreamer管线错误 detect_id={self.detect_id}: {err} ({dbg})")
        self.close()

    def _on_bus_warning(self, bus, msg):
        try:
            warning, dbg = msg.parse_warning()
            logger.warning(f"GStreamer警告 detect_id={self.detect_id}: {warning} ({dbg})")
        except Exception as e:
            logger.warning(f"解析 GStreamer warning 失败 detect_id={self.detect_id}: {e}")

    def _on_ice_candidate(self, webrtcbin, mline_index, candidate):
        # 非 trickle：不发送单个 candidate，等 gathering 完成后一次性带在 SDP 里。
        pass

    def _start_push_timer(self):
        """ICE 连通后挂上 15fps 推帧定时器。协商阶段不推帧，避免与
        nvvidconv/NVENC dmabuf 生命周期竞争。多次调用只挂一次。"""
        if self._closed or self._closing:
            return
        if self._push_timer_id != 0:
            return
        self._push_timer_id = GLib.timeout_add(
            int(1000 / _PUSH_FPS), self._push_one
        )

    def _ensure_pipeline_playing(self):
        if self.pipeline is None:
            raise RuntimeError("pipeline 尚未创建")

        change_ret = self.pipeline.set_state(Gst.State.PLAYING)
        if change_ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer pipeline 无法进入 PLAYING")

        logger.info(f"GStreamer pipeline PLAYING: detect_id={self.detect_id}")
        # 推帧定时器由 _on_ice_state 在 ICE 进入 connected/completed 后通过
        # _start_push_timer() 挂载。协商阶段不推帧，避免编码链 dmabuf 与
        # local-description 设置竞争。若此处 ICE 已连通（理论上不应在协商前
        # 调用），兜底挂上。
        if self._push_timer_id == 0 and self._ice_connected:
            self._start_push_timer()

    def _ensure_pipeline_ready(self):
        if self.pipeline is None:
            raise RuntimeError("pipeline 尚未创建")

        change_ret = self.pipeline.set_state(Gst.State.READY)
        if change_ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer pipeline 无法进入 READY")

        logger.info(f"GStreamer pipeline READY: detect_id={self.detect_id}")

    def _on_ice_state(self, webrtcbin, pspec):
        try:
            state = str(webrtcbin.get_property('ice-connection-state'))
            logger.info(f"GStreamer ICE状态: detect_id={self.detect_id}, state={state}")
            state_lower = state.lower()
            if 'failed' in state_lower:
                self.close()
                return
            if 'closed' in state_lower:
                if self._negotiating:
                    logger.warning(
                        f"ICE state=closed 出现在协商期，忽略瞬态关闭: detect_id={self.detect_id}"
                    )
                    return
                if self._remote_set_ok or self._local_set_ok:
                    self.close()
                return
            # disconnected：浏览器关页面/断网时 ICE 先进 disconnected。旧实现对此
            # 不做任何处理，webrtcbin 不会自己把 peer 关掉，pipeline 一直 PLAYING
            # 继续编码黑帧 → _peers 注册表里堆满僵尸，最终触发 429"已达到上限 8"
            # 且 CPU/GPU 空载高占用。挂一个一次性 GLib 定时器，宽限期内没恢复到
            # connected 就主动 close()。进入 connected/completed 时摘掉这个定时器。
            if 'disconnected' in state_lower:
                self._schedule_disconnect_reclaim()
                return
            # connected/completed：ICE 数据面通了，开始挂推帧定时器。协商阶段
            # （checking 之前）不推帧，避免编码链 dmabuf 与 local-description
            # 设置竞争。多次进入 connected/completed 只挂一次。同时取消上面
            # 挂的 disconnected 回收定时器——恢复连接了就不该被回收。
            if self._reclaim_timer_id:
                try:
                    GLib.source_remove(self._reclaim_timer_id)
                except Exception:
                    pass
                self._reclaim_timer_id = 0
            if ('connected' in state_lower or 'completed' in state_lower) and not self._ice_connected:
                self._ice_connected = True
                self._start_push_timer()
        except Exception:
            pass

    def _schedule_disconnect_reclaim(self):
        """ICE disconnected 后挂一次性定时器，到期仍未恢复就 close() 回收 peer。"""
        if self._reclaim_timer_id:
            return  # 已在等待
        timeout_ms = int(_disconnected_timeout_sec() * 1000)
        self._reclaim_timer_id = GLib.timeout_add(
            timeout_ms, self._reclaim_after_disconnect
        )
        logger.info(
            f"ICE disconnected，{timeout_ms}ms 后未恢复将回收 peer: "
            f"detect_id={self.detect_id}"
        )

    def _reclaim_after_disconnect(self):
        self._reclaim_timer_id = 0
        try:
            state = str(self.webrtcbin.get_property('ice-connection-state')).lower()
        except Exception:
            state = 'unknown'
        # 宽限期内恢复到 connected/completed 了，不关。
        if 'connected' in state or 'completed' in state:
            logger.info(
                f"ICE disconnected 后已恢复({state})，取消回收: "
                f"detect_id={self.detect_id}"
            )
            return False
        logger.warning(
            f"ICE disconnected 持续超过宽限期仍为 {state}，回收 peer: "
            f"detect_id={self.detect_id}"
        )
        self.close()
        return False

    # ---------- 信令 ----------

    @staticmethod
    def _select_h264_payload_type(sdp_text: str):
        """按 video m-line 的顺序选择浏览器 offer 中第一个 H264 payload type。"""
        video_payloads = []
        in_video = False
        h264_payloads = set()

        for raw_line in sdp_text.splitlines():
            line = raw_line.strip()
            if line.startswith('m='):
                parts = line.split()
                in_video = bool(parts and parts[0] == 'm=video')
                if in_video:
                    video_payloads = parts[3:]
                continue

            if not in_video:
                continue

            match = re.match(r'a=rtpmap:(\d+)\s+H264/90000(?:/\d+)?$', line, re.I)
            if match:
                h264_payloads.add(match.group(1))

        for payload in video_payloads:
            if payload in h264_payloads:
                return int(payload)
        return None

    def handle_offer(self, sdp_text: str) -> str:
        """处理浏览器 offer，返回 answer SDP（阻塞直到 ICE 收敛，带超时）。"""
        with self._lock:
            if self._closed or self._closing or self._close_requested:
                raise RuntimeError("peer 已关闭，无法处理 offer")
            self._negotiating = True
            self._close_requested = False

        self._gather_done.clear()
        self._answer_sdp = None
        self._remote_set_ok = False
        self._answer_created_ok = False
        self._local_set_ok = False
        self._last_gather_state = None
        self._answer_retry_count = 0
        self._remote_ready_retry_count = 0
        self._negotiation_error = None
        self._h264_payload_type = self._select_h264_payload_type(sdp_text)

        if self._h264_payload_type is None:
            raise ValueError("offer 的 video m-line 中没有 H264/90000 codec")

        try:
            offer_lines = sdp_text.splitlines()
            m_lines = [ln for ln in offer_lines if ln.startswith('m=')]
            has_h264 = any('h264' in ln.lower() for ln in offer_lines)
            media_directions = [
                ln for ln in offer_lines
                if ln in ('a=sendrecv', 'a=sendonly', 'a=recvonly', 'a=inactive')
            ]
            logger.info(
                f"收到 offer: detect_id={self.detect_id}, m_lines={len(m_lines)}, "
                f"has_h264={has_h264}, h264_pt={self._h264_payload_type}, "
                f"directions={media_directions}"
            )
        except Exception:
            pass

        ok, offer = GstSdp.SDPMessage.new_from_text(sdp_text)
        if ok != GstSdp.SDPResult.OK:
            raise ValueError("无法解析 offer SDP")

        from gi.repository import GstWebRTC as W
        offer_desc = W.WebRTCSessionDescription.new(W.WebRTCSDPType.OFFER, offer)
        try:
            # webrtcbin 在 NULL 时 signaling-state 为 closed；先进入 READY 使其可接受
            # SDP，但暂不启动未链接的编码链。remote offer 生效后再把 sender 绑定到
            # offer 创建的 transceiver 0，并切换至 PLAYING。
            self._ensure_pipeline_ready()
            self.webrtcbin.emit(
                'set-remote-description',
                offer_desc,
                Gst.Promise.new_with_change_func(self._on_remote_description_set, None)
            )
            if not self._gather_done.wait(timeout=10.0):
                logger.error(
                    f"ICE gathering 超时状态: detect_id={self.detect_id}, "
                    f"remote_set={self._remote_set_ok}, answer_created={self._answer_created_ok}, "
                    f"local_set={self._local_set_ok}, gather_state={self._last_gather_state}, "
                    f"error={self._negotiation_error}"
                )
                raise TimeoutError("ICE gathering 超时")
            if self._answer_sdp is None:
                logger.error(
                    f"answer SDP 为空状态: detect_id={self.detect_id}, "
                    f"remote_set={self._remote_set_ok}, answer_created={self._answer_created_ok}, "
                    f"local_set={self._local_set_ok}, gather_state={self._last_gather_state}, "
                    f"error={self._negotiation_error}"
                )
                if self._negotiation_error:
                    raise RuntimeError(self._negotiation_error)
                raise RuntimeError("未能生成 answer SDP")
            return self._answer_sdp
        finally:
            should_close = False
            with self._lock:
                self._negotiating = False
                if self._close_requested and not self._closed:
                    should_close = True
            if should_close:
                self.close()

    def _on_remote_description_set(self, promise, _):
        logger.info(f"WebRTC remote description  : detect_id={self.detect_id}")
        with self._lock:
            if self._closed or self._closing:
                logger.warning(
                    f"忽略已关闭 peer 的 remote-description 回调: detect_id={self.detect_id}"
                )
                self._gather_done.set()
                return
        try:
            promise.wait()
            reply = promise.get_reply()
            if reply is not None and reply.has_field('error'):
                err_value = reply.get_value('error')
                err_text = str(err_value).lower()
                self._negotiation_error = f"set-remote-description 失败: {err_value}"
                self._remote_set_ok = False
                logger.error(
                    f"set-remote-description reply 含 error: detect_id={self.detect_id}, "
                    f"error={err_value}"
                )
                if 'webrtcbin is closed' in err_text or 'closed' in err_text:
                    logger.warning(
                        f"检测到 webrtcbin 已关闭，立即回收并丢弃当前 peer: detect_id={self.detect_id}"
                    )
                    self.close()
                self._gather_done.set()
                return
            self._remote_set_ok = True
        except Exception as e:
            logger.warning(f"读取 set-remote promise reply 失败 detect_id={self.detect_id}: {e}")
            self._remote_set_ok = True

        try:
            state = str(self.webrtcbin.get_property('signaling-state'))
            logger.info(f"WebRTC signaling-state: detect_id={self.detect_id}, state={state}")
        except Exception:
            pass

        try:
            self._setup_webrtc_transceiver()
            self._log_webrtc_transceiver()
            self._ensure_pipeline_playing()
        except Exception as e:
            self._answer_sdp = None
            logger.exception(f"remote description 后绑定 sender 失败 detect_id={self.detect_id}: {e}")
            self._gather_done.set()
            self.close()
            return

        # 关键时序：必须等 signaling-state 真正进入 have-remote-offer 再 create-answer。
        # 部分平台上 set-remote 回调触发时状态仍可能短暂停留在 stable。
        GLib.timeout_add(30, self._create_answer_when_remote_ready)

    def _pay_caps_ready(self) -> bool:
        """rtph264pay src pad 是否已协商出 H264 RTP caps（= sender caps 就绪）。

        pay_src -> sink_0 的 link 在 pipeline 处于 READY 时建立，此刻没有任何帧
        流过、编码器 caps 尚未下发到 webrtcbin 的 sender。若此时 create-answer，
        webrtcbin 看到 sender 无可用 caps，会把 m-line 降级为 a=inactive。等第一帧
        H264 RTP 真正到达 pay src pad 后再 create-answer，answer 才是 a=sendonly。
        """
        if self._pay is None:
            return False
        pad = self._pay.get_static_pad('src')
        if pad is None:
            return False
        caps = pad.get_current_caps()
        if caps is None or caps.get_size() == 0:
            return False
        for i in range(caps.get_size()):
            s = caps.get_structure(i)
            if s.get_name() != 'application/x-rtp':
                continue
            enc = s.get_string('encoding-name') if s.has_field('encoding-name') else None
            if enc == 'H264':
                return True
        return False

    def _create_answer_when_remote_ready(self):
        try:
            state = self.webrtcbin.get_property('signaling-state')
            state_text = str(state)
        except Exception as e:
            logger.warning(f"读取 signaling-state 失败 detect_id={self.detect_id}: {e}")
            state = None
            state_text = ''

        if state != GstWebRTC.WebRTCSignalingState.HAVE_REMOTE_OFFER:
            # 还没进入 have-remote-offer，继续轮询。
            self._remote_ready_retry_count += 1
            if self._remote_ready_retry_count <= 20:
                if self._remote_ready_retry_count in (1, 5, 10, 20):
                    logger.info(
                        f"等待 remote-offer 生效后再 create-answer: detect_id={self.detect_id}, "
                        f"attempt={self._remote_ready_retry_count}, signaling-state={state_text}"
                    )
                return True
            logger.error(
                f"remote-offer 状态等待超时: detect_id={self.detect_id}, signaling-state={state_text}"
            )
            self._negotiation_error = (
                f"remote-offer 状态等待超时，当前 signaling-state={state_text}"
            )
            self._gather_done.set()
            return False

        # signaling-state 已是 have-remote-offer。但 pay_src -> sink_0 的 link 是
        # pipeline 还在 READY 时建立的，第一帧 H264 RTP 可能尚未流到 webrtcbin 的
        # sender；此时 create-answer 会被 webrtcbin 降级为 a=inactive。再等 pay src
        # pad 拿到 H264 RTP caps，确保 sender 就绪后才生成 answer。
        if not self._pay_caps_ready():
            self._pay_caps_retry_count += 1
            if self._pay_caps_retry_count <= 50:  # 每 30ms 一次，上限 ~1.5s
                if self._pay_caps_retry_count in (1, 10, 25, 40, 50):
                    logger.info(
                        f"等待 rtph264pay caps 就绪再 create-answer: detect_id={self.detect_id}, "
                        f"attempt={self._pay_caps_retry_count}"
                    )
                return True
            logger.warning(
                f"rtph264pay caps 等待超时，强行 create-answer: detect_id={self.detect_id}"
            )

        return self._create_answer_once()

    def _log_negotiation_state(self):
        """create-answer 前打印 transceiver/sender 状态，用于定位 a=inactive 根因。"""
        try:
            xcs = self.webrtcbin.emit('get-transceivers')
            n = len(xcs) if xcs is not None else 0
            items = []
            for i in range(n):
                tc = xcs[i]
                def _g(prop):
                    try:
                        return tc.get_property(prop)
                    except Exception:
                        return '?'
                items.append(
                    f"#{i}(mid={_g('mid')},dir={_g('direction')},"
                    f"cur={_g('current-direction')},mline={_g('mlineindex')})"
                )
            sink_caps = None
            if self.webrtc_sink_pad is not None:
                c = self.webrtc_sink_pad.get_current_caps()
                sink_caps = c.as_string() if c is not None else None
            pay_caps = None
            if self._pay is not None:
                p = self._pay.get_static_pad('src')
                if p is not None:
                    c = p.get_current_caps()
                    pay_caps = c.as_string() if c is not None else None
            logger.info(
                f"create-answer 前状态: detect_id={self.detect_id}, "
                f"transceivers=[{', '.join(items)}], sink_0_caps={sink_caps}, "
                f"pay_src_caps={pay_caps}"
            )
        except Exception as e:
            logger.warning(f"打印协商状态失败 detect_id={self.detect_id}: {e}")

    def _create_answer_once(self):
        self._log_negotiation_state()
        try:
            self.webrtcbin.emit(
                'create-answer',
                None,
                Gst.Promise.new_with_change_func(self._on_answer_created, None)
            )
        except Exception as e:
            self._negotiation_error = f"触发 create-answer 失败: {e}"
            logger.error(f"触发 create-answer 失败 detect_id={self.detect_id}: {e}")
            self._gather_done.set()
        return False

    def _fix_answer_direction(self, answer):
        """webrtcbin 1.20.3 在 recvonly offer 下有时把 video m-line 方向误生成
        a=inactive，即便 transceiver 已设 SENDONLY（current-direction=SENDONLY，
        实际在发 RTP）。把 a=inactive 改回 a=sendonly，浏览器才会建立接收器收下
        webrtcbin 已在发的 RTP，否则 ICE 通了也没画面。
        """
        try:
            sdp_text = answer.sdp.as_text()
            if 'a=inactive' not in sdp_text:
                return answer
            fixed = sdp_text.replace('a=inactive', 'a=sendonly')
            logger.info(
                f"修复 answer SDP 方向 a=inactive -> a=sendonly: detect_id={self.detect_id}"
            )
            ok, new_sdp = GstSdp.SDPMessage.new_from_text(fixed)
            if ok != GstSdp.SDPResult.OK:
                logger.error(f"修复后 SDP 解析失败 detect_id={self.detect_id}")
                return answer
            return GstWebRTC.WebRTCSessionDescription.new(
                GstWebRTC.WebRTCSDPType.ANSWER, new_sdp)
        except Exception as e:
            logger.warning(f"修复 answer SDP 失败 detect_id={self.detect_id}: {e}")
            return answer

    def _on_answer_created(self, promise, _):
        try:
            promise.wait()
        except Exception:
            pass
        reply = promise.get_reply()
        if reply is None:
            if self._schedule_answer_retry("create-answer 返回空 reply"):
                return
            self._negotiation_error = "create-answer 返回空 reply"
            logger.error(f"create-answer 返回空 reply detect_id={self.detect_id}")
            self._gather_done.set()
            return

        try:
            if reply.has_field('error'):
                err_value = reply.get_value('error')
                self._negotiation_error = f"create-answer 失败: {err_value}"
                logger.error(
                    f"create-answer reply 含 error: detect_id={self.detect_id}, "
                    f"error={err_value}"
                )
        except Exception:
            pass

        answer = reply.get_value('answer')
        if answer is None:
            if self._schedule_answer_retry("create-answer 返回空 answer"):
                return
            if self._negotiation_error is None:
                self._negotiation_error = "create-answer 返回空 answer"
            logger.error(f"create-answer 返回空 answer detect_id={self.detect_id}")
            self._log_webrtc_transceiver()
            self._gather_done.set()
            return
        self._answer_created_ok = True

        try:
            logger.info(f"===== GStreamer ANSWER CREATED ===== detect_id={self.detect_id}")
            logger.info(f"Answer SDP:\n{answer.sdp.as_text()}")
        except Exception:
            pass

        answer = self._fix_answer_direction(answer)

        self.webrtcbin.emit(
            'set-local-description',
            answer,
            Gst.Promise.new_with_change_func(self._on_local_description_set, None)
        )

    def _schedule_answer_retry(self, reason: str) -> bool:
        # 某些平台上，set-remote 后紧接 create-answer 可能早于编码链 caps 稳定。
        # 用极短延迟重试几次，避免瞬态 race 直接导致协商失败。
        if self._answer_retry_count >= 3:
            return False
        self._answer_retry_count += 1
        logger.warning(
            f"{reason}，将重试 create-answer: detect_id={self.detect_id}, "
            f"attempt={self._answer_retry_count}"
        )
        GLib.timeout_add(80, self._retry_create_answer_once)
        return True

    def _retry_create_answer_once(self):
        return self._create_answer_once()

    def _on_local_description_set(self, promise, _):
        # local-description 生成后由 ice-gathering-state=complete 统一收集最终 SDP。
        self._local_set_ok = True

    def _on_ice_gathering_state(self, webrtcbin, pspec):
        try:
            state = webrtcbin.get_property('ice-gathering-state')
            self._last_gather_state = str(state)
        except Exception as e:
            logger.error(f"读取 ice-gathering-state 失败 detect_id={self.detect_id}: {e}")
            return

        if 'complete' not in str(state).lower():
            return

        try:
            desc = webrtcbin.get_property('local-description')
            if desc is not None:
                with self._lock:
                    self._answer_sdp = desc.sdp.as_text()
        except Exception as e:
            logger.error(f"获取本地SDP失败 detect_id={self.detect_id}: {e}")

        self._gather_done.set()

    def _on_gathering_done(self, promise, _):
        promise.wait()
        try:
            desc_promise = self.webrtcbin.emit('get-local-description')
            desc_promise.wait()
            reply = desc_promise.get_reply()
            desc = reply.get_value('description')
            if desc is not None:
                with self._lock:
                    self._answer_sdp = desc.sdp.as_text()
        except Exception as e:
            logger.error(f"获取本地SDP失败 detect_id={self.detect_id}: {e}")
        self._gather_done.set()

    # ---------- 生命周期 ----------

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closing = True
            self._close_requested = True
            if self._negotiating:
                logger.info(
                    f"协商进行中，延迟真实关闭 peer: detect_id={self.detect_id}"
                )
                return
            self._closed = True

        logger.info(f"关闭 GStreamer peer: detect_id={self.detect_id}, negotiating={self._negotiating}")
        # 先摘掉 15fps 推帧定时器，否则 set_state(NULL) 之后下一拍定时器还会
        # 试图 pull_latest + push-buffer 到已 NULL 的 appsrc，触发段错误。
        # source_remove 必须在 gst-mainloop 线程上调用，这里 close() 本身就
        # 是从该线程（或 close_for_id 的串行调用）触发的。
        for tid_attr in ('_push_timer_id', '_reclaim_timer_id'):
            tid = getattr(self, tid_attr, 0)
            setattr(self, tid_attr, 0)
            if tid:
                try:
                    GLib.source_remove(tid)
                except Exception:
                    pass

        # 彻底释放 native 资源，避免 NVENC session / dmabuf fd 泄漏：旧实现只
        # set_state(NULL)+置 None，但 bus signal watch、appsrc/webrtcbin 上连的
        # 信号回调（on_need_data 闭包捕获 self）、以及 GObject 引用计数都没断，
        # pipeline 一直不归零，每断一次 WebRTC 连接就漏一条管线的 fd。
        try:
            if self.pipeline is not None:
                self.pipeline.set_state(Gst.State.NULL)
        except Exception:
            pass

        # 1) 断开所有信号回调：on_need_data 闭包捕获了 self，不断则 appsrc 持 peer
        # 引用；webrtcbin 的 ICE/gathering 回调同理。handler_disconnect 对未连过
        # 的信号是 no-op，逐个 try 即可。
        for element, signals in (
            (self.pipeline.get_by_name('source') if self.pipeline is not None else None,
             ('need-data',)),
        ):
            if element is None:
                continue
            for sig in signals:
                try:
                    element.disconnect(sig)
                except Exception:
                    pass

        if self.webrtcbin is not None:
            for sig in ('on-ice-candidate', 'notify::ice-connection-state',
                        'notify::ice-gathering-state'):
                try:
                    self.webrtcbin.disconnect(sig)
                except Exception:
                    pass

        # 2) 移除 bus signal watch + 断 bus 信号：watch 持 bus，bus 持 pipeline，
        # pipeline 持全部子 element——这是 native 引用不归零的直接原因。
        if self.pipeline is not None:
            try:
                bus = self.pipeline.get_bus()
                if bus is not None:
                    for sig in ('message::error', 'message::warning'):
                        try:
                            bus.disconnect(sig)
                        except Exception:
                            pass
                    try:
                        bus.remove_signal_watch()
                    except Exception:
                        pass
            except Exception:
                pass

        # 3) 显式 unref pipeline：pipeline 拥有 webrtcbin/appsrc/encoder/payloader，
        # unref 会级联释放它们及其 dmabuf fd。PyGObject 的 toggle ref 在还有
        # Python 引用时不会真正释放，所以放在置 None 之前调用。
        if self.pipeline is not None:
            try:
                Gst.object_unref(self.pipeline)
            except Exception:
                pass

        # 4) 停 track（flush 队列 + 断 appsrc 引用），再丢掉所有 Python 侧引用。
        if self.track is not None:
            try:
                self.track.stop()
            except Exception:
                pass
        self.pipeline = None
        self.webrtcbin = None
        self.webrtc_sink_pad = None
        self.transceiver = None
        self._pay = None
        self._gather_done.set()
        cb = self._on_close
        if cb is not None:
            try:
                cb(self)
            except Exception:
                pass


def create_peer(detect_id) -> "GstPeer":
    peer = GstPeer(detect_id)
    peer._build_pipeline()
    return peer


# 供 webrtc.py 统一回收。
_peers = set()
_peers_lock = threading.Lock()


def register_peer(peer: GstPeer):
    with _peers_lock:
        _peers.add(peer)


def unregister_peer(peer: GstPeer):
    with _peers_lock:
        _peers.discard(peer)
    peer.close()


def close_for_id(detect_id):
    """关闭指定 detect_id 的所有 GStreamer peer（对应 delete_tracks）。"""
    with _peers_lock:
        peers = [p for p in _peers if p.detect_id == detect_id]
        for p in peers:
            _peers.discard(p)
    for p in peers:
        p.close()


def peer_count() -> int:
    with _peers_lock:
        return len(_peers)


def close_all():
    with _peers_lock:
        peers = list(_peers)
        _peers.clear()
    for p in peers:
        p.close()


# ---------- 周期诊断 ----------
# 目的：定位"无 WebRTC 观众却持续高 CPU"的僵尸 pipeline。每 10s 打印当前
# _peers 注册表快照：每个 peer 的 pipeline 状态、ice 状态、帧队列与空闲时长。
# 这些字段若有异常（PLAYING 但 ice 已 closed/disconnected、_closing=True 卡住、
# 帧队列长期空且 last_push_ts 很久），说明 close() 没真正落地、pipeline 仍在
# 跑 videoconvert/编码链。日志级 INFO，仅 GST_BACKEND_READY 时启动。
_DIAG_INTERVAL_SEC = 10.0


def _peer_snapshot(peer: "GstPeer") -> str:
    """单行描述一个 peer 的存活/协商/管线状态，供周期日志定位僵尸。"""
    pid = getattr(peer, 'detect_id', '?')
    closed = peer._closed
    closing = peer._closing
    close_req = peer._close_requested
    negotiating = peer._negotiating

    pipe_state = '?'
    if peer.pipeline is not None:
        try:
            ret, state, _ = peer.pipeline.get_state(0)
            pipe_state = f"{state.value_nick if hasattr(state, 'value_nick') else state}"
        except Exception as e:
            pipe_state = f"err:{e}"
    else:
        pipe_state = 'NULL(pipeline=None)'

    ice_state = '?'
    if peer.webrtcbin is not None:
        try:
            ice_state = str(peer.webrtcbin.get_property('ice-connection-state'))
        except Exception as e:
            ice_state = f"err:{e}"
    elif closed:
        ice_state = 'closed'

    track = peer.track
    qsize = -1
    idle = -1.0
    if track is not None:
        try:
            qsize = track._queue.qsize()
        except Exception:
            pass
        try:
            idle = track.frame_idle_seconds()
        except Exception:
            pass

    flags = []
    if closed:
        flags.append('CLOSED')
    if closing:
        flags.append('closing')
    if close_req and not closed:
        flags.append('closeReq')
    if negotiating:
        flags.append('negotiating')
    if peer.pipeline is not None and not closed:
        flags.append('PIPELINE_LIVE')

    return (
        f"[{pid}] state={pipe_state} ice={ice_state} q={qsize} "
        f"idle={idle:.1f}s flags={','.join(flags) or '-'}"
    )


def _process_fd_count() -> int:
    """统计当前进程已打开的 fd 数（Linux）。用于诊断 FD 泄漏：若 peer 反复
    创建/销毁后这个数持续上涨，说明 close() 没真正释放 native 资源。"""
    try:
        import os
        return len(os.listdir('/proc/self/fd'))
    except Exception:
        return -1


def _diag_loop():
    import time as _time
    while True:
        try:
            _time.sleep(_DIAG_INTERVAL_SEC)
            with _peers_lock:
                peers = list(_peers)
            if not peers:
                continue
            lines = [_peer_snapshot(p) for p in peers]
            logger.info(
                f"[gst-diag] peers={len(peers)} fd_count={_process_fd_count()} "
                f"(注册表):\n  " + "\n  ".join(lines)
            )
        except Exception as e:
            try:
                logger.warning(f"[gst-diag] 诊断循环异常: {e}")
            except Exception:
                pass


if GST_BACKEND_READY:
    threading.Thread(
        target=_diag_loop, name="gst-peer-diag", daemon=True
    ).start()
