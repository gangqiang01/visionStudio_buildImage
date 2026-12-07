"""推流（把摄像头的流推到一个外部地址，比如直播平台/第三方 RTMP 服务器）和转流
（把摄像头的流转成另一种格式/分辨率/码率，供本机或其它系统消费）——跟 _recorder.py
的摄像头录制是同一类"常驻后台任务"，但 _recorder.py 用 OpenCV 逐帧读取再用
cv2.VideoWriter 写文件，这里为了性能直接让 ffmpeg/gstreamer 自己去拉摄像头的流，
不经过 Python/OpenCV 这一层转发——既避免了解码再编码的额外开销（能走 stream
copy 的场景，比如目标分辨率/码率跟源一致，直接不重新编码），也不占用检测主
进程用来处理帧的 CPU/GIL 时间。

只支持网络摄像头（source 是 rtsp://.../http(s)://... 这样的 URL，不是 USB 设备号），
因为 ffmpeg/gstreamer 走 -i <url> 直接拉流；USB 本地摄像头要走 v4l2 之类的平台
相关设备语法，跟这里的场景（网络摄像头推流/转流）不是一回事，暂不支持。
"""
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from logger import logger as LOGGER

from ._state import stream_tasks, stream_tasks_lock
from ._utils import _find_ffmpeg

_gst_path = None
_gst_checked = False


def _find_gst_launch() -> str:
    """跟 _utils._find_ffmpeg 一样的"探测一次、缓存结果"模式，找 gst-launch-1.0。"""
    global _gst_path, _gst_checked
    if not _gst_checked:
        _gst_path = shutil.which('gst-launch-1.0') or ""
        if not _gst_path:
            LOGGER.warning("[stream] 未找到 gst-launch-1.0，tool=gstreamer 的流任务无法启动"
                            "（需要安装 GStreamer 及对应插件包，比如 gst-plugins-good/bad/ugly、"
                            "gst-libav）")
        _gst_checked = True
    return _gst_path


def _is_network_source(source: Any) -> bool:
    return not str(source).isnumeric()


class StreamTask:
    """一个推流/转流任务对应一个常驻的 ffmpeg/gstreamer 子进程。进程意外退出（网络
    抖动、目标端临时拒绝连接等）时自动重启，退避时间逐次翻倍（2s -> 4s -> ... 封顶
    30s），避免目标持续不可用时疯狂重连打爆日志/CPU；调用 stop() 之后不再重启。"""

    def __init__(self, task_id: str, name: str, source: Any, mode: str, tool: str, fmt: str,
                 resolution: str = "", bitrate: int = 0, target_url: str = "",
                 output_path: str = "", output_port: int = 0):
        self.task_id = task_id
        self.name = name or task_id
        self.source = source
        self.mode = mode  # "push" | "relay"
        self.tool = tool if tool == "gstreamer" else "ffmpeg"
        self.format = fmt
        self.resolution = resolution
        self.bitrate = bitrate
        self.target_url = target_url
        self.output_path = output_path
        self.output_port = output_port

        self._process: Optional[subprocess.Popen] = None
        self._stop_flag = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        if not _is_network_source(self.source):
            LOGGER.error(f"[stream] [{self.task_id}] 只支持网络摄像头（rtsp/http(s) 地址），"
                         f"source={self.source!r} 是本地设备号，拒绝启动")
            return
        self._stop_flag = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_flag = True
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                LOGGER.warning(f"[stream] [{self.task_id}] 进程 5 秒内没有响应 terminate，强制 kill")
                proc.kill()

    def _run(self):
        backoff = 2.0
        while not self._stop_flag:
            cmd = self._build_command()
            if not cmd:
                # 缺工具（ffmpeg/gst-launch-1.0 没装）或者当前 tool/mode/format 组合
                # 没实现——_build_command 内部已经打过具体原因的日志，这里直接退出
                # 不重试，重试也不会变好
                return

            LOGGER.info(f"[stream] [{self.task_id}] 启动 ({self.tool}): {' '.join(cmd)}")
            try:
                self._process = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except FileNotFoundError as e:
                LOGGER.error(f"[stream] [{self.task_id}] 启动失败，命令不存在: {e}")
                return

            _, stderr = self._process.communicate()
            if self._stop_flag:
                LOGGER.info(f"[stream] [{self.task_id}] 已停止")
                return

            returncode = self._process.returncode
            stderr_tail = stderr.decode('utf-8', 'ignore')[-500:] if stderr else ""
            LOGGER.warning(f"[stream] [{self.task_id}] 进程意外退出 (returncode={returncode})，"
                            f"{backoff:.0f} 秒后重试。stderr 末尾: {stderr_tail}")
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    def _build_command(self) -> Optional[List[str]]:
        if self.tool == "gstreamer":
            return self._build_gstreamer_command()
        return self._build_ffmpeg_command()

    # ---------- ffmpeg ----------

    def _use_stream_copy(self) -> bool:
        # 分辨率/码率都没指定，说明用户就是想原样转发，没必要重新编码——直接
        # stream copy，既省 CPU 又没有转码带来的额外延迟，这是"性能比较好"这个
        # 要求下的默认最优路径
        return not self.resolution and not self.bitrate

    def _build_ffmpeg_command(self) -> Optional[List[str]]:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            LOGGER.error(f"[stream] [{self.task_id}] 未找到 ffmpeg，无法启动")
            return None

        cmd = [ffmpeg, '-y', '-rtsp_transport', 'tcp', '-i', str(self.source)]

        if self._use_stream_copy():
            cmd += ['-c:v', 'copy']
        else:
            cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency']
            if self.resolution:
                cmd += ['-s', self.resolution]
            if self.bitrate:
                cmd += ['-b:v', f'{self.bitrate}k', '-maxrate', f'{self.bitrate}k',
                        '-bufsize', f'{self.bitrate * 2}k']
        cmd += ['-an']  # 推流/转流不转发音频，跟本项目其它视频功能（录制、告警剪辑）一致

        if self.mode == "push":
            cmd += ['-f', self.format, self.target_url]
        elif self.format == "hls":
            os.makedirs(self.output_path, exist_ok=True)
            playlist = os.path.join(self.output_path, 'index.m3u8')
            cmd += ['-f', 'hls', '-hls_time', '2', '-hls_list_size', '6',
                    '-hls_flags', 'delete_segments+append_list+omit_endlist', playlist]
        elif self.format == "rtsp":
            # ffmpeg 自己的 RTSP muxer 支持 -rtsp_flags listen，直接当一个只服务
            # 单个客户端的迷你 RTSP 服务器用，不需要额外部署一个真正的 RTSP 服务器
            # （比如 MediaMTX）——代价是一个端口只能服务一路流，这也是为什么每个
            # relay+rtsp 任务都要单独分配一个端口（见 Go 侧 AllocateStreamTaskPort）
            cmd += ['-rtsp_flags', 'listen', '-f', 'rtsp', f'rtsp://0.0.0.0:{self.output_port}/stream']
        else:
            LOGGER.error(f"[stream] [{self.task_id}] 不支持的 mode/format 组合: "
                         f"{self.mode}/{self.format}")
            return None
        return cmd

    # ---------- gstreamer ----------

    def _build_gstreamer_command(self) -> Optional[List[str]]:
        """未经真实硬件/网络环境验证——不同发行版打包的 GStreamer 插件集合差异很大
        （rtmpsink 需要 gst-plugins-ugly，srtsink 需要编译时启用 libsrt 的
        gst-plugins-bad，hlssink2 需要 gst-plugins-bad），这里给出的是官方文档里
        标准元素名拼出的管线，实际部署环境插件不全会导致 gst-launch-1.0 报
        "no element" 直接退出（_run 里的 stderr 日志能看到具体缺哪个元素）。
        优先用 tool=ffmpeg（上面那条路径广泛验证过），gstreamer 是按需求提供的
        可选项。
        """
        gst = _find_gst_launch()
        if not gst:
            return None

        use_copy = self._use_stream_copy()
        decode_encode = (
            '' if use_copy else
            f' ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert'
            f'{self._gst_videoscale_fragment()}'
            f' ! x264enc bitrate={self.bitrate or 2000} speed-preset=veryfast'
            f' tune=zerolatency ! h264parse'
        )
        if use_copy:
            src = (f'rtspsrc location={self.source} latency=200 protocols=tcp'
                   f' ! rtph264depay ! h264parse')
        else:
            src = f'rtspsrc location={self.source} latency=200 protocols=tcp{decode_encode}'

        sink = self._gst_sink_fragment()
        if sink is None:
            return None

        pipeline = f'{src} {sink}'
        return [gst, '-e'] + pipeline.split()

    def _gst_videoscale_fragment(self) -> str:
        if not self.resolution or 'x' not in self.resolution:
            return ''
        width, _, height = self.resolution.partition('x')
        if not (width.isdigit() and height.isdigit()):
            return ''
        return f' ! videoscale ! video/x-raw,width={width},height={height}'

    def _gst_sink_fragment(self) -> Optional[str]:
        if self.mode == "push":
            if self.format == "rtmp":
                return f'! flvmux streamable=true ! rtmpsink location="{self.target_url} live=1"'
            if self.format == "flv":
                return f'! flvmux streamable=true ! filesink location={self.target_url}'
            if self.format == "srt":
                return f'! mpegtsmux ! srtsink uri={self.target_url}'
            if self.format == "rtsp":
                return f'! rtspclientsink location={self.target_url}'
            LOGGER.error(f"[stream] [{self.task_id}] gstreamer 不支持 push 格式: {self.format}")
            return None
        if self.mode == "relay":
            if self.format == "hls":
                os.makedirs(self.output_path, exist_ok=True)
                segment = os.path.join(self.output_path, 'segment%05d.ts')
                playlist = os.path.join(self.output_path, 'index.m3u8')
                return (f'! mpegtsmux ! hlssink2 max-files=6 target-duration=2 '
                        f'location={segment} playlist-location={playlist}')
            # relay+rtsp 需要"自己监听端口接受客户端连接"的能力，标准 gst-launch
            # 管线里没有对应的开箱即用 sink 元素（这属于 gst-rtsp-server 那一套
            # 独立 API，不是靠拼 gst-launch-1.0 管线字符串能表达的），所以 relay+
            # rtsp 这个组合固定走 ffmpeg，不提供 gstreamer 实现
            LOGGER.error(f"[stream] [{self.task_id}] gstreamer 不支持 relay+rtsp，"
                         f"这个组合请把 tool 改成 ffmpeg")
            return None
        return None


def start_stream_task(task_id: str, source: Any, mode: str, tool: str, fmt: str,
                      name: str = "", resolution: str = "", bitrate: int = 0,
                      target_url: str = "", output_path: str = "",
                      output_port: int = 0) -> StreamTask:
    with stream_tasks_lock:
        task = stream_tasks.get(task_id)
        if task is None:
            task = StreamTask(task_id, name, source, mode, tool, fmt, resolution, bitrate,
                              target_url, output_path, output_port)
            stream_tasks[task_id] = task
    task.start()
    return task


def stop_stream_task(task_id: str) -> bool:
    with stream_tasks_lock:
        task = stream_tasks.pop(task_id, None)
    if task is None:
        return False
    task.stop()
    return True
