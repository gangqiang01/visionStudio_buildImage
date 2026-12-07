"""Standalone camera screen recording — records a camera's raw (un-annotated)
feed to fixed-length segment files, independent of any detection/algorithm
configuration. Unrelated to AdvancedDetection's event-triggered alert clips:
this just continuously records whatever the camera sees, on demand, via its
own start/stop API.
"""
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from logger import logger as LOGGER

from ._camera import subscribe_camera_reader
from ._state import camera_recorders, camera_recorders_lock
from ._utils import (transcode_video_async, _draw_text_block, _text_size_unicode,
                      OPENCV_CAPS, HW_MEDIA_SEMAPHORE, MAX_CONCURRENT_HW_MEDIA_SESSIONS)

# nvv4l2h264enc/nvv4l2h265enc（Jetson 硬件编码单元）——实测 8 路 1080p/15fps 的
# cv2.VideoWriter(mp4v) 软编码会把 8 个 CPU 核心全部跑满，且落后实时进度一倍多
# （录制/检测都会被拖慢），走硬件编码不占 CPU，是解决多路同时录像的正确手段。
# codec 对应的编码器和 parse 元素必须一一配对（h265 数据流用 h264parse 解析不了，
# 反之亦然），不能像 transcode_video_async 那样只在 encoder 上按 codec 分支。
_HW_ENCODERS = {"h264": ("nvv4l2h264enc", "h264parse"), "h265": ("nvv4l2h265enc", "h265parse")}


def _open_hw_video_writer(save_path: str, w: int, h: int, fps: float, codec: str):
    """尝试用 GStreamer + nvv4l2h264enc/nvv4l2h265enc 直接硬编码写出 save_path
    （已经是浏览器能播的 H.264/H.265，不需要再走 transcode_video_async 那道 CPU
    转码）。跟 _camera.py::_open_rtsp_hw 一样，打不开就返回 None，调用方无缝回退
    到现有的 cv2.VideoWriter(mp4v) + 异步 ffmpeg 转码路径，不引入新的失败模式。

    调用方必须先拿到 HW_MEDIA_SEMAPHORE（跟摄像头硬解共用，见 _utils.py 注释）的
    一个名额再调用这个函数——这个函数本身不检查并发数，只负责实际打开 writer。"""
    encoder, parser = _HW_ENCODERS.get(codec, _HW_ENCODERS["h264"])
    # GStreamer 的 framerate caps 只接受整数分数（"15/1"），fps 这里是 float（比如
    # 15.0，估算帧率甚至可能是 14.7 这种非整数），直接拼进去写成 "15.0/1" 会导致
    # appsrc 连不上 videoconvert（caps 协商失败，pipeline 打不开）——实测踩过这个坑。
    fps_int = max(1, round(fps))
    pipeline = (
        f'appsrc ! video/x-raw,format=BGR,width={w},height={h},framerate={fps_int}/1 ! '
        'videoconvert ! video/x-raw,format=BGRx ! nvvidconv ! '
        f'video/x-raw(memory:NVMM),format=NV12 ! {encoder} ! {parser} ! qtmux ! '
        f'filesink location={save_path}'
    )
    # 传给 cv2.VideoWriter 的 fps（第 4 个参数）必须是整数帧率，和 pipeline 里
    # appsrc caps 的 framerate={fps_int}/1 对齐——OpenCV 的 GStreamer 后端会用这个
    # fps 给 appsrc 设 src caps（写成 framerate=N/1）。这里若传非整数 fps（比如第二段
    # 起 _frame_time_window 算出来的 14.7），OpenCV 设的 src caps framerate=14.7/1
    # 与下游 videoconvert 能接受的整数分数 caps 取不上交集，caps 协商失败、帧全部
    # 缓存进 appsrc 永远流不到 filesink，release 后文件就是 0 字节——这正是"第一段
    # 能播、后面全是 0 字节"的根因：第一段 fps 兜底成 15.0（整数），协商能过；从第二
    # 段起用真实采样率估算（非整数），协商就过不了。pipeline 里的 fps_int 已取整，
    # 这里再传 float(fps_int) 即可保证两端一致。
    try:
        writer = cv2.VideoWriter(pipeline, cv2.CAP_GSTREAMER, 0, float(fps_int), (w, h))
    except Exception:
        return None
    if writer.isOpened():
        return writer
    writer.release()
    return None


class CameraRecorder:
    def __init__(self, record_id: str, source, save_path: str, segment_seconds: float = 180.0,
                 name: str = "", codec: str = "h265"):
        self.record_id = record_id
        self.source = source
        self.save_dir = Path(save_path)
        self.segment_seconds = segment_seconds
        # 叠加在画面左上角的摄像头名字，跟 AdvancedDetection._draw_results 同一个
        # 兜底逻辑：没传名字就显示 record_id，不留空
        self.name = name or record_id
        # h264（默认）/h265，routes/_camera.py 已经校验过，这里不是这两者之一就当
        # h264 处理（transcode_video_async 自己也会兜底一次，双重保险不会传坏值
        # 给 ffmpeg）
        self.codec = codec if codec in ("h264", "h265") else "h264"

        self._thread = None
        self._stop_flag = False
        self._video_writer = None
        self._video_filename = ""
        self._segment_path = ""
        self._segment_started_at = 0.0
        self._frame_time_window = []  # recent frame timestamps, for fps estimation only
        # 当前这段录像是不是硬编码写的——决定 _finalize_segment 要不要再走一遍
        # transcode_video_async（硬编码出来的已经是 H.264/H.265，不需要再转码）
        self._used_hw_encode = False
        # 是不是持有 HW_MEDIA_SEMAPHORE 的名额——跟 _camera.py::_hw_slot_held 同样的
        # 记账方式，release 的时候要归还，不然几段录像下来就把名额耗尽
        self._hw_slot_held = False

    def start(self):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if self._thread is None or not self._thread.is_alive():
            self._stop_flag = False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_flag = True

    def _run(self):
        camera_reader, frame_queue = subscribe_camera_reader(self.source, self.record_id)
        try:
            while not self._stop_flag:
                try:
                    frame = frame_queue.get(timeout=10)
                except queue.Empty:
                    continue
                self._write_frame(frame, time.time())
        finally:
            camera_reader.unsubscribe(self.record_id)
            self._finalize_segment()

    def _write_frame(self, frame, now: float):
        self._frame_time_window.append(now)
        if len(self._frame_time_window) > 30:
            self._frame_time_window.pop(0)

        if self._video_writer is None or now - self._segment_started_at >= self.segment_seconds:
            self._finalize_segment()
            self._start_segment(frame, now)
        annotated = self._draw_overlay(frame, now)
        self._video_writer.write(annotated)

    def _draw_overlay(self, frame, now: float):
        """跟 AdvancedDetection._draw_results 同样的叠加样式：左上角摄像头名字+时间，
        右下角帧率，方便录像回看时能直接确认是哪个摄像头、什么时间、当时录得流不流畅。"""
        annotated = frame.copy()

        window = self._frame_time_window
        if len(window) >= 2:
            elapsed = window[-1] - window[0]
            fps = (len(window) - 1) / elapsed if elapsed > 0 else 0.0
        else:
            fps = 0.0

        time_str = datetime.fromtimestamp(now).strftime('%m-%d %H:%M:%S')
        annotated = _draw_text_block(annotated, [f'Camera: {self.name}', time_str])

        fps_text = f'FPS: {round(fps, 2)}'
        fps_font_px = 16
        fps_w, fps_h = _text_size_unicode(fps_text, fps_font_px)
        margin = 10
        h, w = annotated.shape[:2]
        fps_origin = (w - fps_w - 16 - margin, h - fps_h - 16 - margin)
        annotated = _draw_text_block(annotated, [fps_text], origin=fps_origin, font_px=fps_font_px)

        return annotated

    def _start_segment(self, frame, now: float):
        time_str = datetime.fromtimestamp(now).strftime("%y-%m-%d-%H-%M-%S")
        save_path = str(self.save_dir / time_str) + ".mp4"
        self._video_filename = Path(time_str).with_suffix(".mp4").name
        self._segment_path = save_path

        window = self._frame_time_window
        if len(window) >= 2:
            elapsed = window[-1] - window[0]
            fps = (len(window) - 1) / elapsed if elapsed > 0 else 15.0
        else:
            fps = 15.0
        fps = max(5.0, min(fps, 60.0))

        h, w = frame.shape[:2]
        self._video_writer = None
        self._used_hw_encode = False
        # 直接实测打开硬编码 writer，比只看 hasBackend 更可靠：部分 OpenCV/GStreamer
        # 组合里 CAP_GSTREAMER 的探测可能是 False，但实际 pipeline 仍然可用。
        if HW_MEDIA_SEMAPHORE.acquire(blocking=False):
            self._video_writer = _open_hw_video_writer(save_path, w, h, fps, self.codec)
            if self._video_writer is not None:
                self._hw_slot_held = True
                self._used_hw_encode = True
                LOGGER.info(f"[{self.record_id}] 使用 GStreamer/nvv4l2{self.codec}enc 硬件编码录像: {save_path}")
            else:
                # pipeline 没打开成功，名额没真正用上，还回去给别的摄像头/录像用
                HW_MEDIA_SEMAPHORE.release()
                LOGGER.warning(f"[{self.record_id}] 硬编码 pipeline 打开失败，回退软编码（mp4v）。"
                               f"OpenCV GStreamer 探测={OPENCV_CAPS.get('gstreamer_available')}")
        else:
            LOGGER.warning(f"[{self.record_id}] 硬件解码/编码并发数已达上限"
                           f"（{MAX_CONCURRENT_HW_MEDIA_SESSIONS} 路，跟摄像头硬解共用），改用软编码（mp4v）")
        if self._video_writer is None:
            self._video_writer = cv2.VideoWriter(
                save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self._video_writer.isOpened():
            LOGGER.error(f"[{self.record_id}] Failed to open recording writer at {save_path}")
        self._segment_started_at = now

    def _finalize_segment(self):
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
            if self._hw_slot_held:
                HW_MEDIA_SEMAPHORE.release()
                self._hw_slot_held = False
            if not self._used_hw_encode:
                # cv2.VideoWriter 只能写 mp4v（浏览器 <video> 播不了），转码成
                # H.264/H.265（按这个录制配置选的 codec）是异步的，不会阻塞下一段
                # 录制；找不到 ffmpeg 就原样保留 mp4v 文件。硬编码写的话这一步已经
                # 是目标 codec 了，跳过这道多余的 CPU 转码
                transcode_video_async(self._segment_path, codec=self.codec)


def start_camera_recording(record_id: str, source, save_path: str,
                           segment_seconds: float = 180.0, name: str = "",
                           codec: str = "h265") -> CameraRecorder:
    with camera_recorders_lock:
        recorder = camera_recorders.get(record_id)
        if recorder is None:
            recorder = CameraRecorder(record_id, source, save_path, segment_seconds, name, codec)
            camera_recorders[record_id] = recorder
    recorder.start()
    return recorder


def stop_camera_recording(record_id: str, name: str = "") -> bool:
    with camera_recorders_lock:
        recorder = camera_recorders.pop(record_id, None)
    if recorder is None:
        return False
    LOGGER.info(f"Stopping camera recording: {name or record_id} ({record_id})")
    recorder.stop()
    return True


def get_camera_recording(record_id: str) -> Optional[CameraRecorder]:
    with camera_recorders_lock:
        return camera_recorders.get(record_id)
