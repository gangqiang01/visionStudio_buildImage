"""Standalone camera live view — pumps a camera's raw (un-annotated) frames
into the existing WebRTC track infrastructure (apiServer.transport.webrtc),
so a camera can be viewed live over WebRTC independent of whether any
detection or file recording is running on it.

This reuses the exact same `tracks_map` / `CameraVideoTrack` / `/v1/offer`
machinery that AdvancedDetection already uses for its own live view — the
only thing missing for a camera-only view was something to actually push
frames into `tracks_map[some_id]`, which is all this module does. The
frontend flow is: POST /v1/camera/webrtc/start (this starts the pump), then
the existing POST /v1/offer with the same id to establish the peer
connection — /v1/offer itself needs no changes.
"""
import queue
import threading
import time

from apiServer.transport import webrtc

from ._camera import subscribe_camera_reader
from ._state import camera_live_streams, camera_live_streams_lock
from ._utils import _draw_text_block, _text_size_unicode


class CameraLiveStream:
    def __init__(self, stream_id: str, source, name: str = ""):
        self.stream_id = stream_id
        self.source = source
        # 跟 AdvancedDetection._draw_results / CameraRecorder 同一个兜底逻辑：
        # 没传名字就显示 stream_id，不留空
        self.name = name or stream_id
        self._thread = None
        self._stop_flag = False
        self._frame_time_window = []  # recent frame timestamps, for fps estimation only

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop_flag = False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_flag = True

    def _run(self):
        camera_reader, frame_queue = subscribe_camera_reader(self.source, self.stream_id)
        try:
            while not self._stop_flag:
                try:
                    frame = frame_queue.get(timeout=10)
                except queue.Empty:
                    continue
                annotated = self._draw_overlay(frame, time.time())
                webrtc.put_msg_to_tracks(self.stream_id, annotated)
        finally:
            camera_reader.unsubscribe(self.stream_id)
            webrtc.delete_tracks(self.stream_id)

    def _draw_overlay(self, frame, now: float):
        """跟 AdvancedDetection._draw_results / CameraRecorder 同样的叠加样式：
        左上角摄像头名字+时间，右下角帧率。"""
        self._frame_time_window.append(now)
        if len(self._frame_time_window) > 30:
            self._frame_time_window.pop(0)

        annotated = frame.copy()

        window = self._frame_time_window
        if len(window) >= 2:
            elapsed = window[-1] - window[0]
            fps = (len(window) - 1) / elapsed if elapsed > 0 else 0.0
        else:
            fps = 0.0

        time_str = time.strftime('%m-%d %H:%M:%S', time.localtime(now))
        annotated = _draw_text_block(annotated, [f'Camera: {self.name}', time_str])

        fps_text = f'FPS: {round(fps, 2)}'
        fps_font_px = 16
        fps_w, fps_h = _text_size_unicode(fps_text, fps_font_px)
        margin = 10
        h, w = annotated.shape[:2]
        fps_origin = (w - fps_w - 16 - margin, h - fps_h - 16 - margin)
        annotated = _draw_text_block(annotated, [fps_text], origin=fps_origin, font_px=fps_font_px)

        return annotated


def start_camera_live(stream_id: str, source, name: str = "") -> CameraLiveStream:
    with camera_live_streams_lock:
        stream = camera_live_streams.get(stream_id)
        if stream is None:
            stream = CameraLiveStream(stream_id, source, name)
            camera_live_streams[stream_id] = stream
    stream.start()
    return stream


def stop_camera_live(stream_id: str) -> bool:
    with camera_live_streams_lock:
        stream = camera_live_streams.pop(stream_id, None)
    if stream is None:
        return False
    stream.stop()
    return True
