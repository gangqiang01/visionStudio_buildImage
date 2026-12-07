# webrtc_bridge.py — retained for compatibility; not used by the current webrtc.py.
# The active implementation uses CameraVideoTrack.push_frame() directly.
import queue
import numpy as np


class FrameBridge:
    """Thread-safe bridge between a sync detection thread and an async WebRTC track.

    Uses threading.Queue (not asyncio.Queue) so push() is safe to call from any thread.
    """

    def __init__(self):
        self._queue = queue.Queue(maxsize=2)

    def push(self, frame: np.ndarray):
        """Drop the oldest frame if full, then enqueue the new one."""
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(frame.copy())
        except queue.Full:
            pass

    def get_nowait(self) -> np.ndarray:
        return self._queue.get_nowait()
