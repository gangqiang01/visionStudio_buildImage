import threading

detection_map = {}
detection_map_lock = threading.Lock()
camera_readers = {}
camera_readers_lock = threading.Lock()
camera_recorders = {}
camera_recorders_lock = threading.Lock()
camera_live_streams = {}
camera_live_streams_lock = threading.Lock()
stream_tasks = {}
stream_tasks_lock = threading.Lock()

# 跨布控（多检测线程）共享的全局 CUDA 推理锁。ModelLoader 把模型实例全局缓存、跨
# 所有布控复用，多路布控并发在 CUDA 上推理 / 首次加载 TensorRT 引擎时，PyTorch 的
# CUDACachingAllocator 的 capture 跟踪状态不是线程安全的，会触发
# "captures_underway.empty()" 内部断言把整个进程崩掉。DeepSort Extractor 用 per-instance
# _infer_lock 解决同一类问题；这里提供进程级锁，让 _advanced.py 的推理调用点和
# _models.py 的模型加载点共享同一把锁（定义在 _state 这种被双方 import 的基础模块里，
# 避免 _advanced ↔ _models 互相 import 造成循环依赖）。CPU 路径不上锁，保留多核并行。
_cuda_infer_lock = threading.Lock()


def shutdown_all():
    """Flip every background loop's stop flag (detection/capture/live/record/
    stream threads are all daemon threads reading/decoding via native OpenCV
    /PyAV calls). Ctrl+C only interrupts the aiohttp main thread -- without
    this, those native calls keep running while the interpreter starts
    tearing down, which is what produces the "FATAL: exception not rethrown"
    abort/hang on exit. Called from transport/webrtc.py's on_shutdown, which
    is the one hook aiohttp guarantees runs on SIGINT/SIGTERM. Best-effort:
    one registry's stop() raising must not stop the rest from being told to
    stop, and threads are daemon so we don't join them here -- we just give
    them a head start on releasing native resources before exit."""
    registries = (
        (detection_map, detection_map_lock),
        (camera_readers, camera_readers_lock),
        (camera_recorders, camera_recorders_lock),
        (camera_live_streams, camera_live_streams_lock),
        (stream_tasks, stream_tasks_lock),
    )
    for registry, lock in registries:
        with lock:
            items = list(registry.values())
        for item in items:
            try:
                item.stop()
            except Exception:
                pass
