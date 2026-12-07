import json
import logging
import re
import threading
import time
import queue
import base64
from concurrent.futures import ThreadPoolExecutor
from collections import deque, Counter
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import cv2
import requests
import torch

from logger import logger as LOGGER
from apiServer.transport import notify, webrtc

from ._constants import STEP_DETECTION, STEP_CLASSIFY, STEP_BEHAVIOR, STEP_FEATURE
from ._state import detection_map, detection_map_lock, _cuda_infer_lock
from ._camera import subscribe_camera_reader
from ._utils import (is_timestamp_more_than_second, _draw_detect_region,
                    _draw_text_block, _text_size_unicode, _put_text_unicode, parse_params_string,
                    transcode_video_async, _get_track_color, _draw_crossstat_direction)
from ._models import model_loader
from ._pose_overlay import draw_pose_skeleton
from ._behavior import BehaviorAnalyzer
from ._deepsort import DeepSortTracker
from . import _system_lang
from . import _traffic_store


# 进程内缓存的 use_cuda_graph 参数能力检测结果，None 表示尚未检测
_CUDA_GRAPH_ARG_SUPPORTED: Optional[bool] = None


def _ultralytics_supports_cuda_graph_arg() -> bool:
    """当前安装的 ultralytics 是否认识 predict(use_cuda_graph=...) 参数。

    use_cuda_graph 是 8.3.89 之后才进入 DEFAULT_CONFIG_DICT 的配置项，而 requirements
    只约束了 ultralytics>=8.3.89，旧版本收到不认识的 predict kwarg 会在
    check_dict_alignment 里直接抛 TypeError，让每一帧推理都失败。这里按配置字典做一次
    能力检测（进程内缓存），支持才传该参数；不支持就退回旧版本自身的默认行为。
    """
    global _CUDA_GRAPH_ARG_SUPPORTED
    if _CUDA_GRAPH_ARG_SUPPORTED is not None:
        return _CUDA_GRAPH_ARG_SUPPORTED
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        _CUDA_GRAPH_ARG_SUPPORTED = 'use_cuda_graph' in DEFAULT_CFG_DICT
    except Exception:
        _CUDA_GRAPH_ARG_SUPPORTED = False
    if not _CUDA_GRAPH_ARG_SUPPORTED:
        LOGGER.warning("当前 ultralytics 版本不支持 use_cuda_graph 参数，"
                       "TensorRT CUDAGraph 无法通过该参数禁用，建议升级 ultralytics")
    return _CUDA_GRAPH_ARG_SUPPORTED

# 逐帧/逐检测目标的 [DEBUG] print 之前是无条件执行的纯 print，多摄像头同时布控时
# （N 路 × 每帧每个算法好几条 + 每个检测目标一条）会有明显但完全没必要的 stdout
# I/O + GIL 争抢开销。跟 config/config.yml 里 log.level 配的日志级别保持一致——
# 只有 level: DEBUG 时才打印，改成 INFO/WARNING/ERROR 就关掉，不需要额外的开关。
# LOGGER 是 logger.py 里已经按这份配置 setLevel 好的同一个 logger 实例，这里直接
# 复用它的级别判断（isEnabledFor），而不是自己再读一遍 config.yml 重复一份逻辑。
# 只在进程启动时算一次——运行期改 config.yml 不会立即生效，跟改 log 其它字段
# （文件路径、是否写文件等）一样需要重启服务，这跟原来用环境变量控制时的行为一致。
_DEBUG_FRAME = LOGGER.isEnabledFor(logging.DEBUG)


def _normalize_llm_api_server(api_server: str) -> str:
    """OpenAI-compatible endpoints usually accept the chat-completions route, not the
    bare /v1 root. Normalize a configured base URL into the actual completion URL and
    leave explicit chat/completions URLs unchanged.
    """
    if not api_server:
        return api_server

    trimmed = api_server.strip()
    if not trimmed:
        return trimmed

    parsed = urlsplit(trimmed)
    if not parsed.scheme or not parsed.netloc:
        return trimmed

    path = parsed.path.rstrip('/')
    if not path or path.lower() == '/v1':
        path = '/v1/chat/completions'
    elif 'chat/completions' in path.lower():
        return trimmed
    else:
        path = f"{path}/chat/completions"

    normalized = parsed._replace(path=path)
    return urlunsplit(normalized)


def _debug(msg: str):
    if _DEBUG_FRAME:
        LOGGER.debug(msg)

# 这些告警 type 是按周期汇总的统计结果，不代表检测到了异常/需要人工关注，通知
# golang 服务时走 info 而不是 alert，交给对方用于统计分析而不是触发告警流程——目前
# 没有 sub_type 属于这一类：CROSSSTAT 曾经在这里短暂走过 alert（level=0）以便落
# alert_log 供告警页/告警历史页展示人流量，但人流量统计不属于"需要人工关注的
# 事件"，跟告警列表混在一起既不必要也容易造成误解，所以 CROSSSTAT 的周期上报
# 现在完全不进 alerts、不落 alert_log，只写本地 _traffic_store（供 /v1/traffic/summary
# 单独查询）。
# 其余 type（STAY/LEAVE/AREA/FALL/CLIMB/FIGHT/MOTION/SLEEP/COUNT_EXCEED_MAX/
# COUNT_BELOW_MIN/CROSSCOUNT_ALARM/BASE）只有在真正触发阈值/异常条件时才会出现在
# alerts 里，属于需要告警的 alert
_INFO_ALERT_TYPES = set()

# 大模型核实（_verify_and_send_alert）用的线程池，跨所有布控共享（不是每个布控
# 各开各的）。之前是每条需要核实的告警各自起一个不受限的 threading.Thread——一旦
# 短时间内（比如巡检区域突然进来一群人，同一批目标各自的 alert_cooldown 差不多
# 同时到期）触发一堆告警，会瞬间起一堆线程同时打大模型 API，每个还各带一帧图片
# 占内存，没有任何上限。改成固定大小的线程池后，超出并发上限的核实任务会在池内
# 排队等，不会无限起线程；共享（而不是每个布控各自建一个池）是因为真正的资源
# 瓶颈是大模型 API 本身的并发/配额和这台设备的内存/网络，不是某一个布控内部的
# 并发，多个布控各自建池互相不知道对方，起不到限流作用。4 是经验值，具体多大
# 合适取决于大模型服务商的并发配额，需要的话可以调。
_LLM_VERIFICATION_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix='llm-verify')

# 注意：跨布控共享的全局 CUDA 推理锁 _cuda_infer_lock 不再在这里定义，而是定义在
# _state.py（见该文件注释），由 _advanced.py 和 _models.py 共同 import——这样模型
# 加载路径（_models.py）和推理调用路径（_advanced.py）用的是同一把锁，能在首次
# predict 触发 TensorRT CUDAGraph capture 时也串行化，避免
# "captures_underway.empty()" 断言。如果定义在这里，_models.py 反向 import
# _advanced 会造成循环依赖。

# 告警描述用的系统语言（zh/en）在 _system_lang 模块导入时就绪（直接读本地 config，
# 不再有后台刷新线程），这里无需启动钩子；_build_rule_based_description /
# _do_verify_and_send_alert 各自按需调用 _system_lang.get_language() 即可。


def _build_rule_based_description(alert_type: Optional[str], level: int,
                                   data: Dict[str, Any], lang: str) -> str:
    """没绑大模型核实的算法用这个兜底生成 data.description：纯规则拼接，不依赖任何
    外部服务，保证告警邮件/网页推送永远有一句人类可读的说明。lang 由 _system_lang
    模块周期性从 Go 拉取的系统语言配置决定（"zh"/"en"），不是 "zh" 的值一律按
    "en" 处理。level=0 是恢复通知，统一给出"已恢复正常"的措辞；level=1（或未显式
    给出，按故障处理）按 alert_type 分支给出包含关键阈值/测量值的描述（duration_
    thresh/rise_thresh 等阈值字段由 _behavior.py 在告警产生时一并写进 data，见各
    _analyze_* 方法），未知 alert_type 走最后的通用兜底，不会因为出现新 sub_type
    而报错或吐出空字符串。
    """
    zh = lang == 'zh'

    def g(key, default=''):
        return data.get(key, default)

    if level == 0:
        recovered_zh = {
            'STAY': '目标已离开监控区域，徘徊告警已恢复。',
            'LEAVE': '目标已返回监控区域，离岗告警已恢复。',
            'AREA': '目标已离开限制区域，告警已恢复。',
            'FALL': '人员已重新站起，摔倒告警已恢复。',
            'CLIMB': '目标已离开攀爬区域，告警已恢复。',
            'FIGHT': '打架行为已停止，告警已恢复。',
            'MOTION': '目标已恢复移动，静止告警已恢复。',
            'SLEEP': '目标已恢复活动，睡岗告警已恢复。',
            'FACERECOGNITION': '目标已离开画面，告警已恢复。',
            'BASE': '摄像头遮挡已消失，告警已恢复。',
        }
        recovered_en = {
            'STAY': 'Target has left the monitored area; the stay alert has recovered.',
            'LEAVE': 'Target has returned to the monitored area; the leave alert has recovered.',
            'AREA': 'Target has left the restricted area; alert has recovered.',
            'FALL': 'The person has stood back up; the fall alert has recovered.',
            'CLIMB': 'Target has left the climbing area; alert has recovered.',
            'FIGHT': 'Fighting behavior has stopped; alert has recovered.',
            'MOTION': 'Target has resumed movement; the stationary alert has recovered.',
            'SLEEP': 'Target is active again; the sleep alert has recovered.',
            'FACERECOGNITION': 'Target is no longer detected; alert has recovered.',
            'BASE': 'Camera view occlusion has cleared; alert has recovered.',
        }
        table = recovered_zh if zh else recovered_en
        if alert_type in table:
            return table[alert_type]
        return f"{alert_type} 告警已恢复。" if zh else f"{alert_type} alert has recovered."

    if alert_type == 'COUNT_EXCEED_MAX':
        count, max_count = g('count'), g('total_box_max_count')
        if isinstance(count, (int, float)) and isinstance(max_count, (int, float)):
            over = count - max_count
            return (f"当前人数为 {count} 人，超过设定的最大人数 {max_count} 人，超出 {over} 人。" if zh else
                    f"Current count is {count}, exceeding the configured maximum of {max_count} by {over}.")
        return "当前人数超过设定的最大人数。" if zh else "Current count exceeds the configured maximum."

    if alert_type == 'COUNT_BELOW_MIN':
        count, min_count = g('count'), g('total_box_min_count')
        if isinstance(count, (int, float)) and isinstance(min_count, (int, float)):
            under = min_count - count
            return (f"当前人数为 {count} 人，低于设定的最小人数 {min_count} 人，少 {under} 人。" if zh else
                    f"Current count is {count}, below the configured minimum of {min_count} by {under}.")
        return "当前人数低于设定的最小人数。" if zh else "Current count is below the configured minimum."

    if alert_type == 'STAY':
        duration, thresh = g('duration'), g('duration_thresh')
        return (f"目标在监控区域内停留 {duration}，超过设定阈值 {thresh} 秒。" if zh else
                f"Target has stayed in the monitored area for {duration}, exceeding the configured "
                f"threshold of {thresh}s.")

    if alert_type == 'LEAVE':
        duration, thresh = g('duration'), g('duration_thresh')
        return (f"目标离开监控区域已 {duration}，超过设定阈值 {thresh} 秒。" if zh else
                f"Target has been away from the monitored area for {duration}, exceeding the configured "
                f"threshold of {thresh}s.")

    if alert_type == 'AREA':
        # class_name 命中的可能是 PPE 分类结果（比如 "no_helmet"），也可能是车牌 OCR
        # 识别出的车牌号本身（_ocr_step 把识别文字同时写进 class_name 和 plate_number，
        # 复用同一套 violation_labels 匹配逻辑）；plate_color 是车牌场景独有的额外信息
        # （_classify_plate_color 识别出主色才会有，识别不出是 None），两者互不冲突，
        # 都有就一起展示，不是二选一。
        class_name = g('class_name', None)
        plate_color = g('plate_color', None)
        plate_color_label = None
        if plate_color:
            color_labels_zh = {'green': '绿牌', 'blue': '蓝牌', 'yellow': '黄牌',
                               'white': '白牌', 'black': '黑牌'}
            color_labels_en = {'green': 'green plate', 'blue': 'blue plate', 'yellow': 'yellow plate',
                               'white': 'white plate', 'black': 'black plate'}
            plate_color_label = (color_labels_zh if zh else color_labels_en).get(plate_color, plate_color)

        if class_name and plate_color_label:
            detail = f"{class_name}（{plate_color_label}）" if zh else f"{class_name} ({plate_color_label})"
        else:
            detail = class_name or plate_color_label

        if detail:
            return (f"目标进入限制区域，命中告警条件：{detail}。" if zh else
                    f"Target entered the restricted area matching the configured violation "
                    f"condition '{detail}'.")
        return "目标已进入限制区域。" if zh else "Target has entered the restricted area."

    if alert_type == 'FALL':
        duration = g('duration')
        return (f"检测到摔倒行为，人员已倒地 {duration}。" if zh else
                f"A fall has been detected; the person has been lying down for {duration}.")

    if alert_type == 'CLIMB':
        rise = g('rise')
        return (f"检测到攀爬行为，垂直上升幅度 {rise}。" if zh else
                f"Climbing behavior detected; vertical rise of {rise}.")

    if alert_type == 'FIGHT':
        duration = g('duration')
        return (f"检测到打架行为，持续 {duration}。" if zh else
                f"Fighting behavior detected between tracked targets, lasting {duration}.")

    if alert_type == 'CROSSCOUNT_ALARM':
        direction, count = g('direction'), g('count')
        max_for_dir = g('cc_up_max') if direction == 'up' else g('cc_down_max')
        return (f"{'顺行' if direction == 'up' else '逆行'}累计穿越数达到 {count}，超过设定阈值 "
                f"{max_for_dir}。" if zh else
                f"Cumulative {direction}-direction crossing count reached {count}, exceeding the "
                f"configured threshold of {max_for_dir}.")

    if alert_type == 'MOTION':
        duration, thresh = g('duration'), g('duration_thresh')
        return (f"目标静止不动已 {duration}，超过设定阈值 {thresh} 秒。" if zh else
                f"Target has remained stationary for {duration}, exceeding the configured "
                f"threshold of {thresh}s.")

    if alert_type == 'SLEEP':
        duration, thresh = g('duration'), g('duration_thresh')
        return (f"检测到疑似睡岗姿态，持续 {duration}，超过设定阈值 {thresh} 秒。" if zh else
                f"Sleeping/inactive posture detected for {duration}, exceeding the configured "
                f"threshold of {thresh}s.")

    if alert_type == 'FACERECOGNITION':
        name = g('name', '未知' if zh else 'Unknown')
        similarity = g('similarity', None)
        if similarity is not None:
            return (f"识别到人脸「{name}」，相似度 {similarity}。" if zh else
                    f"Recognized face '{name}' with similarity {similarity}.")
        return f"识别到人脸「{name}」。" if zh else f"Recognized face '{name}'."

    if alert_type == 'BASE':
        duration = g('duration')
        return (f"摄像头画面疑似被遮挡，持续 {duration}。" if zh else
                f"Camera view appears to be occluded for {duration}.")

    return f"{alert_type} 告警已触发。" if zh else f"{alert_type} alert triggered."


class AdvancedDetection:
    """Multi-step detection: detect -> classify -> behavior with support for multiple algorithms"""

    def __init__(self, detect_id: str, name: str, source: str,
                 camera_config: Dict, canvas_size: Optional[List],
                 detect_regions: Optional[List],
                 algorithm_configs: List[Dict], enabled: bool = True, alert_cooldown: int = 30,
                 save_alert_video: bool = True, save_video_path: Optional[str] = None,
                 pre_roll_seconds: float = 5.0, post_roll_seconds: float = 5.0):
        self.detect_id = detect_id
        self.name = name
        self.source = source
        self.camera_config = camera_config
        self.canvas_size = canvas_size       # [ref_w, ref_h] of the coordinate space
        self.detect_regions = detect_regions or []  # list of polygon point lists
        self.algorithm_configs = algorithm_configs
        self.enabled = enabled
        self.alert_cooldown = alert_cooldown
        self.save_alert_video = save_alert_video

        # Event-triggered alert clips: a rolling in-memory buffer of recent
        # (JPEG-encoded) frames is kept at all times; when an alert fires, the
        # buffer's contents (pre_roll_seconds of history) are dumped into a new
        # clip file, which then keeps recording live for post_roll_seconds after
        # the last alert frame. No continuous background recording happens —
        # clips only exist around actual alert events.
        self.save_video_path = save_video_path
        self.pre_roll_seconds = pre_roll_seconds
        self.post_roll_seconds = post_roll_seconds
        self._frame_buffer = deque()  # (timestamp, jpg_bytes), pruned to pre_roll_seconds
        self._clip_writer = None
        self._clip_filename = ""
        self._clip_path = ""
        self._clip_active_until = 0.0
        # 告警触发瞬间不要在主循环里一次性解码+写完整个前滚缓存，改为后续逐帧分批
        # 刷盘，避免把 WebRTC 推流线程卡住。
        self._clip_preload_jpegs = deque()
        self._clip_preload_batch_size = 8
        self._clip_live_write_batch_size = 6
        # 告警录像写盘完全放到后台线程，检测主线程只入队，避免磁盘 I/O 卡住 WebRTC。
        self._clip_write_queue = queue.Queue(maxsize=256)
        self._clip_io_lock = threading.Lock()
        self._clip_writer_stop = threading.Event()
        self._clip_writer_thread = None
        # 告警前滚缓冲不需要按输入帧率逐帧 JPEG 编码（CPU 代价很高），15fps 足以复盘
        # 且能让前滚段和告警后的帧率更接近，避免视频播放时出现帧跳跃感。
        self._frame_buffer_fps = 15.0
        self._frame_buffer_min_interval = 1.0 / self._frame_buffer_fps
        self._last_buffer_push_at = 0.0

        self._thread = None
        self.detect_stop = False
        self.detect_time = ""
        self.handle_time = ""

        self.track_id_counter = 0
        self.trackers = {}
        self.frame_size = (640, 480)

        # detect_regions 的遮罩（_get_region_mask）只跟 canvas_size/detect_regions/
        # 帧分辨率有关，这三者在检测运行期间都是静态的，缓存起来避免每帧都重新
        # np.zeros+fillPoly 一遍——见 _get_region_mask
        self._region_mask = None
        self._region_mask_shape = None

        # 车牌颜色多帧投票用的状态：每个 track_id 存最近几帧的颜色判定结果
        # （deque）+ 最后一次更新时间（用于清理不再活跃的 track_id，防止长时间
        # 运行后这个字典无限增长），见 _vote_plate_color/_ocr_step。跟
        # self.trackers（centroid 兜底追踪器专用）分开存，避免混用两套完全不同
        # 语义的状态。
        self._plate_color_history: Dict[int, Dict[str, Any]] = {}

        self._load_steps()

    def _ensure_clip_writer_worker(self):
        if self._clip_writer_thread is None or not self._clip_writer_thread.is_alive():
            self._clip_writer_stop.clear()
            self._clip_writer_thread = threading.Thread(
                target=self._clip_writer_worker_loop,
                name=f"clip-writer-{self.detect_id}",
                daemon=True,
            )
            self._clip_writer_thread.start()

    def _stop_clip_writer_worker(self):
        self._clip_writer_stop.set()

    def _clip_writer_worker_loop(self):
        while not self._clip_writer_stop.is_set():
            try:
                frame = self._clip_write_queue.get(timeout=0.05)
            except queue.Empty:
                # 队列空闲时不主动刷前滚——前滚只在有 live 帧要写时随同一批刷掉，
                # 保证前滚不会因为空闲被拖到 live 帧之后（那样反而打乱顺序）。
                continue

            frames = [frame]
            while len(frames) < self._clip_live_write_batch_size:
                try:
                    frames.append(self._clip_write_queue.get_nowait())
                except queue.Empty:
                    break

            with self._clip_io_lock:
                if self._clip_writer is not None:
                    # 前滚帧必须整体先于 live 帧写完：之前每批只刷 8 帧前滚就穿插写
                    # 6 帧 live，导致旧的前滚帧夹在新 live 帧之间、告警触发帧同时出现
                    # 在前滚段和 live 段，回放时时间轴来回跳、画面不连贯、同一帧在视频
                    # 中间反复出现。这里一次把剩余前滚 JPEG 全部刷盘（一次性解码，工作
                    # 量就是前滚总帧数，发生在后台线程不阻塞检测主循环；live 帧暂存在
                    # 队列里不会丢），再写这批 live 帧，保证前滚在前、live 在后。
                    self._flush_alert_clip_preload_locked(flush_all=True)
                    for frame_item in frames:
                        self._clip_writer.write(frame_item)

            for _ in frames:
                self._clip_write_queue.task_done()

    def _enqueue_alert_clip_frame(self, frame: np.ndarray):
        if frame is None:
            return
        frame_copy = np.ascontiguousarray(frame).copy()
        try:
            # 后台写盘线程短时来不及时，主线程最多等 30ms 给写线程追上，避免频繁硬丢帧。
            self._clip_write_queue.put(frame_copy, timeout=0.03)
        except queue.Full:
            if _DEBUG_FRAME:
                _debug(f"[{self.detect_id}] clip write queue full; dropping newest frame")

    def _load_steps(self):
        _debug(f"_load_steps: starting, {len(self.algorithm_configs)} algorithm(s)")
        self.algorithm_list = []
        # 同一个 algo_id 在 algorithms 配置里出现两次时，如果不去重会创建两个完全独立的
        # BehaviorAnalyzer 实例（各自维护自己的 trackers/alert_sent 状态），对同一个目标
        # 同一帧各自独立判断、各自独立触发阈值，导致同一次事件被上报两次——之前 data 里
        # 出现过两条 algo_id/type/time 都一样的重复告警，根源就是这里没有去重。
        # 只对"显式配置了 id 且重复"的情况去重；没配 id 时统一退化成占位符 'default'，
        # 属于另一种配置缺失场景，这里不动它，避免误伤本来就允许多个匿名算法的用法。
        seen_algo_ids = set()
        for algo_config in self.algorithm_configs:
            algo_id = algo_config.get('id', 'default')
            if algo_id != 'default' and algo_id in seen_algo_ids:
                print(f"[WARN] _load_steps: algo_id={algo_id} 在 algorithms 配置里重复出现，"
                      f"已跳过这个重复项，避免同一个目标的同一次告警被重复上报")
                continue
            seen_algo_ids.add(algo_id)

            steps = algo_config.get('steps', [])
            _debug(f"_load_steps: algo_id={algo_id}, {len(steps)} step(s)")

            # llm：跟 steps 平级的大模型核实配置（apiServer/apiKey/model/timeout/
            # systemPrompt），由 go 端把 llm_config 表的连接配置和 business algorithm
            # 这一层绑定的 prompt 合并好之后一起下发。没配置（没绑大模型）就是 None，
            # _handle_alerts 那边看到 None 就跳过核实，直接照旧发送告警，行为不变。
            llm_config = algo_config.get('llm')

            algo_data = {
                'id': algo_id,
                'steps': steps,
                'models': {},
                'behavior_analyzer': None,
                'deepsort_tracker': None,
                # 跳帧检测（detection step 的 params 里配 skip_frame=N）用到的状态：
                # 每 N 帧才真正跑一次检测模型推理，中间帧直接复用上一次的检测结果
                'frame_counter': 0,
                'cached_detections': [],
                # 当前帧的 detection 是否来自缓存。skip_frame 跳过模型时，缓存里的
                # detection dict 已经在上一次 feature 步骤被写入 DeepSort track_id，
                # 后续不能再对同一批框重复执行一次昂贵的 ReID CNN。
                'detection_reused': False,
                'llm_config': llm_config,
                # detection.labels 占位符用的目标类别列表——用配置的候选标签而不是
                # "这一帧实际检测到的类别"，因为核实是异步发生的，等大模型真正调用
                # 的时候这一帧早就翻篇了，没法再回头去查当时具体检测到了什么
                'detection_labels': next(
                    (s.get('labels', []) for s in steps if s['type'] == STEP_DETECTION), []
                ),
                # 只打印一次该算法实际使用的推理设备，避免每帧刷日志。
                'gpu_usage_logged': False,
            }

            for step in steps:
                step_type = step['type']
                if step_type in [STEP_DETECTION, STEP_CLASSIFY]:
                    _debug(f"_load_steps: loading model for step type={step_type}, weight={step.get('weight', 'unknown')}")
                    try:
                        algo_data['models'][step_type] = model_loader.get_model(step)
                        _debug(f"_load_steps: model loaded successfully for {step_type}")
                    except Exception as e:
                        # 一个算法里某个模型加载失败，不能让整个 /v1/detect 请求（里面还有其它
                        # 独立的算法）跟着一起崩掉——_detect_step/_classify_step 在 model 为 None
                        # 时都已经是直接跳过、返回空结果，这里只需要把失败的这个 step 标成 None
                        print(f"[WARN] _load_steps: failed to load {step_type} model for {algo_id} ({e});"
                              f" this step will be skipped, other algorithms are unaffected")
                        import traceback
                        traceback.print_exc()
                        algo_data['models'][step_type] = None
                elif step_type == STEP_FEATURE:
                    feature_framework = str(step.get('framework', 'deepsort')).lower()
                    _debug(f"_load_steps: loading feature model for {algo_id}, "
                           f"framework={feature_framework}, weight={step.get('weight', 'unknown')}")
                    try:
                        algo_data['models'][STEP_FEATURE] = model_loader.get_model(step)
                        if feature_framework == 'deepsort':
                            feature_params = parse_params_string(step.get('params', {}))
                            algo_data['draw_trajectory'] = bool(feature_params.get('draw_trajectory', 0))
                            algo_data['trail_length'] = int(feature_params.get('trail_length', 30))
                            algo_data['deepsort_tracker'] = DeepSortTracker(
                                max_age=feature_params.get('max_age', 30),
                                n_init=feature_params.get('n_init', 3),
                                max_cosine_distance=feature_params.get('max_cosine_distance', 0.3),
                                max_iou_distance=feature_params.get('max_iou_distance', 0.7),
                                trail_length=algo_data['trail_length']
                            )
                            _debug(f"_load_steps: DeepSort tracker ready for {algo_id}")
                        else:
                            # paddleocr 等非跟踪类 framework 不需要 DeepSortTracker
                            _debug(f"_load_steps: {feature_framework} model ready for {algo_id}")
                    except Exception as e:
                        print(f"[WARN] _load_steps: failed to load feature model ({e});"
                              f" {algo_id} will fall back to centroid tracking / skip this step")
                        import traceback
                        traceback.print_exc()
                        algo_data['models'][STEP_FEATURE] = None
                        algo_data['deepsort_tracker'] = None

            for step in steps:
                if step['type'] == STEP_BEHAVIOR:
                    _debug(f"_load_steps: creating behavior analyzer, subType={step.get('subType', 'STAY')}")
                    # alert_interval 单位为秒
                    alert_interval = algo_config.get('alert_interval', self.alert_cooldown)
                    # FACERECOGNITION 需要 insightface 的模型目录来给人脸库参考照片算特征
                    # 向量：跟 detection 步骤这个算法用的是同一套 buffalo_l 权重，直接复用
                    # 已经上传好的 weight 路径，不用另外配置/猜测模型在磁盘上的位置
                    insightface_weight = next(
                        (s.get('weight') for s in steps
                         if s['type'] == STEP_DETECTION and str(s.get('framework', '')).lower() == 'insightface'),
                        None
                    )
                    algo_data['behavior_analyzer'] = BehaviorAnalyzer(
                        step.get('subType', 'STAY'),
                        step.get('params', {}),
                        self.canvas_size,
                        self.detect_regions,
                        self.frame_size,
                        alert_interval,
                        insightface_weight=insightface_weight
                    )
                    break

            self.algorithm_list.append(algo_data)
        _debug(f"_load_steps: completed, {len(self.algorithm_list)} algorithm(s) loaded")

    def start(self, tp: str = 'rtsp'):
        _debug(f"Starting detection thread for {self.detect_id}")
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run_detection,
                kwargs={'tp': tp},
                daemon=True
            )
            self._thread.start()
            _debug(f"Detection thread started for {self.detect_id}")
        else:
            LOGGER.info("Detection thread is already running.")

    def stop(self, join: bool = False, join_timeout: float = 12.0):
        """置位 detect_stop，让检测线程在下一个循环检查点退出。

        join=False（默认）时只置标志立即返回，沿用原来的 fire-and-forget
        语义——shutdown_all 和不需要等退出的调用方继续走这条路，daemon
        线程在进程退出时自然结束，不拖慢关停。

        join=True 时同步等待检测线程真正退出：线程的 finally 会把自己从
        detection_map 里 pop 掉，所以 join 返回后 map 一定是清的，紧接着
        调 create_advanced_detection 才能重建实例、让新的 params（比如
        cc_up_max/cc_down_max）真正生效——否则 first-write-wins 会直接
        返回还在 map 里的旧实例，新 params 被整个丢弃（这正是"改了阈值
        但检测/告警还用旧值"的根因）。join_timeout 兜底：摄像头取流卡住
        时 frame_queue.get 最长阻塞 10s，给 12s 通常足够线程自然退出；
        超时仍未退出就强制从 map 里移除本实例，让新实例能接管（旧线程
        仍是 daemon、会在下一个检查点自行退出，不会阻塞进程退出）。
        """
        self.detect_stop = True
        if not join:
            return
        thread = self._thread
        # thread 已为 None（从未 start 或已退出）、或是当前线程自身（避免
        # 检测线程内部调 stop 造成自 join 死锁）时都没有可等的，直接返回。
        if thread is None or not thread.is_alive() or thread is threading.current_thread():
            return
        thread.join(timeout=join_timeout)
        if thread.is_alive():
            print(f"[WARN] stop: detection thread for {self.detect_id} did not exit "
                  f"within {join_timeout}s; forcing removal from detection_map so the "
                  f"new /v1/detect config can take over (old daemon thread will exit on "
                  f"its own at the next loop check)")
            # 只在 map 里仍然指向本实例时才 pop，避免把并发 /v1/detect 已经
            # 新建并注册的另一个实例误删。
            with detection_map_lock:
                if detection_map.get(self.detect_id) is self:
                    detection_map.pop(self.detect_id, None)

    def _run_detection(self, tp: str = 'rtsp'):
        _debug(f"_run_detection started for {self.detect_id}, source: {self.source}")
        camera_reader, frame_queue = subscribe_camera_reader(self.source, self.detect_id)
        _debug("subscribed, waiting for frames...")

        save_dir = Path(self.save_video_path) if self.save_video_path else Path("../../runs/detect") / self.name
        save_dir.mkdir(parents=True, exist_ok=True)

        detect_start_time = datetime.now()
        hearbeat_start_time = datetime.now()
        frame_initialized = False
        frame_count = 0

        # 检测线程启动后立即发送一次心跳，表示检测已开始正常运行
        notify.push_deployment_heartbeat_msg(self.detect_id)

        try:
            while True:
                stime = time.time()
                try:
                    frame = frame_queue.get(timeout=10)
                    if frame_count == 0:
                        _debug(f"First frame received, shape: {frame.shape}")
                    frame_count += 1
                except queue.Empty:
                    if self.detect_stop:
                        break
                    _debug(f"Queue empty, detect_stop={self.detect_stop}")
                    continue

                if self.detect_stop:
                    _debug("Detect stop requested")
                    break

                if not frame_initialized:
                    h, w = frame.shape[:2]
                    self.frame_size = (w, h)
                    _debug(f"Frame size initialized: {w}x{h}")
                    for algo in self.algorithm_list:
                        if algo['behavior_analyzer']:
                            algo['behavior_analyzer'].frame_size = self.frame_size
                            algo['behavior_analyzer'].region_polygons = algo['behavior_analyzer']._build_region_polygons()
                            algo['behavior_analyzer'].cross_line = algo['behavior_analyzer']._build_cross_line()
                    frame_initialized = True

                # 单帧处理/渲染/告警任何一步出异常（比如配置里传了不合法的参数值、模型
                # 推理临时报错），都只应该跳过这一帧，不能让整个检测线程直接崩掉——之前
                # 这里没有 try/except，一次异常就会导致该 detect_id 的检测永久停止，且
                # detection_map 里的记录被清掉，/v1/detect/monitor 和 /v1/detect/stop
                # 都找不到它，用户完全不知道发生了什么，只能重新调 /v1/detect 才能恢复。
                try:
                    frame_result = self._process_frame(frame)

                    self.handle_time = f"{time.time() - stime:.4f}"

                    has_live_subscribers = webrtc.has_tracks(self.detect_id)
                    has_alerts = bool(frame_result['alerts'])
                    # 空闲态（无订阅、无告警、未在写告警片段）跳过整帧绘制，降低 CPU 占用。
                    need_annotated = has_live_subscribers or has_alerts or (self._clip_writer is not None)
                    annotated_frame = self._draw_results(frame, frame_result) if need_annotated else frame

                    now = time.time()
                    clip_filename = ""

                    # 先推给 WebRTC：录像相关的磁盘 I/O 和 JPEG 解码即使偶尔抖动，也不
                    # 影响直播链路先拿到这一帧，避免"触发告警即画面卡住"。
                    if has_live_subscribers:
                        webrtc.put_msg_to_tracks(self.detect_id, annotated_frame)

                    if self.save_alert_video:
                        # 前滚缓存保留原始帧即可，避免空闲时也做昂贵的文本绘制。
                        self._update_frame_buffer(frame, now)
                        if frame_result['alerts'] and self._clip_writer is None:
                            self._start_alert_clip(save_dir, now)
                        if frame_result['alerts']:
                            self._clip_active_until = now + self.post_roll_seconds
                        if self._clip_writer is not None:
                            if not need_annotated:
                                annotated_frame = self._draw_results(frame, frame_result)
                            self._enqueue_alert_clip_frame(annotated_frame)
                            if now >= self._clip_active_until:
                                self._finalize_alert_clip()
                        clip_filename = self._clip_filename

                    if frame_result['alerts']:
                        self._dispatch_alerts(frame_result['alerts'], annotated_frame, clip_filename)
                except Exception as e:
                    print(f"[WARN] _run_detection: frame processing failed for {self.detect_id} ({e}); skipping this frame")
                    import traceback
                    traceback.print_exc()
                    continue

                hearbeat_report_time = datetime.now()
                if is_timestamp_more_than_second(
                        int(hearbeat_report_time.timestamp()),
                        int(hearbeat_start_time.timestamp()), 30):
                    hearbeat_start_time = hearbeat_report_time
                    notify.push_deployment_heartbeat_msg(self.detect_id)

        finally:
            camera_reader.unsubscribe(self.detect_id)
            self._finalize_alert_clip()
            self._stop_clip_writer_worker()
            self._thread = None
            webrtc.delete_tracks(self.detect_id)
            detection_map.pop(self.detect_id, None)

    def _update_frame_buffer(self, frame: np.ndarray, now: float):
        """Keep a rolling pre_roll_seconds window of recent frames, JPEG-encoded
        to keep the memory footprint reasonable (raw frames would be 10-20x
        larger for the same duration)."""
        # 对前滚缓存做采样，避免每帧都做一次 JPEG 编码把 CPU 吃满。
        if now - self._last_buffer_push_at < self._frame_buffer_min_interval:
            return
        success, encoded = cv2.imencode('.jpg', frame)
        if success:
            self._frame_buffer.append((now, encoded.tobytes()))
            self._last_buffer_push_at = now
        while self._frame_buffer and now - self._frame_buffer[0][0] > self.pre_roll_seconds:
            self._frame_buffer.popleft()

    def _start_alert_clip(self, save_dir: Path, now: float):
        """Open a new clip file and immediately dump the current pre-roll buffer
        into it (frames from before this alert), so the clip includes the
        lead-up to the event, not just what comes after it."""
        time_str = datetime.fromtimestamp(now).strftime("%y-%m-%d-%H-%M-%S")
        save_path = str(save_dir / time_str) + ".mp4"
        self._clip_filename = Path(time_str).with_suffix(".mp4").name
        self._clip_path = save_path

        buffered = list(self._frame_buffer)
        if len(buffered) >= 2:
            elapsed = buffered[-1][0] - buffered[0][0]
            fps = (len(buffered) - 1) / elapsed if elapsed > 0 else 15.0
        else:
            fps = 15.0
        fps = max(5.0, min(fps, 60.0))

        w, h = self.frame_size
        self._ensure_clip_writer_worker()
        with self._clip_io_lock:
            self._clip_writer = cv2.VideoWriter(
                save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self._clip_writer.isOpened():
                LOGGER.error(f"[{self.detect_id}] Failed to open alert clip writer at {save_path}")
                return

            # 仅缓存前滚 JPEG，后续由后台 writer 线程分批解码写入。
            self._clip_preload_jpegs = deque(jpg for _, jpg in buffered)

    def _flush_alert_clip_preload_locked(self, flush_all: bool = False):
        if self._clip_writer is None or not self._clip_preload_jpegs:
            return

        batch_size = len(self._clip_preload_jpegs) if flush_all else self._clip_preload_batch_size
        n = 0
        while self._clip_preload_jpegs and n < batch_size:
            jpg_bytes = self._clip_preload_jpegs.popleft()
            img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self._clip_writer.write(img)
            n += 1

    def _finalize_alert_clip(self):
        clip_path = ""
        with self._clip_io_lock:
            has_writer = self._clip_writer is not None
        if not has_writer:
            return

        # 先等待后台写盘队列消费完，避免释放 writer 后把尾帧直接丢掉。
        self._clip_write_queue.join()

        with self._clip_io_lock:
            if self._clip_writer is None:
                return
            self._flush_alert_clip_preload_locked(flush_all=True)

            # 兜底再清一次：把 worker 尚未来得及 get() 的队列帧直接写完。
            while True:
                try:
                    frame = self._clip_write_queue.get_nowait()
                except queue.Empty:
                    break
                self._clip_writer.write(frame)
                self._clip_write_queue.task_done()

            self._clip_writer.release()
            self._clip_writer = None
            self._clip_preload_jpegs.clear()
            clip_path = self._clip_path

        # cv2.VideoWriter 只能写 mp4v（浏览器 <video> 播不了），异步转码成 H.264
        # （+faststart，支持边下边播），不会阻塞检测主循环；找不到 ffmpeg 就原样
        # 保留 mp4v 文件。告警剪辑固定用 H.264：相比 H.265 浏览器 <video> 标签原生
        # 能播（H.265 只有 Safari 支持），前端可以在线预览而不必强制下载。
        transcode_video_async(clip_path, codec='h264')

    def _apply_cached_region_mask(self, frame: np.ndarray) -> np.ndarray:
        """跟 _utils._apply_detect_region 效果完全一样，唯一区别是遮罩本身会缓存——
        canvas_size/detect_regions 在一次检测运行期间是静态配置，帧分辨率通常也不变，
        每帧都重新 np.zeros+fillPoly 生成同一张遮罩纯属浪费，多摄像头同时跑的时候
        这份浪费会跟着摄像头数线性放大。

        少于 3 个点的"区域"（比如 CROSSCOUNT/CROSSSTAT 专用的两点计数线）不构成
        有实际面积的区域，不能拿来当检测范围遮罩——cv2.fillPoly 对 2 个点只会
        画出一条近乎零面积的细线，遮罩出来会把这条线以外的画面全部涂黑，检测器
        因此几乎看不到任何画面内容（表现为无论怎么调检测阈值/模型都测不到人）。
        这里按点数过滤掉这类线状配置，只用真正有面积的区域（>=3 个点）裁剪检测
        范围；如果配置的 detect_regions 全部是这种线，就视为没配遮罩区域，检测
        仍然看整个画面。线状点本身不受影响，会原样传给 BehaviorAnalyzer 用于
        穿线判断。"""
        real_regions = [r for r in self.detect_regions if len(r) >= 3]
        if not self.canvas_size or not real_regions or len(self.canvas_size) != 2:
            # 下游推理、分类裁剪和绘制都不会原地修改 input_frame；没有有效多边形时
            # 直接复用原帧，避免每帧复制一整张 1080p BGR 图。Jetson 上即使已经硬解，
            # 这次 CPU 内存带宽开销仍然存在，而且会随摄像头路数线性增加。
            return frame

        frame_shape = frame.shape[:2]
        if self._region_mask is None or self._region_mask_shape != frame_shape:
            h, w = frame_shape
            ref_w, ref_h = self.canvas_size
            mask = np.zeros((h, w), dtype=np.uint8)
            for region_pts in real_regions:
                pts = np.array(
                    [[int(p[0] / ref_w * w), int(p[1] / ref_h * h)] for p in region_pts],
                    dtype=np.int32
                )
                cv2.fillPoly(mask, [pts], 255)
            self._region_mask = mask
            self._region_mask_shape = frame_shape

        return cv2.bitwise_and(frame, frame, mask=self._region_mask)

    def _process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        start_time = time.time()

        result = {
            'detections': [],
            'classifications': [],
            'behaviors': [],
            'alerts': []
        }

        input_frame = self._apply_cached_region_mask(frame)

        for algo in self.algorithm_list:
            algo_id = algo['id']
            steps = algo['steps']

            algo_detections = []
            algo_classifications = []

            for step in steps:
                step_type = step['type']

                if step_type == STEP_DETECTION:
                    detections = self._detect_step(input_frame, step, algo['models'], algo)
                    algo_detections = detections
                    result['detections'].extend(detections)

                elif step_type == STEP_CLASSIFY and algo_detections:
                    if _DEBUG_FRAME:
                        _debug(f"Running classify step for {algo_id}")
                    classifications = self._classify_step(frame, algo_detections, step, algo['models'])
                    algo_classifications = classifications
                    result['classifications'].extend(classifications)
                    if _DEBUG_FRAME:
                        _debug(f"Classify step for {algo_id} found {len(classifications)} classifications")

                elif step_type == STEP_FEATURE and algo_detections:
                    # 用原始帧（而非按检测区域遮罩后的 input_frame）裁剪，避免外观特征被区域外的黑色遮罩污染
                    step_framework = str(step.get('framework', 'deepsort')).lower()
                    if step_framework == 'paddleocr':
                        if _DEBUG_FRAME:
                            _debug(f"Running OCR step for {algo_id}")
                        ocr_results = self._ocr_step(frame, algo_detections, algo['models'].get(STEP_FEATURE))
                        algo_classifications = algo_classifications + ocr_results
                        result['classifications'].extend(ocr_results)
                        if _DEBUG_FRAME:
                            _debug(f"OCR step for {algo_id} recognized {len(ocr_results)} text region(s)")
                    else:
                        # detection 跳帧时复用的是上一次的同一批 detection dict；其中
                        # track_id 已被上一次 DeepSort 原地更新。直接沿用即可，不再对
                        # 当前新画面中的相同旧框重复裁剪和运行 ReID 卷积网络。
                        if not algo.get('detection_reused', False):
                            self._feature_step(frame, algo_detections,
                                               algo['models'].get(STEP_FEATURE), algo['deepsort_tracker'])
                        if algo.get('draw_trajectory') and algo['deepsort_tracker']:
                            result.setdefault('trails', []).extend([
                                {'track_id': t.track_id, 'points': list(t.trail)}
                                for t in algo['deepsort_tracker'].tracks
                                if t.is_confirmed() and len(t.trail) >= 2
                            ])

                elif step_type == STEP_BEHAVIOR:
                    # 即使本帧没有检测到任何目标(algo_detections 为空)也要运行，
                    # 否则目标彻底消失时 LEAVE 计时无法推进
                    behaviors = self._behavior_step(algo_detections, algo_classifications,
                                                    algo['behavior_analyzer'], algo_id, frame, result)
                    result['behaviors'].extend(behaviors)
                    if behaviors:
                        result['alerts'].extend(behaviors)

        self.detect_time = f"{time.time() - start_time:.4f}"
        return result

    def _detect_step(self, frame: np.ndarray, step_config: Dict, models: Dict,
                      algo: Optional[Dict] = None) -> List[Dict]:
        model = models.get(STEP_DETECTION)
        if model is None:
            _debug("Detection model is None!")
            return []

        # framework=insightface 走完全不同的检测+关键点对齐+特征提取一体化调用，
        # 跟下面通用的 YOLO predict 分支不是一回事，模型本身也是 {"model":..., "type":...}
        # 这种 dict 形状（跟 classify/feature 步骤一致），不是裸的 YOLO 对象
        if isinstance(model, dict) and model.get('type') == 'insightface':
            return self._face_detect_step(frame, model, step_config)

        target_labels = step_config.get('labels', [])

        # 解析 detection params 参数
        detect_params = parse_params_string(step_config.get('params', {}))
        width = detect_params.get('width', 640)
        height = detect_params.get('height', 640)
        nms_threshold = detect_params.get('nms_threshold', 0.5)
        score_threshold = detect_params.get('score_threshold', 0.5)
        device = step_config.get('device', 'cpu')

        # 跳帧检测：params 里配 skip_frame=N（N>1）表示每 N 帧才真正跑一次检测模型推理，
        # 中间的 N-1 帧直接复用上一次的检测结果——在算力有限的设备上用检测时效性换取
        # 更高的整体处理帧率。skip_frame<=1（含未配置，默认值 1）表示不跳帧，逐帧检测，
        # 跟原有行为完全一致。frame_counter/cached_detections 状态挂在 algo 字典上，
        # 按 algo_id 独立计数，互不影响。
        skip_frame = detect_params.get('skip_frame', 1)
        if algo is not None:
            algo['detection_reused'] = False
        if algo is not None and isinstance(skip_frame, (int, float)) and skip_frame > 1:
            skip_frame = int(skip_frame)
            algo['frame_counter'] = algo.get('frame_counter', 0) + 1
            if algo['frame_counter'] % skip_frame != 1:
                cached = algo.get('cached_detections', [])
                algo['detection_reused'] = True
                if _DEBUG_FRAME:
                          _debug(f"Detection step skipped (frame_counter={algo['frame_counter']}, "
                              f"skip_frame={skip_frame}), reusing {len(cached)} cached detection(s)")
                return cached

        # imgsz: YOLO 输入尺寸
        imgsz = width if width == height else (height, width)

        # conf/iou 必须落在 [0,1]，否则 ultralytics 会直接抛 ValueError 崩掉整个检测线程
        # （出现过配置里带 nms_threshold=-0.5 这种无意义占位值导致的崩溃）。这里做一次
        # 防御性校验，值不合法就忽略、退回 ultralytics 自己的默认值，而不是原样传下去崩溃。
        conf = score_threshold if isinstance(score_threshold, (int, float)) and 0.0 <= score_threshold <= 1.0 else 0.5
        if conf != score_threshold:
            print(f"[WARN] score_threshold={score_threshold} 超出合法范围 [0,1]，已忽略并使用默认值 {conf}")

        # YOLO predict 参数
        device_str = str(device).strip().lower()
        if device_str == 'cpu':
            predict_device = 'cpu'
        elif device_str in ('gpu', 'cuda'):
            predict_device = 0
        elif device_str.startswith('cuda:'):
            # ultralytics 支持 "cuda:0" 这类写法，按配置原样传递
            predict_device = device_str
        elif device_str.isdigit():
            # 兼容配置直接写 "0"/"1" 的情况
            predict_device = int(device_str)
        else:
            # 无法识别时退回默认 GPU 0（可用）
            predict_device = 0

        if algo is not None and not algo.get('gpu_usage_logged', False):
            using_gpu = predict_device != 'cpu' and torch.cuda.is_available()
            msg = (
                f"[{self.detect_id}] algo_id={algo.get('id')} detection device resolved: "
                f"config_device={device!r}, predict_device={predict_device!r}, "
                f"using_gpu={using_gpu}, cuda_available={torch.cuda.is_available()}"
            )
            LOGGER.info(msg)
            algo['gpu_usage_logged'] = True

        predict_kwargs = {
            'conf': conf,
            'imgsz': imgsz,
            'verbose': False,
            'device': predict_device
        }

        # 配置的 labels 原来只在 NMS 完成后过滤，所有无关类别仍会进入 Ultralytics
        # 后处理。首次推理后可从 Results.names 得到稳定的类别编号；从第二帧开始把
        # classes 下推给 Ultralytics，尽早剔除无关类别，降低多类别模型的 NMS CPU
        # 开销。原生 yolov5/Ascend 是项目自己的 predict 包装器，暂不传这个参数，
        # 保持其公开签名和行为不变；TensorRT/PyTorch/OpenVINO 的 Ultralytics 后端
        # 均支持 classes。标签为空或配置标签不在模型 names 中时不传，兼容旧配置。
        framework = str(step_config.get('framework', 'yolov11')).lower()
        engine = str(step_config.get('engine', 'pytorch')).lower()
        uses_ultralytics_predictor = framework != 'yolov5' and engine != 'ascend'
        if uses_ultralytics_predictor and algo is not None:
            target_class_ids = algo.get('target_class_ids')
            if target_class_ids:
                predict_kwargs['classes'] = target_class_ids
        # iou: NMS 阈值，同样需要落在 [0,1]，不合法就不传，让 ultralytics 用自己的默认值
        if isinstance(nms_threshold, (int, float)) and 0.0 <= nms_threshold <= 1.0:
            predict_kwargs['iou'] = nms_threshold
        elif nms_threshold is not None:
            pass

        # TensorRT 后端显式关闭 CUDA Graph：ultralytics 首次 predict 时会用 torch.cuda.graph
        # 把推理捕获成图，之后每帧 graph.replay() 要求显存分配序列与捕获时完全一致。同进程
        # 多个 engine 各自建图、predictor 重新 setup_source 等都会在捕获区域之外改动 graph
        # 内存池状态，replay 时抛
        # "Offset increment outside graph capture encountered unexpectedly."，而且图一旦
        # 损坏后续每帧都会持续失败。_cuda_infer_lock 只能串行化、防不了跨模型的池状态污染，
        # 支持 predict 开关的版本在这里显式禁用；直接在 load_model() 内捕获的
        # TensorRTBackend 由 _models.py 在创建后端实例前处理。
        if engine == 'tensorrt' and _ultralytics_supports_cuda_graph_arg():
            predict_kwargs['use_cuda_graph'] = False

        # CUDA 后端（TensorRT/PyTorch-GPU）走全局 _cuda_infer_lock 串行化：ModelLoader
        # 把模型实例跨布控全局缓存复用，多路布控并发 predict 时 TensorRT 内部的
        # torch.cuda.CUDAGraph.replay() 会并发动 CUDACachingAllocator 的 capture 跟踪，
        # 触发 "captures_underway.empty()" 内部断言把进程整个崩掉。CPU predict 不上锁，
        # 保留多核并行；CUDA 路径上锁——单 GPU 上多个 CUDA stream 本就是来回切换而非
        # 真并行，全局串行化在边缘硬件上不损失真实吞吐，单布控时锁无竞争零开销。
        using_cuda = predict_device != 'cpu' and torch.cuda.is_available()
        if using_cuda:
            with _cuda_infer_lock:
                results = model.predict(frame, **predict_kwargs)
        else:
            results = model.predict(frame, **predict_kwargs)
        detections = []

        # 第一次真实推理时建立 label -> class id 缓存，后续帧即可在 predict/NMS 阶段
        # 使用 classes。缓存挂在 algo 上，不在逐帧热路径重复扫描 names。
        if (uses_ultralytics_predictor and target_labels and algo is not None
                and 'target_class_ids' not in algo and results):
            result_names = results[0].names
            name_items = (result_names.items() if isinstance(result_names, dict)
                          else enumerate(result_names))
            target_label_set = set(target_labels)
            target_class_ids = [int(class_id) for class_id, class_name in name_items
                                if class_name in target_label_set]
            # 用空元组标记“已经解析过但没有匹配项”；不把空列表传给 Ultralytics，
            # 继续沿用后面的名称过滤，避免不同版本对 classes=[] 的语义差异。
            algo['target_class_ids'] = tuple(target_class_ids)
            if not target_class_ids and not algo.get('target_class_warning_logged', False):
                LOGGER.warning(
                    f"[{self.detect_id}] algo_id={algo.get('id')} 配置 labels={target_labels!r} "
                    f"未匹配模型类别 names={result_names!r}，未启用 classes 前置过滤"
                )
                algo['target_class_warning_logged'] = True

        # task="obb"（旋转框，framework=yolov11-obb）的输出在 results[0].obb 而不是
        # results[0].boxes（results[0].boxes 对 obb 任务是 None）——跟 detect/pose/
        # segment 三种任务是完全不同的属性，要单独取。obb.xyxyxyxy 是旋转矩形的 4 个
        # 角点 (N,4,2)；这里直接取角点集合的外接矩形（min/max）转成 [x1,y1,x2,y2]，而
        # 不是保留真实的旋转框——整条下游流水线（BehaviorAnalyzer 的宽高比/区域判断、
        # DeepSort、画框）都是按轴对齐框设计的，没有旋转框的几何支持，硬接入要重写
        # 大量下游逻辑。外接矩形会比真实旋转框偏大（尤其目标本身倾斜角度大时，比如
        # 斜着停的车），但至少能让 obb 模型先接入现有流程，好过完全不支持。
        if results[0].obb is not None and len(results[0].obb) > 0:
            corners = results[0].obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
            boxes = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)  # (N, 4)
            confidences = results[0].obb.conf.cpu().numpy()
            class_ids = results[0].obb.cls.cpu().numpy().astype(int)
            class_names = results[0].names
            keypoints_data = None
        elif results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            class_names = results[0].names

            # framework 是 yolov11-pose 之类的姿态模型时，results[0].keypoints 才不是
            # None；形状 (N, 17, 3)，跟 boxes 按检测顺序一一对应（Ultralytics 保证）。
            # 挂到每个检测结果上绘制骨架，也供 BehaviorAnalyzer 里 FALL/CLIMB/FIGHT/MOTION/SLEEP
            # 做更精确的姿态判断，没有姿态模型时这里就是 None，行为分析会自动退回纯框判断。
            # segment（framework=yolov11-seg）任务同样走这个分支——boxes/conf/cls 跟
            # detect 任务格式一样，只是这里没有处理 results[0].masks（分割掩膜），下游
            # 目前没有基于掩膜的逻辑，暂不需要。
            keypoints_data = None
            if results[0].keypoints is not None:
                keypoints_data = results[0].keypoints.data.cpu().numpy()
        else:
            boxes = confidences = class_ids = keypoints_data = None

        if boxes is not None:
            for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                class_name = class_names[cls_id]
                if not target_labels or class_name in target_labels:
                    track_id = self._get_or_create_track_id(box, cls_id)
                    det = {
                        'box': box,
                        'conf': float(conf),
                        'class_id': int(cls_id),
                        'class_name': class_name,
                        'track_id': track_id
                    }
                    if keypoints_data is not None and i < len(keypoints_data):
                        det['keypoints'] = keypoints_data[i]
                    detections.append(det)

        if algo is not None:
            algo['cached_detections'] = detections
        return detections

    def _face_detect_step(self, frame: np.ndarray, model_info: Dict, step_config: Dict) -> List[Dict]:
        """framework=insightface 的检测步骤：一次调用同时完成人脸检测、关键点对齐、
        ArcFace 特征提取，产出的检测框跟通用 YOLO 检测框走同一套下游流程（track_id
        分配、区域判断等），只是额外带一个 'embedding' 字段——供后面 behavior 步骤
        （subType=FACERECOGNITION）跟人脸库比对身份，自己并不知道"这是谁"。

        buffalo_l 这个模型包本身还带了性别/年龄子模型，只要包里有这个子模型，
        insightface 的 Face 对象就会自带 .gender/.age（已经是处理好的结果，不需要
        自己再解析原始输出），这里顺手取出来挂到 'face_attrs' 字段，供
        _analyze_facerecognition 在告警时一并带上。gender 的 0/1 含义是 insightface
        自己的约定（1=male，0=female，来自其官方示例代码），不是这里定义的。
        """
        face_app = model_info['model']
        detect_params = parse_params_string(step_config.get('params', {}))
        score_threshold = detect_params.get('score_threshold', 0.5)

        faces = face_app.get(frame)
        detections = []
        for face in faces:
            conf = float(face.det_score)
            if conf < score_threshold:
                continue
            box = np.array(face.bbox, dtype=np.float32)
            track_id = self._get_or_create_track_id(box, 0)
            det = {
                'box': box,
                'conf': conf,
                'class_id': 0,
                'class_name': 'face',
                'track_id': track_id,
                'embedding': face.embedding,
            }

            gender = getattr(face, 'gender', None)
            age = getattr(face, 'age', None)
            if gender is not None or age is not None:
                face_attrs = {}
                if gender is not None:
                    face_attrs['gender'] = 'male' if int(gender) == 1 else 'female'
                if age is not None:
                    face_attrs['age'] = int(age)
                det['face_attrs'] = face_attrs

            detections.append(det)
        return detections

    def _classify_step(self, frame: np.ndarray, detections: List[Dict],
                      step_config: Dict, models: Dict) -> List[Dict]:
        model_info = models.get(STEP_CLASSIFY)
        if model_info is None:
            return []

        model = model_info['model']

        # 解析 classify params 参数
        classify_params = parse_params_string(step_config.get('params', {}))
        crop_width = classify_params.get('width', 224)
        crop_height = classify_params.get('height', 224)
        score_threshold = classify_params.get('score_threshold', 0.5)
        imgsz = classify_params.get('imgsz', None)

        conf_threshold = score_threshold

        if _DEBUG_FRAME:
                 _debug(f"Classify params: crop=({crop_width},{crop_height}), conf={conf_threshold}"
                     f"{', imgsz=' + str(imgsz) if imgsz is not None else ''}")

        # 先统一裁剪/resize 好所有目标的 crop，记下跟 det 的对应关系——crop 本身不区分
        # 后面走哪个模型分支，拆出来避免每个分支各自重复一遍同样的裁剪逻辑
        crops: List[np.ndarray] = []
        valid_dets: List[Dict] = []
        for det in detections:
            x1, y1, x2, y2 = map(int, det['box'])
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(cv2.resize(crop, (crop_width, crop_height)))
            valid_dets.append(det)

        if not crops:
            return []

        labels = step_config.get('labels', ['helmet', 'no_helmet'])
        classifications = []

        if model_info['type'] == 'yolo':
            # ultralytics 的 predict() 原生支持传入一批图像做一次批量推理并按输入顺序
            # 返回一批 Results——之前是每个目标单独调一次（batch=1），这里改成所有目标
            # 一次调用（batch=N）。检测到越多目标，省下的模型调用次数越多。
            predict_kwargs = {'verbose': False}
            if imgsz is not None:
                predict_kwargs['imgsz'] = imgsz
            # 跟 _detect_step 同理：TensorRT 后端禁用 CUDA Graph，避免 graph.replay() 抛
            # "Offset increment outside graph capture encountered unexpectedly."
            if (str(model_info.get('engine', '')).lower() == 'tensorrt'
                    and _ultralytics_supports_cuda_graph_arg()):
                predict_kwargs['use_cuda_graph'] = False
            # 跟 _detect_step 同理：CUDA 后端上全局 _cuda_infer_lock 串行化，避免多布控
            # 共享同一缓存模型时 CUDAGraph.replay() 并发触发 allocator capture 断言。
            if torch.cuda.is_available():
                with _cuda_infer_lock:
                    results = model.predict(crops, **predict_kwargs)
            else:
                results = model.predict(crops, **predict_kwargs)
            for det, res in zip(valid_dets, results):
                if res.probs is None:
                    continue
                probs = res.probs.data.cpu().numpy()
                class_idx = int(probs.argmax())
                confidence = float(probs[class_idx])
                if confidence >= conf_threshold:
                    classifications.append({
                        'track_id': det['track_id'],
                        'box': det['box'],
                        'class_name': res.names[class_idx],
                        'confidence': confidence
                    })

        elif model_info['type'] == 'torch':
            # 通用 torchvision 分类模型（如 resnet50），标准 ImageNet 预处理，堆成一个
            # batch 一次前向传播，跟原来逐张调用相比数学上完全等价（batch 内每行互不
            # 影响），只是省掉了 N-1 次多余的 Python/CUDA 调用开销
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            batch = np.stack([
                ((cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - mean) / std)
                .transpose(2, 0, 1)
                for c in crops
            ])
            tensor = torch.from_numpy(batch).float().to(model_info['device'])
            with torch.no_grad():
                # torchvision 模型同样跨布控全局缓存，CUDA 上的 forward 也走 _cuda_infer_lock
                # 串行化，跟 ultralytics predict 一致地避免 CUDAGraph/allocator 并发断言。
                if model_info['device'].type == 'cuda':
                    with _cuda_infer_lock:
                        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()
                else:
                    probs = torch.softmax(model(tensor), dim=1).cpu().numpy()
            for det, p in zip(valid_dets, probs):
                class_idx = int(p.argmax())
                confidence = float(p[class_idx])
                if confidence >= conf_threshold:
                    class_name = labels[class_idx] if class_idx < len(labels) else f"class_{class_idx}"
                    classifications.append({
                        'track_id': det['track_id'],
                        'box': det['box'],
                        'class_name': class_name,
                        'confidence': confidence
                    })

        elif model_info['type'] in ('openvino', 'resnet50_openvino'):
            # 编译好的 OpenVINO IR 的输入 batch 维度在导出/compile_model 时就已经固定，
            # 运行时改批大小有让推理直接报错的风险，且没有真实 OpenVINO 部署环境能验证，
            # 这里保持逐张推理不动，只是复用上面统一做好的 crops，避免重复一遍裁剪逻辑
            for det, crop in zip(valid_dets, crops):
                if model_info['type'] == 'resnet50_openvino':
                    # resnet50 导出成 openvino IR：跟通用 openvino 分支一样调用编译好的
                    # 模型，但预处理必须用 resnet50 训练时的 ImageNet 归一化 + RGB，
                    # 而不是通用分支的 /255 缩放
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    rgb = (rgb - mean) / std
                    input_data = rgb.transpose(2, 0, 1)[np.newaxis, :]
                    output_blob = model.output(0)
                    logits = model([input_data])[output_blob]
                    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                    probs = exp / exp.sum(axis=-1, keepdims=True)
                    class_idx = int(probs.argmax())
                    confidence = float(probs[0, class_idx])
                else:
                    output_blob = model.output(0)
                    input_data = crop.transpose(2, 0, 1)[np.newaxis, :] / 255.0
                    result = model([input_data])[output_blob]
                    class_idx = int(result.argmax())
                    confidence = float(result[0, class_idx])

                if confidence >= conf_threshold:
                    class_name = labels[class_idx] if class_idx < len(labels) else f"class_{class_idx}"
                    classifications.append({
                        'track_id': det['track_id'],
                        'box': det['box'],
                        'class_name': class_name,
                        'confidence': confidence
                    })

        return classifications

    def _feature_step(self, frame: np.ndarray, detections: List[Dict],
                      extractor, tracker: Optional[DeepSortTracker]) -> None:
        """Re-assigns det['track_id'] for each detection using DeepSort
        (ReID appearance + Kalman motion), replacing the centroid-based id
        that `_detect_step` assigned. Mutates `detections` in place — the
        same dict objects are already referenced from result['detections'],
        so no further propagation is needed."""
        if extractor is None or tracker is None:
            return

        crops = []
        h, w = frame.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = det['box']
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), w), min(int(y2), h)
            crops.append(frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None)

        try:
            features = extractor.extract(crops)
            track_ids = tracker.update([det['box'] for det in detections], features)
        except Exception as e:
            print(f"[WARN] DeepSort feature step failed ({e}); keeping existing track_ids")
            return

        for det, track_id in zip(detections, track_ids):
            det['track_id'] = track_id

    def _ocr_step(self, frame: np.ndarray, detections: List[Dict], model_info: Optional[Dict],
                  apply_threshold: bool = True) -> List[Dict]:
        """PaddleOCR 版本的 feature 步骤：对每个检测框裁剪出的图像做文字识别（如车牌号），
        结果按 _classify_step 同样的 {track_id, box, class_name, confidence} 结构返回，
        写入 result['classifications'] / algo_classifications——这样后续 behavior 步骤
        （比如 AREA + violation_labels 做黑名单车牌告警）不需要任何改动就能直接复用。
        """
        if model_info is None:
            # 之前这里静默返回 []，导致"paddleocr 模型没加载成功"（比如 use_gpu=True
            # 但装的是 CPU 版 paddlepaddle、custom rec_model_dir 路径不对导致
            # PaddleOCR() 构造失败）跟"模型加载成功但确实没识别出文字"这两种完全不同
            # 的情况在日志里长得一模一样，没法区分——排查"一直识别不出车牌"问题时
            # 第一步就是先确认到底是不是这里。
            print("[WARN] _ocr_step: paddleocr 模型未加载成功（model_info 为 None），"
                  "跳过本帧 OCR 识别——去 _load_steps 的日志里找 "
                  "'failed to load feature model' 这条，看具体是什么原因加载失败的")
            return []

        ocr = model_info['model']
        thres = model_info.get('thres', 0.5)
        h, w = frame.shape[:2]
        results = []

        for det in detections:
            x1, y1, x2, y2 = det['box']
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), w), min(int(y2), h)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]

            try:
                # ocr 是 _load_paddleocr_model 返回的 TextRecognizer（只有 rec 模型，
                # 不是顶层 PaddleOCR() 封装类），调用约定跟 .ocr() 完全不同：接收一个
                # 图片列表（这里始终只喂一张裁剪图），返回 (rec_res, elapse)，rec_res
                # 是跟输入列表一一对应的 [(text, score), ...]
                rec_res, _ = ocr([crop])
            except Exception as e:
                print(f"[WARN] PaddleOCR inference failed: {e}")
                continue

            text, confidence = self._extract_ocr_text(rec_res)
            if not text:
                # 空字符串有两种可能完全不同的原因：真的没识别出文字（rec 模型对着
                # 空白/非文字图像通常直接给空字符串+0.0置信度），或者 rec_res 结构跟
                # 这里的假设对不上。打印原始 rec_res 就能直接看出是哪一种。
                if _DEBUG_FRAME:
                          _debug(f"OCR track_id={det['track_id']}: 识别结果为空, "
                              f"原始 rec_res={rec_res!r}")
            elif apply_threshold and confidence < thres:
                if _DEBUG_FRAME:
                          _debug(f"OCR track_id={det['track_id']}: 识别到文字 '{text}' "
                              f"但置信度 {confidence:.3f} 低于阈值 thres={thres}，已丢弃")
            if text and (not apply_threshold or confidence >= thres):
                raw_color = self._classify_plate_color(crop)
                voted_color = self._vote_plate_color(det['track_id'], raw_color)
                results.append({
                    'track_id': det['track_id'],
                    'box': det['box'],
                    'class_name': text,
                    # class_name 保留是为了复用 AREA 的 violation_labels 黑名单匹配逻辑；
                    # plate_number 是专门给 _behavior_step 识别"这条 classification 来自
                    # 车牌 OCR"用的语义化字段，最终会被塞进告警 data.plate_number，
                    # 跟通用分类结果（比如 PPE 的 class_name）区分开，不会互相污染
                    'plate_number': text,
                    # 绿/蓝/黄/白/黑牌，识别不出主色（比如裁剪框没对准车牌、光照过曝/
                    # 过暗、单帧判断跟历史不一致占不到多数）时是 None，不影响车牌号
                    # 本身的告警。这里是多帧投票之后的结果，不是单帧判断——见
                    # _vote_plate_color
                    'plate_color': voted_color,
                    'confidence': confidence
                })

        return results

    def _vote_plate_color(self, track_id: int, raw_color: Optional[str]) -> Optional[str]:
        """把这一帧 _classify_plate_color 的单帧判定结果计入这个 track_id 最近几帧
        （最多 10 帧）的投票窗口，返回窗口里出现次数最多的结果——单帧 HSV 判断很
        容易因为轻微抖动/瞬时反光偶尔判错或判不出来，多帧投票能把这种偶发噪声滤掉，
        只要大多数帧判断一致就以那个结果为准。None（这一帧没判出主色）也算一票，
        如果确实大多数帧都判不出来，投票结果同样是 None，不会为了给出一个结果而
        强行拼一个可能错误的颜色。

        窗口刚建立、样本数还很少时（比如只有 1~2 帧）多数决会直接退化成"就是这一帧
        的结果"，不需要额外的最小样本量特判。

        顺手清理掉长时间没更新过的 track_id（目标已经离开画面很久），避免这个字典
        随着摄像头长时间运行、track_id 不断变化而无限增长——跟 _cleanup_old_trackers
        是同样的目的，但这里存的是完全独立的一套状态（见 __init__ 的注释），分开清理。
        """
        now = time.time()
        entry = self._plate_color_history.get(track_id)
        if entry is None:
            entry = {'votes': deque(maxlen=10), 'last_seen': now}
            self._plate_color_history[track_id] = entry
        entry['votes'].append(raw_color)
        entry['last_seen'] = now

        stale_ids = [tid for tid, e in self._plate_color_history.items()
                     if now - e['last_seen'] > 300]
        for tid in stale_ids:
            self._plate_color_history.pop(tid, None)

        return Counter(entry['votes']).most_common(1)[0][0]

    @staticmethod
    def _apply_gamma_correction(crop: np.ndarray, gray_mean: float) -> np.ndarray:
        """整体偏暗/偏亮时做一次 Gamma 校正，把平均亮度拉回中间值 128 附近，再进入
        颜色判断——比同态滤波便宜得多（就是一次查表 + LUT），对车牌这种小尺寸裁剪图
        来说已经能覆盖大部分阴影/过曝场景，不需要再上频域处理那一套。曝光本来就
        正常（gray_mean 在 80~180 之间）时直接跳过，避免给没问题的图像引入多余的
        处理噪声。
        """
        if 80 <= gray_mean <= 180:
            return crop
        mean_norm = max(gray_mean, 1.0) / 255.0
        mid = 128.0 / 255.0
        gamma = float(np.log(mid) / np.log(mean_norm))
        gamma = min(max(gamma, 0.4), 2.5)
        table = np.clip((np.arange(256) / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(crop, table)

    @staticmethod
    def _classify_plate_color(crop: np.ndarray) -> Optional[str]:
        """基于 HSV 主色调判断车牌底色：绿牌（新能源）/ 蓝牌 / 黄牌（燃油车）/ 白牌 /
        黑牌。车牌底色是大面积纯色，裁剪框又是紧贴车牌本身（同一份 crop 已经喂给了
        OCR），直接统计每种颜色的像素占比，取占比最高且过半的那个作为车牌颜色——
        不需要额外训练颜色分类模型。

        跟最初版本比多了三点：
        1) 先做 Gamma 校正（见 _apply_gamma_correction）补偿逆光/过曝，再转 HSV；
        2) 白/黑用 V+S 联合判（低饱和度的像素里，V 高的是白牌候选，V 低的是黑牌
           候选），彩色（黄/绿/蓝）才用 H 落在哪个色相区间判断——两条路径互不干扰；
        3) 动态阈值：按 Gamma 校正后的平均亮度分暗/正常/亮三档，动态放宽/收紧 H
           容差和彩色像素要求的 S/V 门槛（暗场景整体饱和度/亮度都会偏低，门槛照搬
           正常光照的标准会把真正的车牌颜色像素当成"无效"丢掉；亮场景反过来，容易
           把反光/过曝像素误判成某个颜色，门槛需要收紧）。这里用 V 通道均值当亮度
           代理，不是接了真实照度传感器的 lux 读数，档位切换点是经验取值。

        占比不过半（裁剪框没对准车牌、色彩严重失真等）时返回 None，代表"识别不出
        主色"，而不是猜一个可能错误的颜色——车牌号本身的识别结果不受影响。这里只是
        单帧判断，最终写进告警的颜色是多帧投票之后的结果，见 _vote_plate_color。
        """
        if crop.size == 0:
            return None

        # 白/黑的判断必须用原始（未经 Gamma 校正）图像的亮度：车牌是黑是白是"这块
        # 牌子本身反射的光线少/多"这个客观属性，Gamma 校正的目的是抵消"外部光照
        # 条件导致整张图偏暗/偏亮"这个环境因素——两者不能混用。如果对一块本来就是
        # 黑色的车牌也做增亮校正，会把它的亮度拉到中间值附近，结果既不够暗、也不够
        # 亮，白/黑都判不出来，反而比不做校正更差（这个坑是实测 crop 跑出来发现的：
        # 纯黑色 crop 校正前 V≈20 稳稳落在黑牌区间，校正后被拉到 V≈92，直接落进白/黑
        # 判断的中间地带，返回了 None）。
        hsv_orig = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        s_orig, v_orig = hsv_orig[:, :, 1], hsv_orig[:, :, 2]

        gray_mean = float(np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
        corrected = AdvancedDetection._apply_gamma_correction(crop, gray_mean)

        hsv = cv2.cvtColor(corrected, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        total = h.size
        if total == 0:
            return None

        mean_v = float(np.mean(v))
        if mean_v < 80:
            hue_adjust, s_min, v_min = 8, 40, 40
        elif mean_v > 180:
            hue_adjust, s_min, v_min = -3, 80, 80
        else:
            hue_adjust, s_min, v_min = 0, 60, 60

        # OpenCV 的 H 范围是 0~179（标准色相 0~359 除以 2），下面按 hue_adjust
        # 动态放宽/收紧这三个区间
        base_ranges = {
            'yellow': (15, 34),
            'green': (35, 90),
            'blue': (100, 124),
        }
        color_ranges = {
            color: (max(lo - hue_adjust, 0), min(hi + hue_adjust, 179))
            for color, (lo, hi) in base_ranges.items()
        }

        # 低饱和度的像素才有资格判白/黑，避免把本来有明确色相的彩色车牌像素
        # 错分进白/黑桶（饱和度对真正的灰/白/黑像素而言，Gamma 校正前后基本不变，
        # 用哪个都一样，这里图方便统一用原始图像的）；彩色像素则要求饱和度/亮度
        # 都达到当前档位的门槛（用 Gamma 校正后的图像，颜色判断才是校正真正要
        # 帮上忙的地方）
        s_achromatic_max = 40
        achromatic = s_orig <= s_achromatic_max
        colorful_enough = (s > s_min) & (v > v_min)

        ratios = {
            'white': int(np.count_nonzero(achromatic & (v_orig >= 170))) / total,
            'black': int(np.count_nonzero(achromatic & (v_orig <= 70))) / total,
        }
        for color, (lo, hi) in color_ranges.items():
            mask = colorful_enough & (h >= lo) & (h <= hi)
            ratios[color] = int(np.count_nonzero(mask)) / total

        best_color = max(ratios, key=ratios.get)
        return best_color if ratios[best_color] > 0.5 else None

    @staticmethod
    def _extract_ocr_text(rec_res) -> Tuple[str, float]:
        """rec_res 是 TextRecognizer.__call__ 的返回值（只有 rec 模型，没有 det/cls），
        结构是跟输入图片列表一一对应的 [(text, score), ...]——这里始终只喂一张裁剪图，
        所以 rec_res 只有一个元素。
        """
        if not rec_res:
            return "", 0.0

        try:
            text, conf = rec_res[0]
        except (ValueError, TypeError):
            return "", 0.0

        # PP-OCRv3/v4 的 rec 模型识别车牌时常在省份汉字后多识别出一个 '·'
        # （比如把"皖AD86766"识别成"皖A·D86766"）——是 rec 模型本身的已知问题，
        # 不是我们的车牌训练数据有这个符号，直接过滤掉即可，参考 CarPlateDetection
        # 项目同样的处理。
        text = text.replace('·', '')
        if not text:
            return "", 0.0
        return text, conf

    def _behavior_step(self, detections: List[Dict], classifications: List[Dict],
                       behavior_analyzer: BehaviorAnalyzer, algo_id: str,
                       frame: Optional[np.ndarray] = None,
                       result: Optional[Dict] = None) -> List[Dict]:
        if behavior_analyzer is None:
            return []

        alerts = []
        current_time = time.time()

        is_count_type = behavior_analyzer.sub_type == 'COUNT'

        all_track_boxes = {det['track_id']: det['box'] for det in detections}
        # 供 AREA 的 violation_labels 使用：把 classify 步骤的结果按 track_id 关联回目标
        class_name_by_track = {c['track_id']: c['class_name'] for c in classifications}
        # 供 AREA 命中车牌黑名单时把识别出的车牌号/颜色写进告警 data.plate_number /
        # data.plate_color；只有 _ocr_step（framework=paddleocr）产出的 classification
        # 才带这两个字段，普通 classify（比如 PPE）没有，.get() 取不到就不写，不影响
        # 其它 sub_type。plate_color 可能是 None（HSV 判断不出主色），跟 plate_number
        # 分开判断存在性，避免 None 覆盖掉本该没有这个字段的情况
        plate_number_by_track = {
            c['track_id']: c['plate_number'] for c in classifications if 'plate_number' in c
        }
        plate_color_by_track = {
            c['track_id']: c['plate_color'] for c in classifications if c.get('plate_color') is not None
        }
        # 供 FALL/CLIMB/FIGHT/MOTION/SLEEP 的姿态关键点判断使用；没有姿态模型时每个
        # det 都不带 'keypoints' 字段，.get() 就是 None，行为分析会自动退回纯框判断
        keypoints_by_track = {det['track_id']: det.get('keypoints') for det in detections}
        # 供 FACERECOGNITION 使用：只有 detection 步骤配置了 framework=insightface 才会
        # 带 'embedding' 字段，没有就是 None，_analyze_facerecognition 会直接跳过不报警
        embedding_by_track = {det['track_id']: det.get('embedding') for det in detections}
        # 供 FACERECOGNITION 告警时附带性别/年龄；insightface 的模型包没带性别/年龄
        # 子模型时这里就是 None，告警里就不会出现 gender/age 字段
        face_attrs_by_track = {det['track_id']: det.get('face_attrs') for det in detections}

        def build_alert(behavior_alert: Dict[str, Any], extra_data: Optional[Dict] = None) -> Dict[str, Any]:
            # 统一所有 sub_type 的告警外层结构：algo_id/time/type 是每条告警都有的三个
            # 字段，具体每种行为关心的内容（duration、count、count_in/count_out 等）都
            # 放进 data——否则不同 sub_type 的告警在顶层字段名上互相打架，下游消费者
            # 没法用统一逻辑解析，只能按 type 特判每一种。extra_data 是 _behavior_step
            # 这里才知道、behavior_alert 本身不知道的字段（目前是逐目标告警的
            # plate_number/plate_color），behavior_alert 里的同名字段优先（before
            # extra_data 展开在前面）。
            # box/track_id 是内部追踪用的坐标/编号，对通知的人类接收方（比如钉钉群）
            # 没有可读价值，故意从对外的 data 里剔除——内部行为分析（cooldown、去抖、
            # 追踪状态）不受影响，因为这两个字段只是在这里被过滤掉，behavior_analyzer
            # 内部该怎么用 track_id 还是怎么用。
            data = dict(extra_data) if extra_data else {}
            data.update({k: v for k, v in behavior_alert.items() if k not in ('type', 'level', 'track_id', 'box')})
            alert_type = behavior_alert.get('type')
            # 0 = 告警已恢复，1 = 故障告警。行为分析器（_behavior.py）在条件持续
            # 触发时不带这个字段，默认按 1（故障）处理；只有条件恢复正常时才会
            # 显式带上 level=0，供 _handle_alerts 拆分成单独的恢复通知
            level = behavior_alert.get('level', 1)
            # 这里先无条件按规则生成一份兜底描述：没绑大模型核实的算法直接用这份；
            # 绑了大模型核实的算法会在 _do_verify_and_send_alert 里用大模型的描述
            # 覆盖它，但如果大模型调用失败/超时（fail-open）或者大模型没返回有效
            # 描述，这份规则兜底能保证告警邮件/网页推送依然有一句人类可读的说明，
            # 不会是空字符串。
            data['description'] = _build_rule_based_description(
                alert_type, level, data, _system_lang.get_language())
            return {
                'algo_id': algo_id,
                'time': datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S'),
                'type': alert_type,
                'level': level,
                'data': data
            }

        for det in detections:
            if is_count_type:
                break

            behavior_alert = behavior_analyzer.update(
                det['track_id'], det['box'], all_track_boxes,
                class_name_by_track.get(det['track_id']),
                keypoints_by_track.get(det['track_id']),
                embedding_by_track.get(det['track_id']),
                face_attrs_by_track.get(det['track_id']),
                plate_color_by_track.get(det['track_id'])
            )
            if behavior_alert:
                extra_data = {}
                plate_number = plate_number_by_track.get(det['track_id'])
                if plate_number is not None:
                    extra_data['plate_number'] = plate_number
                plate_color = plate_color_by_track.get(det['track_id'])
                if plate_color is not None:
                    extra_data['plate_color'] = plate_color
                alerts.append(build_alert(behavior_alert, extra_data=extra_data))

            # FACERECOGNITION 命中人脸库时，把姓名记下来供 _draw_results 画在检测框
            # 上方——独立于上面的 alerts（告警受 alert_cooldown 限流，冷却期内这里
            # 也要能拿到"当前识别到的是谁"，不能只在真正告警的那一帧才显示名字）
            if result is not None and behavior_analyzer.sub_type == 'FACERECOGNITION':
                display_name = behavior_analyzer.get_face_display_name(det['track_id'])
                if display_name:
                    result.setdefault('face_labels', {})[det['track_id']] = display_name

        if is_count_type:
            behavior_alert = behavior_analyzer.update(-1, np.array([0, 0, 0, 0]), all_track_boxes)
            if behavior_alert:
                alerts.append(build_alert(behavior_alert))

        if behavior_analyzer.sub_type == 'LEAVE':
            # 本帧完全没有检测到、但之前被追踪过的目标，视为已离开画面，继续推进离开计时
            missing_track_ids = set(behavior_analyzer.trackers.keys()) - set(all_track_boxes.keys())
            for track_id in missing_track_ids:
                behavior_alert = behavior_analyzer.update_missing(track_id)
                if behavior_alert:
                    alerts.append(build_alert(behavior_alert))

        if behavior_analyzer.sub_type == 'FIGHT':
            # FIGHT 是全局行为，依赖本帧所有目标的位置历史都已在上面的循环里更新完毕
            fight_alert = behavior_analyzer.check_fight(all_track_boxes, current_time)
            if fight_alert:
                alerts.append(build_alert(fight_alert))

        if behavior_analyzer.sub_type == 'CROSSSTAT':
            # 按周期汇总上报，不管这帧有没有检测到目标都要检查——否则周期结束时画面里
            # 刚好没有人，这一次汇总就会被无限期拖到下一个人出现才触发。
            #
            # 只落本地库，不进 alerts——人流量统计不是"检测到异常"，不需要推给 Go
            # 后端走 alert_log/告警历史（那条链路是给需要人工关注的事件用的），只
            # 需要能在 /v1/traffic/summary 按时间范围查询历史人流量就够了。
            crossstat_report = behavior_analyzer.check_crossstat_report(current_time)
            if crossstat_report:
                _traffic_store.record_window(
                    self.detect_id, self.name, algo_id,
                    crossstat_report['window_start'], crossstat_report['window_end'],
                    crossstat_report['count_in'], crossstat_report['count_out']
                )

        if behavior_analyzer.sub_type == 'BASE' and frame is not None:
            # 直接分析原始画面本身是否被遮挡，不依赖任何目标检测——不需要配置
            # detection 步骤，algo_detections 是空的也完全不影响这里运行
            occlusion_alert = behavior_analyzer.check_occlusion(frame, current_time)
            if occlusion_alert:
                alerts.append(build_alert(occlusion_alert))

        self._cleanup_old_trackers(current_time)

        return alerts

    def _get_or_create_track_id(self, box: np.ndarray, class_id: int) -> int:
        center = self._get_box_center(box)
        current_time = time.time()

        best_match_id = None
        min_distance = 100.0

        for track_id, tracker in self.trackers.items():
            if current_time - tracker['last_seen'] > 5:
                continue

            track_center = tracker['center']
            distance = np.sqrt((center[0] - track_center[0])**2 + (center[1] - track_center[1])**2)

            if distance < min_distance:
                min_distance = distance
                best_match_id = track_id

        if best_match_id is not None:
            self.trackers[best_match_id]['last_seen'] = current_time
            self.trackers[best_match_id]['center'] = center
            return best_match_id

        self.track_id_counter += 1
        self.trackers[self.track_id_counter] = {
            'last_seen': current_time,
            'center': center
        }
        return self.track_id_counter

    def _get_box_center(self, box: np.ndarray) -> Tuple[float, float]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _cleanup_old_trackers(self, current_time: float):
        to_remove = []
        for track_id, tracker in self.trackers.items():
            if current_time - tracker['last_seen'] > 5:
                to_remove.append(track_id)
        for track_id in to_remove:
            self.trackers.pop(track_id, None)

    def _adaptive_hud_font_px(self, frame: np.ndarray, min_px: int = 16, max_px: int = 28) -> int:
        """统一 HUD 文本字号：按画面分辨率缩放，避免高分辨率下文字过小或低分辨率下过大。"""
        h, w = frame.shape[:2]
        return max(min_px, min(max_px, int(min(h, w) / 40)))

    def _draw_results(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        annotated = frame.copy()

        annotated = _draw_detect_region(annotated, self.canvas_size, self.detect_regions)

        # CROSSSTAT 的计数线额外画一次进/出方向箭头——只画方向指示，不重复画线本身
        # 的轮廓（上面 _draw_detect_region 已经把 detect_regions 画成蓝色闭合区域了，
        # 这里只是在同一条线上叠加箭头，用的是 behavior_analyzer 已经算好的
        # cross_line，跟真正做穿线判断的那份坐标是同一份，不会出现画的方向和实际
        # 计数方向对不上的情况）
        for algo in self.algorithm_list:
            ba = algo.get('behavior_analyzer')
            if ba is not None and ba.sub_type == 'CROSSSTAT' and ba.cross_line:
                annotated = _draw_crossstat_direction(
                    annotated, ba.cross_line, bool(ba.params.get('reverse', 0))
                )

        # 绘制 YOLO 检测框（红色）；class_name 有可能是中文（比如 PaddleOCR 识别出的车牌号、
        # 中文分类标签），用 _put_text_unicode 而不是 cv2.putText，否则中文会显示成乱码。
        # FACERECOGNITION 命中人脸库的人脸框改用识别出的姓名做标签（金色，跟普通检测框
        # 区分开），没识别出来（"未知"/非人脸框）保持原来的 "class_name: 置信度"
        face_labels = result.get('face_labels', {})
        for det in result['detections']:
            x1, y1, x2, y2 = map(int, det['box'])
            keypoints = det.get('keypoints')
            if keypoints is not None:
                draw_pose_skeleton(annotated, keypoints)
            face_name = face_labels.get(det['track_id'])
            if face_name:
                label = face_name
                color = (0, 215, 255)
            else:
                label = f"{det['class_name']}: {det['conf']:.2f}"
                color = (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            _put_text_unicode(annotated, label, (x1, max(y1 - 32, 0)), font_px=28, color_bgr=color,
                              stroke_width=2)

        # DeepSort 轨迹线：仅当 feature 步骤的 params 里显式配置 draw_trajectory=1 时才有
        # result['trails']，默认不配置就是空列表，画面和性能都不受影响
        for trail in result.get('trails', []):
            pts = np.array(trail['points'], dtype=np.int32)
            color = _get_track_color(trail['track_id'])
            cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        helmet_colors = {
            'helmet': (0, 255, 0),
            'no_helmet': (0, 0, 255)
        }

        for cls in result['classifications']:
            x1, y1, x2, y2 = map(int, cls['box'])
            color = helmet_colors.get(cls['class_name'], (0, 255, 255))
            label = f"{cls['class_name']}: {cls['confidence']:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            _put_text_unicode(annotated, label, (x1, max(y1 - 32, 0)), font_px=28, color_bgr=color,
                              stroke_width=2)

        try:
            handle_time = float(self.handle_time)
            fps = round(1 / handle_time, 2) if self.handle_time and handle_time > 0 else 0
            # handle_time 是“单帧处理耗时”的倒数；极小的耗时会在空闲/快速路径下被
            # 放大成 3000+ FPS，这对 UI 里显示的帧率覆盖层来说是不合理的。把它
            # 限定在一个现实的观看范围内，避免数值抖动造成误导。
            if fps > 60:
                fps = 60
        except (ValueError, ZeroDivisionError):
            fps = 0

        # 左上角：运维最需要实时核对的信息（相机名 + 时间），拆成两行、半透明底色，
        # 避免和检测框/Detection Region 标题打架，也避免在亮背景下看不清。所有 HUD
        # 文本都走统一的一套分辨率自适应字号规则，避免不同位置各自写固定值导致高分辨率
        # 下不一致、模糊或太小。
        camera_name = self.camera_config.get('name', self.name)
        time_str = datetime.now().strftime('%m-%d %H:%M:%S')
        h, w = annotated.shape[:2]
        hud_font_px = self._adaptive_hud_font_px(annotated)
        annotated = _draw_text_block(
            annotated,
            [f'Camera: {camera_name}', time_str],
            origin=(12, 12),
            font_px=hud_font_px,
        )

        # 右下角：FPS 更像调试信息，放在次要位置，不占运维核心信息的空间
        fps_text = f'FPS: {fps}'
        fps_font_px = hud_font_px
        fps_w, fps_h = _text_size_unicode(fps_text, fps_font_px)
        margin = max(8, fps_font_px // 2)
        fps_origin = (
            max(0, w - fps_w - fps_font_px - margin),
            max(0, h - fps_h - fps_font_px - margin),
        )
        annotated = _draw_text_block(annotated, [fps_text], origin=fps_origin, font_px=fps_font_px)

        return annotated

    def _dispatch_alerts(self, alerts: List[Dict], frame: np.ndarray, saveVideoFileName: str):
        """把 alerts 按"这个 algo 有没有绑大模型核实（algo_data['llm_config']）"分成
        两路：没绑的沿用原来的行为，合并成一次 _handle_alerts 立即发送；绑了的每条
        提交给共享的 _LLM_VERIFICATION_EXECUTOR 线程池异步核实，核实通过（或核实
        本身失败/超时，fail-open）才真正调 _handle_alerts 发送，核实认定是误报就
        丢弃、只打日志不发送。

        必须异步，不能同步调用大模型 API：vision 模型一次请求经常要好几秒，同步
        等在这里会直接卡住 _run_detection 的主循环，让这一整个布控（包括画面推流）
        跟着一起卡住，尤其是本来就要跟其它布控抢 GPU/网络的边缘设备上。用固定大小
        的共享线程池而不是来一条告警就开一条不受限的线程，是为了防止短时间内一堆
        告警同时触发（比如一群人同时进入监控区域）瞬间起一堆线程、瞬间把大模型
        API 的并发配额打满。
        """
        llm_config_by_algo = {algo['id']: algo.get('llm_config') for algo in self.algorithm_list}
        detection_labels_by_algo = {algo['id']: algo.get('detection_labels', []) for algo in self.algorithm_list}

        immediate = []
        for alert in alerts:
            llm_config = llm_config_by_algo.get(alert.get('algo_id'))
            if not llm_config:
                # 排查用：这条告警对应的 algo 没绑大模型核实（algo_config 里没有 llm
                # 字段，或者 Go 没下发），走原来的立即发送逻辑，不会调用大模型
                _debug(f"_dispatch_alerts: algo_id={alert.get('algo_id')} 未绑定大模型核实"
                       f"（llm_config 为空），走立即发送，不调用大模型")
                immediate.append(alert)
                continue
            _debug(f"_dispatch_alerts: algo_id={alert.get('algo_id')} 已绑定大模型核实"
                   f"（apiServer={llm_config.get('apiServer')}, model={llm_config.get('model')}），"
                   f"提交到 LLM 核实线程池，异步调用大模型")
            _LLM_VERIFICATION_EXECUTOR.submit(
                self._verify_and_send_alert,
                llm_config, detection_labels_by_algo.get(alert.get('algo_id'), []),
                alert, frame, saveVideoFileName
            )

        if immediate:
            self._handle_alerts(immediate, frame, saveVideoFileName)

    def _verify_and_send_alert(self, llm_config: Dict, detection_labels: List[str],
                               alert: Dict, frame: np.ndarray, saveVideoFileName: str):
        """线程池 worker 里跑：调大模型核实这一条告警，根据结果决定发不发。

        整个方法体包一层 try/except：这是提交进 ThreadPoolExecutor 的任务，没有
        任何地方调用 Future.result()，worker 线程内部没兜住的异常会被 executor
        默默存进 Future 里、永远不会被人看到、也不会被打印出来——比"程序崩溃"更
        隐蔽，会变成"这条告警干脆没发出去，什么日志都没有"。兜底之后至少能在
        [WARN] 日志里看到，并且照 fail-open 原则尽量把原始告警发出去，不因为这里
        的意外故障（比如 dict 结构假设跟实际不符）额外漏报。
        """
        try:
            self._do_verify_and_send_alert(llm_config, detection_labels, alert, frame, saveVideoFileName)
        except Exception as e:
            print(f"[WARN] _verify_and_send_alert: unexpected error for {self.detect_id}/"
                  f"{alert.get('algo_id')} ({e})，fail-open：尝试直接发送原始告警")
            import traceback
            traceback.print_exc()
            try:
                self._handle_alerts([alert], frame, saveVideoFileName)
            except Exception:
                print(f"[WARN] _verify_and_send_alert: fail-open 兜底发送也失败了，这条告警丢了 "
                      f"(detect_id={self.detect_id}, algo_id={alert.get('algo_id')})")

    def _do_verify_and_send_alert(self, llm_config: Dict, detection_labels: List[str],
                                  alert: Dict, frame: np.ndarray, saveVideoFileName: str):
        verdict = self._call_llm_verification(llm_config, detection_labels, alert, frame)

        if verdict is None:
            # fail-open：核实不了（大模型服务不可用/超时/返回内容解析不出结构化
            # 结果）不能等同于"核实为误报"——大模型服务本身的故障不应该导致真实
            # 告警被静默吞掉，宁可偶尔多报一次，不能漏报。data.description 此时
            # 保留 build_alert 里已经写好的规则兜底文案，不会是空字符串。
            print(f"[WARN] LLM verification unavailable for {self.detect_id}/{alert.get('algo_id')} "
                  f"(type={alert.get('type')})，fail-open：按未误报处理，正常发送告警")
        elif verdict.get('is_false_alarm'):
            _debug(f"LLM verification: {self.detect_id}/{alert.get('algo_id')} "
                   f"(type={alert.get('type')}) 判定为误报，描述：{verdict.get('description', '')}，"
                   f"已丢弃，不发送告警通知")
            return
        else:
            _debug(f"LLM verification: {self.detect_id}/{alert.get('algo_id')} "
                   f"(type={alert.get('type')}) 判定为真实告警，描述：{verdict.get('description', '')}")

        if verdict is not None:
            # 大模型的描述追加在 build_alert 已经写好的规则兜底描述后面，两者都保留，
            # 不是互相替换——规则描述给的是"哪个算法、什么阈值/测量值触发的"这类
            # 结构化信息，大模型描述给的是"画面里实际看到了什么"这类图像内容信息，
            # 两者互补，拼在一起信息量比单独一个更完整。大模型没返回有效 description
            # （比如解析失败但整体 verdict 还在，或者模型没遵守格式要求）就什么都不
            # 追加，保留原有的规则兜底文案，不拼一个空字符串上去。
            #
            # 中间不加"大模型分析："这种标签——前端（alertList.vue 的 llmStatus）已经
            # 在展示这整段 description 之前统一加了一次"大模型分析: "前缀，这里再加
            # 一遍会导致同一句话里出现两次"大模型分析"，读起来很怪。
            alert = dict(alert)
            alert_data = dict(alert.get('data') or {})
            alert_data['llm_verified'] = True
            llm_description = verdict.get('description')
            if llm_description:
                base_description = alert_data.get('description', '')
                alert_data['description'] = (
                    f"{base_description} {llm_description}" if base_description else llm_description
                )
            alert['data'] = alert_data

        self._handle_alerts([alert], frame, saveVideoFileName)

    def _call_llm_verification(self, llm_config: Dict, detection_labels: List[str],
                               alert: Dict, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """调大模型（OpenAI 兼容的 chat completions 接口）核实一条告警截图是否为
        误报，同时让大模型针对画面本身撰写一段描述，追加在 build_alert 已经写好的
        规则兜底描述后面（调用方 _do_verify_and_send_alert 负责拼接，这里只负责
        产出大模型自己的这一段）。成功解析出结果返回 {'is_false_alarm': bool,
        'description': str}；请求失败/超时/解析不出结构化结果统一返回 None，调用方
        按 fail-open 处理（此时 data.description 保持只有规则兜底描述，不追加）。
        """
        api_server = llm_config.get('apiServer')
        model_name = llm_config.get('model')
        if not api_server or not model_name:
            print(f"[WARN] LLM verification: llm 配置缺 apiServer/model，跳过核实 "
                  f"(detect_id={self.detect_id})")
            return None

        api_server = _normalize_llm_api_server(api_server)
        prompt = self._render_llm_prompt(llm_config.get('systemPrompt', ''), detection_labels, alert)
        # 把这条告警已知的结构化信息（行为类型 + 触发时的测量值/配置阈值，比如
        # STAY 的 duration/duration_thresh、COUNT_EXCEED_MAX 的 count/
        # total_box_max_count）直接喂给大模型当上下文，而不是指望它单靠图片和
        # 用户写的 systemPrompt 猜出具体阈值是多少——这些数字只有这里的 alert
        # 数据里才有，画面本身看不出配置的阈值是几。
        alert_data = alert.get('data') or {}
        context_json = json.dumps(
            {'type': alert.get('type'), 'level': alert.get('level', 1), **alert_data},
            ensure_ascii=False)
        # 强制要求结构化输出，而不是指望模型自觉守规矩——用户配的 systemPrompt 是
        # 自然语言描述（"请判断是否为误报并给出原因"），不同厂商/模型对这句话的
        # 实际输出格式（纯文字、markdown、代码块包裹的 JSON……）没有保证，这里
        # 额外拼接一条严格的格式要求，最大化"能可靠解析出结果"的概率。description
        # 明确限制字数、禁止输出思考过程、要求描述画面内容而不是复述行为类型/阈值——
        # 这段文字最终会追加在规则兜底描述（已经带了行为类型/阈值这些结构化信息，
        # 见 _build_rule_based_description）后面而不是替换它，两者各司其职就不会
        # 整段话重复啰嗦。有些模型（尤其带推理能力的）默认会在 JSON 前面加一大段
        # <think> 分析，description 字段本身也容易写成一整段分析文字，而这个字段
        # 最终会原样展示在告警邮件/网页推送里，需要精炼。语言跟着 _system_lang
        # 缓存的系统语言设置走，保证大模型撰写的描述和规则兜底描述用的是同一种语言。
        lang = _system_lang.get_language()
        if lang == 'zh':
            format_instruction = (
                f"告警上下文（JSON）：{context_json}\n\n"
                '/no_think\n'
                '请只用如下 JSON 格式回复，不要输出思考过程/分析步骤，不要输出任何其它内容：\n'
                '{"is_false_alarm": true 或 false, "description": "简明描述画面里实际看到的内容'
                '（比如人数、动作、姿态、周围环境等），不需要复述行为检测类型或配置阈值（这些'
                '已经由其它文案给出），不超过60个字"}'
            )
        else:
            format_instruction = (
                f"Alert context (JSON): {context_json}\n\n"
                '/no_think\n'
                'Reply ONLY in the following JSON format, with no reasoning/analysis text and '
                'nothing else:\n'
                '{"is_false_alarm": true or false, "description": "A concise description of what '
                'is actually visible in the image (e.g. number of people, actions, posture, '
                'surroundings) -- do not restate the behavior detection type or configured '
                'threshold, that is already covered elsewhere, no more than 40 words."}'
            )
        prompt = f"{prompt}\n\n{format_instruction}"

        success, encoded = cv2.imencode('.jpg', frame)
        if not success:
            return None
        image_b64 = base64.b64encode(encoded.tobytes()).decode('utf-8')

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
                    ]
                }
            ],
            # 带推理能力的模型（Qwen3 系列等）经常无视 prompt 里"不要输出思考过程"
            # 的要求，先吐一大段 <think> 式分析再给最终 JSON——之前 max_tokens=500
            # 实测直接被这段分析吃满，回复在真正给出 JSON 之前就被截断，
            # _parse_llm_verdict 连 "{" 都找不到，只能 fail-open。加大预算给推理
            # 留够空间，同时 enable_thinking 是 vLLM/Qwen3 那一套 OpenAI 兼容接口
            # 认的额外字段，专门用来直接关掉思考模式——只是"最大努力"：接不认这个
            # 字段的服务端会直接忽略，不会报错，prompt 里额外加的 "/no_think"
            # （Qwen 系列 chat template 认的关闭思考指令）也是同样的兜底思路，两个
            # 加在一起尽量避免思考模式被触发，而不是仅仅靠加大 max_tokens 硬扛。
            "max_tokens": 2000,
            "enable_thinking": False,
        }
        headers = {"Content-Type": "application/json"}
        api_key = llm_config.get('apiKey')
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        timeout = llm_config.get('timeout') or 30

        # 排查用：这一行打印出来就说明确实发起了大模型请求（而不是配置读到了但
        # 代码没走到这一步）——"大模型是否被调用"直接看这条日志有没有出现，
        # 不用等结果解析完
        _debug(f"_call_llm_verification: 调用大模型 (detect_id={self.detect_id}, "
               f"algo_id={alert.get('algo_id')}, apiServer={api_server}, model={model_name}, "
               f"timeout={timeout})")
        try:
            resp = requests.post(api_server, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            content = resp.json()['choices'][0]['message']['content']
        except Exception as e:
            print(f"[WARN] LLM verification request failed (detect_id={self.detect_id}, "
                  f"apiServer={api_server}): {e}")
            return None

        _debug(f"_call_llm_verification: 大模型返回 (detect_id={self.detect_id}, "
               f"algo_id={alert.get('algo_id')}): {content!r}")
        verdict = self._parse_llm_verdict(content)
        if verdict is None:
            print(f"[WARN] _call_llm_verification: 大模型返回内容解析失败，无法提取"
                  f"is_false_alarm/description (detect_id={self.detect_id}, algo_id={alert.get('algo_id')})，"
                  f"原始返回见上一条日志")
        return verdict

    @staticmethod
    def _parse_llm_verdict(content: str) -> Optional[Dict[str, Any]]:
        """从大模型的回复文本里解析 {is_false_alarm, description}。模型经常不严格
        遵守"只回复 JSON" 的要求（比如外面套一层 markdown 代码块、前面加几句
        解释），先尝试整体解析，失败了再用正则找文本里第一个 {...} 块兜底；两种
        都解析不出来就返回 None，交给调用方 fail-open，不强行猜一个可能错误的
        结论。
        """
        if not content:
            return None
        try:
            data = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            match = re.search(r'\{.*\}', content, re.S)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None

        if not isinstance(data, dict) or 'is_false_alarm' not in data:
            return None
        return {
            'is_false_alarm': bool(data.get('is_false_alarm')),
            'description': str(data.get('description', '')),
        }

    def _render_llm_prompt(self, template: str, detection_labels: List[str], alert: Dict) -> str:
        """把 systemPrompt 模板里的占位符换成这次告警的实际内容。目前支持
        {camera.name}/{behavior.subType}/{behavior.duration}/{detection.labels}，
        未知占位符/取不到值就换成空字符串，不报错、不中断核实流程。
        """
        alert_data = alert.get('data') or {}
        context = {
            'camera': {'name': self.camera_config.get('name', self.name)},
            'behavior': {
                'subType': alert.get('type', ''),
                'duration': alert_data.get('duration', ''),
            },
            'detection': {
                'labels': ','.join(detection_labels) if detection_labels else '',
            },
        }

        def _replace(m):
            value = context
            for key in m.group(1).split('.'):
                if not isinstance(value, dict):
                    return ''
                value = value.get(key)
                if value is None:
                    return ''
            return str(value)

        return re.sub(r'\{([\w.]+)\}', _replace, template or '')

    def _handle_alerts(self, alerts: List[Dict], frame: np.ndarray, saveVideoFileName: str):
        # 每个 behavior 内部已经做过去重/限流（alert_sent、alert_cooldown），所以能走到
        # 这里的 alerts 已经代表"新的、真实的告警事件"，不需要再叠加一层全局静默期——
        # 否则会跟按 frame_result['alerts'] 直接触发、不受这层限制的告警视频剪辑脱节，
        # 造成"存的视频远多于收到的告警通知"（此前 is_report 一旦置 False 就再也回不去
        # True，等于第一条告警之后永久不再通知）。
        if not alerts:
            return

        # 排查用：behaviors 已经产出（behavior_analyzer 判断条件满足、alert_cooldown
        # 也放行了），是否真正发出去取决于下面的 send()/push_notify_msg 有没有被调用、
        # 以及 notify.py 里的后台线程有没有把 HTTP 请求发成功——这里先打印一次
        # "确实要发多少条告警" 作为对照基准，之后如果发现 golang 服务端完全没收到，
        # 就能确定问题出在这之后（push_notify_msg/队列/HTTP POST），而不是行为判断
        # 本身没触发
        _debug(f"_handle_alerts: detect_id={self.detect_id}, "
               f"{len(alerts)} alert(s) to dispatch, types={[a.get('type') for a in alerts]}")

        # 一帧里可能同时有需要告警的行为（比如 FALL）和纯统计上报（比如 CROSSSTAT
        # 周期上报），两者语义不同，拆成两条通知分别发给 golang 服务，而不是混在一条
        # 里由对方再去猜每一项该按告警处理还是按统计处理
        alert_items = [a for a in alerts if a.get('type') not in _INFO_ALERT_TYPES]
        info_items = [a for a in alerts if a.get('type') in _INFO_ALERT_TYPES]

        success, encoded_image = cv2.imencode('.jpg', frame)
        image_base64 = ""
        if success:
            image_base64 = base64.b64encode(encoded_image.tobytes()).decode('utf-8')

        def send(notify_type: str, items: List[Dict], level: int = 1):
            if not items:
                return
            # 排查用：这里只是把消息放进 notify.py 的 data_queue（异步，非阻塞），
            # 真正的 HTTP POST 成功/失败日志在 notify.py 的后台 worker 线程里
            # （搜 "[notify] POST" / "Failed to send"）。如果这条 "queuing" 日志
            # 出现了，但 notify.py 那边的 POST 日志没出现，说明是队列/worker 线程
            # 卡住了，而不是这里没调用到
            _debug(f"_handle_alerts.send: queuing notify_type={notify_type}, "
                 f"level={level}, {len(items)} item(s), detect_id={self.detect_id}")
            notify.push_notify_msg({
                "type": notify_type,
                "data": json.dumps(items),
                "image": image_base64,
                "id": self.detect_id,
                "name": self.name,
                "videoFileName": saveVideoFileName,
                "level": level,
            })
            _debug(f"_handle_alerts.send: queued notify_type={notify_type} ok "
                 f"(enqueued only, see notify.py logs for actual POST result)")

        # goserver 端按整条消息的 level 决定是新增/维持告警还是把已有告警标记为已
        # 恢复，level=0（恢复）和 level=1（故障）不能混在同一条消息里，所以即使同一帧
        # 里两者都有也要拆成两条 POST 分别发送
        fault_items = [a for a in alert_items if a.get('level', 1) != 0]
        recovered_items = [a for a in alert_items if a.get('level', 1) == 0]

        send("alert", fault_items, level=1)
        send("alert", recovered_items, level=0)
        send("info", info_items)


def create_advanced_detection(config: Dict) -> AdvancedDetection:
    detect_id = config['id']

    with detection_map_lock:
        dt = detection_map.get(detect_id, None)
    if dt is not None:
        return dt

    # canvasSize may arrive as a JSON string "[320,240]" or a native list [320,240]
    canvas_size_raw = config.get('canvasSize', None)
    if isinstance(canvas_size_raw, str):
        try:
            canvas_size = json.loads(canvas_size_raw)
        except (json.JSONDecodeError, TypeError) as e:
            print(f"[WARN] Failed to parse canvasSize JSON: {e}")
            canvas_size = None
    else:
        canvas_size = canvas_size_raw

    # detectPoints may arrive as a JSON string or a native list of region objects:
    # [{"type": "rect", "points": [[x,y], ...]}, ...]
    detect_regions = []
    detect_points_raw = config.get('detectPoints', None)
    if detect_points_raw:
        if isinstance(detect_points_raw, str):
            try:
                regions = json.loads(detect_points_raw)
                detect_regions = [r['points'] for r in regions
                                  if isinstance(r, dict) and 'points' in r]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"[WARN] Failed to parse detectPoints JSON: {e}")
        elif isinstance(detect_points_raw, list):
            detect_regions = [r['points'] for r in detect_points_raw
                              if isinstance(r, dict) and 'points' in r]

    # 模型加载（AdvancedDetection.__init__ -> _load_steps）可能比较耗时，故意不在
    # detection_map_lock 里做，避免一个摄像头的模型加载卡住其它摄像头并发的
    # /v1/detect 请求
    dt = AdvancedDetection(
        detect_id=detect_id,
        name=config['name'],
        source=config['camera']['source'],
        camera_config=config['camera'],
        canvas_size=canvas_size,
        detect_regions=detect_regions,
        # 布控只绑摄像头、不绑任何业务算法时，Go 端序列化出来的 JSON 是显式的
        # "algorithms":null，不是"没有这个字段"——dict.get(key, default) 的 default
        # 只在 key 缺失时才生效，key 存在但值是 None 时会原样返回 None，不会退回 []。
        # 之前这里直接用 .get('algorithms', []) 就是踩了这个坑：拿到 None 之后一路
        # 传到 _load_steps 对它调用 len()，直接抛 "NoneType has no len()" 崩掉整个
        # /v1/detect 请求。改成 "or []"，None/[]/字段缺失这三种情况统一归一成 []——
        # algorithm_list 为空时 _process_frame 的算法循环天然是空转，不会跑任何检测/
        # 分类/行为分析，效果就是只订阅摄像头、只把原始帧转发给 WebRTC/心跳，符合
        # "只绑摄像头不绑算法就只上报原始帧"的预期，不需要为这个场景另外加分支。
        algorithm_configs=config.get('algorithms') or [],
        enabled=config.get('enabled', True),
        alert_cooldown=config.get('alertCooldown', 30),
        save_alert_video=config.get('saveAlertVideo', False),
        save_video_path=config.get('saveVideoPath', None),
        pre_roll_seconds=config.get('alertPreRollSeconds', 5.0),
        post_roll_seconds=config.get('alertPostRollSeconds', 5.0)
    )

    # 双重检查后再注册：如果在上面构建这个实例（尤其是加载模型，耗时较长）期间，
    # 另一个并发的 /v1/detect 请求已经抢先为同一个 detect_id 注册了一个实例，就
    # 丢弃自己这份、复用已经注册的那个——不然两个完全独立的 AdvancedDetection 实例
    # 会各自开线程、各自订阅同一个摄像头，对同一次真实事件各自独立触发一次告警
    # （出现过同一个 algo_id/type/time 的告警重复两条的问题，根源就是这里之前的
    # get-then-set 没有加锁，是经典的竞态条件）。而且只有最后写入 detection_map 的
    # 那个还能被 /v1/detect/stop 管理到，另一个会变成永远停不掉、持续重复告警的
    # "幽灵线程"。这里丢弃的这份实例还没被调用过 .start()（路由代码是拿到这个函数
    # 的返回值之后才调用 .start() 的），所以不会有已经启动却没人管的线程泄漏。
    with detection_map_lock:
        existing = detection_map.get(detect_id, None)
        if existing is not None:
            return existing
        detection_map[detect_id] = dt

    return dt


def get_detection(detect_id):
    return detection_map.get(detect_id, None)
