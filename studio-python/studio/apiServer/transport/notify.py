import threading
import queue
import requests
import time
import os
from typing import Dict, Any, Optional
from logger import logger as LOGGER
import config as _cfg
from apiServer.auth import service_token_header

data_queue = queue.Queue()

# 复用一条 HTTP 连接池，避免每次告警/心跳都新建 TCP 连接（新 socket = 新 fd）。
# 单 worker 线程消费，requests.Session 本身线程安全；notify 触发频率高，裸
# requests.post 在 FD 紧张时会成为放大器（连接异常路径没及时关，fd 累积）。
_http = requests.Session()
_camera_heartbeat_http = requests.Session()
_camera_heartbeat_condition = threading.Condition()
_camera_heartbeat_pending = {}

# 优先级：环境变量 NOTIFY_URL > config.yml > 默认值
notify_url = os.getenv("NOTIFY_URL") or _cfg.get('notify', 'url', 'http://127.0.0.1:8080')


def notify():
    """通知工作线程，处理队列中的消息"""
    while True:
        msg = data_queue.get()
        if msg is None:
            time.sleep(10)
            continue

        try:
            msg_type = msg.get("type")
            if not msg_type:
                continue

            if msg_type == "notify":
                api_url = f"{notify_url}/v1/aiStudio/notify"
                body = msg.get("data", {})
                # 排查"golang 那边看到的告警重复/data 字段异常"这类问题时，唯一能确定
                # 问题出在 python 这边还是 golang 那边的办法就是对比这里实际发出去的
                # 原始 body——之前没有记录，只能靠猜。这里只打印 id/type/data（不含
                # image 的 base64，太长且没有排查价值）
                LOGGER.info(f"[notify] POST {api_url} id={body.get('id')} "
                            f"type={body.get('type')} data={body.get('data')}")
                response = _http.post(api_url, json=body, headers=service_token_header(), timeout=5)

            elif msg_type == "heartbeat":
                detect_id = msg.get("data", "")
                api_url = f"{notify_url}/v1/aiStudio/heartbeat/{detect_id}"
                response = _http.post(api_url, headers=service_token_header(), timeout=5)

            elif msg_type == "deployment_heartbeat":
                id = msg.get("data", "")
                api_url = f"{notify_url}/v1/aiStudio/heartbeat/deployment/{id}"
                response = _http.post(api_url, headers=service_token_header(), timeout=5)

            response.raise_for_status()
            # heartbeat/deployment_heartbeat 每 30 秒一路摄像头就发一次，多路同时布控时
            # 这两条成功日志会持续刷屏且没有排查价值（心跳发送失败已经有下面的
            # except 分支报错），只保留 notify（真正的告警）的成功日志
            if msg_type == "notify":
                print(f"Sent {msg_type} successfully, status={response.status_code}")
                print(f"[DEBUG] notify {msg_type} ok, url={api_url}, status={response.status_code}")
        except requests.exceptions.RequestException as e:
            LOGGER.error(f"Failed to send {msg_type}: {e}")
            print(f"[DEBUG] notify {msg_type} request error, url={api_url}, err={e}")
        except Exception as e:
            LOGGER.error(f"Unexpected error in notify: {e}")
            print(f"[DEBUG] notify unexpected error, msg={msg}, err={e}")

        data_queue.task_done()


worker = threading.Thread(target=notify)
worker.daemon = True
worker.start()


def push_notify_msg(data: Dict[str, Any]):
    """推送告警消息"""
    # 排查用：只打印 id/type，不打印完整 data（含 base64 图片，太长）。qsize 是为了
    # 排查"消息进了队列但 worker 线程没处理"这种情况——如果 qsize 一直在涨，说明
    # notify() 那个后台线程卡住了或者已经异常退出，消息堆积在队列里发不出去
    print(f"[DEBUG] push_notify_msg: queued type={data.get('type')} id={data.get('id')}, "
          f"qsize={data_queue.qsize()}")
    data_queue.put({"data": data, "type": "notify"})


def push_heartbeat_msg(detect_id: str):
    """推送检测心跳消息（兼容旧拼写）"""
    push_heartbeat(detect_id)


def push_heartbeat(detect_id: str):
    """推送检测心跳消息"""
    data_queue.put({"data": detect_id, "type": "heartbeat"})


def push_deployment_heartbeat_msg(id):
    """推送布控心跳消息"""
    data_queue.put({"data": id, "type": "deployment_heartbeat"})


def push_camera_status_heartbeat_msg(items, ts_ms: Optional[int] = None):
    """按摄像头合并待发送的最新状态，不受告警队列阻塞。"""
    with _camera_heartbeat_condition:
        for item in items:
            camera_id = item.get("cameraId")
            if not camera_id:
                LOGGER.warning("Camera heartbeat item missing cameraId")
                continue
            entry = dict(item)
            entry["ts"] = int(entry.get("ts") or ts_ms or time.time() * 1000)
            previous = _camera_heartbeat_pending.get(camera_id)
            if previous is None or entry["ts"] >= previous["ts"]:
                _camera_heartbeat_pending[camera_id] = entry
        _camera_heartbeat_condition.notify()


def _send_camera_status_heartbeat(items):
    api_url = f"{notify_url}/v1/aiStudio/heartbeat/cameras"
    body = {"items": items, "ts": max(item["ts"] for item in items)}
    response = _camera_heartbeat_http.post(
        api_url, json=body, headers=service_token_header(), timeout=5
    )
    response.raise_for_status()


def _camera_heartbeat_sender():
    while True:
        with _camera_heartbeat_condition:
            while not _camera_heartbeat_pending:
                _camera_heartbeat_condition.wait()
            items = list(_camera_heartbeat_pending.values())
            _camera_heartbeat_pending.clear()
        try:
            _send_camera_status_heartbeat(items)
        except requests.exceptions.RequestException:
            LOGGER.exception("Failed to send camera status heartbeat; next probe will retry")
        except Exception:
            LOGGER.exception("Unexpected error sending camera status heartbeat")


_camera_heartbeat_thread = threading.Thread(target=_camera_heartbeat_sender, daemon=True)
_camera_heartbeat_thread.start()
