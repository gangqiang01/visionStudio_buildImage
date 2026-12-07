import base64
import time
import uuid

import cv2
import numpy as np
from flask import jsonify, request

from apiServer.auth import require_service_token
from apiServer.detection import detect
from apiServer.detection._constants import STEP_DETECTION, STEP_CLASSIFY, STEP_FEATURE
from apiServer.utils import response

from ._shared import bp


@bp.route('/v1/detect', methods=["POST"])
@require_service_token
def run_detect_api():
    json_data = request.get_json()

    detect_id = json_data.get("id")
    name = json_data.get("name")
    camera = json_data.get("camera", {})
    enabled = json_data.get("enabled", True)
    detect_points = json_data.get("detectPoints", None)
    canvas_size = json_data.get("canvasSize", None)
    alert_cooldown = json_data.get("alertCooldown", 30)
    algorithms = json_data.get("algorithms", [])
    save_alert_video = json_data.get("saveAlertVideo", False)
    save_video_path = json_data.get("saveVideoPath", None)

    print(f"[DEBUG] POST /v1/detect: id={detect_id}, name={name}")
    print(f"[DEBUG] camera: {camera}")
    print(f"[DEBUG] canvasSize: {canvas_size}")
    print(f"[DEBUG] detectPoints: {detect_points}")
    print(f"[DEBUG] algorithms: {algorithms}")

    if not detect_id or not camera:
        print(f"[DEBUG] Missing required fields")
        result = response.result(400, "error", "Missing required fields: id or camera")
        return jsonify(result), 400

    # 重新下发配置（改了行为参数，比如 cc_up_max/cc_down_max）必须先停掉还在跑的
    # 旧实例，否则 create_advanced_detection 里的 first-write-wins 会直接返回
    # detection_map 里的旧实例，新 params 被整个丢弃——旧 BehaviorAnalyzer 的
    # self.params 是构造时一次性解析的，运行期间每帧都读这份旧值，所以检测阈值
    # 和告警文案里的阈值都会一直停留在旧值。这里用 join=True 同步等旧线程退出，
    # 保证返回时旧实例已从 detection_map 移除，下面的 create 才能真正重建。
    existing = detect.get_detection(detect_id=detect_id)
    if existing is not None:
        print(f"[DEBUG] Existing detection found for id={detect_id}, stopping it before recreating")
        existing.stop(join=True)
        print(f"[DEBUG] Existing detection stopped, proceeding to recreate")

    source = camera.get("source")
    tp = camera.get("tp", "rtsp")

    print(f"[DEBUG] Checking camera availability: source={source}, tp={tp}")

    with detect.camera_readers_lock:
        camera_already_active = str(source) in detect.camera_readers

    # 已有布控占用该摄像头时跳过独占性探测：本地摄像头一般不允许多个句柄同时打开，
    # 此时再用新的 VideoCapture 去探测会误报 open error，而实际上摄像头已经在正常工作。
    if not camera_already_active and not detect.camera_is_available(source=source, tp=tp):
        print(f"[DEBUG] Camera open error")
        result = response.result(500, "error", "Camera open error")
        return jsonify(result), 500

    try:
        print(f"[DEBUG] Creating advanced detection...")
        dt = detect.create_advanced_detection({
            "id": detect_id,
            "name": name,
            "camera": camera,
            "canvasSize": canvas_size,
            "detectPoints": detect_points,
            "algorithms": algorithms,
            "enabled": enabled,
            "alertCooldown": alert_cooldown,
            "saveAlertVideo": save_alert_video,
            "saveVideoPath": save_video_path
        })
        print(f"[DEBUG] Starting detection...")
        dt.start(tp=tp)
        print(f"[DEBUG] Detection started successfully")
        result = response.result(200, "success")
        return jsonify(result), 200
    except Exception as e:
        print(f"[DEBUG] Exception: {e}")
        import traceback
        traceback.print_exc()
        result = response.result(500, "error", str(e))
        return jsonify(result), 500


@bp.route('/v1/detect/stop', methods=["POST"])
@require_service_token
def stop_detect_api():
    json_data = request.get_json()
    detect_id = json_data.get("id")
    dt = detect.get_detection(detect_id=detect_id)
    if dt is not None and hasattr(dt, 'stop'):
        dt.stop()
    else:
        print(f"Advanced detect is None, id={detect_id}")
        legacy_dt = detect.get_detection(detect_id=detect_id)
        if legacy_dt is not None:
            legacy_dt.stop_detect()
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/detect/monitor', methods=["POST"])
@require_service_token
def get_detect_monitor():
    json = request.get_json()
    detectIds = json.get("detectIds", [])
    print(f"[DEBUG] get_detect_monitor: detectIds={detectIds}, detection_map keys={list(detect.detection_map.keys())}")
    monitor_array = []
    if detectIds:
        for detectId in detectIds:
            dt = detect.get_detection(detect_id=detectId)
            print(f"[DEBUG] get_detection({detectId}) = {dt}")
            if dt is not None:
                detect_time = float(dt.detect_time) if dt.detect_time else 0.0
                handle_time = float(dt.handle_time) if dt.handle_time else 0.0
                fps = round(1 / handle_time, 2) if handle_time > 0 else 0
                monitor_array.append({
                    "detectId": detectId,
                    "detectTime": round(detect_time * 1000, 2),
                    "handleTime": round(handle_time * 1000, 2),
                    "fpsTime": fps,
                    "name": dt.name,
                })
                print(f"[DEBUG] monitor data: detect_time={detect_time}, handle_time={handle_time}, fps={fps}")
    result = response.result(200, "success", monitor_array)
    return jsonify(result), 200


@bp.route('/v1/detect/test', methods=["POST"])
@require_service_token
def run_detect_test_api():
    """One-shot single-image test for a single detection/classify/feature step —
    backs the "test this base algorithm" feature in the studio UI. Unlike
    /v1/detect this never touches a camera and never registers into
    detection_map: it builds a throwaway AdvancedDetection purely to reuse its
    model-loading/caching (_load_steps) and per-step inference methods, runs
    exactly one frame through it, and lets it get garbage-collected.
    """
    json_data = request.get_json() or {}
    image_path = json_data.get("imagePath")
    step = json_data.get("step")

    if not image_path or not step:
        result = response.result(400, "error", "Missing required fields: imagePath or step")
        return jsonify(result), 400

    frame = cv2.imread(image_path)
    if frame is None:
        result = response.result(400, "error", f"Failed to read image: {image_path}")
        return jsonify(result), 400

    start_time = time.time()
    try:
        h, w = frame.shape[:2]
        dt = detect.AdvancedDetection(
            detect_id=f"test-{uuid.uuid4()}",
            name="test",
            source="",
            camera_config={},
            canvas_size=[w, h],
            detect_regions=[],
            algorithm_configs=[{"id": "test", "steps": [step]}],
            enabled=True,
            save_alert_video=False,
        )
    except Exception as e:
        print(f"[DEBUG] run_detect_test_api: failed to load model: {e}")
        import traceback
        traceback.print_exc()
        result = response.result(500, "error", f"Failed to load model: {e}")
        return jsonify(result), 500

    if not dt.algorithm_list:
        result = response.result(500, "error", "Failed to build algorithm from step")
        return jsonify(result), 500

    algo = dt.algorithm_list[0]
    step_type = step.get("type")
    result_data = {"detections": [], "classifications": [], "behaviors": [], "alerts": []}

    try:
        if step_type == STEP_DETECTION:
            result_data = dt._process_frame(frame)
        elif step_type == STEP_CLASSIFY:
            # No preceding detection step in this single-step config, so treat
            # the whole image as the region of interest to classify.
            synthetic = [{"box": np.array([0, 0, w, h]), "conf": 1.0, "class_id": 0,
                          "class_name": "full_image", "track_id": 0}]
            result_data["classifications"] = dt._classify_step(frame, synthetic, step, algo["models"])
        elif step_type == STEP_FEATURE:
            synthetic = [{"box": np.array([0, 0, w, h]), "conf": 1.0, "class_id": 0,
                          "class_name": "full_image", "track_id": 0}]
            framework = str(step.get("framework", "deepsort")).lower()
            if framework == "paddleocr":
                result_data["classifications"] = dt._ocr_step(frame, synthetic, algo["models"].get(STEP_FEATURE))
            else:
                # DeepSort ReID is inherently temporal (matches a track across
                # frames); a single image has no track history, so there's no
                # meaningful class/score to report back — just confirm the
                # extractor ran without error.
                dt._feature_step(frame, synthetic, algo["models"].get(STEP_FEATURE), algo["deepsort_tracker"])
                result_data["classifications"] = [{
                    "box": np.array([0, 0, w, h]), "class_name": "feature extracted", "confidence": 1.0,
                }]
        else:
            result = response.result(400, "error", f"Unsupported step type: {step_type}")
            return jsonify(result), 400
    except Exception as e:
        print(f"[DEBUG] run_detect_test_api: inference failed: {e}")
        import traceback
        traceback.print_exc()
        result = response.result(500, "error", f"Inference failed: {e}")
        return jsonify(result), 500

    annotated = dt._draw_results(frame, result_data)
    _, buf = cv2.imencode(".jpg", annotated)
    annotated_b64 = base64.b64encode(buf).decode("utf-8")

    latency_ms = int((time.time() - start_time) * 1000)

    detections_out = [
        {
            "box": [float(x) for x in det["box"]],
            "conf": float(det["conf"]),
            "classId": int(det["class_id"]),
            "className": det["class_name"],
            "trackId": int(det.get("track_id", 0)),
        }
        for det in result_data.get("detections", [])
    ]
    classifications_out = [
        {
            "className": cls.get("class_name", ""),
            "confidence": float(cls.get("confidence", 0)),
            "box": [float(x) for x in cls["box"]] if "box" in cls else None,
        }
        for cls in result_data.get("classifications", [])
    ]

    result = response.result(200, "success", {
        "detections": detections_out,
        "classifications": classifications_out,
        "annotatedImage": annotated_b64,
        "latencyMs": latency_ms,
    })
    return jsonify(result), 200
