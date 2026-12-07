import os
import random
import string

from flask import jsonify, request

from apiServer.auth import require_service_token
from apiServer.detection import detect
from apiServer.utils import response
from apiServer.detection._camera import _camera_source_key

from ._shared import bp


@bp.route('/v1/camera/screen', methods=["GET"])
@require_service_token
def get_camera_screen():
    source = request.args.get("source")
    tp = request.args.get("type")
    base64Img = detect.get_camera_screen(source, tp=tp)
    if not base64Img:
        result = response.result(500, "error", "Camera frame read failed")
        return jsonify(result), 500
    result = response.result(200, "success", base64Img)
    return jsonify(result), 200


@bp.route('/v1/camera/check', methods=["POST"])
@require_service_token
def check_camera_api():
    """One-shot reachability probe used by the Go side's periodic
    online/offline sweep (exporter/camera_status.go) -- does not start any
    detection/recording/live session, just reports whether the camera can be
    opened right now."""
    json_data = request.get_json() or {}
    source = json_data.get("source")
    tp = json_data.get("tp", "rtsp")

    if not source:
        result = response.result(400, "error", "Missing required field: source")
        return jsonify(result), 400

    with detect.camera_readers_lock:
        reader = detect.camera_readers.get(_camera_source_key(source))

    # Same reasoning as /v1/detect, /v1/camera/record/start, /v1/camera/webrtc/start:
    # a camera already being read by an active session is known-good; opening
    # a second handle to it (local/USB cameras in particular only allow one
    # exclusive reader) can spuriously report unavailable even though it's fine.
    # BUT "a reader object exists" is not the same as "it's still getting frames":
    # once opened, CameraReader._run() never removes itself from camera_readers
    # just because cap.read() keeps failing (e.g. USB camera physically unplugged)
    # -- it only gets removed when the last subscriber unsubscribes. So we also
    # require the reader to have produced a frame recently (is_healthy()); a
    # stale reader falls through to a fresh camera_is_available() probe instead
    # of blindly reporting available=True forever.
    reader_exists = reader is not None
    reader_healthy = reader.is_healthy() if reader is not None else None
    camera_already_active = reader_exists and reader_healthy
    if camera_already_active:
        available = True
    else:
        available = detect.camera_is_available(source=source, tp=tp)
    result = response.result(200, "success", {"available": available})
    return jsonify(result), 200


@bp.route('/v1/camera/record/start', methods=["POST"])
@require_service_token
def start_camera_record():
    json_data = request.get_json()

    record_id = json_data.get("id")
    camera = json_data.get("camera", {})
    save_video_path = json_data.get("saveVideoPath")
    segment_seconds = json_data.get("segmentSeconds", 180.0)
    # h264（默认）/h265；Go 侧的表单已经只允许选这两个值，这里不是其中之一就
    # 兜底成 h264，不因为传了奇怪的值就报 400 拒绝整个录制请求
    codec = json_data.get("codec", "h265")
    if codec not in ("h264", "h265"):
        codec = "h265"

    if not record_id or not camera or not save_video_path:
        result = response.result(400, "error", "Missing required fields: id, camera or saveVideoPath")
        return jsonify(result), 400

    source = camera.get("source")
    tp = camera.get("tp", "rtsp")
    name = camera.get("name", "")

    with detect.camera_readers_lock:
        camera_already_active = _camera_source_key(source) in detect.camera_readers

    # 同 /v1/detect：已有其它布控/录制占用该摄像头时跳过独占性探测，避免误报 open error
    if not camera_already_active and not detect.camera_is_available(source=source, tp=tp):
        result = response.result(500, "error", "Camera open error")
        return jsonify(result), 500

    detect.start_camera_recording(record_id, source, save_video_path, segment_seconds, name, codec)
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/camera/record/stop', methods=["POST"])
@require_service_token
def stop_camera_record():
    json_data = request.get_json()
    record_id = json_data.get("id")
    name = json_data.get("name", "")
    # Stopping a recording that's already stopped (or was never started) is a
    # no-op, not an error -- Go's stop path (e.g. cleanup on delete) should be
    # able to call this unconditionally without having to first check whether
    # a recording is actually running.
    detect.stop_camera_recording(record_id, name)
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/camera/webrtc/start', methods=["POST"])
@require_service_token
def start_camera_webrtc():
    """开启摄像头原始画面的实时播放：这里只负责把该摄像头的帧持续推给
    apiServer.transport.webrtc 的 tracks_map，真正建立播放连接还是走已有的
    POST /v1/offer（不需要改动），用同一个 id 去请求就能收到这里推送的画面。"""
    json_data = request.get_json()

    stream_id = json_data.get("id")
    camera = json_data.get("camera", {})

    if not stream_id or not camera:
        result = response.result(400, "error", "Missing required fields: id or camera")
        return jsonify(result), 400

    source = camera.get("source")
    tp = camera.get("tp", "rtsp")
    name = camera.get("name", "")

    with detect.camera_readers_lock:
        camera_already_active = _camera_source_key(source) in detect.camera_readers

    # 同 /v1/detect、/v1/camera/record/start：已有其它布控/录制/播放占用该摄像头时
    # 跳过独占性探测，避免误报 open error
    if not camera_already_active and not detect.camera_is_available(source=source, tp=tp):
        result = response.result(500, "error", "Camera open error")
        return jsonify(result), 500

    detect.start_camera_live(stream_id, source, name)
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/camera/webrtc/stop', methods=["POST"])
@require_service_token
def stop_camera_webrtc():
    json_data = request.get_json()
    stream_id = json_data.get("id")
    stopped = detect.stop_camera_live(stream_id)
    if not stopped:
        result = response.result(404, "error", "No active live stream for this id")
        return jsonify(result), 404
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/camera/video/screen', methods=["POST"])
@require_service_token
def get_camera_video_screen():
    if 'video' not in request.files:
        return "No file part", 400
    file = request.files['video']
    if file.filename == '':
        return "No selected file", 400

    random_dir = ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(10))
    save_path = os.path.join(os.getcwd(), random_dir)
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, file.filename)
    file.save(file_path)
    base64Img = detect.get_camera_screen(file_path, tp="video")
    os.remove(file_path)
    os.rmdir(save_path)
    result = response.result(200, "success", base64Img)
    return jsonify(result), 200
