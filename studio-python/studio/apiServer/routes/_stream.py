from flask import jsonify, request

from apiServer.auth import require_service_token
from apiServer.detection import detect
from apiServer.utils import response

from ._shared import bp


@bp.route('/v1/stream/start', methods=["POST"])
@require_service_token
def start_stream_task_api():
    json_data = request.get_json() or {}

    task_id = json_data.get("id")
    camera = json_data.get("camera", {})
    mode = json_data.get("mode")
    tool = json_data.get("tool", "ffmpeg")
    fmt = json_data.get("format")

    if not task_id or not camera or mode not in ("push", "relay") or not fmt:
        result = response.result(400, "error",
                                 "Missing/invalid required fields: id, camera, mode or format")
        return jsonify(result), 400

    source = camera.get("source")
    name = camera.get("name", "")

    detect.start_stream_task(
        task_id, source, mode, tool, fmt,
        name=name,
        resolution=json_data.get("resolution", ""),
        bitrate=json_data.get("bitrate", 0) or 0,
        target_url=json_data.get("targetUrl", ""),
        output_path=json_data.get("outputPath", ""),
        output_port=json_data.get("outputPort", 0) or 0,
    )
    result = response.result(200, "success")
    return jsonify(result), 200


@bp.route('/v1/stream/stop', methods=["POST"])
@require_service_token
def stop_stream_task_api():
    json_data = request.get_json() or {}
    task_id = json_data.get("id")
    # 同 /v1/camera/record/stop：停止一个已经停了（或者从没启动过，比如服务重启后
    # 又被删掉）的任务不算错误，Go 那边的删除/清理流程应该能无条件调这个接口
    detect.stop_stream_task(task_id)
    result = response.result(200, "success")
    return jsonify(result), 200
