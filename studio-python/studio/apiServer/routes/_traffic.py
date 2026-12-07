from datetime import datetime

from flask import jsonify, request

from apiServer.auth import require_service_token
from apiServer.detection import _traffic_store
from apiServer.utils import response

from ._shared import bp


def _parse_time_param(value: str) -> float:
    """start/end 支持传 unix 时间戳（字符串数字）或 ISO 格式时间字符串
    （'YYYY-MM-DD HH:MM:SS' / 'YYYY-MM-DDTHH:MM:SS'），跟前端 el-date-picker
    常见的两种输出格式都对得上，不用前端特地转成时间戳再传。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    return datetime.fromisoformat(value.replace('T', ' ')).timestamp()


@bp.route('/v1/traffic/summary', methods=["GET"])
@require_service_token
def get_traffic_summary():
    detect_id = request.args.get('detectId') or None
    granularity = request.args.get('granularity', 'hour')
    if granularity not in ('hour', 'day'):
        granularity = 'hour'

    try:
        start = _parse_time_param(request.args.get('start'))
        end = _parse_time_param(request.args.get('end'))
    except (TypeError, ValueError):
        result = response.result(400, "start/end 参数缺失或格式不对，应为 unix 时间戳或 "
                                       "'YYYY-MM-DD HH:MM:SS' 格式", [])
        return jsonify(result), 400

    buckets = _traffic_store.query_aggregated(detect_id, start, end, granularity)
    result = response.result(200, "success", {"buckets": buckets})
    return jsonify(result), 200
