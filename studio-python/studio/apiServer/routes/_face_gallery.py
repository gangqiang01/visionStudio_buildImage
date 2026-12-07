from flask import jsonify

from apiServer.auth import require_service_token
from apiServer.detection._face_gallery import request_gallery_refresh
from apiServer.utils import response

from ._shared import bp


@bp.route('/v1/faceGallery/refresh', methods=["POST"])
@require_service_token
def refresh_face_gallery():
    """Go CRUD 变更完成后通知刷新；特征计算仍由单个后台线程执行。"""
    request_gallery_refresh()
    return jsonify(response.result(200, "success")), 200
