import sys

import torch
from flask import jsonify
from openvino import __version__

from apiServer.auth import require_service_token
from apiServer.utils import jetson_libraries
from apiServer.utils import response

from ._shared import bp


@bp.route('/v1/detect/cuda', methods=["GET"])
@require_service_token
def get_cuda_version():
    cuda_version = torch.version.cuda if torch.cuda.is_available() else ""
    result = response.result(200, "success", cuda_version)
    return jsonify(result), 200


@bp.route('/v1/detect/env', methods=["GET"])
@require_service_token
def get_detect_env():
    cuda_version = torch.version.cuda if torch.cuda.is_available() else ""
    libs = jetson_libraries.get_libraries()
    gpu_name = ""
    gpu_memory = 0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
    env_map = {
        "cuda_version": cuda_version,
        "cudnn_version": libs.get("cudnn", ""),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "vpi": libs.get("vpi", ""),
        "tensorrt_version": libs.get("tensorrt", ""),
        "vulkan_version": libs.get("vulkan", ""),
        "openvino_version": __version__ or "",
        "gpu_name": gpu_name,
        "gpu_memory": gpu_memory,
    }
    result = response.result(200, "success", env_map)
    return jsonify(result), 200
