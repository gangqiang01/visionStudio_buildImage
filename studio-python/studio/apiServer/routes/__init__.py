"""
Routes package facade.

Endpoints are split by API type into private submodules (_detect, _system,
_camera), each registering its views on the shared blueprint. Consumers use:
from apiServer import routes
"""

from flask import Flask
from flask_cors import CORS

from ._shared import bp
from . import _detect  # noqa: F401  (registers /v1/detect routes on bp)
from . import _system  # noqa: F401  (registers /v1/detect/cuda, /v1/detect/env on bp)
from . import _camera  # noqa: F401  (registers /v1/camera routes on bp)
from . import _stream  # noqa: F401  (registers /v1/stream routes on bp)
from . import _traffic  # noqa: F401  (registers /v1/traffic routes on bp)
from . import _face_gallery  # noqa: F401  (registers /v1/faceGallery/refresh on bp)

app = Flask(__name__)
cors = CORS(app, resources={
    "/v1/*": {
        "origins": "*",
        "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})
