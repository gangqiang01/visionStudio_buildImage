"""Auth decorator for this service's routes.

require_service_token: every route in this service is only ever called by
the Go backend itself (the browser only ever talks to this service directly
for the WebRTC /v1/offer signaling endpoint, which lives outside this Flask
blueprint entirely -- see apiServer/transport/webrtc.py) -- verifies a
freshly generated, time-limited `X-Service-Token` header.

The secret is not config-driven -- it's internal to this same-box/LAN
deployment, not something operators need to rotate per install, so it's a
fixed constant here (must match Go's hardcoded value exactly). The service
token additionally isn't a static bearer value: each call signs a fresh
"<unix_ts>.<hmac-sha256>" token over "studio:<ts>", so a captured header
value stops working after _SERVICE_TOKEN_MAX_SKEW seconds instead of being
replayable forever.
"""
import hashlib
import hmac
import time
from functools import wraps

from flask import jsonify, request

from apiServer.utils import response

# Must match Go's common/utils.go's serviceTokenSecret/serviceTokenPayload exactly.
_SERVICE_TOKEN_SECRET = "aistudio_service_default_token"
_SERVICE_TOKEN_PAYLOAD = "studio"
_SERVICE_TOKEN_MAX_SKEW = 60  # seconds -- must match Go's serviceTokenMaxSkew


def _sign_service_token(ts):
    msg = f"{_SERVICE_TOKEN_PAYLOAD}:{ts}".encode("utf-8")
    return hmac.new(_SERVICE_TOKEN_SECRET.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def generate_service_token():
    ts = int(time.time())
    return f"{ts}.{_sign_service_token(ts)}"


def _verify_service_token(presented):
    ts_str, sep, sig = presented.partition(".")
    if not sep or not sig:
        return False
    try:
        ts = int(ts_str)
    except ValueError:
        return False
    if abs(int(time.time()) - ts) > _SERVICE_TOKEN_MAX_SKEW:
        return False
    return hmac.compare_digest(sig, _sign_service_token(ts))


def service_token_header():
    """Header set this service should attach to its own outbound calls to
    the Go webserver's /v1/aiStudio/* endpoints (see apiServer/transport/notify.py),
    mirroring Go's common/utils.ServiceTokenHeader on the other side."""
    return {"X-Service-Token": generate_service_token()}


def _unauthorized(message):
    result = response.result(401, "error", message)
    return jsonify(result), 401


def require_service_token(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        presented = request.headers.get("X-Service-Token", "")
        if not presented or not _verify_service_token(presented):
            return _unauthorized("illegal service token")
        return view_func(*args, **kwargs)

    return wrapper
