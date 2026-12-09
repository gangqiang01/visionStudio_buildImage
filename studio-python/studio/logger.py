import logging
import os
import sys
from logging.handlers import RotatingFileHandler

import config as _cfg


def _map_log_level_to_opencv(level_name: str) -> int:
    """OpenCV 4.x uses numeric log levels, not Python-style constant names."""
    mapping = {
        'NOTSET': 0,
        'DEBUG': 5,
        'INFO': 4,
        'WARNING': 3,
        'ERROR': 2,
        'CRITICAL': 1,
        'FATAL': 1,
    }
    return mapping.get(str(level_name).upper(), 3)


def _build_ffmpeg_log_env(level_name: str):
    """FFmpeg logs inside OpenCV are driven by OPENCV_FFMPEG_LOGLEVEL."""
    ffmpeg_level = {
        'DEBUG': 'debug',
        'INFO': 'info',
        'WARNING': 'warning',
        'ERROR': 'error',
        'CRITICAL': 'error',
        'FATAL': 'error',
        'NOTSET': 'warning',
    }
    return {'OPENCV_FFMPEG_LOGLEVEL': ffmpeg_level.get(str(level_name).upper(), 'warning')}


def configure_runtime_logging():
    """Configure application and native-library logging independently."""
    level_name = str(_log_cfg.get('level', 'DEBUG')).upper()
    python_level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(python_level)

    # 应用 DEBUG 不应开启 OpenCV/FFmpeg 的逐帧内部调试输出，否则读取视频时
    # cap_ffmpeg_impl.hpp 会为每一帧打印 Input picture format 等大量日志。
    native_level_name = str(_log_cfg.get('opencv_level', 'WARNING')).upper()
    os.environ.update(_build_ffmpeg_log_env(native_level_name))
    os.environ['OPENCV_LOG_LEVEL'] = native_level_name
    os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'

    try:
        import cv2
        cv2.setLogLevel(_map_log_level_to_opencv(native_level_name))
    except Exception:
        pass

    return level_name


_log_cfg = _cfg.get_section('log')

logger = logging.getLogger('EdgeMindStudio')
logger.propagate = False

configure_runtime_logging()

_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)

if _log_cfg.get('file_enabled', True):
    _log_file = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        _log_cfg.get('file', 'EdgeMindStudio.log'),
    ))
    _log_dir = os.path.dirname(_log_file)
    try:
        # RotatingFileHandler 不会自动创建父目录；配置里相对路径指向 ./log/，
        # 首次启动或部署到新目录时该目录尚不存在，需主动创建，否则启动直接抛 FileNotFoundError。
        os.makedirs(_log_dir, exist_ok=True)
        _file_handler = RotatingFileHandler(
            _log_file,
            maxBytes=_log_cfg.get('max_bytes', 10 * 1024 * 1024),
            backupCount=_log_cfg.get('backup_count', 3),
            encoding='utf-8',
        )
        _file_handler.setFormatter(_formatter)
        logger.addHandler(_file_handler)
    except (OSError, ValueError) as e:
        # 日志目录创建/文件打开失败不应阻断服务启动；退回仅控制台输出，便于现场排障。
        print(f"[logger] file logging disabled: cannot open {_log_file}: {e}", file=sys.stderr)

if _log_cfg.get('console_enabled', True):
    # 默认 StreamHandler 输出到 stderr，部分部署只采集 stdout，导致看不到日志。
    _console_handler = logging.StreamHandler(sys.stdout)
    _console_handler.setFormatter(_formatter)
    logger.addHandler(_console_handler)