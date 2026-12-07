"""
Detection package facade.

Re-exports all public symbols from sub-modules for backward compatibility.
Consumers use: from apiServer.detection import detect
"""

from ._constants import (
    VID_FORMATS,
    STEP_DETECTION,
    STEP_CLASSIFY,
    STEP_BEHAVIOR,
)

from ._state import (
    detection_map,
    camera_readers,
    camera_readers_lock,
)

from ._utils import (
    is_timestamp_more_than_second,
    camera_is_available,
    get_camera_screen,
    _apply_detect_region,
    _draw_detect_region,
)

from ._camera import (
    CameraReader,
    get_or_create_camera_reader,
)

from ._recorder import (
    CameraRecorder,
    start_camera_recording,
    stop_camera_recording,
    get_camera_recording,
)

from ._live import (
    CameraLiveStream,
    start_camera_live,
    stop_camera_live,
)

from ._streaming import (
    StreamTask,
    start_stream_task,
    stop_stream_task,
)

from ._models import (
    ModelLoader,
    model_loader,
)

from ._behavior import (
    BehaviorAnalyzer,
)

from ._advanced import (
    AdvancedDetection,
    create_advanced_detection,
    get_detection,
)
