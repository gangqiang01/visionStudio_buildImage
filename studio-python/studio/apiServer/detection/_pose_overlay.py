import cv2
import numpy as np


# COCO-17, zero-based: legs, torso, arms, then head and neck.
_COCO_LIMBS = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)
_KEYPOINT_CONFIDENCE = 0.5


def draw_pose_skeleton(frame: np.ndarray, keypoints: np.ndarray) -> None:
    """Draw standard COCO-17 links and joints in place, using frame-pixel coordinates."""
    if keypoints.shape not in ((17, 2), (17, 3)):
        return

    height, width = frame.shape[:2]
    points = {}
    for index, row in enumerate(keypoints):
        x, y = row[:2]
        if not (0 <= x < width and 0 <= y < height) or (x == 0 and y == 0):
            continue
        if len(row) == 3 and not (_KEYPOINT_CONFIDENCE <= row[2] <= 1.0):
            continue
        points[index] = (int(x), int(y))

    for start, end in _COCO_LIMBS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(frame, point, 3, (0, 255, 255), -1, cv2.LINE_AA)
