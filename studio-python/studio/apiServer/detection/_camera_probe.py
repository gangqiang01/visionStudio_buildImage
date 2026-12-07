"""Isolated one-frame probe for camera sources without a healthy reader."""
import sys

import cv2


def main():
    source = sys.stdin.read().strip()
    if not source:
        raise ValueError("Camera probe source is empty")
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            return 1
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None:
                return 0
        return 1
    finally:
        cap.release()


if __name__ == '__main__':
    sys.exit(main())
