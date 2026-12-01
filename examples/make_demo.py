"""Generate a small artificial video so the project can be tried without CCTV footage."""
from pathlib import Path

import cv2
import numpy as np


def main():
    destination = Path("input_videos/demo.mp4")
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("Could not create demo MP4")
    for i in range(300):
        frame = np.full((360, 640, 3), 30, np.uint8)
        cv2.putText(frame, "SYNTHETIC DEMO", (225, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (130, 130, 130), 1, cv2.LINE_AA)
        if 60 <= i < 125:
            x = 30 + (i - 60) * 4
            cv2.rectangle(frame, (x, 105), (x + 54, 159), (180, 180, 180), -1)
        if 200 <= i < 265:
            x = 325 + (i - 200) * 4
            cv2.rectangle(frame, (x, 235), (x + 54, 289), (190, 190, 190), -1)
        writer.write(frame)
    writer.release()
    print(f"Created {destination}")


if __name__ == "__main__":
    main()
