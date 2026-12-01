import cv2
import numpy as np
import os
import shutil
from experiments.classify_videos import reject_redundant_rois

def classify_lighting(video_path, output_dim_folder, output_bright_folder, luminance_threshold=55, frame_skip=15):
    """
    Classify video as bright or dim using average luminance of ROIs.
    Uses frame skipping for speed (processes every Nth frame).
    """
    if frame_skip < 1:
        raise ValueError("frame_skip must be at least 1")
    os.makedirs(output_dim_folder, exist_ok=True)
    os.makedirs(output_bright_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {video_path}")
        return

    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    roi_luminance_values = []

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames
        frame_count += 1
        if frame_count % frame_skip != 0:
            continue

        fg_mask = back_sub.apply(frame)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 20 or h < 20:
                continue
            rois.append((x, y, w, h))

        rois = reject_redundant_rois(rois)

        for (x, y, w, h) in rois:
            roi = frame[y:y+h, x:x+w]
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            mean_luminance = np.mean(gray_roi)
            roi_luminance_values.append(mean_luminance)

    cap.release()

    if not roi_luminance_values:
        print(f"No ROIs detected in {video_path}")
        return

    avg_luminance = np.mean(roi_luminance_values)
    classification = "bright" if avg_luminance >= luminance_threshold else "dim"

    if classification == "bright":
        dest_path = os.path.join(output_bright_folder, os.path.basename(video_path))
    else:
        dest_path = os.path.join(output_dim_folder, os.path.basename(video_path))

    if os.path.abspath(video_path) != os.path.abspath(dest_path):
        shutil.copy2(video_path, dest_path)
    print(f"{video_path} → {classification.upper()} (avg luminance: {avg_luminance:.2f}) [processed every {frame_skip}th frame]")


if __name__ == "__main__":
    input_folder = "input_videos"
    dim_folder = "output_dim"
    bright_folder = "output_bright"

    for video_file in os.listdir(input_folder):
        if video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            classify_lighting(os.path.join(input_folder, video_file), dim_folder, bright_folder, frame_skip=15)
