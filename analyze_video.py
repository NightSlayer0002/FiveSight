"""Five-region motion analysis with visible evidence and a timestamped event log."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def get_five_regions(frame_shape):
    """Four quadrants and an overlapping centre; coordinates are x1, y1, x2, y2."""
    h, w = frame_shape[:2]
    if h < 4 or w < 4:
        raise ValueError("Frames must be at least 4 x 4 pixels")
    return {
        "R1": (0, 0, w // 2, h // 2),
        "R2": (w // 2, 0, w, h // 2),
        "R3": (0, h // 2, w // 2, h),
        "R4": (w // 2, h // 2, w, h),
        "R5": (w // 4, h // 4, w - w // 4, h - h // 4),
    }


def analyze_video(video_path, output_dir, *, technique="clahe", motion_threshold=0.02,
                  warmup_frames=30, hold_frames=15, show=False):
    """Save annotated.mp4, events.csv and summary.json; never move the input.

    A score is the fraction of foreground pixels in a region, not confidence.
    Nearby triggers join one event; its end is just after the last motion frame.
    """
    if technique not in ("none", "clahe", "negation"):
        raise ValueError("technique must be none, clahe or negation")
    if not math.isfinite(motion_threshold) or not 0 < motion_threshold <= 1:
        raise ValueError("motion_threshold must be greater than 0 and at most 1")
    if warmup_frames < 1 or hold_frames < 0:
        raise ValueError("warmup_frames must be positive and hold_frames nonnegative")

    video_path, output_dir = Path(video_path), Path(output_dir)
    outputs = [output_dir / name for name in ("annotated.mp4", "events.csv", "summary.json")]
    if video_path.resolve() in [path.resolve() for path in outputs]:
        raise ValueError("Output must not overwrite the input video")
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video: {video_path}")
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Video contains no readable frames: {video_path}")
        regions = get_five_regions(frame.shape)
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has invalid FPS; cannot calculate event timestamps")
        output_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(outputs[0]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise OSError(f"Cannot write MP4: {outputs[0]}")

        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=12, detectShadows=False)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        kernel = np.ones((3, 3), np.uint8)
        events, current = [], None
        frame_index, brightness_sum, motion_frames = 0, 0.0, 0
        stopped_early = False

        while ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_sum += float(gray.mean())
            if technique == "clahe":
                processed = clahe.apply(gray)
            elif technique == "negation":
                processed = cv2.bitwise_not(gray)
            else:
                processed = gray

            warming_up = frame_index < warmup_frames
            # Learn quickly at startup, then adapt slowly so moving objects persist.
            mask = subtractor.apply(processed, learningRate=-1 if warming_up else 0.005)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            scores = {}
            for name, (x1, y1, x2, y2) in regions.items():
                crop = mask[y1:y2, x1:x2]
                scores[name] = float(np.count_nonzero(crop == 255) / crop.size)
            triggered = [] if warming_up else [
                name for name, score in scores.items() if score >= motion_threshold]

            if triggered:
                motion_frames += 1
                if current is None:
                    current = {"start_frame": frame_index, "end_frame_exclusive": frame_index + 1,
                               "regions": set(), "peak_motion_fraction": 0.0}
                current["end_frame_exclusive"] = frame_index + 1
                current["regions"].update(triggered)
                current["peak_motion_fraction"] = max(
                    current["peak_motion_fraction"], max(scores[name] for name in triggered))
            elif current is not None and frame_index - current["end_frame_exclusive"] >= hold_frames:
                events.append(current)
                current = None

            annotated = frame.copy()
            for name, (x1, y1, x2, y2) in regions.items():
                color = (50, 60, 240) if name in triggered else (240, 180, 50)
                cv2.rectangle(annotated, (x1, y1), (x2 - 1, y2 - 1), color, 2)
                scale = max(0.3, min(0.65, w / 1000))
                cv2.putText(annotated, f"{name}: {scores[name]:.1%}", (x1 + 4, y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            status = "BACKGROUND WARMUP" if warming_up else (
                "MOTION: " + ", ".join(triggered) if triggered else "NO MOTION")
            cv2.putText(annotated, f"{frame_index / fps:.2f}s | {status}", (6, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.3, min(0.6, w / 1200)),
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(annotated)
            frame_index += 1
            if show:
                cv2.imshow("FiveSight", annotated)
                cv2.imshow("Foreground evidence", mask)
                cv2.imshow(f"Preprocessing: {technique}", processed)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_early = True
                    break
            ok, frame = cap.read()

        if current is not None:
            events.append(current)
        rows = []
        for event in events:
            start = event["start_frame"] / fps
            end = event["end_frame_exclusive"] / fps
            rows.append({
                "start_frame": event["start_frame"],
                "end_frame_exclusive": event["end_frame_exclusive"],
                "start_seconds": round(start, 4), "end_seconds": round(end, 4),
                "duration_seconds": round(end - start, 4),
                "regions": ";".join(sorted(event["regions"])),
                "peak_motion_fraction": round(event["peak_motion_fraction"], 6),
                "reason": f"Foreground fraction >= threshold {motion_threshold:.1%} in listed regions",
            })
        fields = ["start_frame", "end_frame_exclusive", "start_seconds", "end_seconds",
                  "duration_seconds", "regions", "peak_motion_fraction", "reason"]
        with outputs[1].open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=fields)
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        mean_brightness = brightness_sum / frame_index
        summary = {
            "source": video_path.name, "status": "stopped_early" if stopped_early else (
                "insufficient_background" if frame_index <= warmup_frames else "complete"),
            "frames_processed": frame_index, "fps": fps, "width": w, "height": h,
            "duration_seconds": round(frame_index / fps, 4), "technique": technique,
            "mean_grayscale_brightness": round(mean_brightness, 2),
            "lighting": "dim" if mean_brightness < 55 else "bright",
            "lighting_threshold": 55, "motion_threshold": motion_threshold,
            "warmup_frames": warmup_frames, "hold_frames": hold_frames,
            "motion_frames": motion_frames, "event_count": len(rows),
            "regions": regions, "events": rows,
        }
        outputs[2].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="FiveSight: explainable five-region motion analysis")
    parser.add_argument("input", type=Path, help="Video file or folder of videos")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--technique", choices=("none", "clahe", "negation"), default="clahe")
    parser.add_argument("--motion-threshold", type=float, default=0.02,
                        help="Foreground fraction per region (default: 0.02 = 2%%)")
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--hold-frames", type=int, default=15,
                        help="Merge triggers separated by at most this many quiet frames")
    parser.add_argument("--show", action="store_true", help="Preview video, mask and processed view")
    args = parser.parse_args()
    extensions = {".mp4", ".avi", ".mov", ".mkv"}
    videos = sorted(path for path in args.input.iterdir() if path.suffix.lower() in extensions
                    and path.is_file()) if args.input.is_dir() else [args.input]
    if not videos:
        parser.error(f"No videos found in {args.input}")
    for video in videos:
        try:
            # Include the extension to distinguish e.g. clip.mp4 and clip.avi.
            summary = analyze_video(video, args.output / video.name, technique=args.technique,
                                    motion_threshold=args.motion_threshold, warmup_frames=args.warmup_frames,
                                    hold_frames=args.hold_frames, show=args.show)
        except (OSError, ValueError, cv2.error) as error:
            parser.exit(1, f"Error: {error}\n")
        print(f"{video.name}: {summary['event_count']} motion events, {summary['lighting']}, "
              f"{summary['status']} -> {args.output / video.name}")


if __name__ == "__main__":
    main()
