import cv2
import numpy as np
import os
from pathlib import Path

# --- SETTINGS TO CHANGE ---
INPUT_FOLDER_NAME = "output_dim"
OUTPUT_FOLDER_NAME = "processed_explainable_ai"

# --- Motion monitoring settings ---
# Foreground-pixel threshold for each region.
INTENSITY_THRESHOLD = 1500

FRAME_EXTRACTION_DURATION = 60 # How many frames the stimulus remains active.

# Preprocessing: "CLAHE" for local contrast or "NEGATION" for intensity inversion.
DARK_VIDEO_TECHNIQUE = "NEGATION" 

# Optional foreground-mask and processed-frame previews.
SHOW_DEBUG_MASK = True
SHOW_ENHANCED_CONTRAST_VIEW = True
# --------------------------


def get_five_regions(frame_shape):
    """
    Create four quadrants and an overlapping centre region.
    A small margin separates the outer quadrant boxes.
    """
    h, w = frame_shape[:2]
    half_h, half_w = h // 2, w // 2

    regions = {
        "R1": (1, 1, half_w - 1, half_h - 1),
        "R2": (half_w + 1, 1, w - 1, half_h - 1),
        "R3": (1, half_h + 1, half_w - 1, h - 1),
        "R4": (half_w + 1, half_h + 1, w - 1, h - 1),
    }
    cx, cy = w // 4, h // 4
    regions["R5"] = (cx, cy, w - cx, h - cy)

    return regions

def process_video_explainable(video_path, output_path, regions):
    """
    Monitor regional foreground activity and display the trigger evidence.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    # Video writer setup
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    regions = get_five_regions((frame_height, frame_width))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    # MOG2 background model with a low foreground-matching threshold.
    subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=12, detectShadows=False)
    
    # Tool for enhancing contrast if CLAHE method is chosen
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    stimulus_active = False
    stimulus_region = None
    frame_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()

        # Apply the selected preprocessing method.
        if DARK_VIDEO_TECHNIQUE == "CLAHE":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            enhanced_gray = clahe.apply(gray)
            enhanced_frame = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
        elif DARK_VIDEO_TECHNIQUE == "NEGATION":
            # Invert pixel intensities.
            enhanced_frame = cv2.bitwise_not(frame)
        else:
            # Use the original frame for other settings.
            enhanced_frame = frame

        # Estimate foreground from the processed frame.
        fg_mask = subtractor.apply(enhanced_frame)
        
        # Remove small isolated foreground specks.
        kernel = np.ones((3,3), np.uint8)
        cleaned_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        if stimulus_active and frame_counter >= FRAME_EXTRACTION_DURATION:
            stimulus_active = False
            stimulus_region = None
            frame_counter = 0
            print("Stimulus OFF. Resetting monitor.")

        for name, (x1, y1, x2, y2) in regions.items():
            region_mask = cleaned_mask[y1:y2, x1:x2]
            net_intensity = int(np.sum(region_mask == 255))
            box_color = (255, 178, 50)
            thickness = 2
            text = f"{name}: {net_intensity}"

            if not stimulus_active and net_intensity > INTENSITY_THRESHOLD:
                print(f"Stimulus ON. Triggered by {name} with intensity {net_intensity}.")
                stimulus_active = True
                stimulus_region = name
                frame_counter = 0

            if stimulus_active and name == stimulus_region:
                box_color = (0, 0, 255)
                thickness = 4
                text += f" [ACTIVE {frame_counter}/{FRAME_EXTRACTION_DURATION}]"

            cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, thickness)
            cv2.putText(overlay, text, (x1 + 10, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

        alpha = 0.6
        final_frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        if stimulus_active:
            frame_counter += 1
            cv2.putText(final_frame, f"MOTION TRIGGER (from {stimulus_region})",
                        (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        writer.write(final_frame)
        cv2.imshow(f"Five-region motion monitor - {video_path.name}", final_frame)

        if SHOW_DEBUG_MASK:
            cv2.imshow("Foreground mask", cleaned_mask)
        
        if SHOW_ENHANCED_CONTRAST_VIEW:
            cv2.imshow(f"Enhanced View ({DARK_VIDEO_TECHNIQUE})", enhanced_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"✅ Finished processing. Saved to: {output_path}")

# --- Batch processing ---
if __name__ == "__main__":
    input_path = Path(INPUT_FOLDER_NAME)
    output_path = Path(OUTPUT_FOLDER_NAME)

    if not input_path.is_dir():
        print(f"Error: Input folder not found at '{input_path}'")
    else:
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"Input folder:  '{input_path}'")
        print(f"Output folder: '{output_path}'")
        print("-" * 30)

        video_files = [f for f in input_path.iterdir() if f.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']]

        if not video_files:
            print("No video files found in the input folder.")
        else:
            first_cap = cv2.VideoCapture(str(video_files[0]))
            if not first_cap.isOpened():
                 print(f"Could not open first video to get dimensions: {video_files[0]}")
            else:
                ret, first_frame = first_cap.read()
                if ret:
                    regions = get_five_regions(first_frame.shape)
                    first_cap.release()

                    for video_file in video_files:
                        output_file = output_path / f"explained_{video_file.name}"
                        print(f"🎬 Processing: '{video_file.name}'...")
                        process_video_explainable(video_file, output_file, regions)
                    print("\n🎉 All videos processed!")
                else:
                    first_cap.release()
                    print("Could not read a frame from the first video.")

