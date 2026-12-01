import cv2
import os
from pathlib import Path

# --- SETTINGS TO CHANGE ---
# Just change the folder names here. Make sure they exist in your project.
INPUT_FOLDER_NAME = "output_dim"
OUTPUT_FOLDER_NAME = "processed_movement"
MINIMUM_MOVEMENT_AREA = 500  # Adjust this to change sensitivity (higher value = less sensitive)
# --------------------------


def process_video_for_movement(video_path, output_path, min_area):
    """
    Processes a single video file to detect and highlight movement.
    (This function remains the same)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=False)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = subtractor.apply(frame)
        _, thresh_mask = cv2.threshold(fg_mask, 250, 255, cv2.THRESH_BINARY)
        dilated_mask = cv2.dilate(thresh_mask, None, iterations=2)
        contours, _ = cv2.findContours(dilated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        movement_detected = False
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            
            movement_detected = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        if movement_detected:
            cv2.putText(frame, "Movement Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        writer.write(frame)

        # We can still show the video while it processes
        cv2.imshow(f"Processing {video_path.name}", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Processing stopped by user.")
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"✅ Finished processing. Saved to: {output_path}")

# --- MAIN EXECUTION BLOCK ---
# This part now uses the variables you set at the top.
if __name__ == "__main__":
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    
    # Path() creates a correct path regardless of whether you're on Windows, Mac, or Linux
    input_path = Path(INPUT_FOLDER_NAME)
    output_path = Path(OUTPUT_FOLDER_NAME)

    if not input_path.is_dir():
        print(f"Error: Input folder not found at '{input_path}'")
        print(f"Please create '{INPUT_FOLDER_NAME}' or change INPUT_FOLDER_NAME above.")
    else:
        # Create the output directory if it doesn't exist
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Input folder:  '{input_path}'")
        print(f"Output folder: '{output_path}'")
        print(f"Minimum movement area: {MINIMUM_MOVEMENT_AREA} pixels")
        print("-" * 30)

        video_files = [f for f in input_path.iterdir() if f.suffix.lower() in video_extensions]

        if not video_files:
            print("No video files found in the input folder.")
        else:
            for video_file in video_files:
                output_file = output_path / f"movement_{video_file.name}"
                print(f"🎬 Processing: '{video_file.name}'...")
                process_video_for_movement(video_file, output_file, MINIMUM_MOVEMENT_AREA)

            print("\n🎉 All videos processed!")
