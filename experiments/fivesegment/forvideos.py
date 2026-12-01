import cv2
import numpy as np
from pathlib import Path

# --- SETTINGS TO CHANGE ---
# 1. Put the name of your source video here
# The 'r' before the string fixes the SyntaxError by treating backslashes as normal characters.
INPUT_VIDEO_FILE = "input_videos/video1.mp4"

# 2. This will be the name of the saved video
OUTPUT_VIDEO_FILE = "output_brightness_mask.mp4" 
# --------------------------


# This is your original function, unchanged.
def get_regions(frame):
    h, w, _ = frame.shape
    half_h, half_w = h // 2, w // 2
    
    # Quadrants
    R1 = (0, half_h, 0, half_w)      # y1:y2, x1:x2
    R2 = (0, half_h, half_w, w)
    R3 = (half_h, h, 0, half_w)
    R4 = (half_h, h, half_w, w)
    
    # Central square (R5)
    ch = h // 2
    cw = w // 2
    y1 = h//4
    y2 = y1 + ch
    x1 = w//4
    x2 = x1 + cw
    R5 = (y1, y2, x1, x2)
    
    return [R1, R2, R3, R4, R5]

# This is your original function, unchanged.
def is_triggered(region_img, brightness_thresh=100):
    gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)
    # NOTE: The original logic showed the frame when it was NOT triggered (dark).
    # This keeps that exact logic.
    return np.mean(gray) > brightness_thresh

# --- Main Video Processing Block ---
if __name__ == "__main__":
    input_path = Path(INPUT_VIDEO_FILE)
    output_path = Path(OUTPUT_VIDEO_FILE)

    # Check if the input video file exists
    if not input_path.is_file():
        print(f"Error: Input video not found at '{input_path}'")
        print("Please make sure the video file is in your project folder and the name is correct.")
    else:
        # Open the video file for reading
        cap = cv2.VideoCapture(str(input_path))

        # Get video properties for the output writer
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        # Define the video writer to save the results
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 files
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))
        
        print(f"Processing '{input_path.name}'. Press 'q' in the video window to stop early.")
        
        # This is your original `while` loop, modified for file I/O
        while True:
            ret, frame = cap.read()
            if not ret:
                break # Reached the end of the video

            regions = get_regions(frame)
            triggered_regions = []
            mask = np.zeros_like(frame, dtype=np.uint8)
            mask[:] = (128, 128, 128)  # Gray background

            for idx, (y1, y2, x1, x2) in enumerate(regions):
                region_img = frame[y1:y2, x1:x2]
                
                # Your original logic is here:
                # If the region IS bright, you 'continue', doing nothing.
                # If the region IS NOT bright, you show it.
                if is_triggered(region_img):
                    continue
                else:
                    triggered_regions.append(idx + 1)
                    mask[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
            
            # Add text to the screen showing the active "dark" regions
            info_text = f"Showing Dark Regions: {triggered_regions}"
            cv2.putText(mask, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Show the frame on screen as it processes
            cv2.imshow("Monitored", mask)
            
            # Write the final masked frame to the output file
            writer.write(mask)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"✅ Processing finished. Video saved as '{output_path.name}'.")

