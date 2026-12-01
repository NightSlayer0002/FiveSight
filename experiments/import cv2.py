import cv2
import numpy as np

# === Parameters ===
# Grayscale brightness thresholds (0-255).
DARK_THRESHOLD = 40
BRIGHT_THRESHOLD = 100

# === Main Real-Time Camera Loop ===
cap = cv2.VideoCapture(0)  # Change index for other cameras

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate average brightness
    avg_brightness = np.mean(gray_frame)

    # Classify lighting for entire frame
    if avg_brightness < DARK_THRESHOLD:
        lum_label = "Dark"
    elif avg_brightness < BRIGHT_THRESHOLD:
        lum_label = "Dim"
    else:
        lum_label = "Bright"

    # Display brightness and label
    cv2.putText(frame, f"Lighting: {lum_label} ({avg_brightness:.2f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Real-Time Lighting Classification", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
