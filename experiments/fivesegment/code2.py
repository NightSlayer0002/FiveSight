import cv2
import numpy as np

def get_regions(frame):
    h, w, _ = frame.shape
    half_h, half_w = h // 2, w // 2
    
    # Quadrants
    R1 = (0, half_h, 0, half_w)        # y1:y2, x1:x2
    R2 = (0, half_h, half_w, w)
    R3 = (half_h, h, 0, half_w)
    R4 = (half_h, h, half_w, w)
    
    # Central square (R5) - here size is half of height & width
    ch = h // 2
    cw = w // 2
    y1 = h//4
    y2 = y1 + ch
    x1 = w//4
    x2 = x1 + cw
    R5 = (y1, y2, x1, x2)
    
    return [R1, R2, R3, R4, R5]

def is_triggered(region_img, brightness_thresh=100):
    gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) > brightness_thresh

cap = cv2.VideoCapture(0)  # Change to file path if needed

while True:
    ret, frame = cap.read()
    if not ret:
        break

    regions = get_regions(frame)
    triggered_regions = []
    mask = np.zeros_like(frame, dtype=np.uint8)
    mask[:] = (128, 128, 128)  # Gray background

    for idx, (y1, y2, x1, x2) in enumerate(regions):
        region_img = frame[y1:y2, x1:x2]
        if is_triggered(region_img):
            continue
        else:
            triggered_regions.append(idx+1)
            mask[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

    cv2.imshow("Monitored", mask)
    print(f"Triggered regions: {triggered_regions}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
