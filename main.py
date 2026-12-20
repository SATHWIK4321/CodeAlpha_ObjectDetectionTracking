import cv2
from ultralytics import YOLO

# Pre-trained YOLOv8 model (downloads automatically on first run)
model = YOLO("yolov8n.pt")

# 0 = webcam. For a video file, use e.g. "video.mp4"
SOURCE = 0
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    raise RuntimeError("Could not open video source")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect and track objects (ByteTrack, a SORT-family tracker)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    # Draw bounding boxes, labels and tracking IDs
    annotated = results[0].plot()

    cv2.imshow("Object Detection and Tracking - CodeAlpha", annotated)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()