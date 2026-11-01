from pathlib import Path

import cv2
from ultralytics import YOLO

from utils.data_loader import load_videos
from utils.multi_stream_tracking_helpers import person_detection

#lag solution?? 
#Overlap?
#bad accuracy(-1 ids) => YOLO model is weak cuz I am broke and don't have a GPU yay

ROOT = Path(__file__).resolve().parent

# video_path = ROOT / "data" / "raw_videos" / "6387-191695740.mp4"
video_path = ROOT / "data" / "person_detection" / "videos" /"train"/"MOT17-11.mp4"
model_path = ROOT / "models" / "checkpoints" / "best.pt"

model = YOLO(str(model_path))

tracker = person_detection()

for frame in load_videos(str(video_path)):

    # Detect people
    result = model.predict(
        frame,
        classes=[0],
        verbose=False
    )[0]

    # Track people
    annotated_frame, detections = tracker.update(result, frame)

    print("Tracker IDs:", detections.tracker_id)
    print("Number of detections:", len(detections))

    # Display annotated video
    cv2.imshow("VisionTrack - Person Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
