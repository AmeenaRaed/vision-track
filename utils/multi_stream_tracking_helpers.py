import supervision as sv
from trackers import ByteTrackTracker
from utils.config import load_config
from utils.counting_logic import CountingLogic

TRACKING_DEFAULTS = load_config()["tracking"]

class person_detection: #For multistream
    
    def __init__(self, line_x=None, roi=None, frame_rate=30.0, **tracking_params):
        self.tracker = ByteTrackTracker(
            frame_rate=frame_rate, **{**TRACKING_DEFAULTS, **tracking_params}
        )
        self.unique_ids = set()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.line_x = line_x
        self.roi = roi
        self.counter: CountingLogic | None = None
    
    def update(self, yolo_result, frame):
        detections = sv.Detections.from_ultralytics(yolo_result)
        detections = detections[detections.class_id == 0]

        # print("Before tracking:")
        # print("Boxes:", len(detections))
        # print("Confidence:", detections.confidence)
        
        #update the tracker and assign ids
        detections = self.tracker.update(detections)

        # print("After tracking:")
        # print("Tracker IDs:", detections.tracker_id)        
        
        if detections.tracker_id is not None:
            for id in detections.tracker_id:
                if id is not None and id != -1:
                    self.unique_ids.add(int(id))
            
        # person i
        labels = [
        f"Person {tracker_id}" if tracker_id >= 0 else "Person"
        for tracker_id in detections.tracker_id
        ]
        
        #draw box
        annotated_frame = self.box_annotator.annotate(
            scene=frame.copy(), #copy of frame
            detections=detections
        )
        
        #draw id's
        annotated_frame = self.label_annotator.annotate(
        scene=annotated_frame,
        detections=detections,
        labels=labels
        )

        if self.counter is None:
            height, width = frame.shape[:2]
            self.counter = CountingLogic(width, height, line_x=self.line_x, roi=self.roi)
        annotated_frame = self.counter.update(detections, annotated_frame)

        return annotated_frame, detections
    