import supervision as sv
from trackers import ByteTrackTracker

class person_detection: #For multistream
    
    def __init__(self):
        self.tracker = ByteTrackTracker(track_activation_threshold=0.25)
        self.unique_ids = set()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
    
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
        
        for id in detections.tracker_id:
            if id is not None and id != -1:
                self.unique_ids.add(int(id))
            
        # person i
        labels = [
        f"Person {tracker_id}"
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
    
        return annotated_frame, detections
    
    