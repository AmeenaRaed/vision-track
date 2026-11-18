import cv2
import supervision as sv

class CountingLogic:
    def __init__(self, frame_width, frame_height, line_x=None, line_y=None, roi=None):
        self.entered = 0
        self.exited = 0
        self.roi = roi
        self.track_states = {}

        if roi is None:
            self.line_x = frame_width // 2 if line_x is None else line_x
            if not 0 <= self.line_x < frame_width:
                raise ValueError("line_x must be within the frame width.")
            self.line_zone = sv.LineZone(
                start=sv.Point(self.line_x, 0),
                end=sv.Point(self.line_x, frame_height - 1),
                triggering_anchors=(sv.Position.BOTTOM_CENTER,),
            )
        else:
            x1, y1, x2, y2 = roi
            if not (0 <= x1 < x2 < frame_width and 0 <= y1 < y2 < frame_height):
                raise ValueError("ROI must be an in-frame rectangle with positive area.")
            self.roi = (x1, y1, x2, y2)
            self.line_zone = None

    def update(self, detections: sv.Detections, frame):
        if detections.tracker_id is None:
            detections = sv.Detections.empty()

        if self.roi is None:
            self.line_zone.trigger(detections)
            self.entered = self.line_zone.in_count
            self.exited = self.line_zone.out_count
            cv2.line(
                frame,
                (self.line_x, 0),
                (self.line_x, frame.shape[0] - 1),
                (0, 255, 255),
                2,
            )
        else:
            x1, y1, x2, y2 = self.roi
            for box, tracker_id in zip(detections.xyxy, detections.tracker_id):
                if tracker_id is None or tracker_id < 0:
                    continue
                foot_x = int((box[0] + box[2]) / 2)
                foot_y = int(box[3])
                is_inside = x1 <= foot_x <= x2 and y1 <= foot_y <= y2
                track_id = int(tracker_id)
                was_inside = self.track_states.get(track_id)
                if was_inside is not None and was_inside != is_inside:
                    if is_inside:
                        self.entered += 1
                    else:
                        self.exited += 1
                self.track_states[track_id] = is_inside

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                frame,
                "Counting ROI",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        cv2.putText(
            frame,
            f"Entered: {self.entered}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Exited: {self.exited}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )
        return frame
