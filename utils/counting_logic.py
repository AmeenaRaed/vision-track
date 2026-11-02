import cv2
import supervision as sv


class CountingLogic:
    #left-to-right is an entry (placeholder :D)
    def __init__(self, frame_width, frame_height, line_x=None, line_y=None):
        self.line_x = frame_width // 2 if line_x is None else line_x
        if not 0 <= self.line_x < frame_width:
            raise ValueError("line_x must be within the frame width.")

        self.line_zone = sv.LineZone(
            start=sv.Point(self.line_x, 0),
            end=sv.Point(self.line_x, frame_height - 1),
            triggering_anchors=(sv.Position.BOTTOM_CENTER,),
        )

    def update(self, detections: sv.Detections, frame):
        if detections.tracker_id is None:
            detections = sv.Detections.empty()
        self.line_zone.trigger(detections)

        cv2.line(
            frame,
            (self.line_x, 0),
            (self.line_x, frame.shape[0] - 1),
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Entered: {self.line_zone.in_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Exited: {self.line_zone.out_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )
        return frame
