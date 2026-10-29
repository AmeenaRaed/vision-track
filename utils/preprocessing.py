import cv2
import numpy as np
from utils.data_loader import load_videos

def preprocess_frame(frame, max_width=None, normalize=False):
    #validation
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Invalid or empty frame.")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    if frame.dtype != np.uint8:
        raise ValueError("Expected uint8 image data.")
    
    #resizing 
    if max_width is not None:
        if max_width <= 0:
            raise ValueError("max_width must be positive.")

        height, width = frame.shape[:2]

        if width > max_width:
            scale = max_width / width
            new_height = round(height * scale)

            frame = cv2.resize(
                frame,
                (max_width, new_height),
                interpolation=cv2.INTER_AREA
            )
            
        #Normalization
        if normalize:
            frame = frame.astype(np.float32) / 255.0
    
    return frame


###################Testing########################
# image = cv2.imread("data/raw_images/000001.jpg")

# processed = preprocess_frame(image, max_width=640)

# print("Original shape:", image.shape)
# print("Processed shape:", processed.shape)

# cv2.imshow("Processed Image", processed)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# video = load_videos("data/raw_videos/42696-432087106.mp4")

# try:
#     for frame in video:
#         processed = preprocess_frame(frame, max_width=640)

#         cv2.imshow("Processed Video", processed)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
# finally:
#     video.close()
#     cv2.destroyAllWindows()