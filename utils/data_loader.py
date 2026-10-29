from pathlib import Path
import cv2

def load_images(source):
    path = Path(source)
    
    if path.is_file():
        image_paths = [path]
        
    elif path.is_dir():
        image_paths = sorted(
            p for p in path.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    else: 
        raise FileNotFoundError(f"Invalid path: {path}")
    
    images = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Failed to load: {image_path}")
            continue

        images.append((image_path.name, image))
    
    return images

#0 for web cam 
def load_videos(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        print("Error: Could not open video file.")
    else:
        print("Video file opened successfully!")
    
    try:
        while True:
            sucess, frame = cap.read()
            
            if not sucess:
                break
            
            yield frame
            
    finally:
        cap.release()
        
# ##################TESTING###############################################
# images = load_images("data/raw_images/000001.jpg")


# for _, image in images:
#     cv2.imshow("TESTT", image)
#     cv2.waitKey(0)

# cv2.destroyAllWindows()
        

# video = load_videos("data/raw_videos/6387-191695740.mp4")

# try:
#     for frame in video:
#         cv2.imshow("Test", frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

# finally:
#     video.close()
#     cv2.destroyAllWindows()