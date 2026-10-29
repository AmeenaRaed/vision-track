from ultralytics import YOLO
from pathlib import Path
from utils.data_loader import load_images
from utils.preprocessing import preprocess_frame

# class_id x_center y_center width height

project_dir = Path(__file__).resolve().parent.parent

data_yaml = project_dir / "data" / "person_detection" / "dataset.yaml"

if not data_yaml.is_file():
    raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

model = YOLO("yolov8n.pt")

model.info()

# images = load_images(data_dir)

# for filename, image in images:
#     image = preprocess_frame(image, max_width=640)
#     results = model.predict(image, classes=[0], verbose=False)
#     results[0].show()

results = model.train(
    data=str(data_yaml),
    epochs=2,
    imgsz=320,
    batch=4,
    project=str(project_dir / "runs"),
    name="person_detection",
)


