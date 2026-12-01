import torch
from ultralytics import YOLO
from pathlib import Path
# from utils.data_loader import load_images
# from utils.preprocessing import preprocess_frame
import json
from utils.config import load_config
# import shutil


# class_id x_center y_center width height

config = load_config()
project_dir = Path(__file__).resolve().parent.parent
training = config["training"]
data_yaml = project_dir / training["dataset"]
checkpoint_path = project_dir / config["checkpoint"]
metrics_path = project_dir / config["metrics_file"]

if not data_yaml.is_file():
    raise FileNotFoundError(f"Dataset config not found: {data_yaml}")


model = YOLO(training["pretrained_weights"])

model.info()

# images = load_images(data_dir)

# for filename, image in images:
#     image = preprocess_frame(image, max_width=640)
#     results = model.predict(image, classes=[0], verbose=False)
#     results[0].show()

device = 0 if torch.cuda.is_available() else "cpu"

# results = model.train(
#     data=str(data_yaml),
#     epochs=training["epochs"],
#     imgsz=training["imgsz"],
#     batch=training["batch"],
#     patience=training["patience"],
#     workers=training["workers"],
#     cache=training["cache"],
#     cos_lr=training["cos_lr"],
#     close_mosaic=training["close_mosaic"],
#     single_cls=True,
#     device=device,
#     amp=device != "cpu",
#     project=str(project_dir / "runs"),
#     name="person_detection",
#     **training["augmentation"],
# )

# checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
# shutil.copy2(model.trainer.best, checkpoint_path)

#Minimum passing thresholds: Precision ≥ 0.85 Recall ≥ 0.80 F1-score ≥ 0.85 Average FPS ≥ 15 (for 720p video)
#I NEED GPU
#"detection_precision": 0.5034227868569048, => >0.85
# "detection_recall": 0.2163874286146515, => > 0.8
# "f1_score": 0.3026752330338163 => >0.85
#:D
# fps should be > 15, current 11 
# latency? 

best_model_path = (project_dir / checkpoint_path)
best_model = YOLO(str(best_model_path))

metrics = best_model.val(data=str(data_yaml), imgsz=training["imgsz"], device=device)

precision = metrics.box.mp
recall = metrics.box.mr

f1_score = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0
    else 0
)

metrics_path.parent.mkdir(parents=True, exist_ok=True)

performance_metrics = {}
if metrics_path.is_file():
    with open(metrics_path, "r") as file:
        performance_metrics = json.load(file)

performance_metrics.update({
    "detection_precision": float(precision),
    "detection_recall": float(recall),
    "f1_score": float(f1_score),
    "map50": float(metrics.box.map50),
    "map50_95": float(metrics.box.map)
})

with open(metrics_path, "w") as file:
    json.dump(performance_metrics, file, indent=4)
