# VisionTrack

VisionTrack is a Streamlit app for person detection, tracking, and ROI counting
in uploaded videos. It uses Ultralytics YOLO to detect people and a tracker with
unique IDs to count people entering and leaving a user-defined rectangular
region of interest (ROI).

## What the app does

- Accepts multiple uploaded video files and shows each one in its own tab.
- Lets you set the detection confidence per class, the inference device (CUDA or
  CPU, when available), the model variant (PyTorch, pruned, or quantized ONNX),
  and the inference image size.
- Lets you customize the tracker: activation threshold, lost track buffer,
  minimum consecutive frames, and minimum matching IoU.
- Lets you enable or disable detection and tracking for each video.
- Shows tracked IDs, ROI entry/exit counts, FPS, and inference latency.
- Shows live FPS and latency for every stream while it is processed, and a
  metrics dashboard with precision, recall, F1-score, average FPS, and average
  latency compared with the minimum thresholds.
- Plays and downloads the annotated video.

The current app processes uploaded files; it does not connect to webcams, RTSP
feeds, or other live camera sources.

## Setup

### Requirements

- Python and pip
- A YOLO checkpoint at `models/checkpoints/best.pt`

The app requires `best.pt` to load the detector. `best_quantized.onnx` is not
used by the current app.

### Install dependencies

From the project directory, create and activate a virtual environment, then
install the packages:

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the requirements:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### Check the model checkpoint

Place the trained weights at:

```text
models/checkpoints/best.pt
```

### Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload one or more supported videos,
configure each stream's detection, tracking, and ROI settings, then select
**Analyze streams**.

The app offers CUDA when PyTorch reports that CUDA is available. Otherwise,
select CPU.

## Reports and logs

- `reports/performance_metrics.json` stores evaluation metrics and the average
  FPS and latency from successful video analysis. It contains
  `detection_precision`, `detection_recall`, `f1_score`,
  `average_fps_per_stream`, and `average_latency_ms`, plus `map50` and
  `map50_95` after training.
- `reports/resolution_benchmark.json` stores the FPS and latency at 480p, 720p,
  and 1080p.
- `reports/optimization_report.json` compares the baseline, pruned, and
  quantized models.
- `reports/dataset_validation.json` stores the annotation validation summary.
- `logs/app_errors.log` stores application errors.

### Minimum thresholds

The thresholds are defined in `models/checkpoints/config.yaml`: precision ≥ 0.85,
recall ≥ 0.80, F1-score ≥ 0.85, and average FPS ≥ 15 (720p). Check them with:

```bash
python -m utils.check_metrics
```

## Project files

- `app.py` — Streamlit interface, per-video controls, and metrics dashboard.
- `models/yolo_person_detection.py` — transfer learning from pretrained YOLO
  weights, evaluation, and metrics report.
- `models/checkpoints/` — model weights (`best.pt`) and `config.yaml` with the
  training, augmentation, inference, tracking, and threshold settings.
- `utils/video_streams.py` — batched YOLO inference, video encoding, and runtime
  metrics.
- `utils/multi_stream_tracking_helpers.py` — tracking and annotation.
- `utils/counting_logic.py` — ROI entry/exit counting.
- `utils/preprocessing.py`, `utils/data_loader.py` — frame loading, resizing,
  and normalization.
- `utils/preprocess_mot17.py`, `utils/import_coco_persons.py` — dataset
  preparation.
- `utils/validate_dataset.py` — YOLO annotation validation and cleaning.
- `utils/optimize_model.py` — pruning and quantization.
- `utils/benchmark.py` — FPS and latency at several resolutions.
- `utils/check_metrics.py` — minimum threshold check.
- `utils/VisionTrack_Analysis.ipynb` — exploratory data analysis.
- `tests/` — unit tests (`python -m pytest tests`).
- `data/` — datasets (not committed), `reports/` — metrics and benchmarks.

## Datasets

The person detector was trained fully on cloud GPU infrastructure using
`people.ndjson`, a dataset provided by Ultralytics. The local MOT17 and COCO
datasets are used for dataset preparation, local validation, testing, and
optimization. They were not the training dataset used for the cloud-trained
model.

### Dataset sources

| Dataset | Use | Split or subset |
|---|---|---|
| `people.ndjson` (Ultralytics) | Full model training | Used only in the cloud training environment.  |
| [MOT17](https://motchallenge.net/data/MOT17/) | Local person detection data preparation and validation | The MOT17 `train` sequences are divided between local training-preparation and validation folders by whole sequence, using a 20% validation fraction and seed 42. The labeled local training frames use every third frame to reduce adjacent-frame duplication. |
| MOT17 test sequences | Additional test video frames | The MOT17 `test` sequences do not contain public ground-truth annotations. They are converted to full-rate MP4 files and YOLO test images; they are not used for the training or validation loss. |
| [COCO 2017](https://cocodataset.org/) | Diverse person images and background negatives | COCO `train2017` annotations are sampled into a person subset of up to 3,000 positive images, evenly grouped by person density, plus 300 background images without people. A 10% image-level validation split is kept separate, using seed 42. |
| Uploaded or raw benchmark videos | Runtime testing and application testing | Uploaded videos test detection, tracking, and counting in the Streamlit app. The benchmark uses `data/raw_videos/6387-191695740.mp4`, resized to 480p, 720p, and 1080p. |

The final combined dataset is `data/dataset_diverse.yaml`. It contains only the
`person` class:

```text
MOT17 training images + COCO person training images
MOT17 validation images + COCO person validation images
```

The validation report covers both sources and has 4,217 training images with
32,470 boxes and 1,905 validation images with 54,238 boxes. These totals include
empty/background images. MOT17 test sequences provide 5,919 unlabeled test
images for dataset preparation, not annotated model evaluation.

The cloud-only `data/people.ndjson` entry in
`models/checkpoints/config.yaml` identifies the dataset format used for training.
The file is not committed and is not active in the repository's current local
evaluation configuration, which uses `data/dataset_diverse.yaml`.

### Preparing MOT17

Run the converter after extracting MOT17:

```bash
python -m utils.preprocess_mot17 --train-frame-stride 3
```

The converter separates whole sequences between training and validation, so
frames from the same scene do not cross splits. It writes every third frame from
training sequences to the detector dataset to reduce redundant adjacent video
frames, while keeping all validation and test frames. Videos are written at
their original frame rate. Add `--overwrite` to regenerate an existing output
dataset.

### Making the dataset more diverse

MOT17 contains a few street scenes. To improve recall and precision without
changing MOT17, import a COCO person subset (CC BY 4.0 annotations):

```bash
python -m utils.import_coco_persons --max-images 3000 --negative-images 300
python -m utils.validate_dataset --fix
```

The importer downloads only the selected images, samples them evenly from sparse
to crowded scenes, skips images with unlabeled crowd regions, adds background
images without people as hard negatives, and keeps the validation and training
images separate. It writes `data/dataset_diverse.yaml`, which combines MOT17 and
COCO for training and validation. The validation results therefore cover both
sources and are not directly comparable with MOT17-only results.

Training uses the Ultralytics augmentations configured in
`models/checkpoints/config.yaml`, including HSV color changes, translation,
scale, left/right flips, mosaic, and erasing. The active configuration uses
YOLO26s pretrained weights, 100 epochs, 1280-pixel training images, automatic
batch selection, patience 30, and `lr0=0.01`.

## Cloud training and local evaluation

The model was trained entirely on cloud GPU infrastructure using the Ultralytics
`people.ndjson` dataset. The cloud run does not use the repository's local
MOT17/COCO combined dataset for training.

When a model is trained again in a cloud or other environment, upload the
Ultralytics dataset as `people.ndjson`, set `training.dataset` to that file, and
enable the `model.train(...)` call in `models/yolo_person_detection.py`. The
MOT17 and COCO tools remain available for separate local data preparation and
evaluation.

After training, copy the best checkpoint to `models/checkpoints/best.pt`.
The local evaluation script does not start a training run by itself:

```bash
python -m models.yolo_person_detection
```

It evaluates the checkpoint on the configured combined validation split and
writes precision, recall, F1-score, mAP50, and mAP50-95 to
`reports/performance_metrics.json` without removing existing FPS or latency
values. It uses CUDA mixed precision when CUDA is available and CPU otherwise.

## Optimization

```bash
python -m utils.optimize_model   # pruning + dynamic INT8 quantization (ONNX)
python -m utils.check_metrics
```

- **GPU**: the app and the benchmark run on CUDA when available, with FP16
  inference and batched frames from all streams.
- **Pruning**: 10% L1 unstructured pruning of the backbone and neck convolutions
  (`best_pruned.pt`). It mainly reduces the compressed model size.
- **Quantization**: dynamic INT8 quantization to `best_quantized.onnx`, intended
  for CPU inference.

A pruned or quantized model is only saved when its mAP50 is within
`optimization.max_map_drop` of the baseline. The benchmark writes the 720p
result to `average_fps_per_stream` and `average_latency_ms`.
