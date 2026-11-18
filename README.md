# VisionTrack

VisionTrack is a Streamlit app for person detection, tracking, and ROI counting
in uploaded videos. It uses Ultralytics YOLO to detect people and a tracker with
unique IDs to count people entering and leaving a user-defined rectangular
region of interest (ROI).

## What the app does

- Accepts multiple uploaded video files and shows each one in its own tab.
- Lets you set the detection confidence and inference device (CUDA or CPU, when
  available).
- Lets you enable or disable detection and tracking for each video.
- Shows tracked IDs, ROI entry/exit counts, FPS, and inference latency.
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
  FPS and latency from successful video analysis.
- `logs/app_errors.log` stores application errors.

## Project files

- `app.py` — Streamlit interface and per-video controls.
- `utils/video_streams.py` — YOLO inference, video encoding, and runtime metrics.
- `utils/multi_stream_tracking_helpers.py` — tracking and annotation.
- `utils/counting_logic.py` — ROI entry/exit counting.
- `models/checkpoints/` — model weights and configuration.
- `data/person_detection/dataset.yaml` — dataset configuration for training and
  evaluation.

## Dataset Path for finetuning
https://motchallenge.net/data/MOT17/ 
