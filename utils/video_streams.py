import json
import logging
import math
import tempfile
import time
import av
import cv2
import numpy as np
import streamlit as st
import torch
from fractions import Fraction
from pathlib import Path
from threading import Lock
from ultralytics import YOLO
from utils.config import load_config

config = load_config()
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / config["checkpoint"]
MODEL_INFERENCE_LOCK = Lock()
INFERENCE = config["inference"]
CLASS_IDS = sorted(config["classes"])
PROGRESS_UPDATE_INTERVAL = 5 #frames between Streamlit updates

logger = logging.getLogger("visiontrack")
logger.setLevel(logging.INFO)
if not logger.handlers:
    try:
        log_path = PROJECT_DIR / "logs" / "app_errors.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path)
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


def available_models():
    models = {"PyTorch (best.pt)": MODEL_PATH}
    optimized = {
        "Pruned PyTorch (best_pruned.pt)": PROJECT_DIR / config["pruned_checkpoint"],
        "Quantized ONNX (best_quantized.onnx)": PROJECT_DIR / config["onnx_checkpoint"],
    }
    models.update({label: path for label, path in optimized.items() if path.is_file() and path.stat().st_size > 0})
    return models


@st.cache_resource(show_spinner="Loading the VisionTrack model...")
def load_model(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {model_path}")
    return YOLO(str(model_path), task="detect")


def class_thresholds(confidence):
    if isinstance(confidence, dict):
        return {int(class_id): float(value) for class_id, value in confidence.items()}
    return {class_id: float(confidence) for class_id in CLASS_IDS}


#per-class detection thresholds: predict with the lowest one, then drop weaker detections of stricter classes
def filter_class_confidence(prediction, thresholds):
    boxes = prediction.boxes
    if boxes is None or len(boxes) == 0:
        return prediction
    limits = np.array([thresholds[int(class_id)] for class_id in boxes.cls.cpu().numpy()])
    return prediction[boxes.conf.cpu().numpy() >= limits]


def predict_frames(model, frames, thresholds, device, imgsz=None):
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    options = {
        "classes": list(thresholds),
        "conf": min(thresholds.values()),
        "iou": INFERENCE["iou"],
        "max_det": INFERENCE["max_det"],
        "imgsz": imgsz or INFERENCE["imgsz"],
        "device": device,
        "verbose": False,
    }
    if INFERENCE["half"] and use_cuda:
        options["quantize"] = 16 #FP16 on the GPU
    #exported ONNX models have a fixed batch size of one
    if isinstance(model.model, torch.nn.Module):
        predictions = model.predict(source=frames, **options)
    else:
        options.pop("quantize", None)
        predictions = [model.predict(source=frame, **options)[0] for frame in frames]

    if len(set(thresholds.values())) > 1:
        predictions = [filter_class_confidence(item, thresholds) for item in predictions]
    return predictions


def pixel_roi(roi_percent, width, height):
    left, top, right, bottom = roi_percent
    x1 = round(left * (width - 1) / 100)
    y1 = round(top * (height - 1) / 100)
    x2 = round(right * (width - 1) / 100)
    y2 = round(bottom * (height - 1) / 100)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("The ROI must have positive width and height.")
    return x1, y1, x2, y2

#convert the processed image into a video frame and sends it to the H.264 encoder.
def _encode_frame(record, frame):
    output_stream = record["output_stream"]
    if frame.shape[1] != output_stream.width or frame.shape[0] != output_stream.height:
        frame = cv2.copyMakeBorder(
            frame,
            0,
            output_stream.height - frame.shape[0],
            0,
            output_stream.width - frame.shape[1],
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
    video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
    for packet in output_stream.encode(video_frame):
        record["output_container"].mux(packet)


def show_live_metrics(placeholder, record):
    elapsed = max(time.perf_counter() - record["started_at"], 1e-9)
    with placeholder.container():
        columns = st.columns(3)
        columns[0].metric("Live FPS", f'{record["frame_count"] / elapsed:.1f}')
        columns[1].metric(
            "Live latency",
            f'{record["inference_seconds"] * 1000 / record["frame_count"]:.1f} ms',
        )
        columns[2].metric("Frames processed", record["frame_count"])


def process_videos(
    streams,
    model,
    confidence,
    device,
    progress_bars,
    imgsz=None,
    tracking_params=None,
    live_metrics=None,):
    from utils.multi_stream_tracking_helpers import person_detection

    thresholds = class_thresholds(confidence)
    live_metrics = live_metrics or {}
    results = {}
    with tempfile.TemporaryDirectory(prefix="visiontrack_") as temp_dir:
        records = []
        for index, stream in enumerate(streams):
            signature = stream["signature"]
            input_path = Path(temp_dir) / f"stream_{index}_input"
            output_path = Path(temp_dir) / f"stream_{index}_output.mp4"
            record = {
                **stream,
                "input_path": input_path,
                "output_path": output_path,
                "capture": None,
                "output_container": None,
                "output_stream": None,
                "tracker": None,
                "active": False,
                "frame_count": 0,
                "detection_count": 0,
                "inference_seconds": 0.0,
                "started_at": time.perf_counter(),
                "finished_at": None,
            }
            records.append(record)

            try:
                input_path.write_bytes(stream["file"].getvalue())
                capture = cv2.VideoCapture(str(input_path))
                record["capture"] = capture
                if not capture.isOpened():
                    raise ValueError("The uploaded file could not be opened as a video.")

                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                source_fps = capture.get(cv2.CAP_PROP_FPS)
                expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if width <= 0 or height <= 0:
                    raise ValueError("The video has invalid dimensions.")
                if not math.isfinite(source_fps) or source_fps <= 0:
                    source_fps = 25.0

                output_container = av.open(str(output_path), mode="w", format="mp4")
                record["output_container"] = output_container
                #vid encoder
                output_stream = output_container.add_stream(
                    "libx264", #encoder
                    rate=Fraction(source_fps).limit_denominator(1000),
                )
                output_stream.width = width + width % 2
                output_stream.height = height + height % 2
                output_stream.pix_fmt = "yuv420p"
                output_stream.options = {"movflags": "faststart", "preset": "ultrafast"}
                record["output_stream"] = output_stream
                record["expected_frames"] = expected_frames
                record["started_at"] = time.perf_counter()

                if stream["tracking_enabled"]:
                    roi = pixel_roi(stream["roi_percent"], width, height)
                    record["tracker"] = person_detection(
                        roi=roi, frame_rate=source_fps, **(tracking_params or {})
                    )
                record["active"] = True
            except Exception as error:
                logger.exception("Could not open stream %s", stream["name"])
                results[signature] = {"error": str(error)}
                if record["capture"] is not None:
                    record["capture"].release()
                    record["capture"] = None
                if record["output_container"] is not None:
                    record["output_container"].close()
                    record["output_container"] = None

        try:
            while any(record["active"] for record in records):
                frame_records = []
                frames = []
                for record in records:
                    if not record["active"]:
                        continue
                    has_frame, frame = record["capture"].read()
                    if not has_frame:
                        record["active"] = False
                        record["finished_at"] = time.perf_counter()
                        continue
                    frame_records.append(record)
                    frames.append(frame)

                if not frames:
                    break
                
                #threading lock
                inference_started = time.perf_counter()
                with MODEL_INFERENCE_LOCK:
                    predictions = predict_frames(model, frames, thresholds, device, imgsz)
                batch_latency = time.perf_counter() - inference_started
                if len(predictions) != len(frame_records):
                    raise RuntimeError("Model returned an unexpected number of results.")

                per_frame_latency = batch_latency / len(frame_records)
                for record, frame, prediction in zip(frame_records, frames, predictions):
                    if record["tracker"] is not None:
                        annotated_frame, detections = record["tracker"].update(
                            prediction, frame
                        )
                        record["detection_count"] += len(detections)
                    else:
                        annotated_frame = prediction.plot()
                        if prediction.boxes is not None:
                            record["detection_count"] += len(prediction.boxes)

                    _encode_frame(record, annotated_frame)
                    record["frame_count"] += 1
                    record["inference_seconds"] += per_frame_latency
                    if record["frame_count"] % PROGRESS_UPDATE_INTERVAL:
                        continue
                    if record["signature"] in live_metrics:
                        show_live_metrics(live_metrics[record["signature"]], record)
                    expected_frames = record["expected_frames"]
                    if expected_frames > 0:
                        progress_bars[record["signature"]].progress(
                            min(record["frame_count"] / expected_frames, 0.99),
                            text=(
                                f"Analyzing stream {record['index'] + 1}: "
                                f"{record['frame_count']} / {expected_frames} frames"
                            ),
                        )
        except Exception as error:
            logger.exception("Batched stream inference failed")
            for record in records:
                if record["active"]:
                    results[record["signature"]] = {"error": str(error)}
                    record["active"] = False
        finally:
            for record in records:
                if record["capture"] is not None:
                    record["capture"].release()
                if record["output_container"] is not None:
                    try:
                        if record["output_stream"] is not None:
                            for packet in record["output_stream"].encode():
                                record["output_container"].mux(packet)
                    finally:
                        record["output_container"].close()

        for record in records:
            signature = record["signature"]
            if signature in results:
                continue
            if record["frame_count"] == 0:
                results[signature] = {
                    "error": "No readable frames were found in the uploaded video."
                }
                continue

            output_bytes = record["output_path"].read_bytes()
            if not output_bytes:
                results[signature] = {"error": "The annotated video could not be saved."}
                continue

            tracker = record["tracker"]
            counter = tracker.counter if tracker is not None else None
            finished_at = record["finished_at"] or time.perf_counter()
            elapsed = max(finished_at - record["started_at"], 1e-9)
            results[signature] = {
                "video": output_bytes,
                "frame_count": record["frame_count"],
                "detections": record["detection_count"],
                "unique_people": len(tracker.unique_ids) if tracker is not None else None,
                "entered": counter.entered if counter is not None else None,
                "exited": counter.exited if counter is not None else None,
                "fps": record["frame_count"] / elapsed,
                "latency_ms": (
                    record["inference_seconds"] * 1000 / record["frame_count"]
                ),
            }

    successful_results = [
        result
        for result in results.values()
        if "fps" in result and "latency_ms" in result
    ]
    if successful_results:
        average_fps = sum(result["fps"] for result in successful_results) / len(
            successful_results
        )
        average_latency = sum(
            result["latency_ms"] for result in successful_results
        ) / len(successful_results)

        report_path = PROJECT_DIR / "reports" / "performance_metrics.json"
        performance_metrics = {}
        if report_path.is_file():
            with open(report_path, "r") as file:
                performance_metrics = json.load(file)

        performance_metrics.update({
            "average_fps_per_stream": average_fps,
            "average_latency_ms": average_latency,
        })

        with open(report_path, "w") as file:
            json.dump(performance_metrics, file, indent=4)

    return results
