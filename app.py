import logging
import math
import tempfile
import time
import av
import cv2
import streamlit as st
import torch
from ultralytics import YOLO
from pathlib import Path
from fractions import Fraction
import json

#Multistream TODO 
# 1) parallel video processing rather than seq
# 2) Adding more videos without needing to process prev videos again 
# 3) Changing settings for one vid without resetting everything 

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "checkpoints" / "best.pt"
SUPPORTED_VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "mpeg", "mpg", "webm"]
OUTPUT_FORMAT_VERSION = "h264" #video compression standard


def _configure_logging():
    app_logger = logging.getLogger("visiontrack")
    app_logger.setLevel(logging.INFO)
    if app_logger.handlers:
        return app_logger

    try:
        log_path = PROJECT_DIR / "logs" / "app_errors.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path)
    except OSError as error:
        handler = logging.StreamHandler()
        app_logger.warning("Could not open the app log file: %s", error)

    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    app_logger.addHandler(handler)
    return app_logger


logger = _configure_logging()


@st.cache_resource(show_spinner="Loading the VisionTrack model...")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


def process_video(video_bytes, model, confidence, device, tracking_enabled, progress):
    tracker = None
    if tracking_enabled:
        from utils.multi_stream_tracking_helpers import person_detection

        tracker = person_detection()

    with tempfile.TemporaryDirectory(prefix="visiontrack_") as temp_dir:
        input_path = Path(temp_dir) / "input_video"
        output_path = Path(temp_dir) / "annotated_video.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        output_container = None
        output_stream = None
        try:
            if not capture.isOpened():
                raise ValueError("The uploaded file could not be opened as a video.")

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            source_fps = capture.get(cv2.CAP_PROP_FPS)
            expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if width <= 0 or height <= 0:
                raise ValueError("The uploaded video has invalid dimensions.")
            if not math.isfinite(source_fps) or source_fps <= 0:
                source_fps = 25.0

            output_container = av.open(str(output_path), mode="w", format="mp4")
            output_stream = output_container.add_stream(
                "libx264", #H.264 encoder
                rate=Fraction(source_fps).limit_denominator(1000),
            )
            output_stream.width = width + width % 2
            output_stream.height = height + height % 2
            output_stream.pix_fmt = "yuv420p" #pixel format
            output_stream.options = {"movflags": "faststart", "preset": "ultrafast"} # encoder opts

            frame_count = 0
            detection_count = 0
            inference_seconds = 0.0
            started_at = time.perf_counter()
            while True:
                has_frame, frame = capture.read()
                if not has_frame:
                    break

                inference_started = time.perf_counter()
                results = model.predict(
                    source=frame,
                    classes=[0],
                    conf=confidence,
                    device=device,
                    verbose=False,
                )
                result = results[0]
                if tracker is not None:
                    annotated_frame, detections = tracker.update(result, frame)
                    detection_count += len(detections)
                else:
                    annotated_frame = result.plot()
                    detection_count += len(result.boxes) if result.boxes is not None else 0
                inference_seconds += time.perf_counter() - inference_started
                
                #dimension handling
                if (annotated_frame.shape[1] != output_stream.width
                    or annotated_frame.shape[0] != output_stream.height):
                    annotated_frame = cv2.copyMakeBorder(
                        annotated_frame,
                        0,
                        output_stream.height - annotated_frame.shape[0],
                        0,
                        output_stream.width - annotated_frame.shape[1],
                        cv2.BORDER_CONSTANT,
                        value=(0, 0, 0),
                    )
                #convert and encode frames
                video_frame = av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")
                for packet in output_stream.encode(video_frame):
                    output_container.mux(packet)

                frame_count += 1
                if expected_frames > 0:
                    progress.progress(
                        min(frame_count / expected_frames, 0.99),
                        text=f"Analyzing frame {frame_count} of {expected_frames}",
                    )

            if frame_count == 0:
                raise ValueError("No readable frames were found in the uploaded video.")
        finally:
            capture.release()
            if output_container is not None:
                try:
                    if output_stream is not None:
                        for packet in output_stream.encode():
                            output_container.mux(packet)
                finally:
                    output_container.close()

        elapsed = max(time.perf_counter() - started_at, 1e-9)
        output_bytes = output_path.read_bytes()
        if not output_bytes:
            raise RuntimeError("The annotated video could not be saved.")

    entered = exited = None
    if tracker is not None and tracker.counter is not None:
        entered = tracker.counter.line_zone.in_count
        exited = tracker.counter.line_zone.out_count
        
    fps =  frame_count / elapsed
    latency = inference_seconds * 1000 / frame_count
    
    report_path = PROJECT_DIR / "reports" / "performance_metrics.json"
    
    with open(report_path, "r") as file:
        performance_metrics = json.load(file)
    
    performance_metrics.update({
         "average_fps_per_stream": fps,
         "average_latency_ms": latency
    })
    
    with open(report_path, "w") as file:
        json.dump(performance_metrics, file, indent=4)

    return {
        "video": output_bytes,
        "frame_count": frame_count,
        "detections": detection_count,
        "unique_people": len(tracker.unique_ids) if tracker is not None else None,
        "entered": entered,
        "exited": exited,
        "fps": fps,
        "latency_ms": latency,
    }


def render_sidebar():
    st.sidebar.subheader("Settings")
    confidence = st.sidebar.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    devices = ["CPU"]
    if torch.cuda.is_available():
        devices.insert(0, "CUDA")
    selected_device = st.sidebar.selectbox("Inference device", devices)
    device = "cuda:0" if selected_device == "CUDA" else "cpu"
    return confidence, device


def render_results(result, tracking_enabled, download_file_name):
    st.subheader("Analysis results")
    if tracking_enabled:
        metrics = (
            ("Unique people tracked", result["unique_people"]),
            ("Entered", result["entered"]),
            ("Exited", result["exited"]),
            ("Processing FPS", f'{result["fps"]:.2f}'),
            ("Avg. inference latency", f'{result["latency_ms"]:.1f} ms'),
        )
    else:
        metrics = (
            ("Detections across video", result["detections"]),
            ("Processing FPS", f'{result["fps"]:.2f}'),
            ("Avg. inference latency", f'{result["latency_ms"]:.1f} ms'),
        )

    for row_start in range(0, len(metrics), 3):
        columns = st.columns(3)
        for column, (label, value) in zip(columns, metrics[row_start : row_start + 3]):
            column.metric(label, value)

    st.video(result["video"])
    st.download_button(
        "Download annotated video",
        data=result["video"],
        file_name=download_file_name,
        mime="video/mp4",
    )

#Modify later
def main():
    st.set_page_config(page_title="VisionTrack", layout="wide")
    st.title("VisionTrack")
    st.caption("Upload multiple videos to analyze each stream independently.")

    confidence, device = render_sidebar()
    uploaded_files = st.file_uploader(
        "Upload videos",
        type=SUPPORTED_VIDEO_TYPES,
        accept_multiple_files=True,
        help="Supported formats: MP4, MOV, AVI, MKV, MPEG, MPG, and WebM.",
    )

    if not uploaded_files:
        st.info("Upload one or more videos to get started.")
        return

    streams = []
    for index, uploaded_file in enumerate(uploaded_files):
        streams.append(
            {
                "index": index,
                "name": uploaded_file.name,
                "file": uploaded_file,
                "file_id": uploaded_file.file_id,
            }
        )

    stream_settings = []
    tabs = st.tabs(
        [f"Stream {stream['index'] + 1}: {stream['name']}" for stream in streams]
    )
    for stream, tab in zip(streams, tabs):
        widget_prefix = f"stream_{stream['index']}_{stream['file_id']}"
        with tab:
            st.subheader(stream["name"])
            detection_enabled = st.toggle(
                "Person detection",
                value=True,
                key=f"{widget_prefix}_detection",
            )
            tracking_enabled = st.toggle(
                "Tracking and line counting",
                value=True,
                disabled=not detection_enabled,
                help="Track people and count crossings of a center line.",
                key=f"{widget_prefix}_tracking",
            )
            signature = (
                OUTPUT_FORMAT_VERSION,
                stream["file_id"],
                detection_enabled,
                tracking_enabled,
                confidence,
                device,
            )
            stream_settings.append(
                {
                    **stream,
                    "detection_enabled": detection_enabled,
                    "tracking_enabled": tracking_enabled,
                    "signature": signature,
                }
            )

    analysis_key = tuple(item["signature"] for item in stream_settings)
    if st.session_state.get("analysis_key") == analysis_key:
        analysis_results = st.session_state.get("analysis_results", {})
        for stream, tab, settings in zip(streams, tabs, stream_settings):
            with tab:
                result = analysis_results.get(settings["signature"])
                if result is None:
                    st.info("Click Analyze streams to process this video.")
                elif "error" in result:
                    st.error(result["error"])
                elif result.get("detection_disabled"):
                    st.info("Person detection is disabled. Previewing the uploaded video.")
                    st.video(result["video"])
                else:
                    render_results(
                        result,
                        settings["tracking_enabled"],
                        f"visiontrack_stream_{stream['index'] + 1}.mp4",)
    else:
        for tab in tabs:
            with tab:
                st.info("Choose each stream's settings, then click Analyze streams.")

    if st.button("Analyze streams", type="primary"):
        previous_results = st.session_state.get("analysis_results", {})
        analysis_results = {}
        pending_streams = [
            item
            for item in stream_settings
            if item["signature"] not in previous_results
            and item["detection_enabled"]
            and item["file"].size
        ]
        model = None
        if pending_streams:
            try:
                model = load_model()
            except Exception as error:
                logger.exception("Could not load the VisionTrack model")
                for stream in pending_streams:
                    analysis_results[stream["signature"]] = {
                        "error": f"Could not load the detection model: {error}"
                    }

        for stream in stream_settings:
            signature = stream["signature"]
            if signature in analysis_results:
                continue
            if signature in previous_results:
                analysis_results[signature] = previous_results[signature]
            elif not stream["file"].size:
                analysis_results[signature] = {"error": "The uploaded file is empty."}
            elif not stream["detection_enabled"]:
                analysis_results[signature] = {
                    "video": stream["file"].getvalue(),
                    "detection_disabled": True,
                }
            elif model is not None:
                progress = st.progress(0, text=f"Analyzing stream {stream['index'] + 1}")
                try:
                    analysis_results[signature] = process_video(
                        stream["file"].getvalue(),
                        model,
                        confidence,
                        device,
                        stream["tracking_enabled"],
                        progress,
                    )
                    progress.progress(1.0, text="Analysis complete")
                except Exception as error:
                    logger.exception(
                        "Could not analyze uploaded video %s", stream["name"]
                    )
                    analysis_results[signature] = {"error": str(error)}
            else:
                analysis_results[signature] = {
                    "error": "The detection model is unavailable."
                }

        st.session_state["analysis_key"] = analysis_key
        st.session_state["analysis_results"] = analysis_results
        st.rerun()


if __name__ == "__main__":
    main()