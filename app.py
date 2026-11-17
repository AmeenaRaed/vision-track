import hashlib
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

    return {
        "video": output_bytes,
        "frame_count": frame_count,
        "detections": detection_count,
        "unique_people": len(tracker.unique_ids) if tracker is not None else None,
        "entered": entered,
        "exited": exited,
        "fps": frame_count / elapsed,
        "latency_ms": inference_seconds * 1000 / frame_count,
    }


def render_sidebar():
    st.sidebar.subheader("Settings")
    detection_enabled = st.sidebar.toggle("Person detection", value=True)
    tracking_enabled = st.sidebar.toggle(
        "Tracking and line counting",
        value=True,
        disabled=not detection_enabled,
        help="Track people and count crossings of a center line.",
    )
    confidence = st.sidebar.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        disabled=not detection_enabled,
    )

    devices = ["CPU"]
    if torch.cuda.is_available():
        devices.insert(0, "CUDA")
    selected_device = st.sidebar.selectbox("Inference device", devices)
    device = "cuda:0" if selected_device == "CUDA" else "cpu"
    return detection_enabled, tracking_enabled, confidence, device


def render_results(result, tracking_enabled):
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
        file_name="visiontrack_result.mp4",
        mime="video/mp4",
    )


def main():
    st.set_page_config(page_title="VisionTrack", layout="wide")
    st.title("VisionTrack")
    st.caption("Upload a video to detect, track, and count people.")

    detection_enabled, tracking_enabled, confidence, device = render_sidebar()
    uploaded_file = st.file_uploader(
        "Upload a video",
        type=SUPPORTED_VIDEO_TYPES,
        help="Supported formats: MP4, MOV, AVI, MKV, MPEG, MPG, and WebM.",
    )

    if uploaded_file is None:
        st.info("Upload a video to get started.")
        return

    video_bytes = uploaded_file.getvalue()
    video_hash = hashlib.sha256(video_bytes).hexdigest()
    settings_key = (
        OUTPUT_FORMAT_VERSION,
        video_hash,
        detection_enabled,
        tracking_enabled,
        confidence,
        device,
    )
    if st.button("Analyze video", type="primary"):
        if not video_bytes:
            st.error("The uploaded file is empty.")
        elif not detection_enabled:
            st.session_state["analysis_key"] = settings_key
            st.session_state["analysis_result"] = {
                "video": video_bytes,
                "detection_disabled": True,
            }
        else:
            progress = st.progress(0, text="Preparing video...")
            try:
                model = load_model()
                result = process_video(
                    video_bytes,
                    model,
                    confidence,
                    device,
                    tracking_enabled,
                    progress,
                )
                progress.progress(1.0, text="Analysis complete")
                st.session_state["analysis_key"] = settings_key
                st.session_state["analysis_result"] = result
            except Exception as error:
                logger.exception("Could not analyze uploaded video %s", uploaded_file.name)
                st.error(f"Could not analyze this video: {error}")

    if st.session_state.get("analysis_key") == settings_key:
        result = st.session_state["analysis_result"]
        if result.get("detection_disabled"):
            st.info("Person detection is disabled. Previewing the uploaded video.")
            st.video(result["video"])
        else:
            render_results(result, tracking_enabled)


if __name__ == "__main__":
    main()