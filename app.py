import logging
from pathlib import Path
import streamlit as st
import torch
from utils.check_metrics import check_metrics, load_metrics
from utils.config import load_config
from utils.video_streams import load_model, process_videos, available_models


SUPPORTED_VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "mpeg", "mpg", "webm"]
OUTPUT_FORMAT_VERSION = "h264" #video compression standard
logger = logging.getLogger("visiontrack")
config = load_config()
PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_SIZES = [320, 480, 640, 960]


def render_sidebar():
    st.sidebar.subheader("Settings")
    #threshold for each class
    confidence = {}
    for class_id, name in config["classes"].items():
        confidence[class_id] = st.sidebar.slider(
            f"Detection confidence ({name})",
            min_value=0.05,
            max_value=0.95,
            value=float(config["inference"]["class_conf"].get(class_id, 0.25)),
            step=0.05,
        )
    devices = ["CPU"]
    if torch.cuda.is_available():
        devices.insert(0, "CUDA")
    selected_device = st.sidebar.selectbox("Inference device", devices)
    device = "cuda:0" if selected_device == "CUDA" else "cpu"

    models = available_models()
    model_label = st.sidebar.selectbox(
        "Model",
        list(models),
        help="Pruned and quantized models are created with utils/optimize_model.py.",
    )
    default_size = config["inference"]["imgsz"]
    imgsz = st.sidebar.select_slider(
        "Inference image size",
        options=IMAGE_SIZES,
        value=default_size if default_size in IMAGE_SIZES else 640,
        help="Smaller sizes are faster, larger sizes find smaller people.",
    )

    st.sidebar.subheader("Tracking")
    defaults = config["tracking"]
    tracking_params = {
        "track_activation_threshold": st.sidebar.slider(
            "Track activation threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(defaults["track_activation_threshold"]),
            step=0.05,
            help="Minimum detection confidence that can start a new track.",
        ),
        "lost_track_buffer": st.sidebar.slider(
            "Lost track buffer (frames)",
            min_value=5,
            max_value=150,
            value=int(defaults["lost_track_buffer"]),
            step=5,
            help="How long a track is kept alive without a matching detection.",
        ),
        "minimum_consecutive_frames": st.sidebar.slider(
            "Minimum consecutive frames",
            min_value=1,
            max_value=10,
            value=int(defaults["minimum_consecutive_frames"]),
            help="Detections needed before a track gets an ID.",
        ),
        "minimum_iou_threshold": st.sidebar.slider(
            "Minimum matching IoU",
            min_value=0.05,
            max_value=0.9,
            value=float(defaults["minimum_iou_threshold"]),
            step=0.05,
            help="Minimum box overlap to match a detection to a track.",
        ),
    }
    return {
        "confidence": confidence,
        "device": device,
        "model_path": models[model_label],
        "imgsz": imgsz,
        "tracking_params": tracking_params,
        "signature": (
            tuple(sorted(confidence.items())),
            device,
            str(models[model_label]),
            imgsz,
            tuple(sorted(tracking_params.items())),
        ),
    }


def render_metrics_dashboard():
    metrics = load_metrics(PROJECT_DIR / config["metrics_file"])
    checks = {item["metric"]: item for item in check_metrics(metrics, config["thresholds"])}

    def show(column, label, key, scale=1.0, unit="", digits=2):
        check = checks[key]
        if not check["present"]:
            column.metric(label, "n/a")
            return
        value = check["value"] * scale
        delta = None
        if check["minimum"] is not None:
            delta = f'{(check["value"] - check["minimum"]) * scale:+.{digits}f}{unit} vs minimum'
        column.metric(label, f"{value:.{digits}f}{unit}", delta=delta)

    with st.expander("Performance metrics", expanded=True):
        st.caption("Detection quality on the validation set")
        columns = st.columns(3)
        show(columns[0], "Precision", "detection_precision")
        show(columns[1], "Recall", "detection_recall")
        show(columns[2], "F1-score", "f1_score")

        st.caption("Real-time processing (updated after every analysis)")
        columns = st.columns(2)
        show(columns[0], "Average FPS per stream", "average_fps_per_stream", digits=1)
        show(columns[1], "Average latency", "average_latency_ms", unit=" ms", digits=1)


def render_roi_controls(key, detection_enabled, tracking_enabled):
    st.caption("Counting ROI (percent of frame)")
    columns = st.columns(2)
    left = columns[0].slider(
        "Left",
        min_value=0,
        max_value=95,
        value=20,
        step=5,
        key=f"{key}_roi_left",
        disabled=not detection_enabled or not tracking_enabled,
    )
    right = columns[1].slider(
        "Right",
        min_value=5,
        max_value=100,
        value=80,
        step=5,
        key=f"{key}_roi_right",
        disabled=not detection_enabled or not tracking_enabled,
    )
    columns = st.columns(2)
    top = columns[0].slider(
        "Top",
        min_value=0,
        max_value=95,
        value=15,
        step=5,
        key=f"{key}_roi_top",
        disabled=not detection_enabled or not tracking_enabled,
    )
    bottom = columns[1].slider(
        "Bottom",
        min_value=5,
        max_value=100,
        value=85,
        step=5,
        key=f"{key}_roi_bottom",
        disabled=not detection_enabled or not tracking_enabled,
    )
    roi = (left, top, right, bottom)
    valid = left < right and top < bottom
    if detection_enabled and tracking_enabled and not valid:
        st.warning("ROI edges must be ordered: Left < Right and Top < Bottom.")
    return roi, valid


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


#interface and settings
def render_uploaded_videos(options):
    #upload
    uploads = st.file_uploader(
        "Upload videos",
        type=SUPPORTED_VIDEO_TYPES,
        accept_multiple_files=True,
        help="Upload one or more videos to analyze as separate streams.",
    )
    if not uploads:
        st.info("Upload one or more videos to get started.")
        return

    videos = [
        {
            "index": index,
            "name": file.name,
            "file": file,
            "file_id": file.file_id,
        }
        for index, file in enumerate(uploads)
    ]
    #tabs
    tabs = st.tabs([f"Stream {video['index'] + 1}: {video['name']}" for video in videos])
    settings = []
    ##
    for video, tab in zip(videos, tabs):
        key = f"stream_{video['index']}_{video['file_id']}"
        with tab:
            st.subheader(video["name"])
            detection = st.toggle(
                "Person detection", value=True, key=f"{key}_detection"
            )
            tracking = st.toggle(
                "Tracking and ROI counting",
                value=True,
                disabled=not detection,
                key=f"{key}_tracking",
            )
            roi, roi_valid = render_roi_controls(key, detection, tracking)
            
            #save settings
            settings.append(
                {
                    **video,
                    "detection_enabled": detection,
                    "tracking_enabled": detection and tracking,
                    "roi_percent": roi,
                    "roi_is_valid": roi_valid,
                    "signature": (
                        OUTPUT_FORMAT_VERSION,
                        video["file_id"],
                        detection,
                        detection and tracking,
                        roi if detection and tracking else None,
                        options["signature"],
                    ),
                }
            )
            
    
    analysis_key = tuple(item["signature"] for item in settings)
    if st.session_state.get("analysis_key") == analysis_key:
        results = st.session_state.get("analysis_results", {})
        for video, tab, item in zip(videos, tabs, settings):
            with tab:
                result = results.get(item["signature"])
                if result is None:
                    st.info("Click Analyze streams to process this video.")
                elif "error" in result:
                    st.error(result["error"])
                elif result.get("detection_disabled"):
                    st.info("Detection is disabled. Previewing the uploaded video.")
                    st.video(result["video"])
                else:
                    render_results(
                        result,
                        item["tracking_enabled"],
                        f"visiontrack_stream_{video['index'] + 1}.mp4",
                    )
    else:
        for tab in tabs:
            with tab:
                st.info("Configure each stream and click Analyze streams.")

    if not st.button("Analyze streams", type="primary"):
        return
    
    #previous results
    previous = st.session_state.get("analysis_results", {})
    results = {}
    pending = [
        item
        for item in settings
        if item["signature"] not in previous
        and item["detection_enabled"]
        and item["file"].size
        and (not item["tracking_enabled"] or item["roi_is_valid"])
    ]
    model = None
    if pending:
        try:
            model = load_model(options["model_path"])
        except Exception as error:
            logger.exception("Could not load the VisionTrack model")
            for item in pending:
                results[item["signature"]] = {
                    "error": f"Could not load the detection model: {error}"
                }
                
    #progress bar
    if model is not None:
        progress_bars = {}
        live_metrics = {}
        for item in pending:
            progress_bars[item["signature"]] = st.progress(
                0, text=f"Preparing stream {item['index'] + 1}"
            )
            live_metrics[item["signature"]] = st.empty()
        
        #process vid
        results.update(
            process_videos(
                pending,
                model,
                options["confidence"],
                options["device"],
                progress_bars,
                imgsz=options["imgsz"],
                tracking_params=options["tracking_params"],
                live_metrics=live_metrics,
            )
        )
        for progress in progress_bars.values():
            progress.progress(1.0, text="Stream processing complete")
    
    for item in settings:
        signature = item["signature"]
        if signature in results:
            continue
        if signature in previous:
            results[signature] = previous[signature]
        elif not item["file"].size:
            results[signature] = {"error": "The uploaded file is empty."}
        elif not item["detection_enabled"]:
            results[signature] = {
                "video": item["file"].getvalue(),
                "detection_disabled": True,
            }
        elif item["tracking_enabled"] and not item["roi_is_valid"]:
            results[signature] = {
                "error": "ROI edges must be ordered: Left < Right and Top < Bottom."
            }
        else:
            results[signature] = {"error": "The video stream could not be processed."}

    st.session_state["analysis_key"] = analysis_key
    st.session_state["analysis_results"] = results
    st.rerun()


def main():
    st.set_page_config(page_title="VisionTrack", layout="wide")
    st.title("VisionTrack")
    st.caption("Upload multiple videos to analyze as separate streams.")
    options = render_sidebar()
    render_metrics_dashboard()
    render_uploaded_videos(options)


if __name__ == "__main__":
    main()