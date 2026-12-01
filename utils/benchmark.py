"""Benchmark the full VisionTrack pipeline at several video resolutions."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import torch

# from utils.check_metrics import check_metrics, load_metrics
from utils.config import load_config
from utils.video_streams import class_thresholds, load_model, process_videos

RESOLUTIONS = {"480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080)}
REFERENCE_RESOLUTION = "720p"


class VideoUpload:
    """Minimal stand-in for a Streamlit upload."""

    def __init__(self, path):
        self.data = Path(path).read_bytes()
        self.size = len(self.data)

    def getvalue(self):
        return self.data


class SilentProgress:
    def progress(self, *args, **kwargs):
        pass


def write_resized_video(source, output_path, size, max_frames):
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    written = 0
    while written < max_frames:
        has_frame, frame = capture.read()
        if not has_frame:
            break
        writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        written += 1

    capture.release()
    writer.release()

    if written == 0:
        raise ValueError(f"Could not read frames from {source}")

    return written


def benchmark_resolution(name, size, source, model, streams, max_frames, device, imgsz, temp_dir):
    video_path = Path(temp_dir) / f"{name}.mp4"
    frames = write_resized_video(source, video_path, size, max_frames)
    upload = VideoUpload(video_path)

    items = [
        {
            "index": index,
            "name": f"{name}_{index}",
            "file": upload,
            "signature": (name, index),
            "tracking_enabled": True,
            "roi_percent": (20, 15, 80, 85),
        }
        for index in range(streams)
    ]
    progress_bars = {item["signature"]: SilentProgress() for item in items}

    # The first batch warms up the model (CUDA kernels, ONNX session) and is not timed.
    process_videos(items[:1], model, class_thresholds(0.25), device, {items[0]["signature"]: SilentProgress()}, imgsz=imgsz)
    results = process_videos(items, model, class_thresholds(0.25), device, progress_bars, imgsz=imgsz)

    successful = [result for result in results.values() if "fps" in result]
    if not successful:
        raise RuntimeError(f"No stream was processed at {name}: {results}")

    return {
        "width": size[0],
        "height": size[1],
        "streams": streams,
        "frames_per_stream": frames,
        "fps_per_stream": sum(result["fps"] for result in successful) / len(successful),
        "latency_ms": sum(result["latency_ms"] for result in successful) / len(successful),
    }


def main():
    config = load_config()
    project_dir = Path(__file__).resolve().parents[1]
    default_source = project_dir / "data" / "raw_videos" / "6387-191695740.mp4"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default_source)
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=config["inference"]["imgsz"])
    parser.add_argument("--model", type=Path, default=project_dir / config["checkpoint"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.streams < 1 or args.frames < 1:
        raise ValueError("--streams and --frames must be at least 1")
    if not args.source.is_file():
        raise FileNotFoundError(f"Benchmark video not found: {args.source}")

    model = load_model(args.model)
    benchmark = {}

    with tempfile.TemporaryDirectory(prefix="visiontrack_bench_") as temp_dir:
        for name, size in RESOLUTIONS.items():
            benchmark[name] = benchmark_resolution(
                name, size, args.source, model, args.streams, args.frames, args.device, args.imgsz, temp_dir
            )
            print(f"{name}: {benchmark[name]}")

    benchmark_path = project_dir / config["benchmark_file"]
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    with open(benchmark_path, "w") as file:
        json.dump(
            {"device": args.device, "model": args.model.name, "imgsz": args.imgsz, "resolutions": benchmark},
            file,
            indent=4,
        )

if __name__ == "__main__":
    main()
