import argparse
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
import torch
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from torch.nn.utils import prune
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import Detect

if __package__:
    from utils.config import load_config
    from utils.validate_dataset import image_directories
else:
    from config import load_config
    from validate_dataset import image_directories

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MODEL_NODE = re.compile(r"^/model\.(\d+)/")


def prune_model(model, amount):
    """L1 unstructured pruning of the backbone and neck convolutions (the Detect head is kept)."""
    head = {id(module) for module in model.model.modules() if isinstance(module, Detect)}
    head_children = {id(child) for module in model.model.modules() if id(module) in head for child in module.modules()}

    pruned = 0
    for module in model.model.modules():
        if isinstance(module, torch.nn.Conv2d) and id(module) not in head_children:
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight") #make the zeros permanent
            pruned += 1

    return pruned

#teach quantizer what the images look like by feeding it sample validation images
class CalibrationReader(CalibrationDataReader):
    """Feeds letterboxed validation images to the static quantizer."""

    def __init__(self, image_paths, input_name, imgsz):
        letterbox = LetterBox((imgsz, imgsz), auto=False) #resizing
        self.batches = iter(
            {input_name: self.to_input(letterbox, path)} for path in image_paths
        )

    @staticmethod
    def to_input(letterbox, path):
        frame = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        #resize, convert to RGB and change layout to CHW
        image = letterbox(image=frame)[:, :, ::-1].transpose(2, 0, 1)
        # add batch dimension and normalize to [0, 1]
        return np.ascontiguousarray(image[None], dtype=np.float32) / 255.0

    # Return the next batch of calibration data
    def get_next(self):
        return next(self.batches, None)

#ONNX = Open NN exchange
def export_quantized_onnx(model, imgsz, output_path, calibration_images):
    # batch size 1 so the exported graph matches the one-frame-at-a-time ONNX inference path
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=False))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_name = onnxruntime.InferenceSession(str(onnx_path)).get_inputs()[0].name

    # The Detect head (box regression, DFL and decoding) is not quantized because INT8 destroys the box outputs.
    node_names = [node.name for node in onnx.load(str(onnx_path)).graph.node]
    head_index = max(int(m.group(1)) for m in map(MODEL_NODE.match, node_names) if m)
    head_nodes = [name for name in node_names if name.startswith(f"/model.{head_index}/")]
    # static INT8 (QDQ) with per-channel weights; calibration fixes the activation ranges
    quantize_static(
        str(onnx_path),
        str(output_path),
        CalibrationReader(calibration_images, input_name, imgsz),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=head_nodes,
    )
    onnx_path.unlink(missing_ok=True)

    return output_path


def sample_images(directories, split, count, seed):
    images = sorted(
        path
        for image_dir in directories[split]
        if image_dir.is_dir()
        for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    random.Random(seed).shuffle(images)

    return images[:count]

# Create a small validation subset for consistent evaluation across different model variants
def validation_subset(directories, dataset_yaml, max_images, seed, temp_dir):
    """Write a small validation list so every variant is scored on the same images."""
    images = sample_images(directories, "val", max_images, seed)

    list_path = Path(temp_dir) / "val_subset.txt"
    list_path.write_text("\n".join(str(path) for path in images), encoding="utf-8")

    config = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    subset_yaml = Path(temp_dir) / "subset.yaml"
    subset_yaml.write_text(
        yaml.safe_dump({"path": str(Path(temp_dir)), "train": str(list_path), "val": str(list_path), "names": config["names"]}),
        encoding="utf-8",
    )

    return subset_yaml


def evaluate(weights, data_yaml, imgsz, device):
    metrics = YOLO(str(weights), task="detect").val(
        data=str(data_yaml), imgsz=imgsz, device=device, batch=1, plots=False, verbose=False
    )

    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "inference_ms": float(metrics.speed["inference"]),
        "size_mb": round(Path(weights).stat().st_size / 1024 / 1024, 2),
    }


def main():
    config = load_config()
    project_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project_dir / config["training"]["dataset"])
    parser.add_argument("--imgsz", type=int, default=config["inference"]["imgsz"])
    parser.add_argument("--prune-amount", type=float, default=config["optimization"]["prune_amount"])
    parser.add_argument("--val-images", type=int, default=None, help="Limit validation to this many seeded images instead of using the full validation split.")
    parser.add_argument("--calibration-images", type=int, default=100)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-map-drop", type=float, default=config["optimization"]["max_map_drop"])
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.prune_amount < 1:
        raise ValueError("--prune-amount must be in [0, 1)")
    if args.val_images is not None and args.val_images < 1:
        raise ValueError("--val-images must be at least 1")

    checkpoint = project_dir / config["checkpoint"]
    pruned_path = project_dir / config["pruned_checkpoint"]
    onnx_path = project_dir / config["onnx_checkpoint"]
    max_drop = args.max_map_drop

    with tempfile.TemporaryDirectory(prefix="visiontrack_opt_") as temp_dir:
        dataset_yaml = args.dataset.resolve()
        directories, _ = image_directories(dataset_yaml)
        subset_yaml = validation_subset(directories, dataset_yaml, args.val_images, 42, temp_dir)

        report = {"baseline": evaluate(checkpoint, subset_yaml, args.imgsz, args.device)}
        print("baseline:", report["baseline"])

        model = YOLO(str(checkpoint))
        pruned_layers = prune_model(model, args.prune_amount)
        pruned_candidate = Path(temp_dir) / "best_pruned.pt"
        model.save(pruned_candidate)

        report["pruned"] = evaluate(pruned_candidate, subset_yaml, args.imgsz, args.device)
        report["pruned"].update({"pruned_layers": pruned_layers, "amount": args.prune_amount})
        print("pruned:", report["pruned"])

        # Only keep an optimized model that stays close to the baseline accuracy.
        if report["baseline"]["map50"] - report["pruned"]["map50"] <= max_drop:
            shutil.copy2(pruned_candidate, pruned_path)
            report["pruned"]["saved"] = str(pruned_path.relative_to(project_dir))
        else:
            print(f"Pruned model lost more than {max_drop} mAP50 and was not saved.")

        if not args.skip_onnx:
            # calibrate on training images so the validation score stays unbiased
            calibration_images = sample_images(directories, "train", args.calibration_images, 42)
            candidate = export_quantized_onnx(
                YOLO(str(checkpoint)), args.imgsz, Path(temp_dir) / "best_quantized.onnx", calibration_images
            )
            report["quantized_onnx"] = evaluate(candidate, subset_yaml, args.imgsz, "cpu")
            print("quantized_onnx:", report["quantized_onnx"])

            if report["baseline"]["map50"] - report["quantized_onnx"]["map50"] <= max_drop:
                shutil.copy2(candidate, onnx_path)
                report["quantized_onnx"]["saved"] = str(onnx_path.relative_to(project_dir))
            else:
                print(f"Quantized model lost more than {max_drop} mAP50 and was not saved.")

    report_path = project_dir / "reports" / "optimization_report.json"
    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)


if __name__ == "__main__":
    main()
