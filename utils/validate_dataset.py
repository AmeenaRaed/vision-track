"""Validate and clean YOLO annotations (class x_center y_center width height)."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def label_path_for(image_path):
    parts = list(image_path.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"

    return Path(*parts).with_suffix(".txt")


def check_label_line(line, class_ids, min_box_size=0.0):
    """Return (clean_line, problem). The clean line is None when the box is unusable."""
    values = line.split()

    if len(values) != 5:
        return None, "wrong_column_count"

    try:
        class_id = int(values[0])
        x, y, w, h = (float(value) for value in values[1:])
    except ValueError:
        return None, "not_numeric"

    if class_id not in class_ids:
        return None, "unknown_class"
    if not all(math.isfinite(value) for value in (x, y, w, h)):
        return None, "not_finite"
    if w <= 0 or h <= 0:
        return None, "empty_box"

    # Clip boxes that stick out of the image instead of discarding them.
    x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
    x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)

    if x2 <= x1 or y2 <= y1:
        return None, "outside_image"
    if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
        return None, "tiny_box"

    # label files are rounded to 6 decimals, so ignore tiny overshoots
    clipped = any(
        abs(clean - original) > 1e-4
        for clean, original in zip((x1, y1, x2, y2), (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    )
    clean = (
        f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
        f"{x2 - x1:.6f} {y2 - y1:.6f}"
    )

    return clean, "clipped" if clipped else None


def validate_label_file(label_path, class_ids, min_box_size=0.0):
    problems = {}
    kept = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        clean, problem = check_label_line(line, class_ids, min_box_size)

        if problem:
            problems[problem] = problems.get(problem, 0) + 1
        if clean is not None and clean not in kept:
            kept.append(clean)
        elif clean is not None:
            problems["duplicate_box"] = problems.get("duplicate_box", 0) + 1

    return kept, problems


def image_directories(dataset_yaml):
    config = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path", dataset_yaml.parent))
    directories = {}

    for split in ("train", "val"):
        entries = config.get(split, [])
        entries = [entries] if isinstance(entries, str) else entries
        directories[split] = [(dataset_yaml.parent / root / entry).resolve() for entry in entries]

    return directories, set(config["names"])


def validate_dataset(dataset_yaml, fix=False, min_box_size=0.0):
    directories, class_ids = image_directories(dataset_yaml)
    report = {}

    for split, split_dirs in directories.items():
        summary = {
            "images": 0,
            "boxes": 0,
            "empty_images": 0,
            "missing_labels": 0,
            "orphan_labels": 0,
            "unreadable_images": 0,
            "problems": {},
        }

        for image_dir in split_dirs:
            if not image_dir.is_dir():
                continue

            images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            image_stems = {image.stem for image in images}

            for image_path in images:
                summary["images"] += 1

                if cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR) is None:
                    summary["unreadable_images"] += 1
                    continue

                label_path = label_path_for(image_path)

                # A missing label file means "no people"; create an explicit empty one.
                if not label_path.is_file():
                    summary["missing_labels"] += 1
                    summary["empty_images"] += 1
                    if fix:
                        label_path.parent.mkdir(parents=True, exist_ok=True)
                        label_path.write_text("", encoding="utf-8")
                    continue

                kept, problems = validate_label_file(label_path, class_ids, min_box_size)

                for problem, count in problems.items():
                    summary["problems"][problem] = summary["problems"].get(problem, 0) + count

                summary["boxes"] += len(kept)
                summary["empty_images"] += not kept

                if fix and problems:
                    label_path.write_text(
                        "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8"
                    )

            label_dir = label_path_for(image_dir / "x.jpg").parent
            if label_dir.is_dir():
                summary["orphan_labels"] += sum(
                    1 for p in label_dir.glob("*.txt") if p.stem not in image_stems
                )

        report[split] = summary

    return report


def main():
    project_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project_dir / "data" / "dataset_diverse.yaml")
    parser.add_argument("--report", type=Path, default=project_dir / "reports" / "dataset_validation.json")
    parser.add_argument("--min-box-size", type=float, default=0.0)
    parser.add_argument("--fix", action="store_true", help="Rewrite labels without invalid boxes.")
    args = parser.parse_args()

    report = validate_dataset(args.dataset.resolve(), args.fix, args.min_box_size)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as file:
        json.dump(report, file, indent=4)

    for split, summary in report.items():
        print(f"{split}: {summary}")

    issues = sum(summary["unreadable_images"] + sum(summary["problems"].values()) for summary in report.values())
    print(f"\nFound {issues} annotation problems{' (fixed)' if args.fix and issues else ''}.")


if __name__ == "__main__":
    main()
