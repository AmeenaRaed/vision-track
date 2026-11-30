
"""Convert MOT17 into a YOLO person detection dataset."""

import argparse
import configparser
import csv
import math
import random
import shutil
from pathlib import Path

import cv2


PERSON_CLASS_ID = 0
SOURCE_PERSON_CLASS_ID = 1
DETECTOR_VARIANT = "FRCNN"


def read_sequence_info(sequence_dir):
    config = configparser.ConfigParser()
    config.read(sequence_dir / "seqinfo.ini")
    sequence = config["Sequence"]

    return (
        sequence.getint("imWidth"),
        sequence.getint("imHeight"),
        sequence.getfloat("frameRate"),
    )


def scene_id(sequence_dir):
    return sequence_dir.name.removesuffix(f"-{DETECTOR_VARIANT}")


def yolo_labels(annotation_file, image_width, image_height):
    labels = {}

    with annotation_file.open(newline="") as file:
        for row in csv.reader(file):
            frame = int(row[0])
            confidence = float(row[6])
            category = int(row[7])

            # Keep only confident pedestrian annotations.
            if category != SOURCE_PERSON_CLASS_ID or confidence <= 0:
                continue

            left, top, width, height = map(float, row[2:6])

            if not all(math.isfinite(v) for v in (left, top, width, height)):
                continue
            if width <= 0 or height <= 0:
                continue

            # Convert MOT17 coordinates to image coordinates and clip boxes.
            x1 = max(0, left - 1)
            y1 = max(0, top - 1)
            x2 = min(image_width, left - 1 + width)
            y2 = min(image_height, top - 1 + height)

            if x2 <= x1 or y2 <= y1:
                continue

            # YOLO format: class, center_x, center_y, width, height.
            center_x = (x1 + x2) / (2 * image_width)
            center_y = (y1 + y2) / (2 * image_height)
            box_width = (x2 - x1) / image_width
            box_height = (y2 - y1) / image_height

            labels.setdefault(frame, []).append(
                f"{PERSON_CLASS_ID} {center_x:.6f} {center_y:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

    return labels


def select_dataset_images(images, split, train_frame_stride):
    if train_frame_stride < 1:
        raise ValueError("train_frame_stride must be at least 1")

    if split == "train":
        return images[::train_frame_stride]

    return images


def process_sequence(
    sequence_dir, output_dir, split, labeled=True, train_frame_stride=1
):
    width, height, fps = read_sequence_info(sequence_dir)
    images = sorted((sequence_dir / "img1").glob("*.jpg"))

    if not images:
        raise FileNotFoundError(f"No images found in {sequence_dir / 'img1'}")

    dataset_images = select_dataset_images(images, split, train_frame_stride)
    dataset_image_names = {image.name for image in dataset_images}

    scene = scene_id(sequence_dir)
    image_dir = output_dir / "images" / split
    video_dir = output_dir / "videos" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    if labeled:
        label_dir = output_dir / "labels" / split
        label_dir.mkdir(parents=True, exist_ok=True)

        labels = yolo_labels(
            sequence_dir / "gt" / "gt.txt", width, height
        )

    # Create a video from the sequence frames.
    video_path = video_dir / f"{scene}.mp4"
    video = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not video.isOpened():
        video.release()
        raise RuntimeError(f"Could not create video: {video_path}")

    try:
        for image_path in images:
            frame = cv2.imread(str(image_path))

            if frame is None:
                raise ValueError(f"Could not read image: {image_path}")

            if frame.shape[:2] != (height, width):
                raise ValueError(f"Incorrect image dimensions: {image_path}")

            # Keep full-rate video output while sampling dataset images.
            video.write(frame)

            if image_path.name not in dataset_image_names:
                continue

            name = f"{scene}_{image_path.name}"
            shutil.copy2(image_path, image_dir / name)

            # Test sequences have no labels.
            if labeled:
                frame_labels = labels.get(int(image_path.stem), [])
                label_path = label_dir / f"{Path(name).stem}.txt"

                label_path.write_text(
                    "\n".join(frame_labels)
                    + ("\n" if frame_labels else ""),
                    encoding="utf-8",
                )
    finally:
        video.release()

    print(
        f"{scene}: {split}, {len(dataset_images)} dataset images "
        f"({len(images)} video frames)"
    )
    print(f"Created {video_path}")

    return len(dataset_images)


def write_dataset_yaml(output_dir):
    (output_dir / "dataset.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
    )


def main():
    project_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=project_dir / "data" / "MOT17"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "data" / "person_detection",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-frame-stride",
        type=int,
        default=3,
        help="Keep every Nth frame for training images; validation and test use all frames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    if args.train_frame_stride < 1:
        raise ValueError("--train-frame-stride must be at least 1")

    source = args.source.resolve()
    output = args.output.resolve()

    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must not overlap")

    train_dir = source / "train"
    test_dir = source / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError("MOT17 must contain train/ and test/ directories")

    train_sequences = sorted(train_dir.glob(f"*-{DETECTOR_VARIANT}"))
    test_sequences = sorted(test_dir.glob(f"*-{DETECTOR_VARIANT}"))

    if len(train_sequences) < 2:
        raise ValueError("At least two labeled scenes are required")
    if not test_sequences:
        raise FileNotFoundError("No MOT17 test sequences found")

    for sequence in train_sequences:
        if not (sequence / "gt" / "gt.txt").is_file():
            raise FileNotFoundError(f"Missing annotations in {sequence}")
        if not (sequence / "seqinfo.ini").is_file():
            raise FileNotFoundError(f"Missing sequence information in {sequence}")

    for sequence in test_sequences:
        if not (sequence / "seqinfo.ini").is_file():
            raise FileNotFoundError(f"Missing sequence information in {sequence}")

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{output} already exists. Use --overwrite to replace it."
            )
        shutil.rmtree(output)

    output.mkdir(parents=True)

    # Shuffle whole scenes so frames from one scene cannot enter both splits.
    shuffled = train_sequences.copy()
    random.Random(args.seed).shuffle(shuffled)

    val_count = min(
        len(shuffled) - 1,
        max(1, math.ceil(len(shuffled) * args.val_fraction)),
    )
    validation = set(shuffled[:val_count])

    total_labeled = 0
    total_test = 0

    for sequence in train_sequences:
        split = "val" if sequence in validation else "train"
        total_labeled += process_sequence(
            sequence,
            output,
            split,
            train_frame_stride=args.train_frame_stride,
        )

    for sequence in test_sequences:
        total_test += process_sequence(
            sequence, output, "test", labeled=False
        )

    write_dataset_yaml(output)

    print(f"\nCreated {total_labeled} labeled images.")
    print(f"Created {total_test} unlabeled test images.")
    print(f"Dataset configuration: {output / 'dataset.yaml'}")

if __name__ == "__main__":
    main()
