"""Import a diverse COCO person subset and combine it with the MOT17 dataset."""

import argparse
import json
import os
import random
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests


PERSON_CLASS_ID = 0
SOURCE_PERSON_CLASS_ID = 1
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Scenes are grouped by crowd density so sparse and crowded scenes are both sampled.
DENSITY_BUCKETS = ((1, 1), (2, 3), (4, 7), (8, 10_000))


def download_file(url, destination, attempts=3):
    if destination.is_file() and destination.stat().st_size > 0:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=30) as response:
                response.raise_for_status()
                with temp_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        file.write(chunk)
            temp_path.replace(destination)
            return destination
        except requests.RequestException:
            if attempt == attempts:
                raise

    return destination


def load_coco_annotations(cache_dir, split):
    archive_path = download_file(ANNOTATIONS_URL, cache_dir / "annotations_trainval2017.zip")

    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(f"annotations/instances_{split}.json") as file:
            return json.load(file)


def coco_person_labels(annotations, image_width, image_height, min_box_size=2):
    labels = []

    for annotation in annotations:
        left, top, width, height = annotation["bbox"]

        if width < min_box_size or height < min_box_size:
            continue

        # Clip the box to the image before converting it to YOLO coordinates.
        x1 = max(0.0, left)
        y1 = max(0.0, top)
        x2 = min(float(image_width), left + width)
        y2 = min(float(image_height), top + height)

        if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
            continue

        # YOLO format: class, center_x, center_y, width, height.
        center_x = (x1 + x2) / (2 * image_width)
        center_y = (y1 + y2) / (2 * image_height)
        box_width = (x2 - x1) / image_width
        box_height = (y2 - y1) / image_height

        labels.append(
            f"{PERSON_CLASS_ID} {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    return labels


def density_bucket(person_count):
    for index, (low, high) in enumerate(DENSITY_BUCKETS):
        if low <= person_count <= high:
            return index

    return len(DENSITY_BUCKETS) - 1


def stratified_sample(person_counts, max_images, seed):
    """Pick image ids with an equal share from every crowd density bucket."""
    if max_images < 1:
        raise ValueError("max_images must be at least 1")

    buckets = [[] for _ in DENSITY_BUCKETS]

    for image_id, count in sorted(person_counts.items()):
        buckets[density_bucket(count)].append(image_id)

    rng = random.Random(seed)
    for bucket in buckets:
        rng.shuffle(bucket)

    selected = []
    quota = max_images // len(buckets)

    for bucket in buckets:
        selected.extend(bucket[:quota])

    # Fill the quota left by small buckets from the remaining images.
    leftovers = [image_id for bucket in buckets for image_id in bucket[quota:]]
    rng.shuffle(leftovers)
    selected.extend(leftovers[: max_images - len(selected)])

    return selected


def select_images(coco, max_images, negative_count, min_person_height, seed):
    persons = {}
    has_crowd = set()
    has_person = set()

    for annotation in coco["annotations"]:
        if annotation["category_id"] != SOURCE_PERSON_CLASS_ID:
            continue

        image_id = annotation["image_id"]
        has_person.add(image_id)

        # Crowd regions are not boxed individually, so those images would hold unlabeled people.
        if annotation.get("iscrowd", 0):
            has_crowd.add(image_id)
            continue

        persons.setdefault(image_id, []).append(annotation)

    candidates = {
        image_id: len(items)
        for image_id, items in persons.items()
        if image_id not in has_crowd
        and max(item["bbox"][3] for item in items) >= min_person_height
    }

    positives = stratified_sample(candidates, max_images, seed)

    # Images without people teach the detector what is not a person.
    background = sorted(image["id"] for image in coco["images"] if image["id"] not in has_person)
    random.Random(seed).shuffle(background)
    negatives = background[:negative_count]

    return positives, negatives, persons


def fetch_image(image_info, image_dir):
    path = image_dir / image_info["file_name"]

    if not path.is_file():
        download_file(image_info["coco_url"], path)

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        path.unlink(missing_ok=True)
        return None

    return image.shape[1], image.shape[0]


def import_images(image_ids, images, persons, output_dir, split, workers, min_box_size):
    image_dir = output_dir / "images" / split
    label_dir = output_dir / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    def import_one(image_id):
        image_info = images[image_id]

        try:
            size = fetch_image(image_info, image_dir)
        except requests.RequestException:
            return 0

        if size is None:
            return 0

        width, height = size
        labels = coco_person_labels(persons.get(image_id, []), width, height, min_box_size)
        label_path = label_dir / f"{Path(image_info['file_name']).stem}.txt"

        label_path.write_text(
            "\n".join(labels) + ("\n" if labels else ""),
            encoding="utf-8",
        )

        return 1

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return sum(executor.map(import_one, image_ids))


def write_combined_yaml(data_dir, coco_dir, mot_dir, yaml_path):
    coco_relative = Path(os.path.relpath(coco_dir, data_dir)).as_posix()
    mot_relative = Path(os.path.relpath(mot_dir, data_dir)).as_posix()

    yaml_path.write_text(
        "train:\n"
        f"  - {mot_relative}/images/train\n"
        f"  - {coco_relative}/images/train\n"
        "val:\n"
        f"  - {mot_relative}/images/val\n"
        f"  - {coco_relative}/images/val\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
    )


def main():
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "data"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data_dir / "coco_persons")
    parser.add_argument("--mot-dir", type=Path, default=data_dir / "person_detection")
    parser.add_argument("--cache", type=Path, default=data_dir / "coco_cache")
    parser.add_argument("--yaml", type=Path, default=data_dir / "dataset_diverse.yaml")
    parser.add_argument("--coco-split", choices=("train2017", "val2017"), default="train2017")
    parser.add_argument("--max-images", type=int, default=3000)
    parser.add_argument("--negative-images", type=int, default=300)
    parser.add_argument("--min-person-height", type=float, default=32)
    parser.add_argument("--min-box-size", type=float, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    if args.negative_images < 0:
        raise ValueError("--negative-images must not be negative")

    output = args.output.resolve()
    mot_dir = args.mot_dir.resolve()
    yaml_path = args.yaml.resolve()

    if not (mot_dir / "images" / "train").is_dir():
        raise FileNotFoundError(
            f"{mot_dir} is missing. Run utils.preprocess_mot17 first."
        )

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} already exists. Use --overwrite to replace it.")
        shutil.rmtree(output)

    output.mkdir(parents=True)

    print("Loading COCO annotations...")
    coco = load_coco_annotations(args.cache.resolve(), args.coco_split)
    images = {image["id"]: image for image in coco["images"]}

    positives, negatives, persons = select_images(
        coco,
        args.max_images,
        args.negative_images,
        args.min_person_height,
        args.seed,
    )

    # Split by image id so the same photo cannot appear in both splits.
    selected = positives + negatives
    random.Random(args.seed).shuffle(selected)
    val_count = max(1, round(len(selected) * args.val_fraction))
    splits = {"val": selected[:val_count], "train": selected[val_count:]}

    total = 0
    for split, image_ids in splits.items():
        imported = import_images(
            image_ids, images, persons, output, split, args.workers, args.min_box_size
        )
        total += imported
        print(f"{split}: {imported} / {len(image_ids)} images imported")

    write_combined_yaml(data_dir, output, mot_dir, yaml_path)

    print(f"\nImported {total} COCO images ({len(negatives)} background images selected).")
    print(f"Dataset configuration: {yaml_path}")


if __name__ == "__main__":
    main()
