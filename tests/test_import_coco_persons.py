import pytest

from utils.import_coco_persons import (
    coco_person_labels,
    density_bucket,
    select_images,
    stratified_sample,
)


def test_coco_boxes_are_converted_and_clipped_to_yolo_format():
    labels = coco_person_labels([{"bbox": [90, 10, 30, 40]}], 100, 100)

    # The box is clipped at the right image border: x 90-100, y 10-50.
    assert labels == ["0 0.950000 0.300000 0.100000 0.400000"]


def test_tiny_boxes_are_dropped():
    assert coco_person_labels([{"bbox": [10, 10, 1, 50]}], 100, 100) == []


def test_density_buckets_cover_sparse_and_crowded_scenes():
    assert [density_bucket(count) for count in (1, 3, 5, 40)] == [0, 1, 2, 3]


def test_stratified_sample_balances_crowd_density_and_fills_gaps():
    counts = {**{i: 1 for i in range(100)}, **{i: 10 for i in range(100, 104)}}

    selected = stratified_sample(counts, 20, seed=0)

    assert len(selected) == 20
    assert sum(1 for image_id in selected if image_id >= 100) == 4
    assert selected == stratified_sample(counts, 20, seed=0)


def test_stratified_sample_requires_positive_size():
    with pytest.raises(ValueError, match="at least 1"):
        stratified_sample({1: 1}, 0, seed=0)


def test_select_images_skips_crowd_annotations_and_adds_backgrounds():
    person = {"category_id": 1, "iscrowd": 0, "bbox": [0, 0, 20, 60]}
    coco = {
        "images": [{"id": 1}, {"id": 2}, {"id": 3}],
        "annotations": [
            {**person, "image_id": 1},
            {**person, "image_id": 2},
            {**person, "image_id": 2, "iscrowd": 1},
        ],
    }

    positives, negatives, _ = select_images(coco, 10, 5, 32, seed=0)

    assert positives == [1]
    assert negatives == [3]
