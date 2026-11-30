from pathlib import Path

import pytest

from utils.preprocess_mot17 import select_dataset_images


def test_training_images_are_temporally_sampled():
    images = [Path(f"{frame:06}.jpg") for frame in range(1, 8)]

    selected = select_dataset_images(images, "train", train_frame_stride=3)

    assert [image.name for image in selected] == [
        "000001.jpg",
        "000004.jpg",
        "000007.jpg",
    ]


@pytest.mark.parametrize("split", ["val", "test"])
def test_validation_and_test_keep_every_frame(split):
    images = [Path(f"{frame:06}.jpg") for frame in range(1, 5)]

    assert select_dataset_images(images, split, train_frame_stride=3) == images


def test_frame_stride_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        select_dataset_images([Path("000001.jpg")], "train", 0)
