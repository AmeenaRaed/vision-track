import numpy as np
import pytest

from utils.preprocessing import prepare_yolo_input, preprocess_frame


def test_yolo_input_is_letterboxed_normalized_rgb():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 2] = 255 # red in BGR

    tensor = prepare_yolo_input(frame, imgsz=640)

    assert tensor.shape == (3, 384, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0
    assert tensor[0, 192, 320] == 1.0 and tensor[2, 192, 320] == 0.0 # RGB order


def test_yolo_input_rejects_invalid_frames():
    with pytest.raises(ValueError):
        prepare_yolo_input(np.zeros((10, 10), dtype=np.uint8))


def test_normalize_does_not_depend_on_resizing():
    frame = np.full((10, 10, 3), 255, dtype=np.uint8)

    assert preprocess_frame(frame, normalize=True).max() == 1.0
