import pytest

from utils.validate_dataset import check_label_line, validate_label_file


@pytest.mark.parametrize(
    "line, problem",
    [
        ("0 0.5 0.5 0.2", "wrong_column_count"),
        ("0 a 0.5 0.2 0.2", "not_numeric"),
        ("3 0.5 0.5 0.2 0.2", "unknown_class"),
        ("0 0.5 0.5 0 0.2", "empty_box"),
        ("0 1.5 0.5 0.2 0.2", "outside_image"),
    ],
)
def test_invalid_annotations_are_rejected(line, problem):
    assert check_label_line(line, {0}) == (None, problem)


def test_boxes_leaving_the_image_are_clipped():
    clean, problem = check_label_line("0 0.95 0.5 0.2 0.2", {0})

    assert problem == "clipped"
    assert clean == "0 0.925000 0.500000 0.150000 0.200000"


def test_label_file_drops_duplicates_and_invalid_lines(tmp_path):
    label_path = tmp_path / "a.txt"
    label_path.write_text("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n\n")

    kept, problems = validate_label_file(label_path, {0})

    assert kept == ["0 0.500000 0.500000 0.200000 0.200000"]
    assert problems == {"duplicate_box": 1, "unknown_class": 1}
