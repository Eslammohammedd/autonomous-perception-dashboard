"""Unit tests for YOLO / KITTI annotation and split validation."""
from pathlib import Path
from src.data_validation import check_split_stem_overlap, validate_yolo_dataset_pairs


def test_validate_yolo_dataset_pairs_valid_and_invalid(tmp_path: Path):
    imgs = tmp_path / "images"
    lbls = tmp_path / "labels"
    imgs.mkdir()
    lbls.mkdir()

    img1 = imgs / "000001.png"
    img2 = imgs / "000002.png"
    img3 = imgs / "000003.png"
    for p in (img1, img2, img3):
        p.write_bytes(b"placeholder")

    (lbls / "000001.txt").write_text("0 0.5 0.5 0.2 0.3\n2 0.2 0.4 0.1 0.2\n", encoding="utf-8")
    (lbls / "000002.txt").write_text("9 0.5 0.5 0.2 0.2\n0 1.5 0.5 0.0 0.2\n", encoding="utf-8")
    # 000003.txt intentionally missing

    rep = validate_yolo_dataset_pairs([img1, img2, img3], lbls, num_classes=4)
    assert rep.files_checked == 3
    assert rep.boxes_checked == 4
    assert rep.missing_label_files == ["000003.txt"]
    assert len(rep.invalid_lines) == 2


def test_check_split_stem_overlap(tmp_path: Path):
    assert check_split_stem_overlap([tmp_path / "a.png", tmp_path / "b.png"], [tmp_path / "b.jpg", tmp_path / "c.png"]) == {"b"}
