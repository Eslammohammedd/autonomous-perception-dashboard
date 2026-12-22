"""Dataset integrity and split validation tests for Autonomous Perception Dashboard."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def _validate_yolo_split(images_dir: Path, labels_dir: Path, num_classes: int) -> dict:
    """Validate YOLO image/label stem matching, class ID bounds, and MD5 duplicates."""
    img_files = sorted(p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    lbl_files = sorted(labels_dir.glob("*.txt"))
    img_stems = {p.stem for p in img_files}
    lbl_stems = {p.stem for p in lbl_files}

    invalid_class_ids = []
    for lf in lbl_files:
        for line in lf.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            cid = int(parts[0])
            if cid < 0 or cid >= num_classes:
                invalid_class_ids.append((lf.name, cid))

    hashes = {}
    duplicates = []
    for im in img_files:
        digest = hashlib.md5(im.read_bytes()).hexdigest()
        if digest in hashes:
            duplicates.append((hashes[digest], im.name))
        else:
            hashes[digest] = im.name

    return {
        "missing_labels": sorted(img_stems - lbl_stems),
        "orphan_labels": sorted(lbl_stems - img_stems),
        "invalid_class_ids": invalid_class_ids,
        "duplicates": duplicates,
        "hashes": set(hashes.keys()),
    }


def test_av_starter_yaml_schema_valid() -> None:
    cfg_path = ROOT / "av_starter.yaml"
    assert cfg_path.exists(), "av_starter.yaml must exist"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "path" in cfg and "train" in cfg and "val" in cfg and "names" in cfg
    names = cfg["names"]
    assert isinstance(names, dict) and len(names) >= 4
    ids = sorted(int(k) for k in names.keys())
    assert ids == list(range(len(ids))), "Class IDs must be contiguous starting at 0"


def test_dataset_integrity_detects_overlap_duplicates_and_bad_class_ids(tmp_path: Path) -> None:
    train_img = tmp_path / "images" / "train"
    val_img = tmp_path / "images" / "val"
    train_lbl = tmp_path / "labels" / "train"
    val_lbl = tmp_path / "labels" / "val"
    for d in (train_img, val_img, train_lbl, val_lbl):
        d.mkdir(parents=True)

    # Clean distinct train & val images
    (train_img / "frame_001.jpg").write_bytes(b"unique_train_bytes_001")
    (train_lbl / "frame_001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (val_img / "frame_002.jpg").write_bytes(b"unique_val_bytes_002")
    (val_lbl / "frame_002.txt").write_text("3 0.4 0.4 0.1 0.2\n", encoding="utf-8")

    tr = _validate_yolo_split(train_img, train_lbl, num_classes=4)
    va = _validate_yolo_split(val_img, val_lbl, num_classes=4)
    assert not tr["missing_labels"] and not tr["orphan_labels"]
    assert not tr["invalid_class_ids"] and not tr["duplicates"]
    assert tr["hashes"].isdisjoint(va["hashes"]), "Clean train and val splits must not share identical images"

    # Inject duplicate + invalid class ID + cross-split overlap and assert detection
    (val_img / "frame_dup.jpg").write_bytes(b"unique_train_bytes_001")
    (val_lbl / "frame_dup.txt").write_text("99 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    va_bad = _validate_yolo_split(val_img, val_lbl, num_classes=4)
    assert va_bad["invalid_class_ids"] == [("frame_dup.txt", 99)]
    assert not tr["hashes"].isdisjoint(va_bad["hashes"]), "Cross-split image leak must be caught"
