"""Executable CLI to validate YOLO-format KITTI 4-class dataset images and labels.

Usage:
    python scripts/validate_data.py --images-dir data/kitti/images --labels-dir data/kitti/labels
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_validation import validate_yolo_dataset_split  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate KITTI YOLO image/label split integrity.")
    parser.add_argument("--images-dir", required=True, help="Directory with KITTI images.")
    parser.add_argument("--labels-dir", required=True, help="Directory with YOLO .txt label files.")
    args = parser.parse_args()

    img_dir = Path(args.images_dir)
    lbl_dir = Path(args.labels_dir)
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        print(
            f"ERROR: Missing dataset directory ({img_dir} or {lbl_dir}).\n"
            "Acquisition (CC BY-NC-SA 3.0): Download KITTI 2D Object Detection from "
            "https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d "
            "and convert annotations to 4-class YOLO format (0=car, 1=truck, 2=pedestrian, 3=cyclist).",
            file=sys.stderr,
        )
        return 1

    try:
        report = validate_yolo_dataset_split(img_dir, lbl_dir)
        print(f"VALID: {report}")
        return 0
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
