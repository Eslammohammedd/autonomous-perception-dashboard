"""
train_yolo.py — YOLOv8 Training & Fine-Tuning Script.

Supports quick local smoke-testing with coco8.yaml (default) or custom
dataset training (e.g., --data bdd100k.yaml).

Examples:
    python src/train_yolo.py
    python src/train_yolo.py --data bdd100k.yaml --epochs 50 --batch 16
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for YOLOv8 training."""
    parser = argparse.ArgumentParser(
        description="Train or fine-tune YOLOv8 on a specified dataset YAML."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="coco8.yaml",
        help="Dataset YAML path (default: coco8.yaml for quick smoke-testing; pass bdd100k.yaml for BDD100K).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLOv8 checkpoint to start from (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image resolution (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16).",
    )
    return parser.parse_args(argv)


def resolve_data_config(data_arg: str) -> str:
    """
    Resolve a dataset YAML argument honestly.

    - Built-in Ultralytics smoke-test config 'coco8.yaml' is passed through directly.
    - Explicit local paths (such as 'bdd100k.yaml') are resolved relative to the
      working directory or repository root and validated to exist.
    """
    candidate = Path(data_arg)
    if candidate.exists():
        return str(candidate)

    repo_candidate = ROOT_DIR / data_arg
    if repo_candidate.exists():
        return str(repo_candidate)

    if data_arg == "coco8.yaml":
        return data_arg

    raise FileNotFoundError(
        f"Dataset configuration file not found: {data_arg} "
        f"(checked {candidate.resolve()} and {repo_candidate})"
    )


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    import torch
    from ultralytics import YOLO

    data_config = resolve_data_config(args.data)
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        device = 0
        print(f"Training on GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    else:
        device = "cpu"
        print("[WARNING] CUDA not available; falling back to CPU training (slower).")

    print(f"Dataset config : {data_config}")
    print(f"Base weights   : {args.model}")

    model = YOLO(args.model)
    run_name = f"{Path(args.data).stem}_finetune"

    results = model.train(
        data=data_config,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project="AV_Perception",
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.01,
        patience=10,
        workers=4,
        amp=use_cuda,
    )

    print("Training complete.")
    print(f"Best weights saved at: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
