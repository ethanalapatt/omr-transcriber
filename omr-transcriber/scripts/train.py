"""
Fine-tune YOLOv8 on the prepared MUSCIMA++ YOLO dataset.

Usage:
    python scripts/train.py [--epochs 50] [--model yolov8s] [--batch 16]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_YAML = Path(__file__).parent.parent / "data" / "yolo_dataset" / "dataset.yaml"
WEIGHTS_OUT = Path(__file__).parent.parent / "data" / "models" / "omr_yolov8.pt"


def train(epochs: int = 50, model_size: str = "yolov8s", batch: int = 16, imgsz: int = 640):
    from ultralytics import YOLO

    if not DATA_YAML.exists():
        print(f"Dataset YAML not found at {DATA_YAML}")
        print("Run: python scripts/prepare_muscima.py first")
        sys.exit(1)

    model = YOLO(f"{model_size}.pt")
    print(f"[train] starting fine-tune: {model_size}, {epochs} epochs, batch={batch}")

    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=str(Path(__file__).parent.parent / "data" / "runs"),
        name="omr_finetune",
        save=True,
        patience=10,
        lr0=1e-3,
        lrf=0.01,
        warmup_epochs=3,
        mosaic=0.5,
        degrees=5.0,       # slight rotation augmentation
        flipud=0.0,        # don't flip sheet music upside down
        fliplr=0.0,        # don't flip horizontally (breaks clef orientation)
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
    )

    # Copy best weights to standard location
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(best, WEIGHTS_OUT)
        print(f"[train] best weights saved to {WEIGHTS_OUT}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", default="yolov8s")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    train(args.epochs, args.model, args.batch, args.imgsz)
