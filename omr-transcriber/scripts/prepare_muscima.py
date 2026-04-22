"""
Usage:
    python scripts/prepare_muscima.py

Downloads and prepares the MUSCIMA++ dataset for YOLOv8 fine-tuning.
Requires: pip install muscima
Or manual download from https://ufal.mff.cuni.cz/muscima
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from detection.dataset import prepare_yolo_dataset

if __name__ == "__main__":
    try:
        yaml_path = prepare_yolo_dataset()
        print(f"\nDataset ready at: {yaml_path}")
        print("Run training with: python scripts/train.py")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nManual download steps:")
        print("1. Go to https://ufal.mff.cuni.cz/muscima")
        print("2. Download MUSCIMA++ v1.0")
        print("3. Extract to data/muscima_pp/")
        print("   Expected structure: data/muscima_pp/data/annotations/ and data/muscima_pp/data/images/")
