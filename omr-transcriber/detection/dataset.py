"""
CVC-MUSCIMA / MUSCIMA++ dataset preprocessing.

MUSCIMA++ download: https://ufal.mff.cuni.cz/muscima
Place writer folders under data/muscima_pp/data/
"""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

DATA_ROOT = Path(__file__).parent.parent / "data" / "muscima_pp"
YOLO_ROOT = Path(__file__).parent.parent / "data" / "yolo_dataset"

# Map MUSCIMA++ class names → our unified class names
MUSCIMA_CLASS_MAP = {
    "noteheadFull":          "notehead_filled",
    "noteheadHalf":          "notehead_open",
    "noteheadWhole":         "notehead_open",
    "stem":                  "stem",
    "beam":                  "beam",
    "flag8thUp":             "flag",
    "flag8thDown":           "flag",
    "flag16thUp":            "flag",
    "flag16thDown":          "flag",
    "restWhole":             "rest_whole",
    "restHalf":              "rest_half",
    "restQuarter":           "rest_quarter",
    "rest8th":               "rest_eighth",
    "gClef":                 "clef_treble",
    "fClef":                 "clef_bass",
    "cClef":                 "clef_alto",
    "numeral":               "time_sig_num",
    "sharp":                 "key_sig_sharp",
    "flat":                  "key_sig_flat",
    "barline":               "bar_line",
    "ledgerLine":            "ledger_line",
    "slur":                  "slur",
    "tie":                   "tie",
    "augmentationDot":       "dot",
    "accidentalSharp":       "accidental_sharp",
    "accidentalFlat":        "accidental_flat",
    "accidentalNatural":     "accidental_natural",
}

CLASS_NAMES = sorted(set(MUSCIMA_CLASS_MAP.values()))
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def _parse_muscima_annotation(xml_path: Path) -> list[dict]:
    """Parse MUSCIMA++ CropObject XML → list of {class, bbox}."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects = []
    for obj in root.findall(".//CropObject"):
        clsname_el = obj.find("ClassName")
        top_el = obj.find("Top")
        left_el = obj.find("Left")
        height_el = obj.find("Height")
        width_el = obj.find("Width")

        if any(el is None for el in [clsname_el, top_el, left_el, height_el, width_el]):
            continue

        raw_cls = clsname_el.text.strip()
        mapped = MUSCIMA_CLASS_MAP.get(raw_cls)
        if mapped is None:
            continue

        top = int(top_el.text)
        left = int(left_el.text)
        h = int(height_el.text)
        w = int(width_el.text)
        objects.append({"class": mapped, "bbox": [left, top, left + w, top + h]})

    return objects


def _bbox_to_yolo(bbox: list[int], img_w: int, img_h: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return [cx, cy, w, h]


def prepare_yolo_dataset(train_ratio: float = 0.85) -> Path:
    """Convert MUSCIMA++ annotations to YOLO format and write dataset.yaml."""
    ann_dir = DATA_ROOT / "data" / "annotations"
    img_dir = DATA_ROOT / "data" / "images"

    if not ann_dir.exists():
        raise FileNotFoundError(
            f"MUSCIMA++ annotations not found at {ann_dir}.\n"
            "Download from https://ufal.mff.cuni.cz/muscima and place under data/muscima_pp/data/"
        )

    xml_files = sorted(ann_dir.rglob("*.xml"))
    print(f"[dataset] found {len(xml_files)} annotation files")

    for split in ["train", "val"]:
        (YOLO_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_idx = int(len(xml_files) * train_ratio)
    for i, xml_path in enumerate(xml_files):
        split = "train" if i < split_idx else "val"
        stem = xml_path.stem

        # Find matching image
        img_path = None
        for ext in [".png", ".jpg", ".tif"]:
            candidate = img_dir / (stem + ext)
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        objects = _parse_muscima_annotation(xml_path)
        if not objects:
            continue

        dest_img = YOLO_ROOT / "images" / split / img_path.name
        shutil.copy2(img_path, dest_img)

        label_lines = []
        for obj in objects:
            cls_id = CLASS_INDEX[obj["class"]]
            cx, cy, w, h = _bbox_to_yolo(obj["bbox"], iw, ih)
            label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        label_path = YOLO_ROOT / "labels" / split / (stem + ".txt")
        label_path.write_text("\n".join(label_lines))

    yaml_content = {
        "path": str(YOLO_ROOT),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = YOLO_ROOT / "dataset.yaml"
    yaml_path.write_text(yaml.dump(yaml_content, default_flow_style=False))
    print(f"[dataset] YOLO dataset written to {YOLO_ROOT}")
    return yaml_path
