from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).parent.parent / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Classes the detector recognizes
CLASS_NAMES = [
    "notehead_filled",
    "notehead_open",
    "stem",
    "beam",
    "flag",
    "rest_whole",
    "rest_half",
    "rest_quarter",
    "rest_eighth",
    "clef_treble",
    "clef_bass",
    "clef_alto",
    "time_sig_num",
    "time_sig_den",
    "key_sig_sharp",
    "key_sig_flat",
    "bar_line",
    "ledger_line",
    "slur",
    "tie",
    "dot",
    "accidental_sharp",
    "accidental_flat",
    "accidental_natural",
]

CLASS_COLORS = {
    "notehead_filled": (0, 255, 0),
    "notehead_open":   (0, 200, 0),
    "stem":            (255, 165, 0),
    "beam":            (255, 100, 0),
    "flag":            (255, 200, 0),
    "rest_whole":      (0, 0, 255),
    "rest_half":       (0, 100, 255),
    "rest_quarter":    (0, 150, 255),
    "rest_eighth":     (0, 200, 255),
    "clef_treble":     (255, 0, 255),
    "clef_bass":       (200, 0, 255),
    "clef_alto":       (150, 0, 255),
    "time_sig_num":    (255, 0, 100),
    "time_sig_den":    (255, 0, 150),
    "key_sig_sharp":   (0, 255, 255),
    "key_sig_flat":    (0, 200, 200),
    "bar_line":        (128, 128, 128),
    "ledger_line":     (180, 180, 180),
    "slur":            (255, 180, 180),
    "tie":             (180, 255, 180),
    "dot":             (255, 255, 0),
    "accidental_sharp": (200, 50, 50),
    "accidental_flat":  (50, 200, 50),
    "accidental_natural": (50, 50, 200),
}


class OMRDetector:
    """YOLOv8-based music symbol detector."""

    def __init__(self, weights: str | None = None, conf_threshold: float = 0.35):
        self.conf_threshold = conf_threshold
        self._model = None
        self.weights = weights or str(MODEL_DIR / "omr_yolov8.pt")

    def _load(self):
        if self._model is not None:
            return
        from ultralytics import YOLO
        if Path(self.weights).exists():
            print(f"[detector] loading weights from {self.weights}")
            self._model = YOLO(self.weights)
        else:
            # Fall back to pretrained base — fine-tuning required for real use
            print("[detector] no fine-tuned weights found, loading YOLOv8n base")
            self._model = YOLO("yolov8n.pt")

    def predict(self, image: np.ndarray) -> list[dict]:
        """
        Run inference on a BGR image.
        Returns list of dicts: {class_name, confidence, bbox: [x1,y1,x2,y2]}
        """
        self._load()
        results = self._model.predict(
            image,
            conf=self.conf_threshold,
            iou=0.45,
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = (
                    CLASS_NAMES[cls_id]
                    if cls_id < len(CLASS_NAMES)
                    else self._model.names.get(cls_id, f"class_{cls_id}")
                )
                detections.append({
                    "class_name": cls_name,
                    "confidence": float(box.conf[0]),
                    "bbox": [float(v) for v in box.xyxy[0]],
                })
        return detections

    def precision_recall_curve(self, val_dataset_yaml: str) -> dict:
        """Run validation and return P/R metrics per class."""
        self._load()
        metrics = self._model.val(data=val_dataset_yaml, verbose=False)
        return {
            "mp": float(metrics.box.mp),
            "mr": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class": {
                name: {"p": float(p), "r": float(r)}
                for name, p, r in zip(
                    metrics.names.values(),
                    metrics.box.p,
                    metrics.box.r,
                )
            },
        }
