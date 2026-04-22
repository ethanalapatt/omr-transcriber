import cv2
import numpy as np
from pathlib import Path
from detection.model import CLASS_COLORS


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
    show_confidence: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes with class labels on a BGR image."""
    vis = image.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for det in detections:
        cls = det["class_name"]
        conf = det["confidence"]
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        color = CLASS_COLORS.get(cls, (200, 200, 200))

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        label = f"{cls} {conf:.2f}" if show_confidence else cls
        font_scale = 0.4
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

        # Label background
        cv2.rectangle(vis, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1)
        cv2.putText(vis, label, (x1 + 1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    return vis


def draw_staff_lines(image: np.ndarray, systems) -> np.ndarray:
    """Overlay detected staff line positions in blue."""
    vis = image.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for system in systems:
        for y in system.line_y_positions:
            cv2.line(vis, (0, y), (vis.shape[1], y), (255, 100, 0), 1)

    return vis


def side_by_side(original: np.ndarray, annotated: np.ndarray, label_orig: str = "Original", label_ann: str = "Detected") -> np.ndarray:
    """Stack two images horizontally with labels."""
    h = max(original.shape[0], annotated.shape[0])

    def pad(img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        padded = np.ones((h, img.shape[1], 3), dtype=np.uint8) * 255
        padded[:img.shape[0], :img.shape[1]] = img
        return padded

    orig_p = pad(original)
    ann_p = pad(annotated)

    cv2.putText(orig_p, label_orig, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(ann_p, label_ann, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    return np.concatenate([orig_p, ann_p], axis=1)


def save_result(image: np.ndarray, path: str | Path):
    cv2.imwrite(str(path), image)
    print(f"[viz] saved to {path}")
