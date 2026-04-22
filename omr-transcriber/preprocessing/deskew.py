import cv2
import numpy as np


def detect_skew_angle(binary: np.ndarray) -> float:
    """Estimate rotation angle via Hough line transform on horizontal staff lines."""
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)

    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        rho, theta = line[0]
        # Only consider near-horizontal lines (within ±10° of horizontal)
        angle_deg = np.degrees(theta) - 90
        if abs(angle_deg) < 10:
            angles.append(angle_deg)

    if not angles:
        return 0.0

    # Median is more robust than mean against outlier lines
    return float(np.median(angles))


def deskew(image: np.ndarray) -> np.ndarray:
    """Rotate image to correct skew. Works on grayscale or BGR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    angle = detect_skew_angle(binary)
    if abs(angle) < 0.1:
        return image

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated
