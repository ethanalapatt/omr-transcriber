import cv2
import numpy as np


def binarize(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """
    Convert to binary (white background, black ink).
    method: 'otsu' | 'adaptive' | 'sauvola'
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # Normalize illumination with CLAHE before thresholding
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=25,
            C=10,
        )

    elif method == "sauvola":
        # Sauvola: local mean + k * local std — better for uneven lighting
        window = 25
        k = 0.2
        gray_f = gray.astype(np.float64)
        mean = cv2.blur(gray_f, (window, window))
        mean_sq = cv2.blur(gray_f ** 2, (window, window))
        std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
        threshold = mean * (1 + k * (std / 128 - 1))
        binary = np.where(gray_f < threshold, 0, 255).astype(np.uint8)

    else:
        raise ValueError(f"Unknown binarization method: {method}")

    # Remove small noise blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return binary
