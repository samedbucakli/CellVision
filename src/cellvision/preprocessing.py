from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Stages:
    gray: np.ndarray
    filtered: np.ndarray
    clahe: np.ndarray
    otsu: np.ndarray
    mask: np.ndarray


def grayscale(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or not image.size:
        raise ValueError("Boş veya okunamayan görüntü")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("8 veya 16 bit işaretsiz görüntü bekleniyor")
    if image.ndim == 3 and image.shape[2] in (3, 4):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2:
        raise ValueError("Gri, BGR veya BGRA görüntü bekleniyor")
    if image.dtype == np.uint8:
        return image.copy()

    low, high = np.percentile(image, [1, 99.8])
    if high <= low:
        low, high = float(image.min()), float(image.max())
    if high == low:
        return np.zeros(image.shape, np.uint8)
    scaled = (image.astype(np.float32) - float(low)) * (255 / float(high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def preprocess(image: np.ndarray) -> Stages:
    gray = grayscale(image)
    filtered = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(filtered)
    if gray.min() == gray.max():
        otsu = np.zeros_like(gray)
    else:
        _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return Stages(gray, filtered, clahe, otsu, mask)
