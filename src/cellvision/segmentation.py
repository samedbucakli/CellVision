from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count

import cv2
import numpy as np


@dataclass(frozen=True)
class Segmentation:
    labels: np.ndarray
    areas: np.ndarray

    @property
    def count(self) -> int:
        return len(self.areas)


def _components(mask):
    if (not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size
            or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255))):
        raise ValueError("İki boyutlu uint8 maske (0/255) bekleniyor")
    return cv2.connectedComponents(mask, connectivity=8)


def _result(labels):
    return Segmentation(labels, np.bincount(labels.ravel())[1:])


def connected_components(mask: np.ndarray) -> Segmentation:
    return _result(_components(mask)[1])


def _flood(labels, distance, active):
    order = count()
    queue = [(-float(distance[y, x]), next(order), y, x)
             for y, x in zip(*np.nonzero(active & (labels > 0)))]
    heapify(queue)
    while queue:
        level, _, y, x = heappop(queue)
        for row in range(y - 1, y + 2):
            for col in range(x - 1, x + 2):
                if active[row, col] and labels[row, col] == 0:
                    labels[row, col] = labels[y, x]
                    height = max(level, -float(distance[row, col]))
                    heappush(queue, (height, next(order), row, col))


def watershed(mask: np.ndarray, *, peak_radius: int = 10) -> Segmentation:
    if not isinstance(peak_radius, int) or peak_radius < 1:
        raise ValueError("Tepe yarıçapı pozitif tam sayı olmalı")
    n, parts = _components(mask)
    if n == 1:
        return _result(parts)

    parts = np.pad(parts, 1)
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance = cv2.GaussianBlur(distance, (9, 9), 2, borderType=cv2.BORDER_CONSTANT)
    distance[parts == 0] = 0
    size = 2 * peak_radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    peaks = (parts > 0) & (distance == cv2.dilate(distance, disk))
    total, labels = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    owner = np.zeros(total, np.int32)
    owner[labels[peaks]] = parts[peaks]
    per_part = np.bincount(owner[1:], minlength=n)

    missing = np.flatnonzero(per_part[1:] == 0) + 1
    single = np.zeros(n, np.int32)
    single[owner] = np.arange(total)
    single[missing] = np.arange(total, total + len(missing))
    active = per_part[parts] > 1
    labels[~active] = single[parts[~active]]
    if active.any():
        _flood(labels, distance, active)
    return _result(labels[1:-1, 1:-1].copy())
