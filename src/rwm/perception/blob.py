"""Color-blob measurement for simulation images (ball, tape crosses).

A score image (high = target color) is thresholded; the measurement is the score-weighted
centroid of the above-threshold pixels in a window. Pixel coordinates follow OpenCV:
integer (u, v) is the center of column u, row v.
"""

from typing import Optional, Tuple

import numpy as np


def blue_score(img: np.ndarray) -> np.ndarray:
    """How much bluer than red and green each pixel is (blue racquetball)."""
    return img[..., 2] - np.maximum(img[..., 0], img[..., 1])


def magenta_score(img: np.ndarray) -> np.ndarray:
    """Red and blue both well above green (magenta tape)."""
    return np.minimum(img[..., 0], img[..., 2]) - img[..., 1]


def window_centroid(score: np.ndarray, center, radius: int, thr: float) -> Optional[Tuple[np.ndarray, int]]:
    """Weighted centroid of score > thr inside a square window; None if no pixel passes."""
    h, w = score.shape
    cu, cv = int(round(center[0])), int(round(center[1]))
    u0, u1 = max(cu - radius, 0), min(cu + radius + 1, w)
    v0, v1 = max(cv - radius, 0), min(cv + radius + 1, h)
    if u0 >= u1 or v0 >= v1:
        return None
    win = score[v0:v1, u0:u1]
    wgt = np.where(win > thr, win - thr, 0.0)
    total = wgt.sum()
    if total <= 0:
        return None
    vv, uu = np.mgrid[v0:v1, u0:u1]
    return np.array([(wgt * uu).sum() / total, (wgt * vv).sum() / total]), int((wgt > 0).sum())


def find_blob(score: np.ndarray, thr: float, radius: int = 6):
    """Strongest blob in the whole image: seed at the maximum score, then refine twice."""
    v, u = np.unravel_index(np.argmax(score), score.shape)
    if score[v, u] <= thr:
        return None
    res = window_centroid(score, (u, v), radius, thr)
    if res is not None:
        res = window_centroid(score, res[0], radius, thr)
    return res
