"""Find the three reagent spots (anti-A, anti-B, anti-D) on a slide/card photo and crop them.

Approach (classical OpenCV, no learning):
  1. Segment "blood-coloured" pixels: saturated reds/purples/oranges (blood mixed with the blue
     anti-A or yellow anti-B reagent shifts the hue, so the hue window is wide).
  2. Close the mask with a large kernel, because a clumped (agglutinated) spot breaks into many
     small clumps separated by clear fluid; closing merges them back into one blob.
  3. Keep roughly round blobs of plausible size and choose the three that best form a
     horizontal row of similar-sized spots. Order them left to right: A, B, D.

If that fails the caller should ask for a retake rather than guess.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from .config import REAGENTS, WORK_SIZE


class DetectionError(Exception):
    """The three spots could not be located reliably."""


@dataclass
class Spot:
    reagent: str
    center: tuple[float, float]  # working-image coordinates
    radius: float
    bbox: tuple[int, int, int, int]  # x, y, w, h in ORIGINAL image coordinates
    crop: np.ndarray  # BGR square crop around the spot (working resolution)
    glare_frac: float


def to_working(bgr: np.ndarray, work_size: int = WORK_SIZE) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is at most `work_size`. Returns (image, scale)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, work_size / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr, scale


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def fluid_mask(bgr: np.ndarray, threshold: float = 6.0, close_frac: float = 0.05) -> np.ndarray:
    """Fallback mask: anything whose colour (Lab chroma, ignoring brightness, so shading and glare don't
    count) differs from the local background. Finds the faint, nearly clear fluid of a spot whose few
    large clumps the colour mask sees only as fragments."""
    size = max(bgr.shape[:2])
    small = cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, _odd(int(size * 0.25) // 4))
    bg = cv2.resize(bg, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = cv2.GaussianBlur(np.linalg.norm((lab - bg_lab)[..., 1:], axis=2), (5, 5), 0)
    mask = (d > threshold).astype(np.uint8) * 255
    k = _odd(max(5, int(close_frac * size)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return fill_holes(mask)


def blood_mask(bgr: np.ndarray, close_frac: float = 0.03) -> np.ndarray:
    """Binary mask (0/255) of blood-coloured regions, with clumps merged and holes filled."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s_blur = cv2.GaussianBlur(s, (5, 5), 0)
    otsu, _ = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_thr = max(otsu, 60.0)
    hue_ok = (h <= 25) | (h >= 125)  # OpenCV hue is 0-179: red wraps around 0/180
    mask = ((s_blur > s_thr) & hue_ok & (v > 30)).astype(np.uint8) * 255

    size = max(bgr.shape[:2])
    k_close = _odd(max(5, int(close_frac * size)))
    k_open = _odd(max(3, int(0.004 * size)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    return fill_holes(mask)


@dataclass
class _Blob:
    cx: float
    cy: float
    r: float  # half of the larger bbox side
    area: float
    x: int
    y: int
    w: int
    h: int


def _candidate_blobs(mask: np.ndarray) -> list[_Blob]:
    img_area = mask.shape[0] * mask.shape[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.002 * img_area <= area <= 0.15 * img_area):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area <= 0 or area / hull_area < 0.75:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.25 <= w / h <= 4.0):  # drops are often smeared into ellipses
            continue
        mom = cv2.moments(c)
        blobs.append(_Blob(mom["m10"] / mom["m00"], mom["m01"] / mom["m00"], max(w, h) / 2, area, x, y, w, h))
    return blobs


def _names(reagents) -> str:
    return ", ".join(reagents)


def _select_row(blobs: list[_Blob], n: int, reagents=REAGENTS) -> list[_Blob]:
    """Pick the n blobs that best look like a horizontal row of similar spots, sorted left to right."""
    if len(blobs) < n:
        raise DetectionError(
            f"Found {len(blobs)} test spot(s); need {n}. Fit all spots ({_names(reagents)}) inside the guide."
        )
    pool = sorted(blobs, key=lambda b: b.area, reverse=True)[:10]
    best, best_score = None, np.inf
    for combo in itertools.combinations(pool, n):
        row = sorted(combo, key=lambda b: b.cx)
        areas = np.array([b.area for b in row])
        mean_w, mean_h = np.mean([b.w for b in row]), np.mean([b.h for b in row])
        area_cv = areas.std() / areas.mean()
        y_dev = np.std([b.cy for b in row]) / mean_h
        # Neighbouring spots must not overlap horizontally (their crops would leak into each other).
        if any(b2.x < b1.x + b1.w for b1, b2 in zip(row, row[1:])):
            continue
        gaps = np.diff([b.cx for b in row])
        gap_cv = gaps.std() / gaps.mean() if len(gaps) > 1 else 0.0
        if area_cv > 0.8 or y_dev > 0.5 or gap_cv > 0.6 or gaps.min() < 1.05 * mean_w:
            continue
        score = area_cv + y_dev + 0.5 * gap_cv
        if score < best_score:
            best, best_score = row, score
    if best is None:
        raise DetectionError(
            f"Could not find {n} similar spots in a row. Hold the slide level, spots {_names(reagents)} left to right."
        )
    return list(best)


def _crop_spot(img: np.ndarray, b: _Blob, pad: float = 0.08) -> np.ndarray:
    """Bounding box plus a small margin, padded to a square with the background colour (no stretching,
    and no neighbouring spot pulled in)."""
    h, w = img.shape[:2]
    m = int(round(pad * max(b.w, b.h)))
    x0, y0 = max(0, b.x - m), max(0, b.y - m)
    x1, y1 = min(w, b.x + b.w + m), min(h, b.y + b.h + m)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border, axis=0).astype(np.uint8).tolist()
    top, left = (side - ch) // 2, (side - cw) // 2
    return cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left, cv2.BORDER_CONSTANT, value=bg)


def central_spot_mask(crop: np.ndarray) -> np.ndarray:
    """Boolean mask of the blood-coloured component nearest the crop centre (the spot itself)."""
    mask = blood_mask(crop, close_frac=0.08)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    c = np.array(mask.shape[::-1]) / 2
    d = np.linalg.norm(cents[1:] - c, axis=1)
    return labels == 1 + int(np.argmin(d))


def glare_fraction(crop: np.ndarray) -> float:
    """Fraction of near-white specular pixels inside the spot itself."""
    m = central_spot_mask(crop)
    if m.sum() < 50:
        return 0.0
    # Specular highlights are not blood-coloured, so they are holes the fill step closed: look
    # for very bright, unsaturated pixels inside the filled spot.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] >= 245) & (hsv[..., 1] <= 40)
    return float((bright & m).sum() / m.sum())


def detect_spots(bgr_work: np.ndarray, scale: float, reagents=REAGENTS) -> list[Spot]:
    """Locate and crop one spot per reagent (left to right) in a working-size image.

    `scale` is working/original, used to report boxes in original-image coordinates.
    """
    # A strongly agglutinated spot can be a few large clumps in clear fluid, which the colour mask sees
    # as separate fragments. If the row isn't found, retry with progressively stronger merging.
    # Last resort: segment by colour difference from the background, which also catches the clear fluid.
    attempts = [lambda cf=cf: blood_mask(bgr_work, cf) for cf in (0.03, 0.06, 0.09)]
    attempts += [lambda t=t: fluid_mask(bgr_work, t) for t in (6.0, 4.0)]
    best_err, best_found = None, -1
    for make_mask in attempts:
        blobs = _candidate_blobs(make_mask())
        try:
            row = _select_row(blobs, len(reagents), reagents)
            break
        except DetectionError as e:  # report the attempt that came closest, not the last one
            if len(blobs) > best_found:
                best_err, best_found = e, len(blobs)
    else:
        raise best_err
    spots = []
    for reagent, b in zip(reagents, row):
        crop = _crop_spot(bgr_work, b)
        bbox = tuple(int(round(v / scale)) for v in (b.x, b.y, b.w, b.h))
        spots.append(Spot(reagent, (b.cx, b.cy), b.r, bbox, crop, glare_fraction(crop)))
    return spots
