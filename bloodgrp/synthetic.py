"""Synthetic slide-test images for unit tests and for dry-running the pipeline.

THESE ARE NOT DATA. They are drawn shapes that only roughly mimic a clumped vs smooth spot, so
anything trained or measured on them says nothing about real slides. Every artefact derived from
them is marked synthetic and the report generator refuses to use those numbers.
"""

from __future__ import annotations

import cv2
import numpy as np

GROUP_REACTIONS = {
    # group: (anti-A, anti-B, anti-D) agglutination
    "A+": (1, 0, 1), "A-": (1, 0, 0),
    "B+": (0, 1, 1), "B-": (0, 1, 0),
    "AB+": (1, 1, 1), "AB-": (1, 1, 0),
    "O+": (0, 0, 1), "O-": (0, 0, 0),
}


def _draw_spot(img, cx, cy, r, clumped: bool, rng: np.random.Generator):
    if not clumped:
        # Uniform smooth red film with gentle shading.
        color = np.array([40, 40, 170]) + rng.integers(-15, 15, 3)
        cv2.circle(img, (cx, cy), r, color.tolist(), -1, cv2.LINE_AA)
        return
    # Agglutinated: pale pink fluid with many dark red clumps.
    cv2.circle(img, (cx, cy), r, (150, 140, 225), -1, cv2.LINE_AA)
    for _ in range(int(rng.integers(40, 90))):
        ang, rad = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.uniform(0, 0.85))
        x, y = int(cx + rad * np.cos(ang)), int(cy + rad * np.sin(ang))
        axes = (int(rng.integers(r // 25 + 2, r // 9 + 3)), int(rng.integers(r // 25 + 2, r // 9 + 3)))
        cv2.ellipse(img, (x, y), axes, rng.uniform(0, 180), 0, 360, (25, 20, 140), -1, cv2.LINE_AA)


def make_card(
    reactions=(1, 0, 1),
    size=(900, 1600),
    seed: int | None = None,
    blur: float = 0.0,
    brightness: float = 1.0,
    glare: bool = False,
    n_spots: int | None = None,
) -> np.ndarray:
    """Return a BGR photo-like image of a white card with one spot per reaction, in a row
    (3 reactions: A, B, D; 4 reactions: A, B, AB, D)."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), 205, np.uint8)  # bench background
    # The card, slightly rotated.
    card = np.full((int(h * 0.6), int(w * 0.85), 3), 238, np.uint8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), 1.0)
    canvas = img.copy()
    y0, x0 = (h - card.shape[0]) // 2, (w - card.shape[1]) // 2
    canvas[y0 : y0 + card.shape[0], x0 : x0 + card.shape[1]] = card
    cv2.rectangle(canvas, (x0, y0), (x0 + card.shape[1], y0 + card.shape[0]), (90, 90, 90), 3)
    n = len(reactions)
    labels = ["A", "B", "D"] if n == 3 else ["A", "B", "AB", "D"][:n]
    r = int(w * (0.085 if n <= 3 else 0.07))
    for i, react in enumerate(reactions[: n_spots or len(reactions)]):
        cx = int(w * (i + 1) / (n + 1) + rng.integers(-10, 10))
        cy = int(h * 0.5 + rng.integers(-10, 10))
        cv2.putText(canvas, labels[i], (cx - 15, cy - r - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 60), 3)
        _draw_spot(canvas, cx, cy, r, bool(react), rng)
        if glare:
            cv2.ellipse(canvas, (cx - r // 4, cy - r // 4), (r // 2, r // 3), 30, 0, 360, (255, 255, 255), -1)
    img = cv2.warpAffine(canvas, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Uneven lighting + sensor noise.
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 1.0 - 0.12 * ((xx / w - rng.uniform(0.3, 0.7)) ** 2 + (yy / h - 0.5) ** 2)
    img = img.astype(np.float32) * shade[..., None] * brightness
    img += rng.normal(0, 3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img
