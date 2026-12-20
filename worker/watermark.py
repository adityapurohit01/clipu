"""Official Clipu Branded RGBA PNG Watermark Asset Generator (Windows/Linux safe, zero drawtext)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Supersample 3x for razor-sharp antialiased rounded edges, icon mark, and text
_SCALE = 3
_W = 172
_H = 54


def _fill_rounded_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r: int,
    bgra: tuple[int, int, int, int],
) -> None:
    cv2.rectangle(canvas, (x0 + r, y0), (x1 - r, y1), bgra, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y0 + r), (x1, y1 - r), bgra, -1, lineType=cv2.LINE_AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(canvas, (cx, cy), r, bgra, -1, lineType=cv2.LINE_AA)


def _stroke_rounded_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cv2.line(canvas, (x0 + r, y0), (x1 - r, y0), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x0 + r, y1), (x1 - r, y1), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x0, y0 + r), (x0, y1 - r), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x1, y0 + r), (x1, y1 - r), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x0 + r, y0 + r), (r, r), 180, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x1 - r, y0 + r), (r, r), 270, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x0 + r, y1 - r), (r, r), 90, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x1 - r, y1 - r), (r, r), 0, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)


def ensure_clipu_watermark_png(output_path: Path | None = None) -> Path:
    """Idempotently generate the official semi-transparent Clipu badge PNG (`224x54` BGRA)."""
    target = output_path or (Path(__file__).resolve().parent.parent / "assets" / "branding" / "clipu_watermark.png")
    if target.exists() and target.stat().st_size > 512:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    sw, sh = _W * _SCALE, _H * _SCALE
    canvas = np.zeros((sh, sw, 4), dtype=np.uint8)

    # Outer frosted dark pill (#171614 @ ~75% alpha) with warm specular border
    pad = 2 * _SCALE
    _fill_rounded_rect(canvas, pad, pad, sw - pad, sh - pad, 14 * _SCALE, (20, 22, 23, 192))
    _stroke_rounded_rect(canvas, pad, pad, sw - pad, sh - pad, 14 * _SCALE, (248, 251, 252, 70), max(2, _SCALE))

    # Vermilion Clipu cinema-frame mark (#E54826 -> BGR (38, 72, 229))
    icon_x0 = 10 * _SCALE
    icon_y0 = 9 * _SCALE
    icon_sz = 36 * _SCALE
    _fill_rounded_rect(
        canvas,
        icon_x0,
        icon_y0,
        icon_x0 + icon_sz,
        icon_y0 + icon_sz,
        9 * _SCALE,
        (38, 72, 229, 245),
    )
    # Inner vertical 9:16 phone outline in warm white (#FCFBF8)
    _stroke_rounded_rect(
        canvas,
        icon_x0 + 10 * _SCALE,
        icon_y0 + 6 * _SCALE,
        icon_x0 + icon_sz - 10 * _SCALE,
        icon_y0 + icon_sz - 6 * _SCALE,
        3 * _SCALE,
        (248, 251, 252, 255),
        max(2, int(2.2 * _SCALE)),
    )
    # Crisp centered play triangle
    tri = np.array(
        [
            [icon_x0 + 15 * _SCALE, icon_y0 + 13 * _SCALE],
            [icon_x0 + 15 * _SCALE, icon_y0 + 23 * _SCALE],
            [icon_x0 + 23 * _SCALE, icon_y0 + 18 * _SCALE],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [tri], (248, 251, 252, 255), lineType=cv2.LINE_AA)

    # Crisp "CLIPU" wordmark in warm white
    text_x = icon_x0 + icon_sz + 13 * _SCALE
    text_y = 37 * _SCALE
    cv2.putText(
        canvas,
        "CLIPU",
        (text_x, text_y),
        cv2.FONT_HERSHEY_DUPLEX,
        1.05 * _SCALE,
        (248, 251, 252, 245),
        max(2, int(2.4 * _SCALE)),
        cv2.LINE_AA,
    )

    resized = cv2.resize(canvas, (_W, _H), interpolation=cv2.INTER_AREA)
    ok = cv2.imwrite(str(target), resized)
    if not ok:
        raise RuntimeError(f"Failed writing watermark PNG at {target}")
    logger.info("Generated official Clipu watermark PNG at %s", target)
    return target
