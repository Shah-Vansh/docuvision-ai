"""Perspective correction for photographed pages: find the sheet, warp it flat.

A phone photo shows the page as a four-sided shape on a darker background (desk, hand).
We find the largest convex quadrilateral in the edge map and map its corners to a
rectangle. Flat scans have no background and are left untouched.

The guard that matters is contrast: the inside must be clearly brighter than the outside.
Without it, a big table border on a scanned page looks like "a page" and gets cropped.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

ANALYSIS_MAX_SIDE = 800
MIN_PAGE_AREA = 0.2  # share of the photo the sheet must cover
MAX_PAGE_AREA = 0.95  # above this the page fills the frame: nothing to correct
MIN_PAPER_CONTRAST = 25  # grey levels between paper and background


def find_page_quad(gray: NDArray[np.uint8]) -> NDArray[np.float32] | None:
    """Corners (tl, tr, br, bl) of the photographed sheet in pixel coordinates, or None."""
    height, width = gray.shape
    scale = min(1.0, ANALYSIS_MAX_SIDE / max(height, width))
    small = cv2.resize(gray, (round(width * scale), round(height * scale))) if scale < 1 else gray
    edges = cv2.Canny(cv2.GaussianBlur(small, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        area = cv2.contourArea(approx) / (small.shape[0] * small.shape[1])
        if not MIN_PAGE_AREA <= area <= MAX_PAGE_AREA:
            continue
        mask = np.zeros(small.shape, np.uint8)
        cv2.fillConvexPoly(mask, approx, 255)
        inside = float(small[mask > 0].mean())
        outside = float(small[mask == 0].mean())
        if inside - outside < MIN_PAPER_CONTRAST:
            continue
        return order_corners(approx.reshape(4, 2).astype(np.float32) / scale)
    return None


def order_corners(points: NDArray[np.float32]) -> NDArray[np.float32]:
    """Top-left, top-right, bottom-right, bottom-left."""
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()  # y - x
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(diffs)],
            points[np.argmax(sums)],
            points[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )


def warp_page(rgb: NDArray[np.uint8], quad: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Map the quadrilateral to an upright rectangle sized by its longest edges."""
    tl, tr, br, bl = quad
    width = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(quad, target)
    warped = cv2.warpPerspective(rgb, matrix, (width, height), flags=cv2.INTER_LINEAR)
    return np.asarray(warped, dtype=np.uint8)
