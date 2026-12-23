"""Geometry helpers and conversion of model output into Label Studio regions."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """One object, in pixels of the original image."""

    label: int  # index into the prompts given to the model
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float | None = None  # None when the model gives no confidence
    mask: np.ndarray | None = None  # bool, height x width


def clip_box(box, width: int, height: int):
    """Order and clip a box; None when nothing is left of it."""
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    x1, x2 = max(x1, 0.0), min(x2, float(width))
    y1, y2 = max(y1, 0.0), min(y2, float(height))
    return (x1, y1, x2, y2) if x2 - x1 >= 1 and y2 - y1 >= 1 else None


def iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def suppress_duplicates(detections: list[Detection], group, threshold: float) -> list[Detection]:
    """Non-maximum suppression among detections with the same `group(detection)`."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -(d.score if d.score is not None else 1.0)):
        if all(group(det) != group(other) or iou(det.box, other.box) <= threshold for other in kept):
            kept.append(det)
    return kept


def mask_box(mask: np.ndarray):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def encode_rle(mask: np.ndarray) -> list[int]:
    """Encode a mask in the RLE format of Label Studio's brush regions (RGBA, every channel 0 or 255)."""
    flat = np.asarray(mask, dtype=bool).ravel()
    edges = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], edges))
    lengths = np.diff(np.concatenate((starts, [flat.size]))) * 4
    sizes = (3, 4, 8, 16)  # bit widths available for a run length
    bits = [f'{flat.size * 4:032b}', f'{8 - 1:05b}', *(f'{size - 1:04b}' for size in sizes)]
    for start, length in zip(starts, lengths):
        value = '11111111' if flat[start] else '00000000'
        while length > 0:
            run = int(min(length, 1 << 16))
            index = next(i for i, size in enumerate(sizes) if run <= 1 << size)
            bits.append(f'1{index:02b}{run - 1:0{sizes[index]}b}{value}')
            length -= run
    stream = ''.join(bits)
    stream += '0' * (-len(stream) % 8)
    return np.packbits(np.frombuffer(stream.encode(), dtype=np.uint8) - ord('0')).tolist()


def mask_polygon(mask: np.ndarray) -> list[list[float]] | None:
    """Simplified outline of the largest part of a mask, in pixels."""
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = cv2.approxPolyDP(contour, 0.003 * cv2.arcLength(contour, True), True).reshape(-1, 2)
    return points.astype(float).tolist() if len(points) >= 3 else None


def image_region(control, label: str, det: Detection, size: tuple[int, int]) -> dict | None:
    """Region for a RectangleLabels, PolygonLabels or BrushLabels control; None if it cannot be drawn."""
    width, height = size
    kind = control.tag.lower()
    if kind == 'rectanglelabels':
        x1, y1, x2, y2 = det.box
        value = {
            'x': 100 * x1 / width,
            'y': 100 * y1 / height,
            'width': 100 * (x2 - x1) / width,
            'height': 100 * (y2 - y1) / height,
            'rotation': 0,
        }
    elif det.mask is None or not det.mask.any():
        return None
    elif kind == 'polygonlabels':
        points = mask_polygon(det.mask)
        if points is None:
            return None
        value = {'points': [[100 * x / width, 100 * y / height] for x, y in points], 'closed': True}
    else:
        value = {'format': 'rle', 'rle': encode_rle(det.mask)}
    region = {
        'id': uuid.uuid4().hex[:10],
        'from_name': control.name,
        'to_name': control.to_name,
        'type': kind,
        'original_width': width,
        'original_height': height,
        'image_rotation': 0,
        'value': {**value, kind: [label]},
    }
    if det.score is not None:
        region['score'] = round(float(det.score), 4)
    return region
