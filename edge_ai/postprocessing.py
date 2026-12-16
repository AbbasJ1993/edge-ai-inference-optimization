"""Shared NumPy postprocessing for the static raw COCO YOLO11n export."""
from dataclasses import dataclass

import numpy as np

from edge_ai.preprocessing import LetterboxTransform
from edge_ai.contracts import validate_raw_output


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]  # original-image xyxy


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Center x/y, width/height -> left/top/right/bottom."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected (N, 4) boxes")
    result = np.empty_like(boxes)
    result[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
    result[:, 2:] = boxes[:, :2] + boxes[:, 2:] / 2
    return result


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Continuous-coordinate IoU, without +1 pixel conventions."""
    box = np.asarray(box, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    intersection = np.prod(
        np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0),
        axis=1,
    )
    area_one = np.prod(np.maximum(box[2:] - box[:2], 0))
    area_many = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    union = area_one + area_many - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def class_aware_nms(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, threshold: float,
) -> np.ndarray:
    """Greedy NMS. Suppress only same-class boxes with IoU > threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("NMS threshold must be in [0, 1]")
    order = np.argsort(-scores, kind="stable")  # deterministic ties: input order
    kept = []
    while order.size:
        current = int(order[0])
        kept.append(current)
        remaining = order[1:]
        overlap = iou_one_to_many(boxes[current], boxes[remaining])
        suppress = (classes[remaining] == classes[current]) & (overlap > threshold)
        order = remaining[~suppress]
    return np.asarray(kept, dtype=np.int64)


def restore_boxes(boxes: np.ndarray, t: LetterboxTransform) -> np.ndarray:
    """Undo letterbox with actual (rounded) resize dimensions, then clip."""
    restored = np.asarray(boxes, dtype=np.float64).copy()
    restored[:, [0, 2]] = (restored[:, [0, 2]] - t.left) / t.scale_x
    restored[:, [1, 3]] = (restored[:, [1, 3]] - t.top) / t.scale_y
    restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0, t.original_width)
    restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0, t.original_height)
    return restored


def postprocess(
    raw: np.ndarray, transform: LetterboxTransform, *,
    confidence: float = 0.25, iou_threshold: float = 0.45, max_det: int = 300,
) -> list[Detection]:
    """Decode single-label candidates; NMS in input coordinates, then restore."""
    validate_raw_output(raw)
    if transform.size != 640:
        raise ValueError("This YOLO11n raw contract requires 640x640 letterbox")
    if not 0 <= confidence <= 1 or not 0 <= iou_threshold <= 1:
        raise ValueError("Confidence and NMS IoU must be in [0, 1]")
    if not isinstance(max_det, int) or max_det < 1:
        raise ValueError("max_det must be a positive integer")

    candidates = raw[0].T  # (8400, 84)
    box_xywh = candidates[:, :4]
    class_scores = candidates[:, 4:]  # already class probabilities, no separate objectness
    classes = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(classes)), classes]
    valid = (scores > confidence) & (box_xywh[:, 2] > 0) & (box_xywh[:, 3] > 0)
    boxes = xywh_to_xyxy(box_xywh[valid])
    scores = scores[valid]
    classes = classes[valid]

    keep = class_aware_nms(boxes, scores, classes, iou_threshold)
    restored = restore_boxes(boxes[keep], transform)
    detections = []
    for idx, bbox in zip(keep, restored, strict=True):
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue  # entirely outside original image or degenerate after clipping
        detections.append(Detection(int(classes[idx]), float(scores[idx]), tuple(map(float, bbox))))
        if len(detections) == max_det:
            break
    return detections
