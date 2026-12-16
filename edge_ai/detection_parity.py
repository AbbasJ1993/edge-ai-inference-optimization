"""One-to-one final detection comparison, independent of list order."""
import numpy as np

from edge_ai.postprocessing import Detection, iou_one_to_many


def compare_detections(
    reference: list[Detection], actual: list[Detection], *,
    min_iou: float = 0.99, score_atol: float = 1e-4,
) -> dict:
    """Match same-class pairs meeting IoU and confidence thresholds.

    Use augmenting paths for maximum bipartite matching so an early match
    cannot prevent another valid one-to-one assignment.
    """
    if not 0 <= min_iou <= 1 or not 0 <= score_atol <= 1:
        raise ValueError("Matching thresholds must be in [0, 1]")

    actual_boxes = np.asarray([d.bbox for d in actual], dtype=np.float64).reshape(-1, 4)
    adjacency = []
    ious = []
    for det in reference:
        overlaps = iou_one_to_many(np.asarray(det.bbox), actual_boxes)
        valid = [
            j for j, candidate in enumerate(actual)
            if candidate.class_id == det.class_id
            and overlaps[j] >= min_iou
            and abs(candidate.confidence - det.confidence) <= score_atol
        ]
        adjacency.append(sorted(valid, key=lambda j: (-overlaps[j], j)))
        ious.append(overlaps)

    owner = {}  # actual index -> reference index

    def assign(i: int, seen: set[int]) -> bool:
        for j in adjacency[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(reference)):
        assign(i, set())

    pairs = sorted((i, j) for j, i in owner.items())
    matched_reference = {i for i, _ in pairs}
    matches = [
        {
            "pytorch_index": i, "onnxruntime_index": j,
            "class_id": reference[i].class_id,
            "iou": float(ious[i][j]),
            "abs_confidence_error": abs(reference[i].confidence - actual[j].confidence),
            "max_abs_bbox_error_px": max(abs(a - b) for a, b in zip(reference[i].bbox, actual[j].bbox, strict=True)),
        }
        for i, j in pairs
    ]
    return {
        "min_iou": min_iou, "score_atol": score_atol,
        "reference_count": len(reference), "actual_count": len(actual),
        "matched_count": len(matches), "matches": matches,
        "unmatched_pytorch": [i for i in range(len(reference)) if i not in matched_reference],
        "unmatched_onnxruntime": [j for j in range(len(actual)) if j not in owner],
        "passed": len(matches) == len(reference) == len(actual),
        "both_empty": not reference and not actual,
    }
