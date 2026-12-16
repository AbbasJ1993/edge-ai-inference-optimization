"""Run both CPU backends on the same input and compare final detections."""
import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from edge_ai.benchmarking import compare_raw
from edge_ai.detection_parity import compare_detections
from edge_ai.postprocessing import Detection, postprocess
from edge_ai.preprocessing import letterbox_tensor_with_transform
from edge_ai.raw_backends import ONNXRuntimeCPUBackend, PyTorchCPUBackend


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def class_name(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def annotate(image: Image.Image, detections: list[Detection], names, color: str) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width = max(2, int(min(result.size) / 250))
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        coords = (
            min(result.width - 1, max(0, round(x1))),
            min(result.height - 1, max(0, round(y1))),
            min(result.width - 1, max(0, round(x2))),
            min(result.height - 1, max(0, round(y2))),
        )
        draw.rectangle(coords, outline=color, width=width)
        label = f"{class_name(names, det.class_id)} {det.confidence:.3f}"
        draw.text((coords[0], max(0, coords[1] - 14)), label,
                  fill="white", stroke_width=2, stroke_fill="black")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("weights/yolo11n.onnx"))
    parser.add_argument("--image", type=Path, default=Path("test_data/ai_generated_car.jpg"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45, help="NMS suppression IoU")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--match-iou", type=float, default=0.99, help="Minimum IoU for parity")
    parser.add_argument("--match-score-atol", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    args = parser.parse_args()
    for path in (args.weights, args.onnx, args.image):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.threads < 1 or not 1 <= args.max_det <= 300:
        parser.error("threads must be positive and max-det must be 1..300")
    if not all(0 <= v <= 1 for v in (args.confidence, args.iou, args.match_iou, args.match_score_atol)):
        parser.error("Thresholds must be between 0 and 1")

    with Image.open(args.image) as source:
        original = source.convert("RGB")
    tensor, transform = letterbox_tensor_with_transform(original)
    pt = PyTorchCPUBackend(args.weights.resolve(), args.threads)
    names = getattr(pt.model, "names", {})
    pt_raw = pt.predict(tensor)
    ort = ONNXRuntimeCPUBackend(args.onnx.resolve(), args.threads)
    ort_raw = ort.predict(tensor)
    raw_parity = compare_raw(pt_raw, ort_raw)
    settings = dict(confidence=args.confidence, iou_threshold=args.iou, max_det=args.max_det)
    reference = postprocess(pt_raw, transform, **settings)
    actual = postprocess(ort_raw, transform, **settings)
    parity = compare_detections(reference, actual, min_iou=args.match_iou, score_atol=args.match_score_atol)

    run_dir = args.output_dir / datetime.now(timezone.utc).strftime("detections_%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    detections = {
        name: [dict(asdict(d), class_name=class_name(names, d.class_id)) for d in items]
        for name, items in (("pytorch", reference), ("onnxruntime", actual))
    }
    status = ("failed" if not raw_parity["passed"] or not parity["passed"]
              else "inconclusive_empty" if parity["both_empty"] else "passed")
    report = {
        "status": status, "image": args.image.name,
        "image_sha256": file_hash(args.image),
        "model_sha256": {"pytorch": file_hash(args.weights), "onnxruntime": file_hash(args.onnx)},
        "device": "cpu", "threads": args.threads,
        "tensor_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
        "transform": asdict(transform), "postprocessing": settings,
        "raw_parity": raw_parity, "detection_parity": parity,
    }
    (run_dir / "detections.json").write_text(json.dumps(detections, indent=2, allow_nan=False), encoding="utf-8")
    (run_dir / "detection_parity.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    annotate(original, reference, names, "#00c853").save(run_dir / "pytorch.png")
    annotate(original, actual, names, "#00c853").save(run_dir / "onnxruntime.png")

    print(f"Raw parity: {'PASSED' if raw_parity['passed'] else 'FAILED'}")
    for name, items in detections.items():
        print(f"\n{name}: {len(items)} detections")
        for d in items:
            print(f"  {d['class_name']}: confidence={d['confidence']:.6f}, "
                  f"bbox={[round(v, 3) for v in d['bbox']]}")
    print(f"\nMatched detections: {parity['matched_count']}")
    for match in parity["matches"]:
        print(f"  class={match['class_id']}, IoU={match['iou']:.8f}, "
              f"confidence error={match['abs_confidence_error']:.3g}")
    print("DETECTION PARITY:", status.upper())
    if parity["both_empty"]:
        print("No positive detections; try another image or threshold for an informative comparison.")
    print("Results:", run_dir.resolve())
    if status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
