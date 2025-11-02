#!/usr/bin/env python3
"""
Animal Detector with YOLOv8 (Ultralytics)

- Loads a YOLOv8 model (COCO pre-trained) to detect ANIMALS only.
- Draws bounding boxes and labels on the image.
- Saves the annotated image to disk.

Usage:
    python src/detect_animals.py --image path/to/image.jpg [--out out.jpg] [--conf 0.25] [--device cpu]

Notes:
- First run will download the model weights automatically.
- Default model: yolov8n.pt (fast, lightweight). You can change with --model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Set, Any

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception as e:  # pragma: no cover
    print("Ultralytics is required. Install with: pip install ultralytics", file=sys.stderr)
    raise

# COCO animal classes available in YOLOv8 pre-trained weights
ANIMAL_CLASSES: Set[str] = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect animals in an image using YOLOv8 and save an annotated image."
    )
    parser.add_argument(
        "--image",
        required=False,
        default=None,
        help="Path to input image. If omitted, uses a sample path in the repo if present.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output image path. Default: <input_stem>_animals.jpg next to the input.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (0-1). Default: 0.25",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model to use (e.g., yolov8n.pt, yolov8s.pt, path/to/custom.pt).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Computation device, e.g., 'cpu', 'cuda', 'cuda:0'. Default: auto-detect.",
    )
    parser.add_argument(
        "--list-classes",
        action="store_true",
        help="Print the list of animal classes filtered and exit.",
    )
    return parser.parse_args(argv)


def ensure_image_path(image_arg: str | None) -> Path:
    """Resolve the input image path. If not provided, try a fallback sample path.

    Raises a user-friendly error if the path doesn't exist.
    """
    if image_arg:
        img_path = Path(image_arg).expanduser().resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Input image not found: {img_path}")
        return img_path

    # Fallback: look for a common sample file under repo root (optional)
    candidates = [
        Path("sample.jpg"),
        Path("assets/sample.jpg"),
    ]
    for c in candidates:
        c = c.expanduser().resolve()
        if c.exists():
            return c

    raise FileNotFoundError(
        "No --image provided and no sample image found. Please pass --image path/to/img.jpg"
    )


def build_output_path(input_path: Path, out_arg: str | None) -> Path:
    if out_arg:
        out = Path(out_arg).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    # Default next to input: <stem>_animals<.ext>
    return input_path.with_name(f"{input_path.stem}_animals{input_path.suffix}")


def filter_results_to_animals(result) -> Any:
    """Return a sliced Results object keeping only boxes whose class name is in ANIMAL_CLASSES.

    Ultralytics Results supports indexing/slicing by mask/indices.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return result[:0]  # empty slice

    names = result.names  # dict[int, str]
    classes = result.boxes.cls.cpu().numpy().astype(int)

    keep_indices: List[int] = []
    for i, cls_idx in enumerate(classes):
        cls_name = names.get(int(cls_idx), str(cls_idx))
        if cls_name in ANIMAL_CLASSES:
            keep_indices.append(i)

    if not keep_indices:
        return result[:0]

    return result[keep_indices]


def annotate_and_save(image_path: Path, out_path: Path, model_name: str, conf: float, device: str | None) -> int:
    """Run model prediction, keep animal detections, annotate image, save to disk.

    Returns number of kept detections.
    """
    model = YOLO(model_name)

    # Run prediction without auto-saving; we handle visualization ourselves
    results_list = model.predict(
        source=str(image_path),
        conf=conf,
        device=device,  # None -> auto
        verbose=False,
        save=False,
        max_det=300,
    )

    if not results_list:
        raise RuntimeError("No results returned by the model.")

    result = results_list[0]

    # Filter to animals
    animal_result = filter_results_to_animals(result)

    # Count kept detections
    num = 0 if animal_result.boxes is None else len(animal_result.boxes)

    # Render annotated image (numpy array, BGR)
    annotated_bgr: np.ndarray | None = None
    if num == 0:
        # No animals: save original image for clarity
        annotated_bgr = cv2.imread(str(image_path))
        if annotated_bgr is None:
            raise IOError(f"Failed to read image: {image_path}")
    else:
        annotated_bgr = animal_result.plot()

    # Save
    # annotated_bgr is guaranteed non-None here
    if annotated_bgr is None:
        raise IOError("Internal error: annotated image is None")
    # Save annotated image (numpy ndarray is accepted by cv2.imwrite)
    ok = cv2.imwrite(str(out_path), annotated_bgr)
    if not ok:
        raise IOError(f"Failed to save annotated image to: {out_path}")

    return int(num)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_classes:
        print("Animal classes:")
        for name in sorted(ANIMAL_CLASSES):
            print(f"- {name}")
        return 0

    img_path = ensure_image_path(args.image)
    out_path = build_output_path(img_path, args.out)

    try:
        num = annotate_and_save(
            image_path=img_path,
            out_path=out_path,
            model_name=args.model,
            conf=float(args.conf),
            device=args.device,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    if num > 0:
        print(f"Saved annotated image to: {out_path} (animals detected: {num})")
    else:
        print(
            f"Saved image to: {out_path} (no animals detected above conf {args.conf}; original image shown)"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
