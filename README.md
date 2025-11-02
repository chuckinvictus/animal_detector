# Animal Detector (YOLOv8)

Detect animals in an image using the Ultralytics YOLOv8 model. The script loads a pre-trained COCO model, filters detections to animal classes only, draws bounding boxes and labels, and saves the annotated image.

## Features

- Uses YOLOv8 (Ultralytics) with pre-trained COCO weights.
- Filters to animals only: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe.
- Saves an annotated image with bounding boxes and labels.
- Simple CLI with adjustable confidence threshold, output path, and device.

## Requirements

- Python 3.8+
- Linux, macOS, or Windows
- Optional: CUDA-enabled GPU for acceleration

## Installation

1. (Recommended) Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

The first run will download YOLOv8 model weights automatically.

## Usage

Basic run (specify an input image):

```bash
python src/detect_animals.py --image path/to/your_image.jpg
```

Choose a different output path:

```bash
python src/detect_animals.py --image path/to/your_image.jpg --out outputs/annotated.jpg
```

Adjust confidence threshold (default 0.25):

```bash
python src/detect_animals.py --image path/to/your_image.jpg --conf 0.4
```

Select a different YOLOv8 model (e.g., larger, more accurate):

```bash
python src/detect_animals.py --image path/to/your_image.jpg --model yolov8s.pt
```

Force CPU or select GPU device:

```bash
python src/detect_animals.py --image path/to/your_image.jpg --device cpu
# or, if you have CUDA:
python src/detect_animals.py --image path/to/your_image.jpg --device cuda:0
```

List the animal classes filtered by this script:

```bash
python src/detect_animals.py --list-classes
```

Outputs:

- If `--out` is not provided, the script saves next to the input as `<stem>_animals<ext>`.
- The saved image contains only animal detections above the confidence threshold.

## Notes

- Default model is `yolov8n.pt` for speed; you can switch to `yolov8s.pt`/`yolov8m.pt` for higher accuracy.
- Supported animal classes are limited to those in the COCO dataset. For custom animals, fine-tune a model and pass the `.pt` file via `--model`.
- If no animals are detected above the threshold, the output is the original image (no boxes).

## Troubleshooting

- OpenCV save error: Ensure the output directory exists or pass a writeable path via `--out`.
- CUDA not used: Install a CUDA-enabled PyTorch build and use `--device cuda`. Ultralytics will fall back to CPU if CUDA isn't available.

## License

This project is provided as-is for demonstration purposes. YOLOv8 is by Ultralytics; please see their license for model terms.
