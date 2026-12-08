
"""Part A: Detect products and empty gaps using an exported YOLO ONNX model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

_model = None
_input_name = None
_INPUT_SIZE = 640
_CONF_THRESHOLD = 0.001
_IOU_THRESHOLD = 0.45


def _get_model():
    global _model, _input_name

    if _model is None:
        model_path = Path(__file__).resolve().parent / "weights" / "best.onnx"

        if not model_path.exists():
            raise FileNotFoundError(f"ONNX weights not found: {model_path}")

        _model = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )
        _input_name = _model.get_inputs()[0].name

    return _model


def _prepare_image(image: Image.Image):
    """Resize image with letterboxing and convert it to model input."""
    original_width, original_height = image.size

    scale = min(
        _INPUT_SIZE / original_width,
        _INPUT_SIZE / original_height
    )

    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

    pad_x = (_INPUT_SIZE - new_width) / 2
    pad_y = (_INPUT_SIZE - new_height) / 2

    left = round(pad_x - 0.1)
    top = round(pad_y - 0.1)

    canvas = Image.new("RGB", (_INPUT_SIZE, _INPUT_SIZE), (114, 114, 114))
    canvas.paste(resized, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)

    return array, scale, left, top, original_width, original_height


def _iou(box, boxes):
    """Calculate IoU between one box and multiple boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (
        boxes[:, 3] - boxes[:, 1]
    )

    union = area1 + area2 - intersection
    return intersection / np.maximum(union, 1e-7)


def _nms(boxes, scores):
    """Non-maximum suppression for one class."""
    if len(boxes) == 0:
        return []

    order = np.argsort(scores)[::-1]
    kept = []

    while len(order) > 0:
        current = order[0]
        kept.append(current)

        if len(order) == 1:
            break

        remaining = order[1:]
        overlaps = _iou(boxes[current], boxes[remaining])
        order = remaining[overlaps <= _IOU_THRESHOLD]

    return kept


def detect(image_path: str | Path) -> list[dict]:
    """Return detected products and gaps with pixel-coordinate boxes."""
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    input_tensor, scale, pad_x, pad_y, width, height = _prepare_image(image)

    session = _get_model()
    output = session.run(None, {_input_name: input_tensor})[0]

    predictions = np.asarray(output)

    # YOLOv8 output is normally [1, 4 + number_of_classes, candidates].
    if predictions.ndim == 3:
        predictions = predictions[0]

    if predictions.shape[0] == 4 + len(CLASSES):
        predictions = predictions.T
    elif predictions.shape[1] != 4 + len(CLASSES):
        raise ValueError(
            f"Unexpected ONNX output shape: {predictions.shape}"
        )

    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    scores = np.max(class_scores, axis=1)

    valid = scores >= _CONF_THRESHOLD
    boxes_xywh = boxes_xywh[valid]
    class_ids = class_ids[valid]
    scores = scores[valid]

    # Convert centre x/y, width/height into x1/y1/x2/y2.
    boxes = np.zeros_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    detections = []

    for class_id in range(len(CLASSES)):
        class_indices = np.where(class_ids == class_id)[0]
        if len(class_indices) == 0:
            continue

        selected_boxes = boxes[class_indices]
        selected_scores = scores[class_indices]

        for selected_index in _nms(selected_boxes, selected_scores):
            box = selected_boxes[selected_index].copy()
            score = float(selected_scores[selected_index])

            # Undo letterboxing and map to original image pixels.
            box[[0, 2]] = (box[[0, 2]] - pad_x) / scale
            box[[1, 3]] = (box[[1, 3]] - pad_y) / scale

            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)

            x1, y1, x2, y2 = map(float, box)

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "label": CLASSES[class_id],
                "box": [x1, y1, x2, y2],
                "score": score
            })

    return detections
