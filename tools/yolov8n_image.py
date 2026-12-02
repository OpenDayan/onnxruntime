#!/usr/bin/env python3
#***************************************************************************************
# Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
#
# onnxruntime is licensed under the Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#     http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
#
# See the Mulan PSL v2 for more details.
#***************************************************************************************

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import onnx
from PIL import Image, ImageDraw, ImageOps


def class_names(model: onnx.ModelProto) -> dict[str, str]:
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    value = metadata.get("names", "")
    if not value:
        return {}
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise ValueError("ONNX metadata 'names' must be a dictionary")
    return {str(key): str(name) for key, name in parsed.items()}


def xyxy_detection(detection: dict, metadata: dict, box_format: str) -> dict:
    first, second, third, fourth = detection["box"]
    if box_format == "xyxy":
        input_x1, input_y1, input_x2, input_y2 = first, second, third, fourth
    elif box_format == "cxcywh":
        input_x1 = first - third / 2
        input_y1 = second - fourth / 2
        input_x2 = first + third / 2
        input_y2 = second + fourth / 2
    else:
        raise ValueError(f"unsupported box format: {box_format}")
    scale_x = float(metadata["scale_x"])
    scale_y = float(metadata["scale_y"])
    pad_x = float(metadata["pad_x"])
    pad_y = float(metadata["pad_y"])
    image_width = float(metadata["original_width"])
    image_height = float(metadata["original_height"])
    x1 = np.clip((input_x1 - pad_x) / scale_x, 0, image_width)
    y1 = np.clip((input_y1 - pad_y) / scale_y, 0, image_height)
    x2 = np.clip((input_x2 - pad_x) / scale_x, 0, image_width)
    y2 = np.clip((input_y2 - pad_y) / scale_y, 0, image_height)
    return {
        "class_id": int(detection["class_id"]),
        "score": float(detection["score"]),
        "box": [float(x1), float(y1), float(x2), float(y2)],
    }


def draw_detections(image: Image.Image, detections: list[dict], names: dict, color) -> None:
    drawer = ImageDraw.Draw(image)
    for detection in detections:
        x1, y1, x2, y2 = [round(value) for value in detection["box"]]
        class_id = detection["class_id"]
        label = f"{names.get(str(class_id), str(class_id))} {detection['score']:.2f}"
        drawer.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text_y = max(0, y1 - 14)
        text_box = drawer.textbbox((x1, text_y), label)
        drawer.rectangle(text_box, fill=color)
        drawer.text((x1, text_y), label, fill=(255, 255, 255))


def draw(args: argparse.Namespace) -> None:
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    image = ImageOps.exif_transpose(Image.open(metadata["image_path"])).convert("RGB")

    box_format = results.get("box_format", "cxcywh")
    detections = {name: [xyxy_detection(item, metadata, box_format) for item in results[name]]
                  for name in ("cpu", "dayan") if name in results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(metadata["image_path"]).stem
    names = class_names(onnx.load(args.model)) if args.model else metadata.get("class_names", {})
    colors = {"cpu": (0, 180, 0), "dayan": (255, 0, 0)}
    for name, boxes in detections.items():
        rendered = image.copy()
        draw_detections(rendered, boxes, names, colors[name])
        rendered.save(args.output_dir / f"{stem}_{name}.jpg", quality=95)
    if len(detections) == 2:
        overlay = image.copy()
        for name, boxes in detections.items():
            draw_detections(overlay, boxes, names, colors[name])
        overlay.save(args.output_dir / f"{stem}_overlay.jpg", quality=95)
    payload = {**detections, **{f"{name}_count": len(boxes) for name, boxes in detections.items()}}
    (args.output_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"images={args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    draw_parser = subparsers.add_parser("draw")
    draw_parser.add_argument("--model", type=Path)
    draw_parser.add_argument("--metadata", type=Path, required=True)
    draw_parser.add_argument("--results", type=Path, required=True)
    draw_parser.add_argument("--output-dir", type=Path, required=True)
    draw_parser.set_defaults(function=draw)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
