"""
Step 1: Detection & Tracking.

Reads a traffic video, detects vehicles frame-by-frame with a pretrained
YOLOv8 model, and tracks each vehicle across frames (stable track_id) using
the built-in ByteTrack tracker. See the README for why this is a separate
stage from the analysis.

Output: output/tracking_raw.csv, one row per vehicle per frame it appears in.

Usage:
    python src/track_vehicles.py
    python src/track_vehicles.py --video input/other.mp4 --device cuda
"""

import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---- Config -----------------------------------------------------------
DEFAULT_INPUT_VIDEO = Path("input/traffic.mp4")
DEFAULT_OUTPUT_CSV = Path("output/tracking_raw.csv")
MODEL_NAME = "yolov8n.pt"  # smallest/fastest YOLOv8 model - good for CPU

# Inference resolution (long side). Output stays full-res regardless -
# ultralytics rescales boxes back. Raising it finds smaller, more distant
# vehicles at proportionally more compute.
DEFAULT_IMGSZ = 640

# COCO class ids for vehicle types. YOLOv8 is pretrained on the 80-class
# COCO dataset; passing `classes=` filters detections to just these ids.
#   2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Pass --device cuda on a GPU box.
DEFAULT_DEVICE = "cpu"
# -------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--video", type=Path, default=DEFAULT_INPUT_VIDEO)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_CSV)
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ,
                   help=f"inference resolution (default {DEFAULT_IMGSZ}; see module docstring)")
    p.add_argument("--device", default=DEFAULT_DEVICE)
    return p.parse_args()


def main():
    args = parse_args()

    if not args.video.exists():
        raise FileNotFoundError(
            f"No video found at {args.video}. Place your traffic clip there first."
        )

    # Read basic video info (fps, frame count) so we can compute real
    # timestamps later (timestamp = frame_idx / fps).
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0:
        raise RuntimeError("Could not read FPS from video - is the file valid?")

    print(f"Video: {args.video}")
    print(f"  {width}x{height}, {fps:.2f} fps, {frame_count} frames "
          f"(~{frame_count / fps:.1f}s)")
    print(f"  model={MODEL_NAME} imgsz={args.imgsz} device={args.device}")

    model = YOLO(MODEL_NAME)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "track_id", "frame_idx", "timestamp", "x1", "y1", "x2", "y2",
            "area", "class_name", "confidence",
        ])

        # model.track() runs detection + ByteTrack tracking together.
        # persist=True keeps track IDs consistent across the `stream` of
        # frames. ByteTrack uses low-confidence detections to extend existing
        # tracks, which holds an ID through brief occlusion.
        results_stream = model.track(
            source=str(args.video),
            classes=VEHICLE_CLASSES,
            device=args.device,
            imgsz=args.imgsz,
            persist=True,
            stream=True,   # yields one result per frame (memory-friendly)
            verbose=False,
        )

        for frame_idx, result in enumerate(results_stream):
            timestamp = frame_idx / fps
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                # No tracked detections in this frame.
                continue

            for box, track_id, cls, conf in zip(
                boxes.xyxy, boxes.id, boxes.cls, boxes.conf
            ):
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                area = (x2 - x1) * (y2 - y1)
                class_name = model.names[int(cls)]

                writer.writerow([
                    int(track_id), frame_idx, round(timestamp, 4),
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    round(area, 1), class_name, round(float(conf), 3),
                ])
                rows_written += 1

    print(f"Done. Wrote {rows_written} detection rows to {args.out}")


if __name__ == "__main__":
    main()
