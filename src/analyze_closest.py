"""
Step 2: Find each vehicle's closest-to-camera moment.

The signal is the bottom edge of the bounding box (y2) - see the README for
why. Reads output/tracking_raw.csv, writes output/closest_points.csv plus a
manifest recording the assumptions in force.
"""

import argparse
from pathlib import Path

import cv2
import pandas as pd

# ---- Config -------------------------------------------------------------
DEFAULT_INPUT_CSV = Path("output/tracking_raw.csv")
DEFAULT_INPUT_VIDEO = Path("input/traffic.mp4")
DEFAULT_OUTPUT_CSV = Path("output/closest_points.csv")

# Tracks shorter than this are tracking noise, not a real vehicle.
MIN_FRAMES_PER_TRACK = 5

# The only clipping that affects the bottom edge: the box reaching the
# bottom of the frame, where y2 saturates at the frame height. A boundary
# condition, not a tuning knob - 0, 2 and 10 give the same answers.
BOTTOM_CLIP_PX = 2

# A chosen frame this close to the vehicle's last sighting means the clip
# probably ended before it arrived. Still reported - the last frame is the
# best available estimate - but said out loud rather than left implicit.
STILL_APPROACHING_SLACK = 2
# -------------------------------------------------------------------------

ASSUMPTIONS = [
    "The camera is stationary for the duration of the clip.",
    "Vehicles travel on a road plane the camera looks down on; "
    "vertical_travel_px shows how far each one actually descended.",
    "A vehicle partially outside the frame is measured, not excluded.",
    "A vehicle still approaching when the clip ends is reported at its last "
    "observed frame, flagged as still_approaching.",
    "'Closest' is resolved to the nearest frame (~33ms at 30fps); the true "
    "instant falls between frames.",
]


def parse_args():
    p = argparse.ArgumentParser(description="Find each vehicle's closest-to-camera frame.")
    p.add_argument("--tracking", type=Path, default=DEFAULT_INPUT_CSV)
    p.add_argument("--video", type=Path, default=DEFAULT_INPUT_VIDEO)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_CSV)
    return p.parse_args()


def pick_closest(group, height):
    """Frame where the box bottom sits lowest, ignoring frames where it is
    clipped by the bottom of the frame (there y2 saturates and isn't a
    measurement). Falls back to the raw maximum if every frame is clipped."""
    usable = group[group.y2 < height - BOTTOM_CLIP_PX]
    pool = usable if len(usable) else group
    return pool.loc[pool.y2.idxmax()]


def main():
    args = parse_args()
    df = pd.read_csv(args.tracking)

    cap = cv2.VideoCapture(str(args.video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    track_lengths = df.groupby("track_id").size()
    valid_ids = track_lengths[track_lengths >= MIN_FRAMES_PER_TRACK].index
    dropped = sorted(set(df["track_id"]) - set(valid_ids))
    df = df[df["track_id"].isin(valid_ids)]

    results = []
    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame_idx")
        chosen = pick_closest(group, height)

        still_approaching = bool(
            chosen.frame_idx >= group.frame_idx.max() - STILL_APPROACHING_SLACK
        )

        # Majority vote over the track. Display only - doesn't affect the
        # result - but the closest frame is exactly where YOLO's per-frame
        # class is most likely to be wrong (vehicle fills the frame, no
        # wheel visible for scale), so voting avoids a mislabeled caption.
        class_name = group.class_name.mode().iat[0]

        center_x = (chosen.x1 + chosen.x2) / 2
        center_y = (chosen.y1 + chosen.y2) / 2

        results.append({
            "vehicle_id": int(track_id),
            "class_name": class_name,
            "closest_frame": int(chosen.frame_idx),
            "timestamp_s": round(float(chosen.timestamp), 3),
            "still_approaching": still_approaching,
            "x1": chosen.x1, "y1": chosen.y1, "x2": chosen.x2, "y2": chosen.y2,
            "center_x": round(center_x, 1),
            "center_y": round(center_y, 1),
            # Normalized to [0,1] so position is independent of resolution.
            "center_x_norm": round(center_x / width, 3),
            "center_y_norm": round(center_y / height, 3),
            "box_area_px": chosen.area,
            "vertical_travel_px": round(float(group.y2.max() - group.y2.min())),
            "frames_tracked": len(group),
        })

    out = pd.DataFrame(results).sort_values("timestamp_s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    lines = [
        f"video             : {width}x{height} @ {fps:.2f}fps",
        f"tracking input    : {args.tracking}",
        f"vehicles reported : {len(out)}"
        + (f"  (dropped {len(dropped)} tracks < {MIN_FRAMES_PER_TRACK} frames: {dropped})"
           if dropped else ""),
        f"still approaching when clip ended : {int(out.still_approaching.sum())} of {len(out)}",
        "",
        "ASSUMPTIONS:",
    ]
    lines.extend(f"  {i}. {a}" for i, a in enumerate(ASSUMPTIONS, 1))

    report = "\n".join(lines)
    print(report)
    manifest = args.out.with_name(args.out.stem + "_manifest.txt")
    manifest.write_text(report + "\n")
    print(f"\nWrote {args.out} and {manifest}")


if __name__ == "__main__":
    main()
