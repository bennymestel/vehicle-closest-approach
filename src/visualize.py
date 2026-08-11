"""
Step 3: Prove it - visual evidence a reviewer can check without reading code.

Outputs:

1. output/contact_sheet.png (default)
   One cell per vehicle at its chosen frame. The fastest way to audit every
   answer at once.

2. output/annotated_video.mp4 (default)
   The clip re-rendered with each tracked box, its bottom edge drawn thick
   (that edge is the signal), turning orange at the vehicle's closest frame.

3. output/plots/vehicle_<id>.png (--plots)
   Bottom edge over time with the chosen frame marked. Off by default - 26
   near-identical PNGs is noise in a repo.

Usage:
    python src/visualize.py
    python src/visualize.py --plots            # all vehicles
    python src/visualize.py --plots 5 20 7     # just these
    python src/visualize.py --no-video
"""

import argparse
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

# ---- Config -------------------------------------------------------------
DEFAULT_VIDEO = Path("input/traffic.mp4")
DEFAULT_TRACKING_CSV = Path("output/tracking_raw.csv")
DEFAULT_CLOSEST_CSV = Path("output/closest_points.csv")

ANNOTATED_VIDEO_OUT = Path("output/annotated_video.mp4")
PLOTS_DIR = Path("output/plots")
CONTACT_SHEET_OUT = Path("output/contact_sheet.png")

# A single frame at 30fps is 33ms - invisible on playback. Hold the
# highlight either side of it so the moment is actually watchable.
HIGHLIGHT_HALF_WINDOW = 10

# Annotated video only; box coordinates and crops elsewhere come from the
# original full-resolution frames.
OUTPUT_VIDEO_MAX_DIM = 1080

COLOR_NORMAL = (0, 200, 0)     # BGR green
COLOR_CLOSEST = (0, 140, 255)  # BGR orange
# -------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Render visual evidence for the closest-frame results.")
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--tracking", type=Path, default=DEFAULT_TRACKING_CSV)
    p.add_argument("--closest", type=Path, default=DEFAULT_CLOSEST_CSV)
    p.add_argument("--plots", nargs="*", type=int, default=None, metavar="ID",
                   help="render per-vehicle charts; no ids means all")
    p.add_argument("--no-video", action="store_true", help="skip the annotated video")
    p.add_argument("--no-contact-sheet", action="store_true")
    return p.parse_args()


def load_video_meta(path):
    cap = cv2.VideoCapture(str(path))
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return meta


def render_annotated_video(video, df_tracking, df_closest, meta):
    frame_lookup = {fi: list(g.itertuples()) for fi, g in df_tracking.groupby("frame_idx")}
    chosen = {r.vehicle_id: r for r in df_closest.itertuples(index=False)}

    width, height, fps = meta["width"], meta["height"], meta["fps"]
    scale = min(1.0, OUTPUT_VIDEO_MAX_DIM / max(width, height))
    out_w, out_h = int(width * scale), int(height * scale)

    thickness = max(2, width // 400)
    font_scale = width / 2500

    ANNOTATED_VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(ANNOTATED_VIDEO_OUT),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for det in frame_lookup.get(frame_idx, []):
            peak = chosen.get(det.track_id)
            highlighted = peak is not None and abs(frame_idx - peak.closest_frame) <= HIGHLIGHT_HALF_WINDOW

            if highlighted:
                color = COLOR_CLOSEST
                label = f"#{det.track_id} CLOSEST t={peak.timestamp_s:.2f}s"
            else:
                color = COLOR_NORMAL
                label = f"#{det.track_id} {det.class_name}"

            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            # The bottom edge is the signal - draw it thick enough to see.
            cv2.line(frame, (x1, y2), (x2, y2), color, thickness * 3)
            cv2.putText(frame, label, (x1, max(0, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

        cv2.putText(frame, f"frame {frame_idx}  t={frame_idx / fps:.2f}s",
                    (20, int(70 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness)

        writer.write(cv2.resize(frame, (out_w, out_h)))
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Wrote {ANNOTATED_VIDEO_OUT} ({out_w}x{out_h}, {frame_idx} frames)")


def render_plots(df_tracking, df_closest, only_ids):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = {r.vehicle_id: r for r in df_closest.itertuples(index=False)}
    ids = only_ids if only_ids else sorted(rows)

    for track_id in ids:
        peak = rows.get(track_id)
        if peak is None:
            print(f"  (no vehicle #{track_id} in results, skipping)")
            continue
        group = df_tracking[df_tracking.track_id == track_id].sort_values("timestamp")

        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(group.timestamp, group.y2, "-o", markersize=3,
                color="#2CA02C", label="bottom edge (y2)")
        ax.scatter([peak.timestamp_s], [peak.y2], color="#FF8C00", s=120,
                   zorder=5, label=f"closest (frame {peak.closest_frame})")
        ax.axvline(peak.timestamp_s, color="#FF8C00", linestyle="--", alpha=0.5)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("bottom edge y2 (px, higher = closer)")
        ax.set_title(f"Vehicle #{track_id} ({peak.class_name}) - "
                     f"bottom edge over time", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"vehicle_{track_id}.png", dpi=110)
        plt.close(fig)

    print(f"Wrote {len(ids)} plot(s) to {PLOTS_DIR}")


def render_contact_sheet(video, df_closest):
    cap = cv2.VideoCapture(str(video))
    rows = list(df_closest.sort_values("vehicle_id").itertuples(index=False))
    n = len(rows)
    cols = 5
    fig, axes = plt.subplots(math.ceil(n / cols), cols,
                             figsize=(cols * 3, math.ceil(n / cols) * 3.4))
    axes_flat = axes.flatten()

    for ax, row in zip(axes_flat, rows):
        cap.set(cv2.CAP_PROP_POS_FRAMES, row.closest_frame)
        ok, frame = cap.read()
        if not ok:
            ax.axis("off")
            continue

        x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
        pad = int(0.25 * max(x2 - x1, y2 - y1))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2].copy()

        bt = max(2, crop.shape[1] // 80)
        cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), COLOR_CLOSEST, bt)
        cv2.line(crop, (x1 - cx1, y2 - cy1), (x2 - cx1, y2 - cy1), COLOR_CLOSEST, bt * 3)

        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"#{row.vehicle_id} {row.class_name}\n"
                     f"frame {row.closest_frame}  t={row.timestamp_s:.2f}s",
                     fontsize=9)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Closest-to-camera frame per vehicle", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(CONTACT_SHEET_OUT, dpi=130)
    plt.close(fig)
    cap.release()
    print(f"Wrote {CONTACT_SHEET_OUT} ({n} vehicles)")


def main():
    args = parse_args()
    df_tracking = pd.read_csv(args.tracking)
    df_closest = pd.read_csv(args.closest)
    meta = load_video_meta(args.video)

    if not args.no_contact_sheet:
        render_contact_sheet(args.video, df_closest)
    if not args.no_video:
        render_annotated_video(args.video, df_tracking, df_closest, meta)
    if args.plots is not None:
        render_plots(df_tracking, df_closest, args.plots)


if __name__ == "__main__":
    main()
