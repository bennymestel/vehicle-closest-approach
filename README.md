# Vehicle Closest Approach

`YOLOv8` · `ByteTrack` · `OpenCV` · `pandas`

A computer vision pipeline that finds, for every vehicle passing through a
traffic video, the exact moment it is closest to the camera.

Given a clip from a fixed camera, it detects and tracks each vehicle across
frames, then reports a single frame and timestamp per vehicle: the instant of
closest approach. The output is a CSV plus visual evidence you can check by eye.

![contact sheet](output/contact_sheet.png)

---

## How it works

Three stages, each a standalone script that reads the previous stage's file.

**1. Detect and track** — `src/track_vehicles.py`

A pretrained YOLOv8 model finds vehicles in every frame, filtered to the COCO
classes that matter (car, motorcycle, bus, truck). ByteTrack links those
detections into tracks, so the same vehicle keeps one ID as it crosses the
scene. Every (vehicle, frame) pair is written to `output/tracking_raw.csv` with
its bounding box.

**2. Find the closest moment** — `src/analyze_closest.py`

For each track, pick the frame where the vehicle is nearest the camera, and
write `output/closest_points.csv`.

**3. Show the result** — `src/visualize.py`

Renders a contact sheet, an annotated video, and optional per-vehicle charts so
the answers can be audited without reading any code.

Splitting the stages is deliberate: detection takes ~40 seconds, analysis takes
milliseconds. Once the tracking CSV exists, you can re-run the analysis or
change how "closest" is measured for free.

---

## Measuring "closest" from a single camera

One camera gives no depth. So proximity has to be inferred from the geometry of
the image, and the signal this project uses is **the bottom edge of the bounding
box** — roughly where the vehicle's tyres meet the road.

On a camera looking down at a road, everything on the road surface moves *down*
the image as it gets closer. So the frame where a vehicle's box bottom sits
lowest is the frame where it is closest. Peak `y2` is the answer.

The obvious alternative is bounding-box **area** — bigger box, closer vehicle.
It works, but it breaks exactly when the vehicle gets close: as soon as the
vehicle starts leaving the frame, the visible box shrinks while the vehicle is
still approaching, and the peak lands early. Patching that means excluding
frames where the box touches an edge, which needs a margin threshold — and the
answer then depends on where you set it.

The bottom edge sidesteps this. Left, right and top clipping don't move `y2` at
all, so a vehicle half out of frame is still measured correctly rather than
discarded. The only clipping that touches the bottom edge is the vehicle leaving
the bottom of the frame, where `y2` saturates at the frame height — a single
well-defined boundary condition, not a knob to tune.

---

## Setup

```bash
pip install -r requirements.txt
```

Put your clip at `input/traffic.mp4` — any fixed-camera traffic video works. The
sample clip used for the output in this repo is attached to the
[latest release](../../releases/latest) rather than committed, since it's too large
for git. The YOLOv8 weights (`yolov8n.pt`) download automatically on first run.

## Usage

Run the three stages in order:

```bash
python src/track_vehicles.py
```

```bash
python src/analyze_closest.py
```

```bash
python src/visualize.py
```

Useful flags:

```bash
python src/track_vehicles.py --video input/other.mp4 --device cuda
```

```bash
python src/visualize.py --plots 5 20 7 --no-video
```

`--plots` takes vehicle IDs, or no arguments for all of them. It's off by
default because 26 near-identical charts is noise in a repo.

Detection runs at 640px. `--imgsz` raises it, which finds smaller and more
distant vehicles at proportionally more compute.

---

## Output

| File | What it is |
|---|---|
| `output/tracking_raw.csv` | Every detection: one row per vehicle per frame |
| `output/closest_points.csv` | **The answer** — one row per vehicle |
| `output/closest_points_manifest.txt` | Run summary and the assumptions in force |
| `output/contact_sheet.png` | Every vehicle at its chosen frame, in one grid |
| `output/annotated_video.mp4` | The clip with boxes drawn, turning orange at each vehicle's closest moment |
| `output/plots/vehicle_<id>.png` | Bottom edge over time, chosen frame marked |

### `closest_points.csv`

One row per vehicle. The columns that matter:

| Column | Meaning |
|---|---|
| `closest_frame`, `timestamp_s` | **The result** |
| `still_approaching` | The clip ended before this vehicle arrived — see below |
| `vertical_travel_px` | How far the bottom edge descended over the whole track |

Plus `vehicle_id`, `class_name`, the bounding box (`x1, y1, x2, y2` and derived
centre/area columns), and `frames_tracked` — self-explanatory from their names.

`class_name` is a majority vote across the track, not the label from the chosen
frame. YOLO classifies each frame independently, so a vehicle can read "car" in
most frames and "bus" in a few — usually when it fills the frame and there's no
visible wheel to judge scale against. Voting over the track uses information no
single frame has. The class never enters the proximity calculation; this is only
so the label isn't misleading.

`vertical_travel_px` is the honest self-check on the method. A vehicle whose
bottom edge barely moved over its lifetime — background traffic, or a vehicle in
frame for only a moment — isn't really being measured, and this column says so
rather than the result quietly pretending otherwise.

---

## Assumptions and limits

Printed on every run and saved to the manifest:

1. The camera is stationary for the duration of the clip.
2. Vehicles travel on a road plane the camera looks down on.
3. A vehicle partially outside the frame is measured, not excluded.
4. A vehicle still approaching when the clip ends is reported at its last
   observed frame, flagged `still_approaching`.
5. "Closest" resolves to the nearest frame — ~33ms at 30fps. The true instant
   falls somewhere between two frames.

Beyond those:

- **Camera geometry matters.** The method needs a camera high enough, and
  angled down enough, that distance maps to height in the image. A camera at
  road level, or one pointed along the road with almost no downward tilt, gives
  a bottom edge that barely moves — `vertical_travel_px` will be small, and the
  answer should not be trusted.
- **Heavy occlusion.** In dense traffic a vehicle's tyre contact point can be
  hidden behind the vehicle in front, and the detector's box bottom becomes an
  estimate rather than an observation.
- **The result is a proxy, not a distance.** This reports *when* a vehicle was
  closest, which is what's asked for. It does not report *how far away* it was.
  Getting an actual distance needs either camera calibration and a known ground
  plane, or a metric monocular depth model.

---

## Project structure

```
.
├── input/
│   └── traffic.mp4           # not committed - see Setup
├── src/
│   ├── track_vehicles.py     # 1. detect + track
│   ├── analyze_closest.py    # 2. find closest frame
│   └── visualize.py          # 3. render evidence
├── output/
├── requirements.txt
└── README.md
```

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics),
OpenCV, pandas and matplotlib.
