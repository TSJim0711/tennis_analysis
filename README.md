A project tracks tennis balls, detects bounces, and finds court lines on edge devices (NVIDIA Jetson Nano). It pairs a fast small-object detector with a two-step tracking pipeline to fix lost frames.

```text
Video Frame -> YOLO11n-P2 (TensorRT FP16, 640×640)
                     |
                     v
Heatmap Filter (10-frame buffer)
                     │
                     v
Kalman Filter (Online tracking & gating)
                     │
                     v
Cubic Hermite Interpolation (Offline gap repair)
                     │
                     v
Rolling Mean Smoothing & Court Overlay

````

### 1. YOLO11n-P2 + TensorRT FP16

- Adds an extra **P2 head** to `YOLO11-Nano` to find tiny, fast-moving tennis balls.
- Trains at 1280*1280 (400 epochs) and runs at 640*640 with TensorRT FP16 quantization for higher FPS and lower VRAM use.
- Checks the local `.engine` file on startup; if missing or not valid(compile in other machine), it converts `.pt` to `.engine` automatically.

### 2. Heatmap Filter

- YOLO runs at low confidence >=P(0.15) to catch blurred balls, which also brings false boxes (logos, court signs).
- A **10-frame heatmap** adds heat to every box and cools down each frame. It can drop satic elements box in hot areas, the moving ball in cool areas gets picked.

### 3. Kalman Filter (Online predict)

- A 5-state Kalman Filter ($x, y, dx, dy, ddy) predict lost track gap with gravity(ddy).
- Boxes outside a trust radius (`80 px`, grows `+30 px` per lost frame) are dropped. When the ball is lost, the filter predicts its path and logs a gap ticket.

### 4. Cubic Hermite Interpolation (Offline gap repair)

- Kalman Filter only looks backward, so it drifts a lot in long gaps and misses mid-gap hits or bounces.
- After detection, `fine_fill_gap` merges close gaps (<=2 frames apart), gets ball speed from up to 5 frames before and after each gap, and apply **Cubic Hermite polynomial** to rebuild the curved path.

### 5. Court Keypoints
This function provided by origin author and I did not alter it, learn this part from [abdullahtarek/tennis_analysis](https://github.com/abdullahtarek/tennis_analysis)

## Rusult

### 1. Detection in diff progress
Raw `YOLO11n` often outputs extra false boxes and loses the ball near players or the net. Lower resolution (`568p`) adds box jitter, making false boxes harder to filter.

|Progress                     | Sample1 (720p)                 | Sample2 (568p)               | It shows |
| ---                         | ---                            | ---                          |---|
|Native                       |![native720](./doc/native720.png)|![native568](./doc/native568.png)|Yolo locks on multi static target.|
|Heatmap filter (single frame)|![hm720](./doc/hm720.png)|![hm568](./doc/hm568.png)|It filters static target, but not acc.<br>720p output fallback to static court sign because it couldn't track the ball.|
|Heatmap filter (trajectory)  |![hm720-traj](./doc/hm720-traj.png)|![hm568-traj](./doc/hm568-traj.png)|Some frame lost track the ball.|
|Kalman Filter (single frame) |![kf720](./doc/kf720.png)|![kf568](./doc/kf568.png)|closer to tennis ball|
|Kalman Filter (trajectory)   |![kf720](./doc/kf720-traj.png)|![kf568](./doc/kf568-traj.png)|White ? sign is frame predict by Kalman Filter|
|Hermite Interpolation (single frame) |![herm720](./doc/herm720.png)|![herm568](./doc/herm568.png)||
|Hermite Interpolation (trajectory)   |![herm720-traj](./doc/herm720-traj.png)|![herm568-traj](./doc/herm568-traj.png)|Black ! sign is frame handled by Cubic Hermite Interpolation. Clean and accurate.|

In above 720p trajectory:
- **Kalman Filter Only:** Filled **12 gaps**, covering **15% (31 frames)** of the clip.
- **Kalman Filter + Cubic Hermite:** Merged the 12 gaps into 4 tickets big gap, rebuilding **16% (40 frames)** with Hermite curves and keeping **0.5%** from the Kalman Filter for short gaps ($\le 2$ frames).

### 3. Speed Benchmark (On Nvidia Jetson Nano)
1280*720 213-frame video input:

| Step | Time (s) | Total (s) | Notes |
| --- | --- | --- | --- |
| Check `.engine` file | 68 | 68 | Verify current .engine model file. |
| Heatmap + Kalman Filter | 100 | 168 | `~0.3 s/frame` online tracking |
| Offline Gap Repair | 125 | 293 | Cubic Hermite + smoothing |

> Build Note: First-time compile from `.pt` to `.engine` on Jetson Nano takes **9 min 40 sec** and needs 2 GB of extra swap space. Each device must build its own `.engine` file once.

