# mesa_vision_ws: MESA vision subsystem (v0.2, Deliverable III)

ROS 2 workspace for the Luxonis OAK-D Lite camera on the MESA social wellness robot (RIT Dubai capstone).
It detects people and obstacles, measures their distance, confirms obstacles against LiDAR, and asks the
speech subsystem to request help (for example, "could you please move the chair?").

**Status (v0.2):** decision logic, person tracker and 39 unit tests pass (17 core tests in `test_core.py`, 17 boundary tests added
after mutation analysis, 5 desk-tool tests); scenario simulation, mutation check and line coverage run in CI. The camera nodes are
written; the desk demo (`scripts/desk_demo.py`) is ready for the first run on hardware. Face recognition is not included (ethics approval pending).

## Layout
- `src/mesa_vision_msgs`: DetectedObject(Array), ObstacleAlert, SpeechRequest
- `src/mesa_vision`: `core.py` (pure logic: decision rules, request manager, person tracker), `oak_camera_node`, `person_tracker_node`, `obstacle_confirm_node`, launch (with a static camera transform) and config
- `scripts/benchmark_oak.py`: camera bring-up and FPS/latency/depth-fill benchmark (no ROS needed)
- `scripts/desk_demo.py`: live overlay (label, distance, confirmed or not, action, spoken sentence); `s` saves a photo, `q` quits
- `scripts/simulate_scenarios.py`, `scripts/mutation_check.py`, `scripts/line_coverage.py`: evidence for the tests (outputs in `evidence/`)
- `docs/interfaces.md`, `docs/test_plan.md`

## Quick start
```bash
pip install -r requirements.txt
# 1. unit tests (no ROS, no camera)
cd src/mesa_vision && python -m pytest -q test && cd ../..
# 2. camera bring-up (camera on a USB 3 port; compile a MobileNet-SSD blob with blobconverter first)
python3 scripts/benchmark_oak.py --blob models/mobilenet-ssd.blob --seconds 60 --save-frames
# 3. ROS 2 (Humble or newer)
colcon build --symlink-install && source install/setup.bash
ros2 launch mesa_vision vision.launch.py blob_path:=$PWD/models/mobilenet-ssd.blob
```
Powering: the OAK-D Lite draws up to 1.5 A; use a USB 3 port or the Luxonis Y-adapter.

## Desk demonstration
```bash
pip install "depthai>=2.24,<3" numpy opencv-python pytest
python3 scripts/desk_demo.py --blob models/mobilenet-ssd_openvino_2021.4_6shave.blob --pseudo-scan
python3 scripts/desk_demo.py --synthetic        # no camera: renders a labelled simulated frame
```
Without a LiDAR, `--pseudo-scan` builds a scan from the camera's own depth image. It is a stand-in and is not independent confirmation.

## Evidence scripts
```bash
python3 scripts/simulate_scenarios.py
python3 scripts/mutation_check.py --tests test_core.py test_boundaries.py
python3 scripts/line_coverage.py src/mesa_vision/test
```

## Known limitations
DepthAI v2 API is pinned (v3 is the default in newer ROS 2 drivers; migration is a tracked risk). The "path blocked" test is a
fixed corridor (+/-20 deg, 1.5 m) until integrated with the Nav2 costmap. LiDAR/camera extrinsics are not yet calibrated.
