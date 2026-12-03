#!/usr/bin/env python3
"""Desk demonstration: live camera view with the MESA decision logic drawn on top.

Shows, for every detection, the label, 3-D distance, whether it is confirmed, the action chosen by
mesa_vision.core.decide() and the sentence MESA would speak. Press  s  to save a numbered snapshot to
evidence/photos/, q to quit. Every detection is also logged to evidence/desk_log_<time>.csv.

  python3 scripts/desk_demo.py --blob models/mobilenet-ssd_openvino_2021.4_6shave.blob          (real camera)
  python3 scripts/desk_demo.py --synthetic                                                     (no camera: code-path check)

Confirmation on a desk: with no LiDAR, --pseudo-scan builds a scan from the camera's own depth image. That
is only a stand-in and is printed on screen as such; use a real /scan (obstacle_confirm_node) for the test T5.
Needs: pip install "depthai>=2.24,<3" numpy opencv-python
"""
import argparse, csv, math, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "mesa_vision"))
from mesa_vision.core import AskManager, bearing_from_xz, decide, distance_from_xyz, lidar_range_at
from mesa_vision.desk_tools import overlay_text, pseudo_scan_from_depth, spoken_line

VOC = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
       "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
HFOV = math.radians(73.0)          # OAK-D Lite stereo horizontal field of view (datasheet value, rounded)
COLOURS = {"yield": (0, 200, 255), "ask_to_move": (0, 128, 255), "replan": (0, 0, 255), "monitor": (160, 160, 160)}


def draw(frame, items, spoken, mode_note):
    for (x0, y0, x1, y1, text, action) in items:
        c = COLOURS[action]
        cv2.rectangle(frame, (x0, y0), (x1, y1), c, 2)
        cv2.putText(frame, text, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    if spoken:
        cv2.rectangle(frame, (0, frame.shape[0] - 30), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame, 'MESA: "' + spoken + '"', (6, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, mode_note, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return frame


def evaluate(dets, scan, ask, now, allow_depth_only=False):
    """dets: [(label, x_m, y_m, z_m, bbox)] -> (items to draw, sentence or None, log rows)."""
    items, spoken, rows = [], None, []
    for label, x, y, z, bbox in dets:
        dist, brg = distance_from_xyz(x, y, z), bearing_from_xz(x, z)
        lid = lidar_range_at(*scan, brg) if scan else None
        d = decide(label, dist, brg, lid, allow_depth_only=allow_depth_only)
        line = spoken_line(label, d, d.action == "ask_to_move" and ask.should_ask(label, now))
        spoken = spoken or line
        items.append((*bbox, overlay_text(label, dist, d), d.action))
        rows.append([round(now, 2), label, round(dist, 3), round(math.degrees(brg), 1),
                     None if lid is None else round(lid, 3), d.source, d.action, line or ""])
    return items, spoken, rows


def run_synthetic(out):
    """Renders one synthetic frame through the same code path (labelled SIMULATED, never a camera photo)."""
    frame = np.full((400, 640, 3), 40, np.uint8)
    dets = [("chair", 0.1, 0.2, 1.0, (250, 150, 400, 330)), ("person", -1.2, 0.0, 2.5, (40, 60, 160, 380))]
    scan = ([1.05] * 91, -HFOV / 2, HFOV / 90)
    items, spoken, _ = evaluate(dets, scan, AskManager(), 0.0)
    cv2.imwrite(out, draw(frame, items, spoken, "SIMULATED FRAME (no camera): code-path check"))
    print("wrote", out, "| spoken:", spoken)


def run_camera(a):
    import depthai as dai
    p = dai.Pipeline()
    cam, l, r = p.create(dai.node.ColorCamera), p.create(dai.node.MonoCamera), p.create(dai.node.MonoCamera)
    st, nn = p.create(dai.node.StereoDepth), p.create(dai.node.MobileNetSpatialDetectionNetwork)
    cam.setPreviewSize(300, 300); cam.setInterleaved(False); cam.setFps(a.fps)
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setVideoSize(640, 400) if hasattr(cam, "setVideoSize") else None
    for m, s in ((l, dai.CameraBoardSocket.CAM_B), (r, dai.CameraBoardSocket.CAM_C)):
        m.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P); m.setBoardSocket(s); m.setFps(a.fps)
    st.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    st.setDepthAlign(dai.CameraBoardSocket.CAM_A); st.setOutputSize(640, 400)
    l.out.link(st.left); r.out.link(st.right)
    nn.setBlobPath(a.blob); nn.setConfidenceThreshold(a.confidence); nn.input.setBlocking(False)
    nn.setBoundingBoxScaleFactor(0.5); nn.setDepthLowerThreshold(200); nn.setDepthUpperThreshold(6000)
    cam.preview.link(nn.input); st.depth.link(nn.inputDepth)
    for name, src in (("det", nn.out), ("depth", st.depth), ("rgb", cam.video)):
        x = p.create(dai.node.XLinkOut); x.setStreamName(name); src.link(x.input)
    os.makedirs("evidence/photos", exist_ok=True)
    log = open(time.strftime("evidence/desk_log_%Y%m%d_%H%M%S.csv"), "w", newline="")
    w = csv.writer(log); w.writerow(["t_s", "label", "dist_m", "bearing_deg", "scan_m", "source", "action", "spoken"])
    ask, shot, t0 = AskManager(), 0, time.time()
    note = "DESK DEMO | pseudo-scan from depth (stand-in, not independent)" if a.pseudo_scan else "DESK DEMO | no LiDAR: unconfirmed"
    with dai.Device(p) as dev:
        q = {k: dev.getOutputQueue(k, 4, False) for k in ("det", "depth", "rgb")}
        depth, frame, last = None, None, ([], None, "")
        while True:
            m = q["depth"].tryGet()
            if m is not None:
                depth = m.getFrame()
            m = q["rgb"].tryGet()
            if m is not None:
                frame = m.getCvFrame()
            d = q["det"].tryGet()
            if d is not None and frame is not None:
                h, wid = frame.shape[:2]
                dets = []
                for x in d.detections:
                    s = x.spatialCoordinates
                    if s.z <= 0 or x.label >= len(VOC):
                        continue
                    bb = (int(x.xmin * wid), int(x.ymin * h), int(x.xmax * wid), int(x.ymax * h))
                    dets.append((VOC[x.label], s.x / 1000.0, s.y / 1000.0, s.z / 1000.0, bb))
                scan = None
                if a.pseudo_scan and depth is not None:
                    band = depth[depth.shape[0] // 3: 2 * depth.shape[0] // 3].tolist()
                    scan = pseudo_scan_from_depth(band, HFOV)
                items, spoken, rows = evaluate(dets, scan, ask, time.time() - t0, a.pseudo_scan)
                for r_ in rows:
                    w.writerow(r_)
                last = (items, spoken, note)
            if frame is not None:
                view = draw(frame.copy(), last[0], last[1] if len(last) > 1 else None, note)
                cv2.imshow("MESA vision desk demo", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    shot += 1
                    fn = f"evidence/photos/desk_{time.strftime('%Y%m%d_%H%M%S')}_{shot:02d}.png"
                    cv2.imwrite(fn, view); print("saved", fn)
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blob"); ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--confidence", type=float, default=0.5)
    ap.add_argument("--pseudo-scan", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="evidence/synthetic_overlay.png")
    a = ap.parse_args()
    if a.synthetic:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); run_synthetic(a.out)
    elif a.blob:
        run_camera(a)
    else:
        ap.error("give --blob for the camera or --synthetic")
