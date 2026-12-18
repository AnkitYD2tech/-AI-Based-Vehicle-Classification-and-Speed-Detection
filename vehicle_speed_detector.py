import cv2
import numpy as np
import argparse
import time
import torch
import openpyxl
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


class Config:
    # Line A
    LINE_A_START = (118, 427)
    LINE_A_END   = (860, 415)
    LINE_A_Y     = 421     # avg of 427 and 415
    LINE_A_X_MIN = 118
    LINE_A_X_MAX = 860

    # Line B
    LINE_B_START = (127, 333)
    LINE_B_END   = (408, 325)
    LINE_B_Y     = 329
    LINE_B_X_MIN = 127
    LINE_B_X_MAX = 408

    REAL_DISTANCE_M  = 40
    CONF_THRESHOLD   = 0.35   # tuned: lowered further (was 0.40) to catch distant motorcycles
    AUTO_CONF_THRESHOLD = 0.45   # tuned: was 0.25 - reduces false-positive "Autorickshaw" on buses/trucks
    IOU_THRESHOLD    = 0.40
    IMG_SIZE         = 960   # tuned: was default 640 - higher res helps detect small/distant bikes
    LARGE_VEHICLE_CLASSES = {"Bus", "Truck"}  # general model wins over Autorickshaw label on overlap
    VEHICLE_CLASSES  = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck", }
    COLOR_LINE_A     = (0, 165, 255)
    COLOR_LINE_B     = (0, 200, 255)
    COLOR_BOX        = (0, 255, 0)
    COLOR_ALERT      = (0, 0, 255)
    SPEED_LIMIT_KPH  = 30

    # ── DeepSORT params ──────────────────────────────────────────────────────
    DS_MAX_AGE       = 15        # tuned: was 30, lost tracks expire faster (fewer ghost duplicates)
    DS_N_INIT        = 3         # tuned: was 2, more frames needed before a track is confirmed
    DS_MAX_IOU_DIST  = 0.7       # gating threshold for IoU association
    DS_MAX_COSINE    = 0.4       # tuned: was 0.3, loosened for noisy small/distant crops
    DS_EMBEDDER      = "mobilenet"   # feature extractor: mobilenet | torchreid | clip_*
    DS_HALF          = False     # FP16 embedder (GPU only)
    DS_BGS_CLASS_ID  = None      # background-subtraction class filter (unused)

cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
class SpeedCalculator:
    def __init__(self):
        self.cross_A    = {}
        self.cross_B    = {}
        self.speeds     = {}
        self.prev_wy    = {}
        self.prev_wx    = {}
        self.prev_time  = {}
        self.labels     = {}   # track_id -> vehicle type label (for Excel report)

    def update(self, track_id, wheel_x, wheel_y, frame_time_ms, label=None):
        prev_wy   = self.prev_wy.get(track_id)
        prev_time = self.prev_time.get(track_id)

        self.prev_wy[track_id]   = wheel_y
        self.prev_wx[track_id]   = wheel_x
        self.prev_time[track_id] = frame_time_ms

        # Remember the most recent vehicle-type label for this track,
        # so it can be written to the Excel report later.
        if label is not None:
            self.labels[track_id] = label

        if prev_wy is None:
            return None

        if self._crossed(prev_wy, wheel_y, cfg.LINE_A_Y):
            if cfg.LINE_A_X_MIN <= wheel_x <= cfg.LINE_A_X_MAX:
                if track_id not in self.cross_A:
                    t = self._interp_time(prev_wy, wheel_y, prev_time, frame_time_ms, cfg.LINE_A_Y)
                    self.cross_A[track_id] = t
                    print(f"  [Line A] ID:{track_id} crossed at {t:.0f}ms")

        if self._crossed(prev_wy, wheel_y, cfg.LINE_B_Y):
            if cfg.LINE_B_X_MIN <= wheel_x <= cfg.LINE_B_X_MAX:
                if track_id not in self.cross_B:
                    t = self._interp_time(prev_wy, wheel_y, prev_time, frame_time_ms, cfg.LINE_B_Y)
                    self.cross_B[track_id] = t
                    print(f"  [Line B] ID:{track_id} crossed at {t:.0f}ms")

        if (track_id in self.cross_A and
                track_id in self.cross_B and
                track_id not in self.speeds):

            dt_ms = abs(self.cross_B[track_id] - self.cross_A[track_id])

            if dt_ms > 0:
                dt_s      = dt_ms / 1000.0
                speed_kph = (cfg.REAL_DISTANCE_M / dt_s) * 3.6
                self.speeds[track_id] = round(speed_kph, 1)
                print(f"  [SPEED] ID:{track_id} = {self.speeds[track_id]} km/h")
                return self.speeds[track_id]

        return self.speeds.get(track_id)

    @staticmethod
    def _crossed(y_prev, y_curr, line_y):
        return (y_prev < line_y <= y_curr) or (y_curr < line_y <= y_prev)

    @staticmethod
    def _interp_time(y_prev, y_curr, t_prev, t_curr, line_y):
        # Sub-frame interpolation: estimate the exact timestamp at which the
        # tracked point crossed line_y, instead of snapping to whichever
        # frame happened to land on the other side. At 25 FPS each frame is
        # ~40ms apart, so without this, crossing-time error alone can shift
        # a measured speed by several km/h.
        if t_prev is None or y_curr == y_prev:
            return t_curr
        frac = (line_y - y_prev) / (y_curr - y_prev)
        frac = max(0.0, min(1.0, frac))
        return t_prev + frac * (t_curr - t_prev)


# ─────────────────────────────────────────────────────────────────────────────
def draw_lines(frame):
    cv2.line(frame, cfg.LINE_A_START, cfg.LINE_A_END, cfg.COLOR_LINE_A, 3)
    cv2.putText(frame, "Line A",
                (cfg.LINE_A_START[0], cfg.LINE_A_START[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cfg.COLOR_LINE_A, 2)

    cv2.line(frame, cfg.LINE_B_START, cfg.LINE_B_END, cfg.COLOR_LINE_B, 3)
    cv2.putText(frame, "Line B",
                (cfg.LINE_B_START[0], cfg.LINE_B_START[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cfg.COLOR_LINE_B, 2)


def draw_vehicle(frame, x1, y1, x2, y2,
                 track_id, label, speed=None, is_over=False):
    color = cfg.COLOR_ALERT if is_over else cfg.COLOR_BOX

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    wheel_x = (x1 + x2) // 2
    cv2.circle(frame, (wheel_x, y2), 5, (0, 0, 255), -1)

    speed_str = f"{speed} km/h" if speed is not None else "Measuring..."
    text = f"ID:{track_id} {label} | {speed_str}"

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)

    cv2.rectangle(frame,
                  (x1, y1 - th - 8), (x1 + tw + 4, y1),
                  color, -1)
    cv2.putText(frame, text,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def draw_dashboard(frame, speed_calc, fps, vehicle_count):
    h, w = frame.shape[:2]
    overlay  = frame.copy()
    measured = len(speed_calc.speeds)
    box_h    = 200 + max(0, measured) * 16

    cv2.rectangle(overlay, (w - 260, 0), (w, box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    speeds = list(speed_calc.speeds.values())
    info = [
        f"FPS       : {fps:.1f}",
        f"Vehicles  : {vehicle_count}",
        f"Measured  : {measured}",
        f"Avg Speed : {round(np.mean(speeds), 1) if speeds else 0} km/h",
        f"Max Speed : {round(max(speeds), 1) if speeds else 0} km/h",
        f"Limit     : {cfg.SPEED_LIMIT_KPH} km/h",
    ]

    for i, ln in enumerate(info):
        cv2.putText(frame, ln,
                    (w - 255, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)

    y_offset = 160
    cv2.putText(frame, "ID   Speed     Status",
                (w - 255, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    y_offset += 18

    for tid, spd in sorted(speed_calc.speeds.items()):
        status = "OVER" if spd > cfg.SPEED_LIMIT_KPH else "OK"
        color  = (0, 0, 255) if status == "OVER" else (0, 255, 0)
        cv2.putText(frame, f"{tid:<4} {spd:<9} {status}",
                    (w - 255, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        y_offset += 16
        if y_offset > h - 10:
            break


# ─────────────────────────────────────────────────────────────────────────────
def run(source):
    # General vehicle detector (car, bus, truck, motorcycle)
    model = YOLO("yolov8m.pt")

    # Your custom autorickshaw detector
    auto_model = YOLO("best.pt")

    # ── DeepSORT tracker ─────────────────────────────────────────────────────
    tracker = DeepSort(
        max_age=cfg.DS_MAX_AGE,
        n_init=cfg.DS_N_INIT,
        max_iou_distance=cfg.DS_MAX_IOU_DIST,
        max_cosine_distance=cfg.DS_MAX_COSINE,
        embedder=cfg.DS_EMBEDDER,
        half=cfg.DS_HALF,
        bgr=True,                                  # OpenCV frames are BGR
        embedder_gpu=torch.cuda.is_available(),    # tuned: was hardcoded False
    )
    # ─────────────────────────────────────────────────────────────────────────

    speed_calc  = SpeedCalculator()
    cap         = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")

    fps_display = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_idx   = 0
    active_ids  = set()
    prev_wall   = time.time()

    print("[INFO] Running — press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))

        # ── ROI ──────────────────────────────────────────────────────────────
        height, width = frame.shape[:2]
        ymin, ymax    = int(height * 0.15), int(height * 0.85)
        xmin, xmax    = int(width  * 0.10), int(width  * 0.95)
        roi           = frame[ymin:ymax, xmin:xmax]

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

        frame_idx += 1

        frame_time_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

        # ── YOLO detection (inside ROI) ───────────────────────────────────────
        results = model(
            roi,
            conf=cfg.CONF_THRESHOLD,
            iou=cfg.IOU_THRESHOLD,
            imgsz=cfg.IMG_SIZE,
            classes=list(cfg.VEHICLE_CLASSES.keys()),
            verbose=False,
        )[0]
        auto_results = auto_model(
            roi,
            conf=0.25,
            imgsz=cfg.IMG_SIZE,
            verbose=False,
        )[0]

        # DeepSORT expects: list of ( [left, top, w, h], confidence, class_id )
        # All coordinates in ROI space; we pass the ROI frame for appearance
        # embedding, then shift back to full-frame space after tracking.
        candidates = []  # (rx1, ry1, rx2, ry2, conf, cls_id, label)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in cfg.VEHICLE_CLASSES:
                continue

            rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])   # ROI-space
            conf = float(box.conf[0])
            candidates.append((rx1, ry1, rx2, ry2, conf, cls_id, cfg.VEHICLE_CLASSES[cls_id]))

        for box in auto_results.boxes:
            rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            candidates.append((rx1, ry1, rx2, ry2, conf, 100, "Autorickshaw"))

        # ── De-duplicate: if best.pt and yolov8n both fire on the same
        # physical vehicle, their boxes will overlap heavily - keep only
        # the higher-confidence one. This is what was causing multiple
        # overlapping IDs (Car/Bus/Autorickshaw) on a single vehicle.
        def _iou(a, b):
            xA, yA = max(a[0], b[0]), max(a[1], b[1])
            xB, yB = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, xB - xA) * max(0, yB - yA)
            if inter == 0:
                return 0.0
            areaA = (a[2] - a[0]) * (a[3] - a[1])
            areaB = (b[2] - b[0]) * (b[3] - b[1])
            return inter / float(areaA + areaB - inter)

        candidates.sort(key=lambda c: c[4], reverse=True)
        kept = []
        for cand in candidates:
            if any(_iou(cand[:4], k[:4]) > 0.3 for k in kept):
                continue
            kept.append(cand)

        raw_dets   = []   # (ltwh_roi, conf, cls_id)
        det_labels = {}   # (x1_full, y1_full) → class name  (for label lookup)

        for rx1, ry1, rx2, ry2, conf, cls_id, label in kept:
            rw = rx2 - rx1
            rh = ry2 - ry1
            raw_dets.append(([rx1, ry1, rw, rh], conf, cls_id))
            det_labels[(rx1 + xmin, ry1 + ymin)] = label

        # ── Debug: confirm de-duplication is reducing overlapping detections
        print(f"Vehicle detections: {len(results.boxes)} | "
              f"Auto detections: {len(auto_results.boxes)} | "
              f"After dedup raw_dets: {len(raw_dets)}")

        # ── DeepSORT update ──────────────────────────────────────────────────
        # Pass the ROI frame so the embedder can crop appearance patches
        tracks = tracker.update_tracks(raw_dets, frame=roi)
        # ─────────────────────────────────────────────────────────────────────

        active_ids.clear()

        for track in tracks:
            # Skip unconfirmed tracks
            if not track.is_confirmed():
                continue

            track_id = track.track_id

            # to_ltrb() → [x1, y1, x2, y2] in ROI coordinates
            rx1, ry1, rx2, ry2 = map(int, track.to_ltrb())

            # Shift back to full-frame coordinates
            x1 = rx1 + xmin
            y1 = ry1 + ymin
            x2 = rx2 + xmin
            y2 = ry2 + ymin

            active_ids.add(track_id)

            wheel_x = (x1 + x2) // 2
            wheel_y = y2

            # Best-match label from current detections
            label = "Vehicle"
            if det_labels:
                best = min(
                    det_labels.keys(),
                    key=lambda b: abs(b[0] - x1) + abs(b[1] - y1),
                )
                label = det_labels[best]

            speed = speed_calc.update(track_id, wheel_x, wheel_y, frame_time_ms, label)

            is_over = speed is not None and speed > cfg.SPEED_LIMIT_KPH

            draw_vehicle(frame, x1, y1, x2, y2,
                         track_id, label, speed, is_over)

        draw_lines(frame)

        now_wall    = time.time()
        fps_display = (0.9 * fps_display +
                       0.1 / max(now_wall - prev_wall, 1e-6))
        prev_wall   = now_wall

        draw_dashboard(frame, speed_calc, fps_display, len(active_ids))

        cv2.imshow("Vehicle Speed Detection", frame)

        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Final report ─────────────────────────────────────────────────────────
    print("\n" + "═" * 45)
    print(f"  SPEED REPORT ({len(speed_calc.speeds)} vehicles measured)")
    print("═" * 45)

    for tid, spd in sorted(speed_calc.speeds.items()):
        status = "⚠ OVER LIMIT" if spd > cfg.SPEED_LIMIT_KPH else "OK"
        print(f"ID {tid} | {spd} km/h | {status}")

    print("═" * 45)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Speed Report"

    def ms_to_mmss(ms):
        """Convert milliseconds → MM:SS.s  e.g. 84353 ms → '01:24.4'"""
        if ms is None:
            return "–"
        total_s = ms / 1000.0
        mins    = int(total_s // 60)
        secs    = total_s % 60
        return f"{mins:02d}:{secs:04.1f}"

    ws.append([
        "Vehicle ID",
        "Vehicle Type",
        "Time at Line B (MM:SS)",
        "Time at Line B (s)",
        "Time at Line A (MM:SS)",
        "Time at Line A (s)",
        "Speed (km/h)",
        "Status",
    ])

    for tid, spd in sorted(speed_calc.speeds.items()):
        status       = "OVER LIMIT" if spd > cfg.SPEED_LIMIT_KPH else "OK"
        vehicle_type = speed_calc.labels.get(tid, "Vehicle")
        t_a_ms       = speed_calc.cross_A.get(tid)
        t_b_ms       = speed_calc.cross_B.get(tid)
        t_a_s        = round(t_a_ms / 1000.0, 6) if t_a_ms is not None else ""
        t_b_s        = round(t_b_ms / 1000.0, 6) if t_b_ms is not None else ""
        ws.append([
            tid,
            vehicle_type,
            ms_to_mmss(t_b_ms),
            t_b_s,
            ms_to_mmss(t_a_ms),
            t_a_s,
            spd,
            status,
        ])

    excel_file = "speed_report_Bhopal9.xlsx"
    wb.save(excel_file)
    print(f"[INFO] Excel report saved as '{excel_file}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="Bhopal4.mp4",
        help="Video file or camera index (0, 1, …)",
    )
    args = parser.parse_args()

    src = (
        int(args.source)
        if (args.source.isdigit() and len(args.source) == 1)
        else args.source
    )

    run(src)

