# vehicle_dataset_generator.py
"""
Vehicle dataset generator with class-aware padding + low-conf as other_object.
Supports .pt (torch.hub yolov7 custom) and .onnx detection models.

Usage (example):
python3 vehicle_dataset_generator.py --video / --line 1281,1061,1881,632 --output-dir ./out --model y7t_vehicle/best.onnx --conf 0.4 --cooldown 30 --progress-file ./out/progress.json
"""
import os
import cv2
import math
import argparse
import numpy as np
import time
import json
import torch
from sort import Sort  # local file sort.py

# Optional onnxruntime import guarded
_onnx_available = True
try:
    import onnxruntime as ort
except Exception:
    _onnx_available = False

# ------------------------
# CLI
# ------------------------
parser = argparse.ArgumentParser(description="Vehicle dataset generator with progress reporting")
parser.add_argument("--video", type=str, required=True, help="Path to input video")
parser.add_argument("--output-dir", type=str, default="output_dataset", help="Root output directory")
parser.add_argument("--line", type=str, required=True, help="Line coords as x1,y1,x2,y2")
parser.add_argument("--conf", type=float, default=0.40, help="Confidence threshold for known classes")
parser.add_argument("--imgsz", type=int, default=640, help="Inference image size for YOLO")
parser.add_argument("--model", type=str, default="y7t_vehicle/best.pt", help="Path to your YOLO model (.pt/.onnx)")
parser.add_argument("--cooldown", type=int, default=30, help="Cooldown frames to prevent duplicate saves")
parser.add_argument("--progress-file", type=str, default=None, help="If set, write progress JSON to this path periodically")
args = parser.parse_args()

VIDEO_PATH   = args.video
OUTPUT_DIR   = args.output_dir
PROGRESS_FILE = args.progress_file
CONF_THRESHOLD = float(args.conf)
IMG_SIZE = int(args.imgsz)
SAVE_COOLDOWN = int(args.cooldown)
MODEL_PATH = args.model

# parse line
try:
    x1, y1, x2, y2 = map(int, args.line.split(","))
    LINE_P1 = (x1, y1); LINE_P2 = (x2, y2)
except Exception:
    raise SystemExit("Invalid --line argument. Expected x1,y1,x2,y2")

# ------------------------
# Prepare folders
# ------------------------
ROOT_FRAMES_DIR = os.path.join(OUTPUT_DIR, "frames")
DETECTED_DIR = os.path.join(ROOT_FRAMES_DIR, "detected")
OTHERS_DIR   = os.path.join(ROOT_FRAMES_DIR, "others")
os.makedirs(DETECTED_DIR, exist_ok=True)
os.makedirs(OTHERS_DIR, exist_ok=True)

# ------------------------
# Model load (supports local yolov7 hub custom .pt and ONNX detection model)
# ------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

def letterbox(img, new_shape=(IMG_SIZE, IMG_SIZE), color=(114,114,114)):
    """Resize and pad image to new_shape (new_shape = (w,h)) while keeping aspect ratio.
       Returns resized image, ratio (width, height), and padding (dw, dh) applied (left, top).
    """
    shape = img.shape[:2]  # current shape [h, w]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h0, w0 = shape
    w_new, h_new = new_shape
    # scale ratio (new / old)
    r = min(w_new / w0, h_new / h0)
    new_unpad_w, new_unpad_h = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = w_new - new_unpad_w, h_new - new_unpad_h
    dw /= 2  # divide padding into 2 sides
    dh /= 2

    img_resized = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img_padded, r, (left, top)

class ONNXDetector:
    """
    Lightweight wrapper for ONNX detection models.
    Expects ONNX model that outputs final detections in an array with rows like:
       [x1, y1, x2, y2, conf, class_id] (absolute coordinates relative to the model input)
    The wrapper will:
      - letterbox the original BGR frame to IMG_SIZE
      - convert to RGB, transpose to (1,3,H,W), float32, and feed to ONNX
      - attempt to find the first suitable output array and treat it as detections
      - remap coordinates back to original frame space
    """

    def __init__(self, path, img_size=IMG_SIZE):
        if not _onnx_available:
            raise RuntimeError("onnxruntime is required for ONNX models. Install with pip install onnxruntime (or onnxruntime-gpu).")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
        try:
            # prefer CUDA if available
            sess_options = ort.SessionOptions()
            self.session = ort.InferenceSession(path, sess_options, providers=providers)
        except Exception as e:
            # fallback to CPU-only if CUDA provider failed/absent
            try:
                self.session = ort.InferenceSession(path, sess_options, providers=["CPUExecutionProvider"])
            except Exception as ee:
                raise RuntimeError(f"Failed to create ONNX InferenceSession: {ee}") from e

        # find input name and expected shape (N,C,H,W) or (N,H,W,C)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape  # may contain None
        self.img_size = img_size

        # some ONNX detection models output a single tensor of detections, others multiple outputs.
        # we'll pick the first output that seems like [N,6] or [N,7] or [1,N,6]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def __call__(self, frame, size=None):
        """
        Run inference on a single BGR frame (numpy). Returns an object with attribute xyxy
        where xyxy[0] is a numpy array shape (N,6) -> x1,y1,x2,y2,conf,cls
        If nothing detected, xyxy[0] will be empty array shape (0,6)
        """
        if size is None:
            size = self.img_size
        img_in, ratio, (pad_w, pad_h) = letterbox(frame, new_shape=(size, size))
        # convert BGR->RGB
        img_rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
        # HWC -> CHW, float32
        img_tensor = img_rgb.astype(np.float32)
        # many YOLO ONNX exports expect 0-255 input or 0-1; we will send 0-255 (same as most hub flows)
        # normalize to float32 and transpose
        img_tensor = np.transpose(img_tensor, (2,0,1))[np.newaxis, ...]  # shape (1,3,H,W)
        # ensure contiguous
        img_tensor = np.ascontiguousarray(img_tensor)

        # Prepare feed - convert to the type the model expects
        inp_name = self.input_name
        try:
            outputs = self.session.run(self.output_names, {inp_name: img_tensor})
        except Exception as e:
            # try converting to float32 explicitly
            try:
                outputs = self.session.run(self.output_names, {inp_name: img_tensor.astype(np.float32)})
            except Exception as e2:
                print("ONNX inference failed:", e2)
                return SimpleResult(np.empty((0,6), dtype=np.float32))

        # find output array with shape indicating detections
        det = None
        for out in outputs:
            a = np.array(out)
            if a is None:
                continue
            # possible detection shapes:
            # - (N,6) or (N,7)
            # - (1,N,6)
            # - (N,85) (raw YOLO before NMS) -> we cannot handle reliably here
            if a.ndim == 2 and a.shape[1] >= 6:
                det = a
                break
            if a.ndim == 3 and a.shape[0] == 1 and a.shape[2] >= 6:
                det = a[0]
                break

        if det is None:
            # Nothing matched the guesses; return empty
            return SimpleResult(np.empty((0,6), dtype=np.float32))

        # At this point 'det' is NxM where M >=6. We'll assume first 6 columns are x1,y1,x2,y2,conf,cls
        # Convert to float numpy
        det_np = np.array(det, dtype=np.float32)
        if det_np.shape[1] > 6:
            # if there are extra columns, we ignore them
            det_np = det_np[:, :6]

        # If coordinates are relative (0..1), detect by checking max coordinate <=1
        coords_max = det_np[:, :4].max() if det_np.size else 0.0
        if coords_max <= 1.001:
            # convert normalized to absolute on model input size
            det_np[:, 0] *= size
            det_np[:, 1] *= size
            det_np[:, 2] *= size
            det_np[:, 3] *= size

        # Rescale boxes from padded (letterboxed) image back to original frame coordinates
        # Recall we applied scale r and pad (left, top)
        left, top = pad_w, pad_h
        r = ratio
        # reverse padding and scaling: (x - left)/r
        det_np[:, 0] = (det_np[:, 0] - left) / (r + 1e-8)
        det_np[:, 1] = (det_np[:, 1] - top) / (r + 1e-8)
        det_np[:, 2] = (det_np[:, 2] - left) / (r + 1e-8)
        det_np[:, 3] = (det_np[:, 3] - top) / (r + 1e-8)

        # Build the xyxy list object consistent with previous torch Hub output
        # ensure ints/floats as expected
        # columns: x1,y1,x2,y2,conf,cls (cls may be float)
        return SimpleResult(det_np)

class SimpleResult:
    """Thin object to mimic the results structure used in the PT hub path:
       results.xyxy[0] -> tensor/ndarray of detections Nx6 (x1,y1,x2,y2,conf,cls)
    """
    def __init__(self, arr):
        self._arr = arr
        self.xyxy = [arr]

# Torch hub loader preserved exactly as before for .pt models
def load_torch_model(path):
    try:
        print(f"Loading model with torch.hub from: {path} (device={device})")
        model = torch.hub.load("yolov7", "custom", path, source="local", trust_repo=True)
        model.to(device).eval()
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model via torch.hub: {e}")

# Decide which model wrapper to use
if MODEL_PATH.lower().endswith(".onnx"):
    if not _onnx_available:
        raise SystemExit("onnxruntime is not installed. Install it with `pip install onnxruntime` or `onnxruntime-gpu`.")
    print(f"Using ONNX model: {MODEL_PATH}")
    model = ONNXDetector(MODEL_PATH, img_size=IMG_SIZE)
else:
    model = load_torch_model(MODEL_PATH)

# Class names must match your trained model
CLASS_NAMES = [
    "two_wheeler", "licence_plate", "person", "others", "helmet", "truck",
    "car", "auto", "buggy", "bus", "blur", "forklift", "tractor", "lcv"
]

# simple padding rules (pixels)
PADDING_RULES = {
    "truck": 2, "bus": 2, "car": 2, "two_wheeler": 2, "person": 2, "auto": 2,
    "tractor": 2, "lcv": 2, "others": 2, "other_object": 2
}
DEFAULT_PADDING = 2

# ------------------------
# Utilities
# ------------------------
def point_side_of_line(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

def point_line_distance(p, a, b):
    x0, y0 = p; x1, y1 = a; x2, y2 = b
    num = abs((y2 - y1)*x0 - (x2 - x1)*y0 + x2*y1 - y2*x1)
    den = math.hypot(y2 - y1, x2 - x1)
    return num / (den + 1e-6)

def center_of_bbox(x1, y1, x2, y2):
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))

def _format_t_from_frame(frame_index, fps_val):
    sec = frame_index / max(1e-6, fps_val)
    ms = int(round((sec - int(sec)) * 1000))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}-{m:02d}-{s:02d}-{ms:03d}"

def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass

# ------------------------
# Video capture
# ------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
frame_count = frame_count_est if frame_count_est > 0 else None

print(f"▶️ Starting: {VIDEO_PATH}")
print(f"   Resolution: {w}x{h} @ {fps:.2f} fps | Frames: {frame_count if frame_count else 'unknown'}")
print(f"   Device: {'CUDA' if device=='cuda' else 'CPU'} | Model: {MODEL_PATH}")

# ------------------------
# Save reference frame (with line)
# ------------------------
def save_reference_frame(cap, line_p1, line_p2, out_dir):
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return
        ref_frame = frame.copy()
        cv2.line(ref_frame, line_p1, line_p2, (0, 0, 255), 3)
        cv2.putText(ref_frame, "Counting Line", (line_p1[0], max(0, line_p1[1]-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        out_path = os.path.join(out_dir, "reference_line.jpg")
        cv2.imwrite(out_path, ref_frame)
        print(f"Saved reference line image at: {out_path}")
    except Exception as e:
        print("Failed saving reference frame:", e)

save_reference_frame(cap, LINE_P1, LINE_P2, OUTPUT_DIR)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# ------------------------
# Crop saver
# ------------------------
def save_crop_class(cname, bbox, frame, frame_index):
    x1, y1, x2, y2 = bbox
    H, W = frame.shape[:2]
    pad = PADDING_RULES.get(cname, DEFAULT_PADDING)
    x1p = max(0, int(x1 - pad))
    y1p = max(0, int(y1 - pad))
    x2p = min(W, int(x2 + pad))
    y2p = min(H, int(y2 + pad))
    crop = frame[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        return
    tstr = _format_t_from_frame(frame_index, fps)
    fname = f"{cname}_F{frame_index}_T{tstr}.jpg"
    if cname == "other_object":
        out_dir = OTHERS_DIR
    else:
        out_dir = os.path.join(DETECTED_DIR, cname)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)
    cv2.imwrite(out_path, crop)

# ------------------------
# Tracking & main loop
# ------------------------
tracker = Sort(max_age=75, min_hits=2, iou_threshold=0.1)
tid_to_gid = {}
gid_last_side = {}
gid_last_saved_frame = {}
frame_idx = 0
next_gid = 1

# progress helpers
start_time = time.time()
last_progress_write_time = 0
progress_interval = 1.0  # seconds

def write_progress(frame_idx_local):
    if not PROGRESS_FILE:
        return
    elapsed = int(time.time() - start_time)
    percent = None
    eta = None
    if frame_count:
        percent = round(min(100.0, (frame_idx_local / float(frame_count)) * 100.0), 2)
        if frame_idx_local > 0:
            rate = frame_idx_local / max(1e-6, elapsed)
            remaining = max(0.0, (frame_count - frame_idx_local) / max(1e-6, rate))
            eta = int(remaining)
    payload = {
        "frame": int(frame_idx_local),
        "total_frames": int(frame_count) if frame_count else None,
        "elapsed": int(elapsed),
        "eta_seconds": eta,
        "percent": percent
    }
    atomic_write_json(PROGRESS_FILE, payload)

# Main loop
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_idx += 1
    clean_frame = frame.copy()

    # run model inference
    try:
        # Both torch model and ONNX wrapper expose callable(model(frame, size=IMG_SIZE))
        results = model(frame, size=IMG_SIZE)
        dets_tensor = results.xyxy[0]
        # detach if torch tensor
        det_np = dets_tensor.detach().cpu().numpy() if hasattr(dets_tensor, "detach") else np.array(dets_tensor)
    except Exception as e:
        # model inference failed for this frame; continue but log
        print(f"Inference error at frame {frame_idx}: {e}")
        det_np = np.empty((0,6))

    keep_boxes, keep_scores, keep_clsids = [], [], []
    for row in det_np:
        if len(row) < 6:
            continue
        bx1, by1, bx2, by2, conf, cls = row[:6]
        try:
            c = int(cls)
        except Exception:
            c = -1
        if conf >= CONF_THRESHOLD:
            keep_boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
            keep_scores.append(float(conf))
            keep_clsids.append(c)
        else:
            # below threshold considered other_object
            keep_boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
            keep_scores.append(float(conf))
            keep_clsids.append(-1)

    dets_for_sort = (np.hstack([np.array(keep_boxes, dtype=np.float32),
                                np.array(keep_scores, dtype=np.float32).reshape(-1,1)]) if keep_boxes else np.empty((0,5), dtype=np.float32))

    tracks = tracker.update(dets_for_sort)

    # assign class per track by IoU
    def iou_xyxy(a, b):
        xA, yA = max(a[0], b[0]), max(a[1], b[1])
        xB, yB = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        areaA = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
        areaB = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
        return inter / (areaA + areaB - inter + 1e-6)

    track_class = {}
    for trk in tracks:
        tbox = trk[:4]
        best_iou, best_cls = 0.0, None
        for db, cls_id in zip(keep_boxes, keep_clsids):
            i = iou_xyxy(tbox, db)
            if i > best_iou:
                best_iou, best_cls = i, cls_id
        if best_cls is not None:
            if best_cls == -1:
                track_class[int(trk[4])] = "other_object"
            else:
                idx = int(best_cls)
                cname = CLASS_NAMES[idx] if idx >=0 and idx < len(CLASS_NAMES) else f"class_{idx}"
                track_class[int(trk[4])] = cname

    # check line crossing and save crops with cooldown per gid
    for trk in tracks:
        bx1, by1, bx2, by2, tid = trk
        tid = int(tid)
        cx, cy = center_of_bbox(int(bx1), int(by1), int(bx2), int(by2))

        if tid not in tid_to_gid:
            tid_to_gid[tid] = next_gid
            next_gid += 1
        gid = tid_to_gid[tid]

        side_now = point_side_of_line((cx, cy), LINE_P1, LINE_P2)
        side_prev = gid_last_side.get(gid, None)
        dist_to_line = point_line_distance((cx, cy), LINE_P1, LINE_P2)

        if side_prev is not None:
            crossed = (side_prev * side_now < 0) or (dist_to_line < 20)
            if crossed:
                last_saved = gid_last_saved_frame.get(gid, -1e9)
                if frame_idx - last_saved >= SAVE_COOLDOWN:
                    cname = track_class.get(tid, "other_object")
                    try:
                        save_crop_class(cname, (int(bx1), int(by1), int(bx2), int(by2)), clean_frame, frame_idx)
                        gid_last_saved_frame[gid] = frame_idx
                    except Exception as e:
                        print("Failed to save crop:", e)

        gid_last_side[gid] = side_now

    # write progress periodically (time-based)
    now = time.time()
    if PROGRESS_FILE and (now - last_progress_write_time >= progress_interval):
        write_progress(frame_idx)
        last_progress_write_time = now

# final progress and cleanup
if PROGRESS_FILE:
    write_progress(frame_idx)

cap.release()
try:
    cv2.destroyAllWindows()
except Exception:
    pass
print("✅ Done.")
print(f"   Detected crops: {DETECTED_DIR}")
print(f"   Low-confidence crops (others): {OTHERS_DIR}")
print(f"   Reference line image: {os.path.join(OUTPUT_DIR, 'reference_line.jpg')}")

