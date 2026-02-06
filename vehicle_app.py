# (Full file — replace your existing vehicle_app.py with this)
"""
Flask + SocketIO backend for vehicle dataset generator (video -> object crops)
Enhancements in this version:
 - Login enforced before upload/dashboard
 - Worker spawns vehicle_dataset_generator.py and passes --progress-file
 - Worker polls progress.json and emits job_progress via Socket.IO (throttled to 3s)
 - Download endpoint creates zip in background thread and streams it (prevents server stop)
 - Endpoint /preview_line/<job_id> returns preview image with counting line drawn
 - /api/history returns progress snapshot and status
 - Cancel/Delete APIs
"""
import os
import sqlite3
import uuid
import threading
import queue
import subprocess
import shutil
import json
import time
import datetime
import signal
from functools import wraps
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file, jsonify, abort, Response, stream_with_context
from flask_socketio import SocketIO, emit, join_room
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import psutil
import cv2
import zipfile
import io

# Config
APP_ROOT = os.path.dirname(__file__)
UPLOAD_FOLDER = os.path.join(APP_ROOT, "uploads")
OUTPUT_ROOT = os.path.join(APP_ROOT, "outputs_video_jobs")
DB_FILE = os.path.join(APP_ROOT, "video_history.db")
VEHICLE_SCRIPT = os.path.join(APP_ROOT, "vehicle_dataset_generator.py")  # generator script (writes progress.json)
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 4000

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Flask + SocketIO
app = Flask(__name__)
app.secret_key = os.environ.get("APP_SECRET", "change-me-vehicle-app")

# Use "threading" to avoid importing eventlet (avoids green-socket / trio/httpcore conflicts).
# For production/high-concurrency use, install gevent and change async_mode to "gevent".
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

# Queue and worker
job_queue = queue.Queue()
worker_thread = None

# running processes map
running_procs = {}
running_procs_lock = threading.Lock()

# ----------------------------
# Database helpers & schema
# ----------------------------
def db_conn():
    return sqlite3.connect(DB_FILE, timeout=30)

def db_execute(sql, args=(), fetch=False, retry=True):
    try:
        conn = db_conn()
        c = conn.cursor()
        c.execute(sql, args)
        if fetch:
            rows = c.fetchall()
            conn.close()
            return rows
        conn.commit()
        conn.close()
    except sqlite3.OperationalError:
        if retry:
            ensure_schema()
            return db_execute(sql, args, fetch=fetch, retry=False)
        raise

def table_exists(name):
    rows = db_execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,), fetch=True)
    return len(rows) > 0

def column_exists(table, column):
    try:
        rows = db_execute(f"PRAGMA table_info({table})", fetch=True)
        for r in rows:
            if r[1] == column:
                return True
        return False
    except Exception:
        return False

def ensure_schema():
    if not table_exists("users"):
        db_execute("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                password TEXT,
                is_admin INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
    if not table_exists("video_jobs"):
        db_execute("""
            CREATE TABLE video_jobs (
                id TEXT PRIMARY KEY,
                user_id INTEGER,
                original_filename TEXT,
                stored_path TEXT,
                preview_frame TEXT,
                line_coords TEXT,
                model TEXT,
                conf REAL,
                cooldown INTEGER,
                status TEXT,
                output_dir TEXT,
                log_path TEXT,
                preview_w INTEGER,
                preview_h INTEGER,
                fps REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP,
                finished_at TIMESTAMP,
                error_msg TEXT
            )
        """)
    else:
        # add columns defensively
        for col, typ in (("preview_w","INTEGER"), ("preview_h","INTEGER"), ("fps","REAL")):
            if not column_exists("video_jobs", col):
                try:
                    db_execute(f"ALTER TABLE video_jobs ADD COLUMN {col} {typ}")
                except Exception:
                    pass

ensure_schema()

# ----------------------------
# Auth helpers
# ----------------------------
def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    rows = db_execute("SELECT id, username, is_admin FROM users WHERE id=?", (uid,), fetch=True)
    if not rows:
        return None
    r = rows[0]
    return {"id": r[0], "username": r[1], "is_admin": bool(r[2])}

@app.context_processor
def inject_user():
    return {"current_user": current_user}

def ensure_admin_user():
    rows = db_execute("SELECT COUNT(*) FROM users", fetch=True)[0][0]
    if rows == 0:
        db_execute("INSERT INTO users (username,password,is_admin) VALUES (?,?,1)", ("admin", generate_password_hash("admin")))
ensure_admin_user()

# ----------------------------
# Utilities
# ----------------------------
def allowed_video(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_VIDEO_EXT

def run_ffprobe(path):
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json",
            path
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        j = json.loads(out)
        s = j.get("streams", [])[0]
        w = int(s.get("width"))
        h = int(s.get("height"))
        r = s.get("r_frame_rate", "0/1")
        nb_frames = s.get("nb_frames", None)
        if "/" in r:
            num, den = r.split("/")
            fps = float(num) / float(den) if float(den) != 0 else 0.0
        else:
            fps = float(r)
        total_frames = int(nb_frames) if (nb_frames and str(nb_frames).isdigit()) else None
        return {"width": w, "height": h, "fps": fps, "frames": total_frames}
    except Exception:
        return None

def extract_first_frame_fullres(video_path, out_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, None, None
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return False, None, None
    h, w = frame.shape[:2]
    cv2.imwrite(out_path, frame)
    return True, w, h

# ----------------------------
# Routes - auth & UI pages
# ----------------------------
@app.route("/")
def index():
    if not current_user():
        return redirect(url_for("login"))
    return redirect(url_for("user_dashboard"))

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        u = request.form.get("username","").strip()
        p = request.form.get("password","")
        if not u or not p:
            flash("username & password required")
            return redirect(url_for("register"))
        hashed = generate_password_hash(p)
        try:
            db_execute("INSERT INTO users (username,password) VALUES (?,?)", (u, hashed))
            flash("Registered — login now")
            return redirect(url_for("login"))
        except Exception:
            flash("Username taken")
            return redirect(url_for("register"))
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        u = request.form.get("username","").strip()
        p = request.form.get("password","")
        rows = db_execute("SELECT id,password FROM users WHERE username=?", (u,), fetch=True)
        if not rows:
            flash("Invalid credentials")
            return redirect(url_for("login"))
        uid, hashed = rows[0]
        if check_password_hash(hashed, p):
            session["user_id"] = uid
            flash("Logged in")
            return redirect(url_for("user_dashboard"))
        flash("Invalid credentials")
        return redirect(url_for("login"))
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user_id", None)
    flash("Logged out")
    return redirect(url_for("login"))

@app.route("/dashboard")
def user_dashboard():
    if not current_user():
        return redirect(url_for("login"))
    return render_template("video_upload.html")

# ----------------------------
# Upload
# ----------------------------
@app.route("/upload_video", methods=["POST"])
def upload_video():
    if not current_user():
        return redirect(url_for("login"))
    if "video" not in request.files:
        flash("No file")
        return redirect(url_for("user_dashboard"))
    f = request.files["video"]
    if f.filename == "":
        flash("Select file")
        return redirect(url_for("user_dashboard"))
    fname = secure_filename(f.filename)
    if not allowed_video(fname):
        flash("Unsupported video type")
        return redirect(url_for("user_dashboard"))
    uid = current_user()["id"]
    job_uuid = str(uuid.uuid4())
    stored_name = f"{job_uuid}_{fname}"
    stored_path = os.path.join(UPLOAD_FOLDER, stored_name)
    f.save(stored_path)

    meta = run_ffprobe(stored_path)
    orig_w = orig_h = None
    fps = None
    total_frames = None
    if meta:
        orig_w = int(meta["width"])
        orig_h = int(meta["height"])
        fps = float(meta["fps"])
        total_frames = meta.get("frames")
    preview_path = os.path.join(UPLOAD_FOLDER, f"{job_uuid}_preview.jpg")
    ok, w, h = extract_first_frame_fullres(stored_path, preview_path)
    if ok:
        if not orig_w or not orig_h:
            orig_w, orig_h = w, h
    else:
        try:
            subprocess.check_call(["ffmpeg", "-y", "-i", stored_path, "-frames:v", "1", "-q:v", "2", preview_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cap = cv2.VideoCapture(preview_path)
            ok2, frame2 = cap.read()
            cap.release()
            if ok2 and frame2 is not None:
                orig_h, orig_w = frame2.shape[0], frame2.shape[1]
        except Exception:
            preview_path = None

    db_execute("""
        INSERT INTO video_jobs (id, user_id, original_filename, stored_path, preview_frame, status, preview_w, preview_h, fps)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (job_uuid, uid, fname, stored_path, preview_path, "uploaded", orig_w, orig_h, fps))

    flash("Video uploaded. Draw the counting line on the preview to start detection.")
    return redirect(url_for("line_draw", job_id=job_uuid))

@app.route("/draw_line/<job_id>")
def line_draw(job_id):
    if not current_user():
        return redirect(url_for("login"))
    rows = db_execute("SELECT user_id, preview_frame, original_filename, preview_w, preview_h, fps FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        abort(404)
    owner_id, preview_frame, fname, preview_w, preview_h, fps = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        abort(403)
    return render_template("draw_line.html", job_id=job_id, preview=preview_frame, filename=fname, orig_w=preview_w, orig_h=preview_h, fps=fps)

# ----------------------------
# Start job + worker
# ----------------------------
@app.route("/start_job/<job_id>", methods=["POST"])
def start_job(job_id):
    if not current_user():
        return redirect(url_for("login"))
    rows = db_execute("SELECT user_id, stored_path FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return jsonify({"error":"not found"}), 404
    owner_id, stored_path = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        return jsonify({"error":"forbidden"}), 403

    coords = request.form.get("line_coords", "").strip()
    model = request.form.get("model", "").strip() or "y7t_vehicle/best.onnx"
    conf = float(request.form.get("conf", 0.4))
    cooldown = int(request.form.get("cooldown", 30))
    out_dir = os.path.join(OUTPUT_ROOT, job_id)
    os.makedirs(out_dir, exist_ok=True)

    db_execute("UPDATE video_jobs SET line_coords=?, model=?, conf=?, cooldown=?, output_dir=?, status=? WHERE id=?",
               (coords, model, conf, cooldown, out_dir, "queued", job_id))

    job_queue.put(job_id)
    socketio.emit("job_update", {"job_id": job_id, "status": "queued"}, room=f"job_{job_id}")
    return jsonify({"ok": True, "job_id": job_id})

def worker_loop():
    """
    Worker starts the generator subprocess and polls progress.json periodically.
    Throttles socket job_progress emits to once every emit_interval seconds.
    """
    emit_interval = 3.0  # seconds between progress emits (reduce server load)
    while True:
        job_id = job_queue.get()
        try:
            rows = db_execute("SELECT user_id, stored_path, line_coords, model, conf, cooldown, output_dir FROM video_jobs WHERE id=?", (job_id,), fetch=True)
            if not rows:
                job_queue.task_done()
                continue
            user_id, stored_path, line_coords, model, conf, cooldown, output_dir = rows[0]
            db_execute("UPDATE video_jobs SET status=?, started_at=? WHERE id=?", ("running", datetime.datetime.utcnow().isoformat(), job_id))
            socketio.emit("job_update", {"job_id": job_id, "status": "running"}, room=f"job_{job_id}")

            if not line_coords:
                raise RuntimeError("No line coordinates provided for job.")

            progress_path = os.path.join(output_dir, "progress.json")
            cmd = [
                "python3", VEHICLE_SCRIPT,
                "--video", stored_path,
                "--line", line_coords,
                "--model", model,
                "--output-dir", output_dir,
                "--conf", str(conf),
                "--cooldown", str(cooldown),
                "--progress-file", progress_path
            ]

            os.makedirs(output_dir, exist_ok=True)
            log_path = os.path.join(output_dir, "job_log.txt")
            db_execute("UPDATE video_jobs SET log_path=? WHERE id=?", (log_path, job_id))

            with open(log_path, "ab") as lf:
                # start process in its own process group so it can be killed safely
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
                with running_procs_lock:
                    running_procs[job_id] = proc

                last_emit = 0.0
                while True:
                    ret = proc.poll()
                    try:
                        if os.path.exists(progress_path):
                            with open(progress_path, "r") as pf:
                                try:
                                    pj = json.load(pf)
                                except Exception:
                                    pj = None
                            if pj:
                                frame = int(pj.get("frame", 0))
                                total = pj.get("total_frames", None) or pj.get("frames", None) or None
                                percent = pj.get("percent", None)
                                eta = pj.get("eta_seconds", None)
                                now = time.time()
                                if now - last_emit >= emit_interval:
                                    payload = {"job_id": job_id, "frame": frame, "total_frames": total, "percent": percent, "eta_seconds": eta}
                                    try:
                                        socketio.emit("job_progress", payload, room=f"job_{job_id}")
                                    except Exception:
                                        pass
                                    last_emit = now
                    except Exception:
                        pass
                    if ret is not None:
                        break
                    time.sleep(0.5)

            # cleanup running map
            with running_procs_lock:
                running_procs.pop(job_id, None)

            if proc.returncode != 0:
                # read tail of log for hint
                err_msg = None
                try:
                    with open(log_path, "r", errors="ignore") as f:
                        lines = f.readlines()
                        err_msg = "".join(lines[-160:])
                except Exception:
                    err_msg = f"exit code {proc.returncode}"
                db_execute("UPDATE video_jobs SET status=?, error_msg=? WHERE id=?", ("failed", err_msg, job_id))
                socketio.emit("job_update", {"job_id": job_id, "status": "failed", "error": err_msg}, room=f"job_{job_id}")
            else:
                db_execute("UPDATE video_jobs SET status=?, finished_at=? WHERE id=?", ("completed", datetime.datetime.utcnow().isoformat(), job_id))
                socketio.emit("job_update", {"job_id": job_id, "status": "completed"}, room=f"job_{job_id}")

        except Exception as e:
            msg = str(e)
            db_execute("UPDATE video_jobs SET status=?, error_msg=? WHERE id=?", ("failed", msg, job_id))
            socketio.emit("job_update", {"job_id": job_id, "status": "failed", "error": msg}, room=f"job_{job_id}")
        finally:
            job_queue.task_done()

def start_worker():
    global worker_thread
    if worker_thread and worker_thread.is_alive():
        return
    worker_thread = threading.Thread(target=worker_loop, daemon=True)
    worker_thread.start()
start_worker()

# ----------------------------
# History & utilities
# ----------------------------
@app.route("/history")
def history():
    if not current_user():
        return redirect(url_for("login"))
    return render_template("history.html")

@app.route("/api/history")
def api_history():
    u = current_user()
    if not u:
        return jsonify({"error":"login required"}), 403
    if u["is_admin"]:
        rows = db_execute("SELECT id, user_id, original_filename, status, created_at, started_at, finished_at, output_dir FROM video_jobs ORDER BY created_at DESC", fetch=True)
    else:
        rows = db_execute("SELECT id, user_id, original_filename, status, created_at, started_at, finished_at, output_dir FROM video_jobs WHERE user_id=? ORDER BY created_at DESC", (u["id"],), fetch=True)
    res = []
    for r in rows:
        job = {"id": r[0], "user_id": r[1], "filename": r[2], "status": r[3],
               "created_at": r[4], "started_at": r[5], "finished_at": r[6], "output_dir": r[7]}
        # try to read progress.json snapshot
        prog = None
        try:
            od = job["output_dir"]
            if od:
                pf = os.path.join(od, "progress.json")
                if os.path.exists(pf):
                    with open(pf, "r") as f:
                        try:
                            prog = json.load(f)
                        except Exception:
                            prog = None
        except Exception:
            prog = None
        job["progress"] = prog
        res.append(job)
    return jsonify({"jobs": res})

@app.route("/preview/<job_id>")
def preview_image(job_id):
    rows = db_execute("SELECT preview_frame FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return "Not found", 404
    preview_path = rows[0][0]
    if not preview_path or not os.path.exists(preview_path):
        return "Preview not available", 404
    return send_file(preview_path, mimetype="image/jpeg")

@app.route("/preview_line/<job_id>")
def preview_line(job_id):
    """
    Returns preview image with drawn line coordinates.
    Accepts optional query param `line` as x1,y1,x2,y2; if not present, uses saved line if any.
    """
    rows = db_execute("SELECT preview_frame, line_coords, output_dir FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return "Not found", 404
    preview_path, saved_line, output_dir = rows[0]
    if not preview_path or not os.path.exists(preview_path):
        return "Preview not available", 404

    # prefer query param
    qline = request.args.get("line", None)
    if qline:
        try:
            x1, y1, x2, y2 = map(int, qline.split(","))
            line_coords = (x1, y1, x2, y2)
        except Exception:
            line_coords = None
    else:
        if saved_line:
            try:
                x1, y1, x2, y2 = map(int, saved_line.split(","))
                line_coords = (x1, y1, x2, y2)
            except Exception:
                line_coords = None
        else:
            line_coords = None

    # read image and draw a red line
    try:
        img = cv2.imread(preview_path)
        if img is None:
            return "Preview unavailable", 404
        out = img.copy()
        if line_coords:
            cv2.line(out, (line_coords[0], line_coords[1]), (line_coords[2], line_coords[3]), (0,0,255), 3)
            cv2.putText(out, "Counting line", (line_coords[0], max(0,line_coords[1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        # if reference line image exists under output_dir, optionally overlay? keep simple.
        # encode and return
        _, buf = cv2.imencode(".jpg", out)
        return Response(buf.tobytes(), mimetype="image/jpeg")
    except Exception as e:
        return f"Error rendering preview: {e}", 500

@app.route("/api/log/<job_id>")
def api_log(job_id):
    if not current_user():
        return jsonify({"error":"login"}), 403
    rows = db_execute("SELECT user_id, log_path, error_msg FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return jsonify({"error":"not found"}), 404
    owner_id, log_path, err = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        return jsonify({"error":"forbidden"}), 403
    if err and (not log_path or not os.path.exists(log_path)):
        return jsonify({"error":"failed","message":err}), 200
    if not log_path or not os.path.exists(log_path):
        return jsonify({"error":"log not yet available"}), 404
    try:
        with open(log_path, "r", errors="ignore") as f:
            return f.read(), 200, {"Content-Type":"text/plain; charset=utf-8"}
    except Exception as e:
        return jsonify({"error":"cannot read log","detail": str(e)},), 500

# ----------------------------
# Download - background zip + streaming
# ----------------------------
def create_zip_background(output_dir, zip_path, ready_event):
    """
    Create zip file of output_dir at zip_path (do not include the zip file itself).
    Signal ready_event when done (or set attribute .error on event in case of failure).
    """
    try:
        # Ensure parent exists
        parent = os.path.dirname(zip_path)
        os.makedirs(parent, exist_ok=True)
        # Create zip by walking the directory
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(output_dir):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    # skip the zip if in same dir
                    if os.path.abspath(fpath) == os.path.abspath(zip_path):
                        continue
                    # arcname relative to output_dir
                    arcname = os.path.relpath(fpath, start=output_dir)
                    try:
                        zf.write(fpath, arcname)
                    except Exception:
                        # skip file if problem
                        pass
        ready_event.set()
    except Exception as e:
        ready_event.error = str(e)
        ready_event.set()

@app.route("/download/<job_id>")
def download_result(job_id):
    if not current_user():
        return redirect(url_for("login"))
    rows = db_execute("SELECT user_id, output_dir FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return "Not found", 404
    owner_id, output_dir = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        return "Forbidden", 403
    if not output_dir or not os.path.exists(output_dir):
        return "Output not ready", 404

    # Prepare zip path inside output_dir/.. to avoid zipping into the directory being archived
    zip_path = os.path.join(output_dir, f"{job_id}_results.zip")
    # If zip already exists and is recent, stream it directly
    if os.path.exists(zip_path):
        return send_file(zip_path, as_attachment=True)

    # Otherwise create zip in background thread and stream once ready
    ready_event = threading.Event()
    t = threading.Thread(target=create_zip_background, args=(output_dir, zip_path, ready_event), daemon=True)
    t.start()

    def generator():
        # wait for zip to be ready
        ready_event.wait()
        if hasattr(ready_event, "error"):
            # error during zip creation
            yield (f"Error creating zip: {ready_event.error}".encode("utf-8"))
            return
        # stream the zip in chunks
        with open(zip_path, "rb") as f:
            chunk = f.read(8192)
            while chunk:
                yield chunk
                chunk = f.read(8192)

    headers = {"Content-Disposition": f"attachment; filename={job_id}_results.zip"}
    return Response(stream_with_context(generator()), mimetype="application/zip", headers=headers)

# ----------------------------
# Cancel & Delete endpoints
# ----------------------------
@app.route("/api/cancel_job/<job_id>", methods=["POST"])
def api_cancel_job(job_id):
    if not current_user():
        return jsonify({"error":"login required"}), 403
    rows = db_execute("SELECT user_id, status FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return jsonify({"error":"not found"}), 404
    owner_id, status = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        return jsonify({"error":"forbidden"}), 403

    with running_procs_lock:
        proc = running_procs.get(job_id)
        if not proc:
            return jsonify({"error":"not running"}), 400
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            running_procs.pop(job_id, None)
            db_execute("UPDATE video_jobs SET status=?, error_msg=? WHERE id=?", ("cancelled", "cancelled by user", job_id))
            socketio.emit("job_update", {"job_id": job_id, "status": "cancelled"}, room=f"job_{job_id}")
            return jsonify({"ok": True})
        except Exception as e:
            return jsonify({"error":"failed to cancel", "detail": str(e)}), 500

@app.route("/api/delete_output/<job_id>", methods=["POST"])
def api_delete_output(job_id):
    if not current_user():
        return jsonify({"error":"login required"}), 403
    rows = db_execute("SELECT user_id, output_dir, status FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if not rows:
        return jsonify({"error":"not found"}), 404
    owner_id, output_dir, status = rows[0]
    if owner_id != current_user()["id"] and not current_user()["is_admin"]:
        return jsonify({"error":"forbidden"}), 403

    with running_procs_lock:
        if job_id in running_procs:
            return jsonify({"error":"job running, cancel it first"}), 400

    if output_dir and os.path.exists(output_dir):
        try:
            shutil.rmtree(output_dir)
        except Exception as e:
            return jsonify({"error":"failed to delete", "detail": str(e)}), 500

    db_execute("UPDATE video_jobs SET output_dir=?, status=? WHERE id=?", (None, "deleted", job_id))
    socketio.emit("job_update", {"job_id": job_id, "status": "deleted"}, room=f"job_{job_id}")
    return jsonify({"ok": True})

# ----------------------------
# Socket handlers
# ----------------------------
@socketio.on("join_job")
def on_join_job(data):
    job_id = data.get("job_id")
    join_room(f"job_{job_id}")
    rows = db_execute("SELECT status FROM video_jobs WHERE id=?", (job_id,), fetch=True)
    if rows:
        emit("job_update", {"job_id": job_id, "status": rows[0][0]})

# Admin page
@app.route("/admin")
def admin_page():
    if not current_user() or not current_user().get("is_admin"):
        return redirect(url_for("login"))
    return render_template("admin.html")

@app.route("/api/admin/metrics")
def api_admin_metrics():
    if not current_user() or not current_user().get("is_admin"):
        return jsonify({"error":"forbidden"}), 403
    cpu = psutil.cpu_percent(interval=0.2)
    mem = psutil.virtual_memory().percent
    jobs_today = db_execute("SELECT COUNT(*) FROM video_jobs WHERE DATE(created_at)=DATE('now')", fetch=True)[0][0]
    per_user = db_execute("SELECT users.username, COUNT(video_jobs.id) FROM users LEFT JOIN video_jobs ON users.id=video_jobs.user_id AND DATE(video_jobs.created_at)=DATE('now') GROUP BY users.id", fetch=True)
    per_user_list = [{"username": r[0], "count": r[1]} for r in per_user]
    return jsonify({"cpu": cpu, "ram": mem, "jobs_today": jobs_today, "per_user": per_user_list})

if __name__ == "__main__":
    print("Starting vehicle dataset web app on http://0.0.0.0:5001")
    socketio.run(app, debug=True, host="0.0.0.0", port=5001)

