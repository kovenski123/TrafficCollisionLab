"""Local-only video inspection interface."""

import csv
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from analysis import VERIFIER_WINDOW_SEC, VERIFIER_WINDOWS_SEC, analyze

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024
JOBS = {}
LOCK = threading.Lock()
ACTIVE = None
ALLOWED = {".mp4", ".mov", ".avi", ".mkv"}


def worker(job_id, source, duration, verifier_window_sec):
    def update(**changes):
        with LOCK:
            job = JOBS[job_id]
            if "event" in changes:
                job["events"].append(changes.pop("event"))
            if "model_event" in changes:
                job["model_events"].append(changes.pop("model_event"))
            if "preview" in changes:
                job["_preview"] = changes.pop("preview")
            job.update(changes)
    try:
        update(status="loading", message="Đang tải mô hình và khởi tạo tracker…")
        analyze(source, RUNS / job_id, update, max_seconds=duration, verifier_window_sec=verifier_window_sec)
    except Exception as exc:
        update(status="error", message=f"{type(exc).__name__}: {exc}")


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/start")
def start():
    global ACTIVE
    with LOCK:
        if ACTIVE and JOBS[ACTIVE]["status"] in {"loading", "processing"}:
            return jsonify(error="Đang phân tích video khác. Vui lòng đợi hoàn tất."), 409
    mode = request.form.get("source")
    try:
        requested_duration = request.form.get("duration", "20")
        duration = None if requested_duration == "full" else max(3, min(35, int(requested_duration)))
        verifier_window_sec = float(request.form.get("verifier_window", VERIFIER_WINDOW_SEC))
    except ValueError:
        return jsonify(error="Thời lượng hoặc cửa sổ model không hợp lệ."), 400
    if verifier_window_sec not in VERIFIER_WINDOWS_SEC:
        return jsonify(error="Cửa sổ model phải là 0.75, 1.0 hoặc 1.25 giây."), 400
    job_id = uuid.uuid4().hex[:12]
    work = RUNS / job_id
    work.mkdir()
    if mode == "sample":
        video = ROOT / "samples" / "traffic_sample.mp4"
        label = "Video mẫu: giao thông (không gắn nhãn tai nạn)"
    elif mode == "accident":
        video = ROOT / "samples" / "real_videos" / "c_fIpDR79Wo_00.mp4"
        label = "Video mẫu ACCIDENT: t-bone, mốc nhãn 6,17 giây (không phải dự đoán)"
    elif mode == "upload":
        upload = request.files.get("file")
        if not upload or not upload.filename:
            return jsonify(error="Bạn chưa chọn video."), 400
        extension = Path(upload.filename).suffix.lower()
        if extension not in ALLOWED:
            return jsonify(error="Chỉ nhận MP4, MOV, AVI hoặc MKV."), 400
        label = secure_filename(upload.filename)
        video = work / ("input" + extension)
        upload.save(video)
    else:
        return jsonify(error="Chọn video mẫu hoặc tải video lên."), 400
    with LOCK:
        JOBS[job_id] = {"id": job_id, "status": "loading", "current": 0, "total": 0,
                        "vehicles": 0, "events": [], "model_events": [],
                        "label": label, "message": "Đang chuẩn bị…"}
        ACTIVE = job_id
    threading.Thread(target=worker, args=(job_id, video, duration, verifier_window_sec), daemon=True).start()
    return jsonify(id=job_id), 202


@app.get("/api/jobs/<job_id>")
def status(job_id):
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify(error="Không có phiên này."), 404
        return jsonify({key: value for key, value in job.items() if not key.startswith("_")})


@app.get("/api/latest")
def latest():
    with LOCK:
        return jsonify(id=ACTIVE) if ACTIVE else jsonify(id=None)


@app.get("/api/jobs/<job_id>/preview")
def preview(job_id):
    with LOCK:
        image = JOBS.get(job_id, {}).get("_preview")
    if image is None:
        return Response(status=404)
    return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/<job_id>/files/<filename>")
def output(job_id, filename):
    allowed_fixed = {
        "annotated.mp4", "annotated_raw.mp4", "trajectories.csv", "candidates.csv",
        "model_events.csv", "analytics.json", "incident_report.json", "incident_report.md",
    }
    is_evidence = (
        Path(filename).name == filename
        and filename.startswith(("clip_", "storyboard_", "pair_crop_"))
        and filename.endswith((".mp4", ".jpg"))
    )
    if job_id not in JOBS or (filename not in allowed_fixed and not is_evidence):
        return Response(status=404)
    return send_from_directory(
        RUNS / job_id,
        filename,
        as_attachment=filename.endswith((".csv", ".md", ".json")),
    )


@app.post("/api/jobs/<job_id>/feedback")
def feedback(job_id):
    """Active Learning operator feedback endpoint persisting verified labels to JSONL & Parquet/CSV."""
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify(error="Không có phiên này."), 404
        verdict = job.get("verdict") or (job.get("analytics") or {}).get("verdict") or {}
        label_name = job.get("label", "")
    payload = request.get_json(silent=True) or {}
    human_label = str(payload.get("label", "")).strip()
    if human_label not in {"true_accident", "minor_contact", "false_alarm"}:
        return jsonify(error="Nhãn phản hồi không hợp lệ."), 400
    record = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "job_id": job_id,
        "video_label": label_name,
        "system_verdict": verdict.get("code", ""),
        "involved_vehicles": verdict.get("involved_vehicles", ""),
        "impact_time_s": verdict.get("impact_time_s"),
        "confidence_pct": verdict.get("confidence_pct"),
        "human_label": human_label,
        "note": str(payload.get("note", "")).strip()[:240],
    }
    jsonl_path = RUNS / "active_learning_feedback.jsonl"
    with LOCK:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        csv_path = RUNS / "active_learning_feedback.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(record.keys()))
            writer.writeheader()
            writer.writerows(rows)
        parquet_saved = False
        try:
            import pandas as pd  # type: ignore

            pd.DataFrame(rows).to_parquet(RUNS / "active_learning_feedback.parquet", index=False)
            parquet_saved = True
        except Exception:
            pass
    return jsonify(ok=True, saved_count=len(rows), parquet_saved=parquet_saved, record=record)


if __name__ == "__main__":
    print("TrafficCollisionLab http://127.0.0.1:8765")
    app.run(host="127.0.0.1", port=8765, threaded=True, debug=False)
