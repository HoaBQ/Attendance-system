"""Ứng dụng Web điểm danh sinh viên bằng nhận dạng khuôn mặt (Flask + OpenCV + face_recognition)."""

import io
import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from database import (
    clear_attendance_logs,
    delete_student,
    get_attendance_logs,
    get_student,
    init_db,
    is_attendance_marked,
    list_sessions,
    list_students,
    mark_attendance,
    upsert_student,
)
from face_engine import FaceEngine
from sheets_sync import sync_logs_to_google_sheet

app = Flask(__name__)
engine = FaceEngine(tolerance=0.40, max_width=480, confirm_frames=2)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/check-pose")
def api_check_pose():
    """Kiểm tra khuôn mặt trong khung Oval eKYC có đúng góc yêu cầu không."""
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    target_pose = str(data.get("pose", "straight")).strip()
    if not image_data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400
    try:
        report = engine.check_ekyc_pose(image_data, target_pose=target_pose)
        return jsonify(report)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/check-face")
def api_check_face():
    """Kiểm tra chất lượng ảnh chụp lẻ (độ sáng, độ nét, số khuôn mặt)."""
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    if not image_data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400
    try:
        report = engine.assess_face_quality(image_data)
        return jsonify(report)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/register")
def api_register():
    data = request.get_json(silent=True) or {}
    code = str(data.get("code", "")).strip()
    name = str(data.get("name", "")).strip()
    images = data.get("images", [])
    overwrite = bool(data.get("overwrite", False))

    if not code or not name:
        return jsonify(error="Vui lòng nhập đầy đủ Mã sinh viên và Họ tên."), 400
    existing = get_student(code)
    if existing and not overwrite:
        return (
            jsonify(
                error=f"MSSV {code} đã tồn tại ({existing['name']}). Hãy tick 'Ghi đè nếu MSSV đã tồn tại' nếu muốn cập nhật."
            ),
            409,
        )
    if not isinstance(images, list) or len(images) == 0:
        return jsonify(error="Không có ảnh khuôn mặt nào được gửi lên."), 400

    encodings = []
    for im in images:
        try:
            rgb = engine.decode_base64_image(im, enhance_light=True)
            enc = engine.extract_single_encoding(rgb)
            if enc is not None:
                encodings.append(enc)
        except Exception:
            continue

    if len(encodings) < 3:
        return (
            jsonify(
                error=f"Chỉ nhận diện được {len(encodings)}/{len(images)} ảnh hợp lệ (cần tối thiểu 3 ảnh rõ khuôn mặt)."
            ),
            400,
        )

    upsert_student(code, name, encodings)
    total_vectors = engine.reload()
    return jsonify(ok=True, saved=len(encodings), total_vectors=total_vectors)


@app.get("/api/students")
def api_students():
    return jsonify(students=list_students())


@app.delete("/api/students/<code>")
def api_delete_student(code: str):
    deleted = delete_student(code.strip())
    if not deleted:
        return jsonify(error="Không tìm thấy sinh viên."), 404
    engine.reload()
    return jsonify(ok=True)


@app.post("/api/recognize")
def api_recognize():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    session = str(data.get("session", "Buổi 1")).strip() or "Buổi 1"
    enhance = bool(data.get("enhance", True))
    liveness = bool(data.get("liveness", True))

    if not image_data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400

    try:
        rgb = engine.decode_base64_image(image_data, enhance_light=enhance)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    results, width, height = engine.recognize_frame(
        rgb, session=session, require_liveness=liveness
    )
    for item in results:
        item["new"] = False
        item["marked"] = False
        if item["code"] is not None:
            if is_attendance_marked(item["code"], session):
                item["marked"] = True
            elif item["confirmed"]:
                item["new"] = mark_attendance(item["code"], item["name"], session)
                item["marked"] = True

    return jsonify(
        results=results,
        w=width,
        h=height,
        liveness=liveness,
        confirm_frames=engine.confirm_frames,
    )


@app.post("/api/inspect-image")
def api_inspect_image():
    """Phân tích 1 ảnh upload: trả về 4 ảnh trung gian (gốc, tiền xử lý, landmarks, nhận dạng)."""
    file = request.files.get("file")
    if not file:
        return jsonify(error="Vui lòng chọn file ảnh."), 400

    denoise = request.form.get("denoise", "true").lower() == "true"
    enhance = request.form.get("enhance", "true").lower() == "true"

    np_arr = np.frombuffer(file.read(), dtype=np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="File tải lên không phải ảnh hợp lệ."), 400

    report = engine.inspect_image_pipeline(bgr, denoise=denoise, enhance_light=enhance)
    return jsonify(report)


@app.post("/api/inspect-video")
def api_inspect_video():
    """Phân tích video upload, lấy mẫu frame và tùy chọn tự động điểm danh."""
    file = request.files.get("file")
    if not file:
        return jsonify(error="Vui lòng chọn file video."), 400

    session = request.form.get("session", "Buổi 1").strip() or "Buổi 1"
    auto_mark = request.form.get("auto_mark", "true").lower() == "true"

    suffix = os.path.splitext(file.filename or ".mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        summary = engine.process_video_file(tmp_path)
    except Exception as exc:
        return jsonify(error=str(exc)), 400
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if auto_mark:
        for person in summary["recognized"]:
            person["newly_marked"] = mark_attendance(person["code"], person["name"], session)

    return jsonify(summary)


@app.get("/api/log")
def api_log():
    day = request.args.get("day", datetime.now().strftime("%Y-%m-%d")).strip()
    session = request.args.get("session", "").strip()
    rows = get_attendance_logs(day=day, session=session)
    return jsonify(rows=rows)


@app.get("/api/sessions")
def api_sessions():
    day = request.args.get("day", "").strip()
    return jsonify(sessions=list_sessions(day=day))


@app.delete("/api/log")
def api_clear_logs():
    deleted = clear_attendance_logs()
    with engine._lock:
        engine._liveness_state.clear()
        engine._streaks.clear()
    return jsonify(ok=True, deleted=deleted)


@app.get("/export")
def export_excel():
    day = request.args.get("day", datetime.now().strftime("%Y-%m-%d")).strip()
    session = request.args.get("session", "").strip()
    rows = get_attendance_logs(day=day, session=session)

    wb = Workbook()
    ws = wb.active
    ws.title = "DiemDanh"

    headers = ["STT", "Mã SV", "Họ tên", "Buổi học", "Ngày", "Giờ điểm danh"]
    ws.append(headers)

    header_fill = PatternFill(start_color="1E40AF", end_color="1E40AF", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for idx, r in enumerate(rows, start=1):
        ws.append([idx, r["code"], r["name"], r["session"], r["day"], r["time"]])

    col_widths = [6, 15, 28, 18, 14, 16]
    for idx, width in enumerate(col_widths, start=1):
        col_letter = ws.cell(row=1, column=idx).column_letter
        ws.column_dimensions[col_letter].width = width

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    suffix = f"_{session}" if session else ""
    filename = f"diemdanh_{day}{suffix}.xlsx".replace(" ", "_")
    return send_file(
        buf,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/api/sync-sheets")
def api_sync_sheets():
    data = request.get_json(silent=True) or {}
    spreadsheet_name = str(data.get("spreadsheet_name", "")).strip()
    day = str(data.get("day", datetime.now().strftime("%Y-%m-%d"))).strip()
    session = str(data.get("session", "")).strip()

    if not spreadsheet_name:
        return jsonify(error="Vui lòng nhập tên Google Sheet."), 400

    logs = get_attendance_logs(day=day, session=session)
    try:
        count = sync_logs_to_google_sheet(spreadsheet_name, logs)
        return jsonify(ok=True, synced=count)
    except Exception as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    init_db()
    engine.reload()
    app.run(host="127.0.0.1", port=5000, debug=True)
