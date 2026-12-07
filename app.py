"""Ứng dụng Web điểm danh sinh viên bằng nhận dạng khuôn mặt (Flask + OpenCV + face_recognition)."""

import io
import os
import re
import tempfile
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from database import (
    add_class,
    append_student_encodings,
    class_exists,
    clear_attendance_logs,
    delete_class,
    delete_student,
    get_attendance_logs,
    get_student,
    init_db,
    is_attendance_marked,
    list_class_details,
    list_classes,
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
    mirrored = bool(data.get("mirrored", True))
    if not image_data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400
    try:
        report = engine.check_ekyc_pose(
            image_data, target_pose=target_pose, mirrored=mirrored
        )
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
    class_name = str(data.get("class_name", "")).strip()
    images = data.get("images", [])
    overwrite = bool(data.get("overwrite", False))

    if not code or not name or not class_name:
        return jsonify(error="Vui lòng nhập đầy đủ Mã sinh viên, Họ tên và chọn Lớp học."), 400
    if not class_exists(class_name):
        return (
            jsonify(
                error=f"Lớp '{class_name}' chưa được tạo. Hãy thêm lớp ở mục Quản lý lớp học trước."
            ),
            400,
        )
    existing = get_student(code)
    if existing and not overwrite:
        return (
            jsonify(
                error=f"MSSV {code} đã tồn tại ({existing['name']} - {existing['class_name'] or 'Chưa phân lớp'}). Hãy tick 'Ghi đè nếu trùng MSSV' nếu muốn cập nhật."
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

    dup = engine.find_duplicate_face(encodings, exclude_code=code)
    if dup is not None:
        return (
            jsonify(
                error=(
                    f"Khuôn mặt này đã được đăng ký cho MSSV {dup['code']} "
                    f"({dup['name']} - {dup['class_name'] or 'Chưa phân lớp'}, d={dup['distance']}). "
                    "Không thể dùng cùng một khuôn mặt cho 2 MSSV khác nhau."
                )
            ),
            409,
        )

    upsert_student(code, name, class_name, encodings)
    total_vectors = engine.reload()
    return jsonify(ok=True, saved=len(encodings), total_vectors=total_vectors)


@app.get("/api/classes")
def api_classes():
    return jsonify(classes=list_classes(), details=list_class_details())


@app.post("/api/classes")
def api_add_class():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    if not name:
        return jsonify(error="Vui lòng nhập tên lớp học."), 400
    created = add_class(name)
    if not created:
        return jsonify(error=f"Lớp '{name}' đã tồn tại."), 409
    return jsonify(ok=True, name=name), 201


@app.delete("/api/classes/<path:name>")
def api_delete_class(name: str):
    ok, err = delete_class(name.strip())
    if not ok:
        status = 404 if "Không tìm thấy" in err else 409
        return jsonify(error=err), status
    return jsonify(ok=True)


@app.get("/api/students")
def api_students():
    class_name = request.args.get("class_name", "").strip()
    return jsonify(students=list_students(class_name=class_name))


@app.delete("/api/students/<code>")
def api_delete_student(code: str):
    deleted = delete_student(code.strip())
    if not deleted:
        return jsonify(error="Không tìm thấy sinh viên."), 404
    engine.reload()
    return jsonify(ok=True)


@app.post("/api/students/<code>/add-samples")
def api_add_student_samples(code: str):
    """Bổ sung ảnh mẫu (ví dụ trạng thái đeo kính / tháo kính / đổi gọng) cho sinh viên đã đăng ký."""
    code = code.strip()
    existing = get_student(code)
    if not existing:
        return jsonify(error="Không tìm thấy sinh viên."), 404

    data = request.get_json(silent=True) or {}
    images = data.get("images") or []
    if not isinstance(images, list) or len(images) == 0:
        return jsonify(error="Không có ảnh bổ sung nào được gửi lên."), 400

    encodings = []
    for im in images:
        try:
            rgb = engine.decode_base64_image(im, enhance_light=True)
            enc = engine.extract_single_encoding(rgb)
            if enc is not None:
                encodings.append(enc)
        except Exception:
            continue

    if len(encodings) < 1:
        return (
            jsonify(
                error="Không phát hiện khuôn mặt rõ ràng trong ảnh bổ sung."
            ),
            400,
        )

    dup = engine.find_duplicate_face(encodings, exclude_code=code)
    if dup is not None:
        return (
            jsonify(
                error=(
                    f"Khuôn mặt trong ảnh trùng với MSSV khác: {dup['code']} "
                    f"({dup['name']}, d={dup['distance']})."
                )
            ),
            409,
        )

    self_dists = [
        d
        for d in (engine.min_distance_to_student(e, code) for e in encodings)
        if d is not None
    ]
    if self_dists and min(self_dists) > 0.58:
        return (
            jsonify(
                error=(
                    f"Khuôn mặt trong ảnh bổ sung quá khác so với sinh viên {code} "
                    f"(d={min(self_dists)}). Vui lòng nhìn thẳng vào camera và thử lại."
                )
            ),
            400,
        )

    total_samples = append_student_encodings(code, encodings)
    total_vectors = engine.reload()
    return jsonify(
        ok=True,
        added=len(encodings),
        total_samples=total_samples,
        total_vectors=total_vectors,
    )


@app.post("/api/recognize")
def api_recognize():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    class_name = str(data.get("class_name", "")).strip()
    session = str(data.get("session", "Buổi 1")).strip() or "Buổi 1"
    enhance = bool(data.get("enhance", True))
    liveness = bool(data.get("liveness", True))
    mirrored = bool(data.get("mirrored", True))

    if not image_data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400

    try:
        rgb = engine.decode_base64_image(image_data, enhance_light=enhance)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    today = datetime.now().strftime("%Y-%m-%d")
    marked_codes = {
        row["code"]
        for row in get_attendance_logs(
            day=today, session=session, class_name=class_name
        )
    }
    results, width, height = engine.recognize_frame(
        rgb,
        session=session,
        class_name=class_name,
        require_liveness=liveness,
        mirrored=mirrored,
        already_marked_codes=marked_codes,
    )
    for item in results:
        item["new"] = False
        item["marked"] = False
        if item["code"] is not None and not item["wrong_class"]:
            target_class = class_name or item["class_name"]
            if is_attendance_marked(item["code"], session, class_name=target_class):
                item["marked"] = True
            elif item["confirmed"]:
                item["new"] = mark_attendance(
                    item["code"], item["name"], target_class, session
                )
                item["marked"] = True

    return jsonify(
        results=results,
        w=width,
        h=height,
        liveness=liveness,
        confirm_frames=engine.confirm_frames,
    )


@app.post("/api/reset-liveness")
def api_reset_liveness():
    """Đặt lại trạng thái thử thách Active 3D Liveness hiện tại."""
    engine.reset_liveness()
    return jsonify(ok=True)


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

    class_name = request.form.get("class_name", "").strip()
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
            student_class = person.get("class_name", "")
            if class_name and student_class != class_name:
                person["wrong_class"] = True
                person["newly_marked"] = False
                continue
            person["wrong_class"] = False
            target_class = class_name or student_class
            person["newly_marked"] = mark_attendance(
                person["code"], person["name"], target_class, session
            )

    return jsonify(summary)


@app.get("/api/log")
def api_log():
    day = request.args.get("day", datetime.now().strftime("%Y-%m-%d")).strip()
    class_name = request.args.get("class_name", "").strip()
    session = request.args.get("session", "").strip()
    rows = get_attendance_logs(day=day, session=session, class_name=class_name)
    return jsonify(rows=rows)


@app.get("/api/sessions")
def api_sessions():
    day = request.args.get("day", "").strip()
    class_name = request.args.get("class_name", "").strip()
    return jsonify(sessions=list_sessions(day=day, class_name=class_name))


@app.delete("/api/log")
def api_clear_logs():
    class_name = request.args.get("class_name", "").strip()
    deleted = clear_attendance_logs(class_name=class_name)
    with engine._lock:
        engine._streaks.clear()
    return jsonify(ok=True, deleted=deleted)


def _safe_filename_part(value: str) -> str:
    """Loại bỏ ký tự không hợp lệ cho tên file trên Windows/macOS/Linux."""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", value.strip())
    return cleaned.strip("_")


def _safe_sheet_title(value: str) -> str:
    """Chuẩn hóa tên worksheet Excel (tối đa 31 ký tự, bỏ ký tự cấm)."""
    cleaned = re.sub(r'[\[\]:*?/\\]+', "_", value.strip())
    return (cleaned or "DiemDanh")[:31]


@app.get("/export")
def export_excel():
    day = request.args.get("day", datetime.now().strftime("%Y-%m-%d")).strip()
    class_name = request.args.get("class_name", "").strip()
    session = request.args.get("session", "").strip()
    rows = get_attendance_logs(day=day, session=session, class_name=class_name)

    wb = Workbook()
    ws = wb.active
    ws.title = _safe_sheet_title(f"DiemDanh_{class_name}" if class_name else "DiemDanh")

    headers = [
        "STT",
        "Mã SV",
        "Họ tên",
        "Lớp học",
        "Buổi học",
        "Ngày",
        "Giờ điểm danh",
        "Trạng thái",
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="1E40AF", end_color="1E40AF", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    absent_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    absent_font = Font(color="991B1B")
    summary_font = Font(bold=True)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    row_idx = 0
    for r in rows:
        row_idx += 1
        ws.append(
            [
                row_idx,
                r["code"],
                r["name"],
                r["class_name"] or "-",
                r["session"],
                r["day"],
                r["time"],
                "Có mặt",
            ]
        )

    # Khi xuất theo 1 lớp học cụ thể, bổ sung danh sách sinh viên vắng của lớp đó và dòng tổng kết
    if class_name:
        attended_codes = {r["code"] for r in rows}
        class_students = list_students(class_name=class_name)
        absent_students = [s for s in class_students if s["code"] not in attended_codes]
        for s in absent_students:
            row_idx += 1
            ws.append(
                [
                    row_idx,
                    s["code"],
                    s["name"],
                    s["class_name"],
                    session or "-",
                    day,
                    "",
                    "Vắng",
                ]
            )
            excel_row = ws.max_row
            for col_idx in range(1, len(headers) + 1):
                c = ws.cell(row=excel_row, column=col_idx)
                c.fill = absent_fill
                c.font = absent_font

        present_count = len(attended_codes)
        total_count = len(class_students)
        absent_count = len(absent_students)
        ws.append([])
        ws.append(
            [
                "",
                "Tổng kết",
                f"Lớp: {class_name}",
                f"Sĩ số: {total_count}",
                f"Có mặt: {present_count}",
                f"Vắng: {absent_count}",
                "",
                "",
            ]
        )
        for col_idx in range(1, len(headers) + 1):
            ws.cell(row=ws.max_row, column=col_idx).font = summary_font

    col_widths = [6, 15, 28, 16, 18, 14, 16, 14]
    for idx, width in enumerate(col_widths, start=1):
        col_letter = ws.cell(row=1, column=idx).column_letter
        ws.column_dimensions[col_letter].width = width

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    parts = ["diemdanh"]
    if class_name:
        parts.append(_safe_filename_part(class_name))
    parts.append(_safe_filename_part(day))
    if session:
        parts.append(_safe_filename_part(session))
    filename = "_".join(p for p in parts if p) + ".xlsx"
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
    class_name = str(data.get("class_name", "")).strip()
    session = str(data.get("session", "")).strip()

    if not spreadsheet_name:
        return jsonify(error="Vui lòng nhập tên Google Sheet."), 400

    logs = get_attendance_logs(day=day, session=session, class_name=class_name)
    worksheet_title = _safe_sheet_title(
        f"DiemDanh_{class_name}" if class_name else "DiemDanh"
    )
    try:
        count = sync_logs_to_google_sheet(
            spreadsheet_name, logs, worksheet_title=worksheet_title
        )
        return jsonify(ok=True, synced=count)
    except Exception as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    init_db()
    engine.reload()
    app.run(host="127.0.0.1", port=5000, debug=True)
