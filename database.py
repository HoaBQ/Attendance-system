"""Quản lý cơ sở dữ liệu SQLite cho hệ thống điểm danh khuôn mặt."""

import json
import sqlite3
from datetime import datetime
from typing import List, Tuple

DB_PATH = "attendance.db"


def get_conn() -> sqlite3.Connection:
    """Mở kết nối SQLite với row_factory dạng dict-like."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Khởi tạo các bảng nếu chưa tồn tại."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                code TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                encodings TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance (
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                session TEXT NOT NULL,
                day TEXT NOT NULL,
                time TEXT NOT NULL,
                PRIMARY KEY (code, session, day)
            );
            """
        )


def upsert_student(code: str, name: str, encodings: List[List[float]]) -> None:
    """Thêm mới hoặc cập nhật thông tin và vector đặc trưng của sinh viên."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(encodings)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO students (code, name, encodings, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(code) DO UPDATE SET
                name = excluded.name,
                encodings = excluded.encodings,
                created_at = excluded.created_at
            """,
            (code, name, payload, now_str),
        )


def get_student(code: str) -> dict | None:
    """Kiểm tra sinh viên theo mã số, trả về dict nếu tồn tại."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT code, name, created_at FROM students WHERE code = ?", (code,)
        ).fetchone()
    return dict(row) if row else None


def list_students() -> List[dict]:
    """Lấy danh sách sinh viên (không trả về toàn bộ vector encoding)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT code, name, encodings, created_at FROM students ORDER BY code"
        ).fetchall()
    result = []
    for r in rows:
        encs = json.loads(r["encodings"])
        result.append(
            {
                "code": r["code"],
                "name": r["name"],
                "sample_count": len(encs),
                "created_at": r["created_at"],
            }
        )
    return result


def delete_student(code: str) -> bool:
    """Xóa sinh viên theo mã số. Trả về True nếu có bản ghi bị xóa."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE code = ?", (code,))
        return cur.rowcount > 0


def load_all_encodings() -> Tuple[List[List[float]], List[Tuple[str, str]]]:
    """Đọc toàn bộ encoding và thông tin (code, name) để nạp vào bộ nhớ."""
    known_enc: List[List[float]] = []
    known_info: List[Tuple[str, str]] = []
    with get_conn() as conn:
        rows = conn.execute("SELECT code, name, encodings FROM students").fetchall()
    for r in rows:
        encs = json.loads(r["encodings"])
        for e in encs:
            known_enc.append(e)
            known_info.append((r["code"], r["name"]))
    return known_enc, known_info


def is_attendance_marked(code: str, session: str) -> bool:
    """Kiểm tra sinh viên đã điểm danh trong buổi học và ngày hôm nay chưa."""
    day = datetime.now().strftime("%Y-%m-%d")
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM attendance WHERE code = ? AND session = ? AND day = ?",
            (code, session, day),
        ).fetchone()
    return row is not None


def mark_attendance(code: str, name: str, session: str) -> bool:
    """Ghi nhận điểm danh theo buổi học và ngày. Trả về True nếu là lần đầu."""
    now = datetime.now()
    day = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO attendance (code, name, session, day, time) VALUES (?, ?, ?, ?, ?)",
            (code, name, session, day, time_str),
        )
        return cur.rowcount == 1


def get_attendance_logs(day: str, session: str = "") -> List[dict]:
    """Lấy danh sách điểm danh theo ngày và (tùy chọn) theo buổi học."""
    with get_conn() as conn:
        if session:
            rows = conn.execute(
                """
                SELECT code, name, session, day, time
                FROM attendance
                WHERE day = ? AND session = ?
                ORDER BY time ASC
                """,
                (day, session),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT code, name, session, day, time
                FROM attendance
                WHERE day = ?
                ORDER BY session ASC, time ASC
                """,
                (day,),
            ).fetchall()
    return [dict(r) for r in rows]


def list_sessions(day: str = "") -> List[str]:
    """Lấy danh sách các buổi học đã có dữ liệu điểm danh (tùy chọn lọc theo ngày)."""
    with get_conn() as conn:
        if day:
            rows = conn.execute(
                "SELECT DISTINCT session FROM attendance WHERE day = ? ORDER BY session ASC",
                (day,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT session FROM attendance ORDER BY session ASC"
            ).fetchall()
    return [r["session"] for r in rows]


def clear_attendance_logs() -> int:
    """Xóa toàn bộ lịch sử điểm danh đã lưu. Trả về số bản ghi đã xóa."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM attendance")
        return cur.rowcount
