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


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Lấy tập tên cột hiện có của một bảng SQLite."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {r["name"] for r in rows}


def init_db() -> None:
    """Khởi tạo các bảng nếu chưa tồn tại và nâng cấp schema lớp học an toàn."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS classes (
                name TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS students (
                code TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL DEFAULT '',
                encodings TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance (
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL DEFAULT '',
                session TEXT NOT NULL,
                day TEXT NOT NULL,
                time TEXT NOT NULL,
                PRIMARY KEY (code, class_name, session, day)
            );
            """
        )

        # Migration an toàn cho DB cũ chưa có cột class_name ở bảng students
        student_cols = _table_columns(conn, "students")
        if "class_name" not in student_cols:
            conn.execute(
                "ALTER TABLE students ADD COLUMN class_name TEXT NOT NULL DEFAULT ''"
            )

        # Migration an toàn cho DB cũ chưa có cột class_name ở bảng attendance
        # Tạo lại bảng để cập nhật PRIMARY KEY (code, class_name, session, day)
        att_cols = _table_columns(conn, "attendance")
        if "class_name" not in att_cols:
            conn.executescript(
                """
                CREATE TABLE attendance_new (
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    class_name TEXT NOT NULL DEFAULT '',
                    session TEXT NOT NULL,
                    day TEXT NOT NULL,
                    time TEXT NOT NULL,
                    PRIMARY KEY (code, class_name, session, day)
                );

                INSERT OR IGNORE INTO attendance_new (code, name, class_name, session, day, time)
                SELECT a.code, a.name, COALESCE(s.class_name, ''), a.session, a.day, a.time
                FROM attendance a
                LEFT JOIN students s ON s.code = a.code;

                DROP TABLE attendance;
                ALTER TABLE attendance_new RENAME TO attendance;
                """
            )

        # Đồng bộ các lớp cũ đã có trong students/attendance vào bảng classes
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT OR IGNORE INTO classes (name, created_at)
            SELECT DISTINCT class_name, ? FROM students WHERE TRIM(class_name) != ''
            UNION
            SELECT DISTINCT class_name, ? FROM attendance WHERE TRIM(class_name) != ''
            """,
            (now_str, now_str),
        )


def add_class(name: str) -> bool:
    """Thêm lớp học mới. Trả về True nếu tạo mới, False nếu đã tồn tại."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO classes (name, created_at) VALUES (?, ?)",
            (name, now_str),
        )
        return cur.rowcount == 1


def class_exists(name: str) -> bool:
    """Kiểm tra lớp học đã được tạo chưa."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM classes WHERE name = ?", (name,)
        ).fetchone()
    return row is not None


def delete_class(name: str) -> Tuple[bool, str]:
    """Xóa lớp học nếu chưa có sinh viên nào thuộc lớp đó."""
    with get_conn() as conn:
        cnt_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM students WHERE class_name = ?", (name,)
        ).fetchone()
        cnt = int(cnt_row["cnt"]) if cnt_row else 0
        if cnt > 0:
            return False, f"Lớp '{name}' đang có {cnt} sinh viên, hãy xóa sinh viên trước."
        cur = conn.execute("DELETE FROM classes WHERE name = ?", (name,))
        if cur.rowcount == 0:
            return False, "Không tìm thấy lớp học."
        return True, ""


def list_class_details() -> List[dict]:
    """Lấy danh sách lớp học kèm số sinh viên đã đăng ký."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.name, c.created_at, COUNT(s.code) AS student_count
            FROM classes c
            LEFT JOIN students s ON s.class_name = c.name
            GROUP BY c.name, c.created_at
            ORDER BY c.name ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def upsert_student(
    code: str, name: str, class_name: str, encodings: List[List[float]]
) -> None:
    """Thêm mới hoặc cập nhật thông tin, lớp học và vector đặc trưng của sinh viên."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(encodings)
    with get_conn() as conn:
        if class_name:
            conn.execute(
                "INSERT OR IGNORE INTO classes (name, created_at) VALUES (?, ?)",
                (class_name, now_str),
            )
        conn.execute(
            """
            INSERT INTO students (code, name, class_name, encodings, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(code) DO UPDATE SET
                name = excluded.name,
                class_name = excluded.class_name,
                encodings = excluded.encodings,
                created_at = excluded.created_at
            """,
            (code, name, class_name, payload, now_str),
        )


def get_student(code: str) -> dict | None:
    """Kiểm tra sinh viên theo mã số, trả về dict nếu tồn tại."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT code, name, class_name, created_at FROM students WHERE code = ?",
            (code,),
        ).fetchone()
    return dict(row) if row else None


def append_student_encodings(
    code: str, new_encodings: List[List[float]], max_samples: int = 12
) -> int | None:
    """Bổ sung vector khuôn mặt mới (vd: khi đeo/tháo kính) cho sinh viên hiện có."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT encodings FROM students WHERE code = ?",
            (code,),
        ).fetchone()
        if not row:
            return None
        existing = json.loads(row["encodings"])
        merged = existing + list(new_encodings)
        if len(merged) > max_samples:
            # Giữ lại 4 mẫu nền ban đầu + các mẫu bổ sung mới nhất
            merged = merged[:4] + merged[-(max_samples - 4) :]
        conn.execute(
            "UPDATE students SET encodings = ? WHERE code = ?",
            (json.dumps(merged), code),
        )
    return len(merged)


def list_students(class_name: str = "") -> List[dict]:
    """Lấy danh sách sinh viên (tùy chọn lọc theo lớp học)."""
    with get_conn() as conn:
        if class_name:
            rows = conn.execute(
                """
                SELECT code, name, class_name, encodings, created_at
                FROM students
                WHERE class_name = ?
                ORDER BY code
                """,
                (class_name,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT code, name, class_name, encodings, created_at
                FROM students
                ORDER BY class_name ASC, code ASC
                """
            ).fetchall()
    result = []
    for r in rows:
        encs = json.loads(r["encodings"])
        result.append(
            {
                "code": r["code"],
                "name": r["name"],
                "class_name": r["class_name"],
                "sample_count": len(encs),
                "created_at": r["created_at"],
            }
        )
    return result


def list_classes() -> List[str]:
    """Lấy danh sách các lớp học hiện có."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT name AS class_name FROM classes WHERE TRIM(name) != ''
            UNION
            SELECT DISTINCT class_name FROM students WHERE TRIM(class_name) != ''
            UNION
            SELECT DISTINCT class_name FROM attendance WHERE TRIM(class_name) != ''
            ORDER BY class_name ASC
            """
        ).fetchall()
    return [r["class_name"] for r in rows]


def delete_student(code: str) -> bool:
    """Xóa sinh viên theo mã số. Trả về True nếu có bản ghi bị xóa."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE code = ?", (code,))
        return cur.rowcount > 0


def load_all_encodings() -> Tuple[List[List[float]], List[Tuple[str, str, str]]]:
    """Đọc toàn bộ encoding và thông tin (code, name, class_name) để nạp vào bộ nhớ."""
    known_enc: List[List[float]] = []
    known_info: List[Tuple[str, str, str]] = []
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT code, name, class_name, encodings FROM students"
        ).fetchall()
    for r in rows:
        encs = json.loads(r["encodings"])
        for e in encs:
            known_enc.append(e)
            known_info.append((r["code"], r["name"], r["class_name"]))
    return known_enc, known_info


def is_attendance_marked(code: str, session: str, class_name: str = "") -> bool:
    """Kiểm tra sinh viên đã điểm danh trong lớp, buổi học và ngày hôm nay chưa."""
    day = datetime.now().strftime("%Y-%m-%d")
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT 1 FROM attendance
            WHERE code = ? AND class_name = ? AND session = ? AND day = ?
            """,
            (code, class_name, session, day),
        ).fetchone()
    return row is not None


def mark_attendance(code: str, name: str, class_name: str, session: str) -> bool:
    """Ghi nhận điểm danh theo lớp học, buổi học và ngày. Trả về True nếu là lần đầu."""
    now = datetime.now()
    day = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO attendance (code, name, class_name, session, day, time)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (code, name, class_name, session, day, time_str),
        )
        return cur.rowcount == 1


def get_attendance_logs(
    day: str, session: str = "", class_name: str = ""
) -> List[dict]:
    """Lấy danh sách điểm danh theo ngày và (tùy chọn) theo lớp học, buổi học."""
    clauses = ["day = ?"]
    params: list[str] = [day]
    if class_name:
        clauses.append("class_name = ?")
        params.append(class_name)
    if session:
        clauses.append("session = ?")
        params.append(session)

    where_sql = " AND ".join(clauses)
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT code, name, class_name, session, day, time
            FROM attendance
            WHERE {where_sql}
            ORDER BY class_name ASC, session ASC, time ASC
            """,
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def list_sessions(day: str = "", class_name: str = "") -> List[str]:
    """Lấy danh sách các buổi học đã có dữ liệu điểm danh (tùy chọn lọc theo ngày, lớp)."""
    clauses = []
    params: list[str] = []
    if day:
        clauses.append("day = ?")
        params.append(day)
    if class_name:
        clauses.append("class_name = ?")
        params.append(class_name)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT DISTINCT session FROM attendance {where_sql} ORDER BY session ASC",
            tuple(params),
        ).fetchall()
    return [r["session"] for r in rows]


def clear_attendance_logs(class_name: str = "") -> int:
    """Xóa lịch sử điểm danh (toàn bộ hoặc theo 1 lớp học). Trả về số bản ghi đã xóa."""
    with get_conn() as conn:
        if class_name:
            cur = conn.execute(
                "DELETE FROM attendance WHERE class_name = ?", (class_name,)
            )
        else:
            cur = conn.execute("DELETE FROM attendance")
        return cur.rowcount
