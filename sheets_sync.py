"""Module mở rộng: Đồng bộ nhật ký điểm danh lên Google Sheets."""

import os
from typing import List

CREDENTIALS_FILE = "credentials.json"


def sync_logs_to_google_sheet(
    spreadsheet_name: str,
    logs: List[dict],
    worksheet_title: str = "DiemDanh",
) -> int:
    """
    Ghi danh sách điểm danh lên Google Sheets.
    Yêu cầu có file credentials.json (Service Account) và đã share quyền Editor cho email Service Account.
    """
    if not os.path.exists(CREDENTIALS_FILE):
        raise FileNotFoundError(
            "Chưa có file credentials.json trong thư mục dự án. "
            "Xem hướng dẫn cấu hình Google Sheets trong README.md."
        )

    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError as exc:
        raise ImportError(
            "Chưa cài thư viện gspread hoặc google-auth. "
            "Chạy: pip install gspread google-auth"
        ) from exc

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
    client = gspread.authorize(creds)

    sheet = client.open(spreadsheet_name)
    try:
        ws = sheet.worksheet(worksheet_title)
    except gspread.WorksheetNotFound:
        ws = sheet.add_worksheet(title=worksheet_title, rows=500, cols=6)

    ws.clear()
    rows = [["Mã SV", "Họ tên", "Lớp học", "Buổi học", "Ngày", "Giờ điểm danh"]]
    for item in logs:
        rows.append(
            [
                item["code"],
                item["name"],
                item.get("class_name", ""),
                item["session"],
                item["day"],
                item["time"],
            ]
        )
    ws.update(values=rows, range_name="A1")
    return len(logs)
