"""Module xử lý ảnh (OpenCV) và phát hiện/nhận dạng khuôn mặt (face_recognition)."""

import base64
import json
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

from database import load_all_encodings


class FaceEngine:
    """Quản lý tiền xử lý ảnh, cache encoding, ảnh trung gian và xác nhận nhiều frame."""

    def __init__(
        self,
        tolerance: float = 0.40,
        max_width: int = 480,
        confirm_frames: int = 2,
        model_config_path: Optional[str] = None,
    ) -> None:
        self.tolerance = tolerance
        self.model_source = "default"
        self.max_width = max_width
        self.confirm_frames = confirm_frames

        self._lock = threading.Lock()
        self._known_enc: List[np.ndarray] = []
        self._known_info: List[Tuple[str, str, str]] = []
        self._streaks: Dict[Tuple[str, str, str], int] = {}
        self._liveness_state: Dict[Tuple[str, str, str], dict] = {}
        self.load_kaggle_config(model_config_path)

    def load_kaggle_config(self, config_path: Optional[str] = None) -> bool:
        """Tự động nạp ngưỡng tối ưu (best_euclidean_threshold) từ model_config.json đã train trên Kaggle."""
        candidates = (
            [config_path]
            if config_path
            else [
                os.path.join("face_attendance_model", "model_config.json"),
                "model_config.json",
            ]
        )
        for path in candidates:
            if path and os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    thr = cfg.get("best_euclidean_threshold")
                    if isinstance(thr, (int, float)) and 0.25 <= float(thr) <= 0.65:
                        # Giữ trần <= 0.40 cho webcam thực tế để tránh nhận nhầm giữa 2 sinh viên khác nhau
                        self.tolerance = round(min(0.40, float(thr)), 4)
                        self.model_source = path
                        return True
                except Exception:
                    continue
        return False

    def reload(self) -> int:
        """Nạp lại toàn bộ vector khuôn mặt từ SQLite vào bộ nhớ."""
        raw_enc, info = load_all_encodings()
        enc_arrays = [np.array(e, dtype=np.float64) for e in raw_enc]
        with self._lock:
            self._known_enc = enc_arrays
            self._known_info = info
        return len(enc_arrays)

    @staticmethod
    def _encode_bgr_to_data_url(bgr: np.ndarray) -> str:
        """Mã hóa ảnh BGR sang data URL JPEG để hiển thị trên web."""
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def preprocess_bgr(
        bgr: np.ndarray,
        max_width: int = 480,
        denoise: bool = True,
        enhance_light: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize, khử nhiễu Gaussian nhẹ và cân bằng sáng CLAHE trên kênh L (LAB)."""
        h, w = bgr.shape[:2]
        if w > max_width:
            new_h = int(h * max_width / w)
            bgr = cv2.resize(bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)

        original_resized = bgr.copy()
        processed = bgr.copy()

        if denoise:
            processed = cv2.GaussianBlur(processed, (3, 3), 0)

        if enhance_light:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            mean_l = float(np.mean(l_ch))
            # Nếu khung hình tối, tự động nâng sáng bằng hiệu chỉnh Gamma mượt trên kênh L trước khi CLAHE
            if mean_l < 115.0:
                gamma = max(0.45, mean_l / 120.0)
                lut = np.array(
                    [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
                    dtype=np.uint8,
                )
                l_ch = cv2.LUT(l_ch, lut)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_ch)
            merged = cv2.merge((l_eq, a_ch, b_ch))
            processed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        return original_resized, processed

    def decode_base64_image(self, data_url: str, enhance_light: bool = True) -> np.ndarray:
        """Giải mã ảnh base64 từ trình duyệt, tiền xử lý bằng OpenCV và trả về RGB."""
        encoded = data_url.split(",")[-1]
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Không thể giải mã dữ liệu ảnh")

        _, processed_bgr = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=True, enhance_light=enhance_light
        )
        return cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

    def extract_single_encoding(self, rgb_img: np.ndarray) -> Optional[List[float]]:
        """Trích xuất vector 128 chiều của khuôn mặt lớn nhất (gần camera nhất)."""
        locs = face_recognition.face_locations(rgb_img, model="hog")
        if not locs:
            return None
        # Nếu có người khác ở phía sau, chọn khuôn mặt có diện tích lớn nhất
        best_box = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        encs = face_recognition.face_encodings(rgb_img, known_face_locations=[best_box])
        if not encs:
            return None
        return encs[0].tolist()

    def assess_face_quality(self, data_url: str) -> dict:
        """
        Kiểm tra chất lượng 1 ảnh chụp đăng ký:
        - Độ sáng trung bình (quá tối < 55, quá sáng > 215)
        - Độ nét theo phương sai Laplacian (mờ < 45)
        - Số khuôn mặt phát hiện được
        """
        encoded = data_url.split(",")[-1]
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Không thể giải mã ảnh")

        orig_bgr, _ = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=False, enhance_light=False
        )
        gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Dùng bản đã CLAHE để kiểm tra có detect được mặt không
        _, enhanced_bgr = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=True, enhance_light=True
        )
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog")

        warnings = []
        if brightness < 30:
            warnings.append("Ảnh quá tối")
        elif brightness > 220:
            warnings.append("Ảnh bị chói/sáng quá")

        if sharpness < 40:
            warnings.append("Ảnh hơi mờ/nhòe")

        if len(locs) == 0:
            warnings.append("Không tìm thấy khuôn mặt")
        elif len(locs) > 1:
            warnings.append(f"Có {len(locs)} người trong khung hình (sẽ lấy mặt lớn nhất)")

        ok = len(locs) >= 1 and 30 <= brightness <= 220 and sharpness >= 40
        return {
            "ok": ok,
            "face_count": len(locs),
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
            "warnings": warnings,
        }

    def _match_encoding(
        self, enc: np.ndarray
    ) -> Tuple[Optional[str], str, str, Optional[float]]:
        """So khớp một vector 128 chiều với dữ liệu đã đăng ký."""
        with self._lock:
            known_enc = list(self._known_enc)
            known_info = list(self._known_info)

        if not known_enc:
            return None, "Unknown", "", None

        distances = face_recognition.face_distance(known_enc, enc)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        if best_dist <= self.tolerance:
            code, name, class_name = known_info[best_idx]
            # Kiểm tra thêm trung bình 2 mẫu gần nhất của cùng sinh viên để tránh khớp nhầm bởi 1 góc ngoại lai
            person_dists = sorted(
                float(d) for d, (c, _, _) in zip(distances, known_info) if c == code
            )
            top2_avg = (
                sum(person_dists[:2]) / 2.0
                if len(person_dists) >= 2
                else person_dists[0]
            )
            if top2_avg <= self.tolerance + 0.03:
                return code, name, class_name, round(best_dist, 3)
        return None, "Unknown", "", round(best_dist, 3)

    def find_duplicate_face(
        self, encodings: List[List[float]], exclude_code: str = ""
    ) -> Optional[dict]:
        """Kiểm tra bộ vector đăng ký mới có trùng khuôn mặt với MSSV khác đã có trong DB không."""
        with self._lock:
            known_enc = list(self._known_enc)
            known_info = list(self._known_info)

        if not known_enc or not encodings:
            return None

        filtered_enc = []
        filtered_info = []
        for enc, info in zip(known_enc, known_info):
            if info[0] != exclude_code:
                filtered_enc.append(enc)
                filtered_info.append(info)

        if not filtered_enc:
            return None

        best_match: Optional[dict] = None
        for raw_enc in encodings:
            vec = np.array(raw_enc, dtype=np.float64)
            distances = face_recognition.face_distance(filtered_enc, vec)
            best_idx = int(np.argmin(distances))
            best_dist = float(distances[best_idx])
            if best_dist <= self.tolerance:
                code, name, class_name = filtered_info[best_idx]
                person_dists = sorted(
                    float(d)
                    for d, (c, _, _) in zip(distances, filtered_info)
                    if c == code
                )
                top2_avg = (
                    sum(person_dists[:2]) / 2.0
                    if len(person_dists) >= 2
                    else person_dists[0]
                )
                if top2_avg <= self.tolerance + 0.03:
                    if best_match is None or best_dist < best_match["distance"]:
                        best_match = {
                            "code": code,
                            "name": name,
                            "class_name": class_name,
                            "distance": round(best_dist, 3),
                        }
        return best_match

    @staticmethod
    def _eye_aspect_ratio(pts: List[Tuple[int, int]]) -> float:
        """Tính chỉ số mở mắt EAR (Eye Aspect Ratio) từ 6 điểm landmarks của 1 mắt."""
        if len(pts) != 6:
            return 0.3
        p = [np.array(pt, dtype=np.float64) for pt in pts]
        v1 = np.linalg.norm(p[1] - p[5])
        v2 = np.linalg.norm(p[2] - p[4])
        h = np.linalg.norm(p[0] - p[3])
        return float((v1 + v2) / (2.0 * h)) if h > 1e-6 else 0.3

    @classmethod
    def _compute_eye_ears(
        cls, landmarks: dict
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Tính EAR riêng từng mắt (trái, phải) và trung bình hai mắt."""
        left = landmarks.get("left_eye")
        right = landmarks.get("right_eye")
        if not left or not right:
            return None, None, None
        l_ear = round(cls._eye_aspect_ratio(left), 3)
        r_ear = round(cls._eye_aspect_ratio(right), 3)
        return l_ear, r_ear, round((l_ear + r_ear) / 2.0, 3)

    @staticmethod
    def _compute_head_pose(landmarks: dict) -> Tuple[Optional[float], Optional[float]]:
        """Tính tỷ lệ yaw và pitch của đầu để kiểm tra độ ổn định (chống lắc ảnh tĩnh)."""
        chin = landmarks.get("chin")
        nose_tip = landmarks.get("nose_tip")
        left_eye = landmarks.get("left_eye")
        right_eye = landmarks.get("right_eye")
        if not (chin and len(chin) >= 17 and nose_tip and left_eye and right_eye):
            return None, None
        nose_x = float(np.mean([p[0] for p in nose_tip]))
        nose_y = float(np.mean([p[1] for p in nose_tip]))
        d_left = max(1.0, nose_x - chin[0][0])
        d_right = max(1.0, chin[16][0] - nose_x)
        yaw_ratio = d_left / d_right
        eye_y = float(np.mean([p[1] for p in (left_eye + right_eye)]))
        chin_y = float(chin[8][1])
        pitch_ratio = (nose_y - eye_y) / max(1.0, chin_y - eye_y)
        return yaw_ratio, pitch_ratio

    def recognize_frame(
        self,
        rgb_img: np.ndarray,
        session: str,
        class_name: str = "",
        require_liveness: bool = True,
    ) -> Tuple[List[dict], int, int]:
        """
        Phát hiện và nhận dạng 1 khuôn mặt chính (lớn nhất) trong khung hình.
        Nếu class_name được chọn và sinh viên thuộc lớp khác, gắn cờ wrong_class=True và không xác nhận điểm danh.
        Nếu require_liveness=True, yêu cầu phát hiện chớp mắt (EAR) để xác nhận người thật.
        """
        locs = face_recognition.face_locations(rgb_img, model="hog")
        results: List[dict] = []

        if not locs:
            # Mất mặt khỏi khung hình -> reset trạng thái liveness của (class_name, session) để chống gian lận
            with self._lock:
                for k in [
                    k for k in self._liveness_state if k[0] == class_name and k[1] == session
                ]:
                    del self._liveness_state[k]
                for k in [
                    k for k in self._streaks if k[0] == class_name and k[1] == session
                ]:
                    del self._streaks[k]
            h, w = rgb_img.shape[:2]
            return results, w, h

        # Chỉ xử lý 1 khuôn mặt lớn nhất (gần camera nhất) để điểm danh 1 người
        best_box = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        encs = face_recognition.face_encodings(rgb_img, known_face_locations=[best_box])
        landmarks_list = face_recognition.face_landmarks(rgb_img, face_locations=[best_box])

        if encs:
            enc = encs[0]
            top, right, bottom, left = best_box
            code, name, student_class, distance = self._match_encoding(enc)
            lm0 = landmarks_list[0] if landmarks_list else None
            left_ear, right_ear, ear = (
                self._compute_eye_ears(lm0) if lm0 else (None, None, None)
            )
            yaw, pitch = self._compute_head_pose(lm0) if lm0 else (None, None)
            cx = (left + right) / 2.0
            cy = (top + bottom) / 2.0
            fw = max(1.0, float(right - left))

            confirmed = False
            blinked = False
            streak = 0
            liveness_phase = "WAIT_OPEN"
            wrong_class = bool(
                code is not None and class_name and student_class != class_name
            )

            if code is not None and not wrong_class:
                key = (class_name, session, code)
                with self._lock:
                    # Nếu đổi sang người khác, xóa trạng thái cũ của người trước
                    for k in [
                        k
                        for k in self._liveness_state
                        if k[0] == class_name and k[1] == session and k != key
                    ]:
                        del self._liveness_state[k]

                    streak = self._streaks.get(key, 0) + 1
                    self._streaks[key] = streak

                    if (
                        require_liveness
                        and ear is not None
                        and left_ear is not None
                        and right_ear is not None
                    ):
                        st = self._liveness_state.setdefault(
                            key,
                            {
                                "phase": "WAIT_OPEN",
                                "stable_frames": 0,
                                "open_ear": ear,
                                "open_left": left_ear,
                                "open_right": right_ear,
                                "min_ear": ear,
                                "min_left": left_ear,
                                "min_right": right_ear,
                                "prev_geom": (cx, cy, fw, yaw, pitch),
                            },
                        )

                        # Chống lắc ảnh tĩnh: nếu khung mặt dịch chuyển hoặc nghiêng/xoay mạnh -> reset trạng thái chớp mắt
                        prev_cx, prev_cy, prev_fw, prev_yaw, prev_pitch = st["prev_geom"]
                        moved = (
                            abs(cx - prev_cx) / fw > 0.06
                            or abs(cy - prev_cy) / fw > 0.06
                            or abs(fw - prev_fw) / fw > 0.06
                        )
                        tilted = (
                            yaw is not None
                            and prev_yaw is not None
                            and (
                                abs(yaw - prev_yaw) > 0.12
                                or abs(pitch - prev_pitch) > 0.07
                            )
                        )
                        st["prev_geom"] = (cx, cy, fw, yaw, pitch)

                        if st["phase"] != "DONE" and (moved or tilted):
                            st["phase"] = "WAIT_OPEN"
                            st["stable_frames"] = 0
                            st["open_ear"] = ear
                            st["open_left"] = left_ear
                            st["open_right"] = right_ear
                            liveness_phase = "HOLD_STILL"
                            blinked = False
                            confirmed = False
                        else:
                            phase = st["phase"]
                            if phase == "WAIT_OPEN":
                                # Pha 1: Cần 2 frame đầu đứng yên & mắt mở (>= 0.14) để lấy nền ổn định
                                if ear >= 0.14:
                                    st["stable_frames"] += 1
                                    if st["stable_frames"] == 1:
                                        st["open_ear"] = ear
                                        st["open_left"] = left_ear
                                        st["open_right"] = right_ear
                                    else:
                                        st["open_ear"] = 0.5 * st["open_ear"] + 0.5 * ear
                                        st["open_left"] = 0.5 * st["open_left"] + 0.5 * left_ear
                                        st["open_right"] = 0.5 * st["open_right"] + 0.5 * right_ear
                                        st["min_ear"] = st["open_ear"]
                                        st["min_left"] = st["open_left"]
                                        st["min_right"] = st["open_right"]
                                        st["phase"] = "WAIT_CLOSE"
                                else:
                                    st["stable_frames"] = 0
                            elif phase == "WAIT_CLOSE":
                                # Pha 2: Cả HAI mắt phải cùng khép đồng bộ khi đầu giữ yên
                                both_ratio = (
                                    left_ear <= st["open_left"] * 0.85
                                    and right_ear <= st["open_right"] * 0.85
                                    and ear <= st["open_ear"] * 0.84
                                )
                                both_drop = (
                                    (st["open_left"] - left_ear) >= 0.025
                                    and (st["open_right"] - right_ear) >= 0.025
                                )
                                if both_ratio or both_drop:
                                    st["min_ear"] = ear
                                    st["min_left"] = left_ear
                                    st["min_right"] = right_ear
                                    st["phase"] = "WAIT_REOPEN"
                                elif ear >= 0.14:
                                    st["open_ear"] = 0.75 * st["open_ear"] + 0.25 * ear
                                    st["open_left"] = 0.75 * st["open_left"] + 0.25 * left_ear
                                    st["open_right"] = 0.75 * st["open_right"] + 0.25 * right_ear
                            elif phase == "WAIT_REOPEN":
                                st["min_ear"] = min(st["min_ear"], ear)
                                st["min_left"] = min(st["min_left"], left_ear)
                                st["min_right"] = min(st["min_right"], right_ear)
                                # Pha 3: Cả hai mắt cùng mở lại gần mức nền ban đầu -> xác nhận người thật
                                both_reopened = (
                                    left_ear >= st["min_left"] + 0.018
                                    and right_ear >= st["min_right"] + 0.018
                                    and ear >= st["open_ear"] * 0.88
                                )
                                if both_reopened:
                                    st["phase"] = "DONE"

                            liveness_phase = st["phase"]
                            blinked = liveness_phase == "DONE"
                            confirmed = blinked
                    else:
                        confirmed = streak >= self.confirm_frames

            results.append(
                {
                    "box": [top, right, bottom, left],
                    "code": code,
                    "name": name,
                    "class_name": student_class,
                    "wrong_class": wrong_class,
                    "distance": distance,
                    "ear": ear,
                    "blinked": blinked,
                    "liveness_phase": liveness_phase,
                    "streak": streak,
                    "confirmed": confirmed,
                }
            )

        h, w = rgb_img.shape[:2]
        return results, w, h

    def check_ekyc_pose(
        self, data_url: str, target_pose: str, mirrored: bool = True
    ) -> dict:
        """
        Kiểm tra khung hình eKYC kiểu app ngân hàng cho 5 góc:
        'straight' (thẳng), 'left' (trái), 'right' (phải), 'up' (ngẩng nhẹ), 'down' (cúi nhẹ).
        Trả về matched=True nếu mặt nằm gọn trong khung Oval, đủ sáng/nét và đúng góc yêu cầu.
        """
        encoded = data_url.split(",")[-1]
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Không thể giải mã ảnh")

        orig_bgr, _ = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=False, enhance_light=False
        )
        gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        _, enhanced_bgr = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=True, enhance_light=True
        )
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        locs = face_recognition.face_locations(rgb, model="hog")

        if not locs:
            return {"matched": False, "message": "Đưa khuôn mặt vào giữa khung Oval"}

        best_box = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        top, right, bottom, left = best_box
        cx = (left + right) / 2.0 / w
        cy = (top + bottom) / 2.0 / h
        face_w_ratio = (right - left) / w

        if face_w_ratio < 0.18:
            return {"matched": False, "message": "Đưa mặt lại gần camera hơn một chút"}
        if not (0.28 <= cx <= 0.72 and 0.20 <= cy <= 0.80):
            return {"matched": False, "message": "Căn chỉnh khuôn mặt vào chính giữa khung Oval"}
        if brightness < 30:
            return {"matched": False, "message": "Ánh sáng quá tối, vui lòng thêm sáng"}
        if brightness > 220:
            return {"matched": False, "message": "Ánh sáng bị chói quá"}
        if sharpness < 35:
            return {"matched": False, "message": "Giữ yên đầu, ảnh đang hơi mờ"}

        lms = face_recognition.face_landmarks(rgb, face_locations=[best_box])
        if not lms:
            return {"matched": False, "message": "Không rõ đường nét khuôn mặt"}

        lm = lms[0]
        chin = lm["chin"]
        nose_tip = lm["nose_tip"]
        left_eye = lm["left_eye"]
        right_eye = lm["right_eye"]

        nose_x = float(np.mean([p[0] for p in nose_tip]))
        nose_y = float(np.mean([p[1] for p in nose_tip]))
        d_left = max(1.0, nose_x - chin[0][0])
        d_right = max(1.0, chin[16][0] - nose_x)
        yaw_ratio = d_left / d_right

        eye_y = float(np.mean([p[1] for p in (left_eye + right_eye)]))
        chin_y = float(chin[8][1])
        pitch_ratio = (nose_y - eye_y) / max(1.0, chin_y - eye_y)

        # Khi ảnh đã lật gương (mirrored=True, giống soi gương):
        # - Quay sang TRÁI -> mũi lệch trái -> d_left nhỏ -> yaw_ratio < 0.78
        # - Quay sang PHẢI -> mũi lệch phải -> d_left lớn -> yaw_ratio > 1.28
        # Khi ảnh chưa lật (mirrored=False): ngược lại.
        matched = False
        msg = "Giữ yên tư thế..."

        if target_pose == "straight":
            matched = 0.76 <= yaw_ratio <= 1.32 and 0.34 <= pitch_ratio <= 0.52
            if not matched:
                msg = "Hãy nhìn THẲNG vào chính giữa camera"
        elif target_pose == "left":
            matched = (yaw_ratio < 0.78) if mirrored else (yaw_ratio > 1.28)
            if not matched:
                msg = "Quay nhẹ mặt sang TRÁI thêm chút nữa"
        elif target_pose == "right":
            matched = (yaw_ratio > 1.28) if mirrored else (yaw_ratio < 0.78)
            if not matched:
                msg = "Quay nhẹ mặt sang PHẢI thêm chút nữa"
        elif target_pose == "up":
            matched = pitch_ratio < 0.34 and 0.72 <= yaw_ratio <= 1.38
            if not matched:
                msg = "Ngẩng nhẹ đầu LÊN trên một chút"

        return {
            "matched": matched,
            "message": "Giữ yên đang chụp..." if matched else msg,
            "yaw": round(yaw_ratio, 2),
            "pitch": round(pitch_ratio, 2),
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
        }

    def inspect_image_pipeline(
        self,
        bgr: np.ndarray,
        denoise: bool = True,
        enhance_light: bool = True,
    ) -> dict:
        """
        Chạy đầy đủ pipeline trên 1 ảnh BGR và trả về ảnh trung gian của từng bước:
        1) Ảnh gốc, 2) Ảnh sau tiền xử lý, 3) Ảnh phát hiện mặt & 68 landmarks, 4) Kết quả nhận dạng.
        """
        t0 = time.perf_counter()
        orig_bgr, prep_bgr = self.preprocess_bgr(
            bgr, max_width=640, denoise=denoise, enhance_light=enhance_light
        )
        rgb = cv2.cvtColor(prep_bgr, cv2.COLOR_BGR2RGB)

        locs = face_recognition.face_locations(rgb, model="hog")
        landmarks_list = face_recognition.face_landmarks(rgb, face_locations=locs)
        encs = face_recognition.face_encodings(rgb, known_face_locations=locs)

        # Bước 3: Vẽ bounding box + 68 điểm landmarks
        detect_vis = prep_bgr.copy()
        for (top, right, bottom, left), lm in zip(locs, landmarks_list):
            cv2.rectangle(detect_vis, (left, top), (right, bottom), (255, 165, 0), 2)
            for pts in lm.values():
                for x, y in pts:
                    cv2.circle(detect_vis, (x, y), 1, (0, 255, 255), -1)

        # Bước 4: Nhận dạng & vẽ nhãn kết quả
        result_vis = prep_bgr.copy()
        faces = []
        for (top, right, bottom, left), enc in zip(locs, encs):
            code, name, student_class, dist = self._match_encoding(enc)
            color = (34, 197, 94) if code else (0, 0, 239)
            label = f"{code} - {name} ({dist})" if code else f"Unknown ({dist})"
            cv2.rectangle(result_vis, (left, top), (right, bottom), color, 2)
            cv2.rectangle(result_vis, (left, max(0, top - 24)), (right, top), color, -1)
            cv2.putText(
                result_vis,
                label,
                (left + 4, max(16, top - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            faces.append(
                {"code": code, "name": name, "class_name": student_class, "distance": dist}
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

        return {
            "steps": {
                "original": self._encode_bgr_to_data_url(orig_bgr),
                "preprocessed": self._encode_bgr_to_data_url(prep_bgr),
                "detection_landmarks": self._encode_bgr_to_data_url(detect_vis),
                "recognition": self._encode_bgr_to_data_url(result_vis),
            },
            "faces": faces,
            "elapsed_ms": round(elapsed_ms, 1),
            "fps": round(fps, 2),
        }

    def process_video_file(self, video_path: str, sample_step: int = 10, max_frames: int = 25) -> dict:
        """Đọc file video, lấy mẫu frame, nhận dạng khuôn mặt và tổng hợp kết quả."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Không thể mở file video đã tải lên.")

        frame_idx = 0
        processed_count = 0
        total_ms = 0.0
        recognized_summary: Dict[str, dict] = {}
        preview_frames: List[str] = []

        try:
            while processed_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_step == 0:
                    info = self.inspect_image_pipeline(frame, denoise=True, enhance_light=True)
                    processed_count += 1
                    total_ms += info["elapsed_ms"]
                    for f in info["faces"]:
                        if f["code"]:
                            entry = recognized_summary.setdefault(
                                f["code"],
                                {
                                    "code": f["code"],
                                    "name": f["name"],
                                    "class_name": f.get("class_name", ""),
                                    "hits": 0,
                                    "best_dist": f["distance"],
                                },
                            )
                            entry["hits"] += 1
                            if f["distance"] is not None and f["distance"] < entry["best_dist"]:
                                entry["best_dist"] = f["distance"]
                    if len(preview_frames) < 4:
                        preview_frames.append(info["steps"]["recognition"])
                frame_idx += 1
        finally:
            cap.release()

        avg_ms = total_ms / processed_count if processed_count else 0.0
        avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        return {
            "sampled_frames": processed_count,
            "avg_ms": round(avg_ms, 1),
            "avg_fps": round(avg_fps, 2),
            "recognized": list(recognized_summary.values()),
            "previews": preview_frames,
        }
