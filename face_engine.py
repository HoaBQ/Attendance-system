"""Module xử lý ảnh (OpenCV) và phát hiện/nhận dạng khuôn mặt (face_recognition)."""

import base64
import json
import os
import random
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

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
        self.glasses_tolerance: float = 0.49
        self.single_student_glasses_tolerance: float = 0.465
        self.normal_margin: float = 0.035
        self.glasses_margin: float = 0.09
        self.model_source = "default"
        self.max_width = max_width
        self.confirm_frames = confirm_frames

        self._lock = threading.Lock()
        self._known_enc: List[np.ndarray] = []
        self._known_info: List[Tuple[str, str, str]] = []
        self._streaks: Dict[Tuple[str, str, str], int] = {}

        # Trạng thái thử thách Active 3D Liveness (quay đầu ngẫu nhiên + há miệng + độ phẳng 2D)
        self._active_challenge: Optional[dict] = None
        self.liveness_timeout_sec: float = 12.0

        self.load_kaggle_config(model_config_path)

    def load_kaggle_config(self, config_path: Optional[str] = None) -> bool:
        """Tự động nạp ngưỡng tối ưu từ model_config.json."""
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
                        # Giữ khoảng [0.40, 0.42] tối ưu thực tế cho webcam laptop (tránh rớt nhận dạng khi đổi góc nhẹ)
                        self.tolerance = round(min(0.42, max(0.40, float(thr) + 0.03)), 4)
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
            # Đo độ sáng ưu tiên vùng trung tâm (vị trí khuôn mặt) để chống sai lệch do nền quá tối/quá sáng
            lh, lw = l_ch.shape[:2]
            center_l = l_ch[lh // 4 : (3 * lh) // 4, lw // 4 : (3 * lw) // 4]
            mean_l = float(np.mean(center_l)) if center_l.size else float(np.mean(l_ch))

            # Hiệu chỉnh Adaptive Gamma 2 chiều: kéo sáng ảnh quá tối (<115) & nén chói ảnh quá sáng (>165)
            gamma = 1.0
            if mean_l < 115.0 or mean_l > 165.0:
                safe_l = max(12.0, min(245.0, mean_l))
                target_l = 135.0
                gamma = float(np.log(target_l / 255.0) / np.log(safe_l / 255.0))
                gamma = max(0.42, min(2.20, gamma))

            if abs(gamma - 1.0) > 0.05:
                lut = np.array(
                    [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
                    dtype=np.uint8,
                )
                l_ch = cv2.LUT(l_ch, lut)

            # Cân bằng tương phản cục bộ bằng CLAHE (hữu ích khi ngược sáng / bóng đổ nửa mặt)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_ch)
            merged = cv2.merge((l_eq, a_ch, b_ch))
            processed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        return original_resized, processed

    def decode_base64_pair(
        self, data_url: str, enhance_light: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Giải mã ảnh base64 thành cặp (raw_rgb chưa blur/CLAHE, processed_rgb đã tiền xử lý)."""
        encoded = data_url.split(",")[-1]
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Không thể giải mã dữ liệu ảnh")

        orig_bgr, processed_bgr = self.preprocess_bgr(
            bgr, max_width=self.max_width, denoise=True, enhance_light=enhance_light
        )
        return (
            cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB),
        )

    def decode_base64_image(self, data_url: str, enhance_light: bool = True) -> np.ndarray:
        """Giải mã ảnh base64 từ trình duyệt, tiền xử lý bằng OpenCV và trả về RGB."""
        _, processed_rgb = self.decode_base64_pair(data_url, enhance_light=enhance_light)
        return processed_rgb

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
        code, name, class_name = known_info[best_idx]
        other_dists = [
            float(d) for d, (c, _, _) in zip(distances, known_info) if c != code
        ]

        if best_dist <= self.tolerance:
            # Tầng 1: Ngưỡng chuẩn kèm kiểm tra margin tối thiểu 0.035 so với SV khác gần nhất
            if not other_dists or (min(other_dists) - best_dist) >= self.normal_margin:
                return code, name, class_name, round(best_dist, 3)
        elif best_dist <= self.glasses_tolerance:
            # Tầng 2 (vùng đệm kính mắt): chỉ chấp nhận nếu tách biệt rất rõ (>= 0.09) với SV khác
            if other_dists:
                if (min(other_dists) - best_dist) >= self.glasses_margin:
                    return code, name, class_name, round(best_dist, 3)
            elif best_dist <= self.single_student_glasses_tolerance:
                return code, name, class_name, round(best_dist, 3)

        return None, "Unknown", "", round(best_dist, 3)

    def min_distance_to_student(
        self, enc: List[float], code: str
    ) -> Optional[float]:
        """Tính khoảng cách Euclidean nhỏ nhất từ 1 vector tới các mẫu hiện có của sinh viên `code`."""
        with self._lock:
            student_encs = [
                e for e, info in zip(self._known_enc, self._known_info) if info[0] == code
            ]
        if not student_encs:
            return None
        dists = face_recognition.face_distance(
            student_encs, np.array(enc, dtype=np.float64)
        )
        return round(float(np.min(dists)), 3)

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
    def _extract_liveness_features(lm: dict) -> dict:
        """Trích xuất góc quay yaw, điểm neo mặt phẳng và điểm mũi 3D."""
        chin = lm["chin"]
        nose_bridge = lm["nose_bridge"]
        nose_tip = lm["nose_tip"]
        left_eye = lm["left_eye"]
        right_eye = lm["right_eye"]
        left_eyebrow = lm["left_eyebrow"]
        right_eyebrow = lm["right_eyebrow"]

        nose_x = float(np.mean([p[0] for p in nose_tip]))
        d_left = max(1.0, nose_x - chin[0][0])
        d_right = max(1.0, chin[16][0] - nose_x)
        yaw = float(d_left / d_right)

        anchor_list = (
            list(left_eye)
            + list(right_eye)
            + list(left_eyebrow)
            + list(right_eyebrow)
            + [chin[i] for i in (0, 2, 4, 8, 12, 14, 16)]
        )
        anchor_pts = np.array(anchor_list, dtype=np.float32)
        nose_pts = np.array(list(nose_bridge) + list(nose_tip), dtype=np.float32)

        left_eye_c = np.mean(np.array(left_eye, dtype=np.float64), axis=0)
        right_eye_c = np.mean(np.array(right_eye, dtype=np.float64), axis=0)
        inter_ocular = float(max(1.0, np.linalg.norm(right_eye_c - left_eye_c)))

        return {
            "yaw": yaw,
            "anchor_pts": anchor_pts,
            "nose_pts": nose_pts,
            "inter_ocular": inter_ocular,
        }

    @staticmethod
    def _compute_3d_parallax(
        base_anchor: np.ndarray,
        base_nose: np.ndarray,
        cur_anchor: np.ndarray,
        cur_nose: np.ndarray,
        inter_ocular: float,
    ) -> float:
        """Tính độ lệch 3D (parallax) của sống mũi so với phép biến đổi phẳng Homography 2D."""
        h_mat, _ = cv2.findHomography(base_anchor, cur_anchor, cv2.RANSAC, 3.0)
        if h_mat is None:
            m_mat, _ = cv2.estimateAffine2D(base_anchor, cur_anchor, method=cv2.RANSAC)
            if m_mat is None:
                return 0.0
            pred_nose = (base_nose @ m_mat[:, :2].T) + m_mat[:, 2]
        else:
            pred_nose = cv2.perspectiveTransform(
                base_nose.reshape(-1, 1, 2), h_mat
            ).reshape(-1, 2)
        return float(
            np.mean(np.linalg.norm(cur_nose - pred_nose, axis=1))
            / max(1.0, inter_ocular)
        )

    @staticmethod
    def _liveness_action_text(action: str) -> str:
        labels = {
            "turn_left": "Quay nhẹ đầu sang TRÁI",
            "turn_right": "Quay nhẹ đầu sang PHẢI",
        }
        return labels.get(action, "Giữ yên khuôn mặt")

    def reset_liveness(self) -> None:
        """Xóa trạng thái thử thách Active 3D Liveness hiện tại."""
        with self._lock:
            self._active_challenge = None

    def recognize_frame(
        self,
        rgb_img: np.ndarray,
        session: str,
        class_name: str = "",
        require_liveness: bool = True,
        mirrored: bool = True,
        already_marked_codes: Optional[Set[str]] = None,
    ) -> Tuple[List[dict], int, int]:
        """
        Phát hiện và nhận dạng 1 khuôn mặt chính (lớn nhất) trong khung hình.
        - Nếu class_name được chọn và sinh viên thuộc lớp khác -> wrong_class=True.
        - Nếu require_liveness=True -> thực hiện thử thách Active 3D (quay đầu ngẫu nhiên + há miệng + kiểm tra 3D parallax).
        """
        locs = face_recognition.face_locations(rgb_img, model="hog")
        results: List[dict] = []
        now = time.monotonic()

        if not locs:
            with self._lock:
                for k in [
                    k for k in self._streaks if k[0] == class_name and k[1] == session
                ]:
                    del self._streaks[k]
                if (
                    self._active_challenge is not None
                    and now - self._active_challenge["last_seen"] > 2.5
                ):
                    self._active_challenge = None
            h, w = rgb_img.shape[:2]
            return results, w, h

        best_box = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        encs = face_recognition.face_encodings(rgb_img, known_face_locations=[best_box])

        if encs:
            enc = encs[0]
            top, right, bottom, left = best_box
            code, name, student_class, distance = self._match_encoding(enc)
            confirmed = False
            streak = 0
            wrong_class = bool(
                code is not None and class_name and student_class != class_name
            )
            liveness_info: Optional[dict] = None
            marked_set = already_marked_codes or set()

            if not require_liveness:
                with self._lock:
                    self._active_challenge = None
                    if code is not None and not wrong_class:
                        key = (class_name, session, code)
                        for k in [
                            k
                            for k in self._streaks
                            if k[0] == class_name and k[1] == session and k != key
                        ]:
                            del self._streaks[k]
                        streak = self._streaks.get(key, 0) + 1
                        self._streaks[key] = streak
                        confirmed = streak >= self.confirm_frames
            else:
                if code is not None and not wrong_class and code in marked_set:
                    with self._lock:
                        if (
                            self._active_challenge is not None
                            and self._active_challenge["code"] == code
                        ):
                            self._active_challenge = None
                elif not wrong_class:
                    lms = face_recognition.face_landmarks(
                        rgb_img, face_locations=[best_box]
                    )
                    feats = self._extract_liveness_features(lms[0]) if lms else None

                    with self._lock:
                        ch = self._active_challenge
                        if ch is not None and (
                            ch["class_name"] != class_name
                            or ch["session"] != session
                            or (now - ch["created_at"] > self.liveness_timeout_sec)
                        ):
                            ch = None
                            self._active_challenge = None

                        if ch is not None:
                            if code is not None and code != ch["code"]:
                                self._active_challenge = None
                                liveness_info = {
                                    "active": True,
                                    "step_index": 0,
                                    "total_steps": len(ch["steps"]),
                                    "current_action": "mismatch",
                                    "instruction": "Phát hiện đổi người trong lúc xác thực!",
                                    "remaining_sec": 0.0,
                                    "flat_warning": True,
                                }
                            else:
                                same_dist = float(np.linalg.norm(enc - ch["base_enc"]))
                                if code != ch["code"] and same_dist > self.tolerance + 0.14:
                                    ch["mismatch_hits"] += 1
                                    if ch["mismatch_hits"] > 3:
                                        self._active_challenge = None
                                    code = ch["code"]
                                    name = ch["name"]
                                    student_class = ch["student_class"]
                                    rem = max(
                                        0.0,
                                        self.liveness_timeout_sec
                                        - (now - ch["created_at"]),
                                    )
                                    act = ch["steps"][ch["step_index"]]
                                    liveness_info = {
                                        "active": True,
                                        "step_index": ch["step_index"],
                                        "total_steps": len(ch["steps"]),
                                        "current_action": act,
                                        "instruction": f"Bước {ch['step_index'] + 1}/{len(ch['steps'])}: {self._liveness_action_text(act)}",
                                        "remaining_sec": round(rem, 1),
                                        "flat_warning": False,
                                    }
                                else:
                                    ch["mismatch_hits"] = 0
                                    ch["last_seen"] = now
                                    code = ch["code"]
                                    name = ch["name"]
                                    student_class = ch["student_class"]
                                    flat_warning = False

                                    if feats is not None:
                                        act = ch["steps"][ch["step_index"]]
                                        step_passed = False

                                        if act in ("turn_left", "turn_right"):
                                            yaw = feats["yaw"]
                                            yaw_ok = (
                                                (yaw < 0.76)
                                                if mirrored
                                                else (yaw > 1.32)
                                            ) if act == "turn_left" else (
                                                (yaw > 1.32)
                                                if mirrored
                                                else (yaw < 0.76)
                                            )
                                            yaw_delta_ok = (
                                                abs(yaw - ch["base_yaw"]) >= 0.20
                                            )
                                            parallax = self._compute_3d_parallax(
                                                ch["base_anchor"],
                                                ch["base_nose"],
                                                feats["anchor_pts"],
                                                feats["nose_pts"],
                                                feats["inter_ocular"],
                                            )
                                            if yaw_ok and yaw_delta_ok:
                                                if parallax >= 0.045:
                                                    step_passed = True
                                                else:
                                                    ch["flat_hits"] += 1
                                                    if ch["flat_hits"] >= 3:
                                                        flat_warning = True

                                        if step_passed:
                                            ch["step_index"] += 1
                                            ch["flat_hits"] = 0

                                        if ch["step_index"] >= len(ch["steps"]):
                                            confirmed = True
                                            self._active_challenge = None
                                            liveness_info = {
                                                "active": False,
                                                "passed": True,
                                                "step_index": len(ch["steps"]),
                                                "total_steps": len(ch["steps"]),
                                                "current_action": "done",
                                                "instruction": "Xác thực 3D thành công!",
                                                "remaining_sec": 0.0,
                                                "flat_warning": False,
                                            }
                                        else:
                                            next_act = ch["steps"][ch["step_index"]]
                                            rem = max(
                                                0.0,
                                                self.liveness_timeout_sec
                                                - (now - ch["created_at"]),
                                            )
                                            instr = (
                                                "Phát hiện bề mặt phẳng 2D (nghi ảnh/điện thoại nghiêng)!"
                                                if flat_warning
                                                else f"Bước {ch['step_index'] + 1}/{len(ch['steps'])}: {self._liveness_action_text(next_act)}"
                                            )
                                            liveness_info = {
                                                "active": True,
                                                "step_index": ch["step_index"],
                                                "total_steps": len(ch["steps"]),
                                                "current_action": next_act,
                                                "instruction": instr,
                                                "remaining_sec": round(rem, 1),
                                                "flat_warning": flat_warning,
                                            }
                        elif code is not None and feats is not None:
                            is_straight = 0.72 <= feats["yaw"] <= 1.38
                            if is_straight:
                                steps = ["turn_left", "turn_right"]
                                random.shuffle(steps)
                                ch_new = {
                                    "code": code,
                                    "name": name,
                                    "student_class": student_class,
                                    "class_name": class_name,
                                    "session": session,
                                    "base_enc": enc,
                                    "base_yaw": feats["yaw"],
                                    "base_anchor": feats["anchor_pts"],
                                    "base_nose": feats["nose_pts"],
                                    "steps": steps,
                                    "step_index": 0,
                                    "flat_hits": 0,
                                    "mismatch_hits": 0,
                                    "created_at": now,
                                    "last_seen": now,
                                }
                                self._active_challenge = ch_new
                                first_act = steps[0]
                                liveness_info = {
                                    "active": True,
                                    "step_index": 0,
                                    "total_steps": len(steps),
                                    "current_action": first_act,
                                    "instruction": f"Bước 1/{len(steps)}: {self._liveness_action_text(first_act)}",
                                    "remaining_sec": self.liveness_timeout_sec,
                                    "flat_warning": False,
                                }
                            else:
                                liveness_info = {
                                    "active": True,
                                    "step_index": 0,
                                    "total_steps": 2,
                                    "current_action": "baseline",
                                    "instruction": "Nhìn THẲNG vào camera để bắt đầu xác thực 3D",
                                    "remaining_sec": self.liveness_timeout_sec,
                                    "flat_warning": False,
                                }

            results.append(
                {
                    "box": [top, right, bottom, left],
                    "code": code,
                    "name": name,
                    "class_name": student_class,
                    "wrong_class": wrong_class,
                    "distance": distance,
                    "streak": streak,
                    "confirmed": confirmed,
                    "liveness": liveness_info,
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
