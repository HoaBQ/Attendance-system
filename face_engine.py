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
        self._dnn_lock = threading.Lock()
        self._known_enc: List[np.ndarray] = []
        self._known_info: List[Tuple[str, str, str]] = []
        self._streaks: Dict[Tuple[str, str, str], int] = {}

        # Mô hình Anti-Spoofing ONNX (OpenCV DNN) được train từ Kaggle v2
        self._spoof_net = None
        self._spoof_input_size = 128
        self._spoof_threshold = 0.45

        self.load_kaggle_config(model_config_path)

    def load_kaggle_config(self, config_path: Optional[str] = None) -> bool:
        """Tự động nạp ngưỡng tối ưu và model Anti-Spoof ONNX từ model_config.json."""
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
                    base_dir = os.path.dirname(path) or "."
                    loaded_any = False

                    thr = cfg.get("best_euclidean_threshold")
                    if isinstance(thr, (int, float)) and 0.25 <= float(thr) <= 0.65:
                        # Giữ khoảng [0.40, 0.42] tối ưu thực tế cho webcam laptop (tránh rớt nhận dạng khi đổi góc nhẹ)
                        self.tolerance = round(min(0.42, max(0.40, float(thr) + 0.03)), 4)
                        self.model_source = path
                        loaded_any = True

                    spoof_cfg = cfg.get("anti_spoof_model")
                    if isinstance(spoof_cfg, dict) and spoof_cfg.get("file"):
                        spoof_path = os.path.join(base_dir, spoof_cfg["file"])
                        if os.path.isfile(spoof_path):
                            self._spoof_net = cv2.dnn.readNetFromONNX(spoof_path)
                            self._spoof_input_size = int(spoof_cfg.get("input_size", 128))
                            # Ngưỡng kiểm tra ở Pha 1 (mặt nhìn thẳng) trước khi vào thử thách quay đầu 3D
                            cfg_thr = float(spoof_cfg.get("real_threshold", 0.45))
                            self._spoof_threshold = round(min(0.45, max(0.30, cfg_thr)), 3)
                            loaded_any = True

                    if loaded_any:
                        return True
                except Exception:
                    continue
        return False

    @staticmethod
    def _softmax_class1(logits: np.ndarray) -> float:
        """Tính xác suất lớp dương (index=1) bằng softmax ổn định số học."""
        arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            return 0.5
        shifted = arr - np.max(arr)
        exps = np.exp(shifted)
        return float(exps[1] / np.sum(exps))

    def _run_spoof_net(self, rgb_patch: np.ndarray) -> float:
        """Chạy 1 lượt inference anti_spoof_cnn.onnx trên ảnh RGB chưa qua blur/CLAHE."""
        resized = cv2.resize(
            rgb_patch,
            (self._spoof_input_size, self._spoof_input_size),
            interpolation=cv2.INTER_AREA,
        )
        blob = (
            np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[np.newaxis, ...]
        )
        with self._dnn_lock:
            self._spoof_net.setInput(blob)
            logits = self._spoof_net.forward()
        return self._softmax_class1(logits)

    def _predict_real_prob(
        self, rgb_img: np.ndarray, face_box: Tuple[int, int, int, int]
    ) -> Optional[float]:
        """Dự đoán xác suất khuôn mặt người thật (Real) bằng anti_spoof_cnn.onnx trên ảnh gốc (crop vuông vùng mặt + toàn khung)."""
        if self._spoof_net is None or rgb_img is None or rgb_img.size == 0:
            return None

        h, w = rgb_img.shape[:2]
        top, right, bottom, left = face_box
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        side = int(round(max(right - left, bottom - top) * 1.7))
        half = max(16, side // 2)
        x1 = max(0, int(round(cx)) - half)
        y1 = max(0, int(round(cy)) - half)
        x2 = min(w, int(round(cx)) + half)
        y2 = min(h, int(round(cy)) + half)

        probs = [self._run_spoof_net(rgb_img)]
        if x2 - x1 >= 24 and y2 - y1 >= 24:
            probs.append(self._run_spoof_net(rgb_img[y1:y2, x1:x2]))
        # Lấy trung bình (toàn khung + vùng mặt) để viền điện thoại/màn hình ở khung rộng vẫn kéo điểm spoof xuống
        return round(sum(probs) / len(probs), 3)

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
        if best_dist <= self.tolerance:
            code, name, class_name = known_info[best_idx]
            # Kiểm tra khoảng cách an toàn (margin) so với sinh viên KHÁC gần nhất để tránh khớp nhầm
            other_dists = [
                float(d) for d, (c, _, _) in zip(distances, known_info) if c != code
            ]
            if not other_dists or (min(other_dists) - best_dist) >= 0.035:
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

    def recognize_frame(
        self,
        rgb_img: np.ndarray,
        session: str,
        class_name: str = "",
        raw_rgb: Optional[np.ndarray] = None,
        require_anti_spoof: bool = True,
    ) -> Tuple[List[dict], int, int]:
        """
        Phát hiện và nhận dạng 1 khuôn mặt chính (lớn nhất) trong khung hình.
        - Nếu class_name được chọn và sinh viên thuộc lớp khác -> wrong_class=True.
        - Nếu require_anti_spoof=True -> kiểm tra Anti-Spoof AI trên ảnh gốc trước khi xác nhận.
        """
        locs = face_recognition.face_locations(rgb_img, model="hog")
        results: List[dict] = []

        if not locs:
            with self._lock:
                for k in [
                    k for k in self._streaks if k[0] == class_name and k[1] == session
                ]:
                    del self._streaks[k]
            h, w = rgb_img.shape[:2]
            return results, w, h

        # Chỉ xử lý 1 khuôn mặt lớn nhất (gần camera nhất) để điểm danh 1 người
        best_box = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        encs = face_recognition.face_encodings(rgb_img, known_face_locations=[best_box])

        if encs:
            enc = encs[0]
            top, right, bottom, left = best_box
            code, name, student_class, distance = self._match_encoding(enc)
            spoof_input = raw_rgb if raw_rgb is not None else rgb_img
            real_prob = self._predict_real_prob(spoof_input, best_box)
            is_spoof = bool(
                require_anti_spoof
                and real_prob is not None
                and real_prob < self._spoof_threshold
            )

            confirmed = False
            streak = 0
            wrong_class = bool(
                code is not None and class_name and student_class != class_name
            )

            if code is not None and not wrong_class:
                key = (class_name, session, code)
                with self._lock:
                    if is_spoof:
                        self._streaks.pop(key, None)
                        streak = 0
                        confirmed = False
                    else:
                        for k in [
                            k
                            for k in self._streaks
                            if k[0] == class_name and k[1] == session and k != key
                        ]:
                            del self._streaks[k]
                        streak = self._streaks.get(key, 0) + 1
                        self._streaks[key] = streak
                        confirmed = streak >= self.confirm_frames

            results.append(
                {
                    "box": [top, right, bottom, left],
                    "code": code,
                    "name": name,
                    "class_name": student_class,
                    "wrong_class": wrong_class,
                    "distance": distance,
                    "real_prob": real_prob,
                    "is_spoof": is_spoof,
                    "streak": streak,
                    "confirmed": confirmed,
                }
            )

        h, w = rgb_img.shape[:2]
        return results, w, h

    @staticmethod
    def _skin_mean_rgb(
        raw_rgb: np.ndarray, face_box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Tính trung bình kênh màu (R, G, B) trên vùng da mặt trung tâm (60% rộng x 65% cao)."""
        h, w = raw_rgb.shape[:2]
        top, right, bottom, left = face_box
        bw = max(1, right - left)
        bh = max(1, bottom - top)
        x1 = max(0, int(round(left + bw * 0.20)))
        x2 = min(w, int(round(right - bw * 0.20)))
        y1 = max(0, int(round(top + bh * 0.15)))
        y2 = min(h, int(round(bottom - bh * 0.20)))
        patch = raw_rgb[y1:y2, x1:x2]
        if patch.size == 0:
            patch = raw_rgb[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
        return patch.reshape(-1, 3).mean(axis=0).astype(np.float64)

    @staticmethod
    def _border_mean_rgb(
        raw_rgb: np.ndarray, face_box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Tính trung bình (R, G, B) vùng nền xung quanh ngoài khung mặt để khử trôi AWB của webcam."""
        h, w = raw_rgb.shape[:2]
        top, right, bottom, left = face_box
        mask = np.ones((h, w), dtype=bool)
        pad_x = max(10, int((right - left) * 0.25))
        pad_y = max(10, int((bottom - top) * 0.25))
        y1 = max(0, top - pad_y)
        y2 = min(h, bottom + pad_y)
        x1 = max(0, left - pad_x)
        x2 = min(w, right + pad_x)
        mask[y1:y2, x1:x2] = False
        bg_pixels = raw_rgb[mask]
        if bg_pixels.size == 0:
            return np.zeros(3, dtype=np.float64)
        return bg_pixels.reshape(-1, 3).mean(axis=0).astype(np.float64)

    def verify_flash_liveness(
        self,
        base_data_url: str,
        flash1_data_url: str,
        flash2_data_url: str,
        color1: str,
        color2: str,
        class_name: str = "",
        enhance_light: bool = True,
        require_anti_spoof: bool = True,
    ) -> dict:
        """
        Xác thực người thật kết hợp 2 tầng:
        1) Phản xạ ánh sáng màn hình có khử trôi AWB nền (Inverse-Square Law: mặt gần màn hình phản xạ mạnh hơn nền)
           + kiểm tra tỉ số tương đối trên độ sáng nền của mặt (chặn màn hình điện thoại tự phát sáng & kính phản gương).
        2) Kết hợp Anti-Spoof AI (anti_spoof_cnn.onnx) trên khung base gốc (nếu require_anti_spoof=True).
        """
        color_to_idx = {"red": 0, "green": 1, "blue": 2}
        if color1 not in color_to_idx or color2 not in color_to_idx or color1 == color2:
            raise ValueError("Cặp màu flash không hợp lệ (cần 2 màu khác nhau trong red/green/blue).")

        c1 = color_to_idx[color1]
        c2 = color_to_idx[color2]

        raw_base, proc_base = self.decode_base64_pair(base_data_url, enhance_light=enhance_light)
        raw_f1, proc_f1 = self.decode_base64_pair(flash1_data_url, enhance_light=enhance_light)
        raw_f2, proc_f2 = self.decode_base64_pair(flash2_data_url, enhance_light=enhance_light)

        def _largest_face(img_rgb: np.ndarray):
            locs = face_recognition.face_locations(img_rgb, model="hog")
            if not locs:
                return None
            return max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))

        box0 = _largest_face(proc_base)
        if not box0:
            return {
                "ok": False,
                "reason": "Không thấy rõ khuôn mặt trong khung Oval ở bước chuẩn bị. Hãy nhìn thẳng vào giữa khung.",
            }
        # Khi đèn màu Đỏ/Xanh chiếu mạnh, HOG có thể bỏ sót 1 frame màu -> dùng lại box0 nếu đã bắt chuẩn mặt ở base
        box1 = _largest_face(proc_f1) or box0
        box2 = _largest_face(proc_f2) or box0

        # Kiểm tra độ ổn định vị trí mặt giữa 3 frame (tránh giật/tráo khung hình)
        fw0 = max(1.0, float(box0[1] - box0[3]))
        cx0 = (box0[3] + box0[1]) / 2.0
        cy0 = (box0[0] + box0[2]) / 2.0
        for bx in (box1, box2):
            cx = (bx[3] + bx[1]) / 2.0
            cy = (bx[0] + bx[2]) / 2.0
            if abs(cx - cx0) / fw0 > 0.25 or abs(cy - cy0) / fw0 > 0.25:
                return {
                    "ok": False,
                    "reason": "Khuôn mặt dịch chuyển quá mạnh lúc nháy sáng. Hãy giữ yên đầu khoảng 1 giây.",
                }

        encs0 = face_recognition.face_encodings(proc_base, known_face_locations=[box0])
        if not encs0:
            return {"ok": False, "reason": "Không trích xuất được đặc trưng khuôn mặt."}

        code, name, student_class, dist = self._match_encoding(encs0[0])
        if code is None:
            return {"ok": False, "reason": "Khuôn mặt chưa đăng ký (Unknown)."}
        if class_name and student_class != class_name:
            return {
                "ok": False,
                "wrong_class": True,
                "code": code,
                "name": name,
                "class_name": student_class,
                "reason": f"{code} - {name} thuộc lớp '{student_class or 'Chưa phân lớp'}', không thuộc lớp '{class_name}'.",
            }

        # Tầng 1: Kiểm tra Anti-Spoof AI trên ảnh base gốc (dùng ngưỡng mềm 0.35 khi đã có Flash đi kèm)
        real_prob = self._predict_real_prob(raw_base, box0)
        flash_ai_thr = min(0.35, self._spoof_threshold)
        if (
            require_anti_spoof
            and real_prob is not None
            and real_prob < flash_ai_thr
        ):
            return {
                "ok": False,
                "is_spoof": True,
                "code": code,
                "name": name,
                "class_name": student_class,
                "real_prob": real_prob,
                "reason": f"Anti-Spoof AI phát hiện ảnh/màn hình giả (Real={round(real_prob * 100)}%) — từ chối điểm danh.",
            }

        # Tầng 2: Tính trung bình RGB vùng da mặt & vùng nền trên ảnh RAW (chưa CLAHE) tại 3 thời điểm
        m0 = self._skin_mean_rgb(raw_base, box0)
        m1 = self._skin_mean_rgb(raw_f1, box1)
        m2 = self._skin_mean_rgb(raw_f2, box2)

        bg0 = self._border_mean_rgb(raw_base, box0)
        bg1 = self._border_mean_rgb(raw_f1, box1)
        bg2 = self._border_mean_rgb(raw_f2, box2)

        def _chroma(delta: np.ndarray, ch: int) -> float:
            others = [j for j in range(3) if j != ch]
            return float(delta[ch] - 0.5 * (delta[others[0]] + delta[others[1]]))

        raw_s1 = _chroma(m1 - m0, c1)
        raw_s2 = _chroma(m2 - m0, c2)
        bg_s1 = max(0.0, _chroma(bg1 - bg0, c1))
        bg_s2 = max(0.0, _chroma(bg2 - bg0, c2))

        # Khử phần trôi cân bằng trắng AWB của toàn khung (mặt gần màn hình phải phản xạ trội hơn nền)
        score1 = raw_s1 - 0.60 * bg_s1
        score2 = raw_s2 - 0.60 * bg_s2
        cross_face = float((m1[c1] - m2[c1]) + (m2[c2] - m1[c2]))
        cross_bg = max(0.0, float((bg1[c1] - bg2[c1]) + (bg2[c2] - bg1[c2])))
        net_cross = cross_face - 0.60 * cross_bg

        base_luma = max(45.0, float(np.mean(m0)))
        rel_cross = net_cross / base_luma

        # Kiểm tra phản xạ khuếch tán đều trên 4 vùng da (trán trái/phải, má trái/phải) để loại bỏ đốm chói kính ĐT
        h_img, w_img = raw_base.shape[:2]
        top, right, bottom, left = box0
        bw = max(1, right - left)
        bh = max(1, bottom - top)
        sx1 = max(0, int(round(left + bw * 0.20)))
        sx2 = min(w_img, int(round(right - bw * 0.20)))
        sy1 = max(0, int(round(top + bh * 0.15)))
        sy2 = min(h_img, int(round(bottom - bh * 0.20)))
        mx = (sx1 + sx2) // 2
        my = (sy1 + sy2) // 2
        quad_boxes = [
            (sy1, my, sx1, mx),
            (sy1, my, mx, sx2),
            (my, sy2, sx1, mx),
            (my, sy2, mx, sx2),
        ]
        quad_hits = 0
        for qy1, qy2, qx1, qx2 in quad_boxes:
            p1 = raw_f1[qy1:qy2, qx1:qx2]
            p2 = raw_f2[qy1:qy2, qx1:qx2]
            if p1.size and p2.size:
                qm1 = p1.reshape(-1, 3).mean(axis=0).astype(np.float64)
                qm2 = p2.reshape(-1, 3).mean(axis=0).astype(np.float64)
                q_cross = float((qm1[c1] - qm2[c1]) + (qm2[c2] - qm1[c2])) - 0.60 * cross_bg
                if q_cross >= 2.0:
                    quad_hits += 1

        passed = (
            score1 >= 2.5
            and score2 >= 2.5
            and net_cross >= 7.0
            and rel_cross >= 0.065
            and quad_hits >= 3
        )
        return {
            "ok": passed,
            "code": code,
            "name": name,
            "class_name": student_class,
            "distance": dist,
            "real_prob": real_prob,
            "colors": [color1, color2],
            "score1": round(score1, 2),
            "score2": round(score2, 2),
            "cross_diff": round(net_cross, 2),
            "rel_cross": round(rel_cross, 3),
            "quad_hits": quad_hits,
            "reason": (
                "Xác thực phản xạ ánh sáng thành công!"
                if passed
                else f"Từ chối (nghi ảnh/màn hình giả): Δ1={score1:.1f}, Δ2={score2:.1f}, Cross={net_cross:.1f}, Rel={rel_cross:.2f}, Vùng={quad_hits}/4."
            ),
        }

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
