"""
Thực nghiệm so sánh Baseline (Haar + PCA Eigenfaces), Mô hình gốc và Mô hình cải tiến (Gaussian + CLAHE),
đồng thời đánh giá độ bền vững (Robustness & Ablation) trên các điều kiện ánh sáng, nhiễu, mờ, độ phân giải.
"""

import time
from typing import Callable, Dict, List, Tuple

import cv2
import face_recognition
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    return img


def apply_preprocess(rgb: np.ndarray) -> np.ndarray:
    """Tiền xử lý đề xuất: Khử nhiễu Gaussian + Cân bằng sáng CLAHE trên kênh L (LAB)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)


def degrade_low_light(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)


def degrade_noise(rgb: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 18, rgb.shape)
    return np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def degrade_blur(rgb: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (7, 7), 2.0)


def degrade_low_res(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def extract_fr_embeddings(
    images: np.ndarray, preprocess: bool
) -> Tuple[List[np.ndarray], List[int], float]:
    """Trích xuất embedding 128-d bằng face_recognition, trả về vector, index giữ lại và FPS."""
    embs: List[np.ndarray] = []
    kept_idx: List[int] = []
    t0 = time.perf_counter()

    for idx, raw in enumerate(images):
        rgb = to_uint8_rgb(raw)
        if preprocess:
            rgb = apply_preprocess(rgb)
        locs = face_recognition.face_locations(rgb, model="hog")
        if not locs:
            continue
        encs = face_recognition.face_encodings(rgb, known_face_locations=[locs[0]])
        if encs:
            embs.append(encs[0])
            kept_idx.append(idx)

    elapsed = time.perf_counter() - t0
    fps = len(images) / elapsed if elapsed > 0 else 0.0
    return embs, kept_idx, fps


def run_baseline_haar_pca(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> Tuple[float, float, float]:
    """Baseline truyền thống: OpenCV Haar Cascade crop mặt + PCA Eigenfaces + k-NN."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def prep_gray(img: np.ndarray) -> np.ndarray:
        rgb = to_uint8_rgb(img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        if len(faces) > 0:
            x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
            gray = gray[y : y + h, x : x + w]
        return cv2.resize(gray, (64, 64)).flatten().astype(np.float32) / 255.0

    t0 = time.perf_counter()
    x_tr_vec = np.array([prep_gray(im) for im in x_train])
    n_comp = min(50, len(x_tr_vec) - 1)
    pca = PCA(n_components=n_comp, whiten=True, random_state=42)
    z_tr = pca.fit_transform(x_tr_vec)
    clf = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
    clf.fit(z_tr, y_train)

    t_test = time.perf_counter()
    x_te_vec = np.array([prep_gray(im) for im in x_test])
    preds = clf.predict(pca.transform(x_te_vec))
    test_elapsed = time.perf_counter() - t_test
    fps = len(x_test) / test_elapsed if test_elapsed > 0 else 0.0

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    return acc, f1, fps


def eval_fr_classifier(
    train_embs: List[np.ndarray],
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    preprocess: bool,
) -> Tuple[float, float, float]:
    """Đánh giá nhận dạng đa lớp bằng Nearest Neighbor trên khoảng cách 128-d."""
    clf = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    clf.fit(np.array(train_embs), train_labels)

    t0 = time.perf_counter()
    preds = []
    for raw in test_images:
        rgb = to_uint8_rgb(raw)
        if preprocess:
            rgb = apply_preprocess(rgb)
        locs = face_recognition.face_locations(rgb, model="hog")
        if not locs:
            preds.append(-1)  # Không phát hiện được mặt
            continue
        encs = face_recognition.face_encodings(rgb, known_face_locations=[locs[0]])
        if not encs:
            preds.append(-1)
            continue
        preds.append(int(clf.predict([encs[0]])[0]))

    elapsed = time.perf_counter() - t0
    fps = len(test_images) / elapsed if elapsed > 0 else 0.0
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds, average="weighted", zero_division=0)
    return acc, f1, fps


def main() -> None:
    print("Đang nạp dataset LFW (người có >= 25 ảnh để chia train/test đa lớp)...")
    lfw = fetch_lfw_people(min_faces_per_person=25, color=True, resize=1.0)
    x_all, y_all, names = lfw.images, lfw.target, lfw.target_names

    # Giới hạn tối đa 6 lớp đầu để chạy nhanh trên CPU
    selected_classes = np.arange(min(6, len(names)))
    mask = np.isin(y_all, selected_classes)
    x_sub, y_sub = x_all[mask], y_all[mask]

    x_train, x_test, y_train, y_test = train_test_split(
        x_sub, y_sub, test_size=0.3, stratify=y_sub, random_state=42
    )
    print(
        f"Thống kê tập thực nghiệm (Mục 2.1): {len(selected_classes)} lớp, "
        f"Train = {len(x_train)} ảnh, Test = {len(x_test)} ảnh.\n"
    )

    # 1. So sánh Baseline vs Mô hình gốc vs Mô hình cải tiến
    print("=== SO SÁNH PHƯƠNG PHÁP (MỤC 1.4 & 2.4) ===")
    b_acc, b_f1, b_fps = run_baseline_haar_pca(x_train, y_train, x_test, y_test)

    tr_raw_embs, tr_raw_idx, _ = extract_fr_embeddings(x_train, preprocess=False)
    raw_acc, raw_f1, raw_fps = eval_fr_classifier(
        tr_raw_embs, y_train[tr_raw_idx], x_test, y_test, preprocess=False
    )

    tr_prep_embs, tr_prep_idx, _ = extract_fr_embeddings(x_train, preprocess=True)
    prop_acc, prop_f1, prop_fps = eval_fr_classifier(
        tr_prep_embs, y_train[tr_prep_idx], x_test, y_test, preprocess=True
    )

    print(f"{'Phương pháp':<38} | {'Accuracy':>8} | {'F1-Score':>8} | {'FPS':>7}")
    print("-" * 70)
    print(f"{'Baseline (Haar + PCA Eigenfaces)':<38} | {b_acc:>8.4f} | {b_f1:>8.4f} | {b_fps:>7.2f}")
    print(f"{'face_recognition gốc (không tiền xử lý)':<38} | {raw_acc:>8.4f} | {raw_f1:>8.4f} | {raw_fps:>7.2f}")
    print(f"{'Đề xuất (Gaussian + CLAHE + face_rec)':<38} | {prop_acc:>8.4f} | {prop_f1:>8.4f} | {prop_fps:>7.2f}")

    # 2. Đánh giá độ bền vững & Ablation (Mục 2.5)
    print("\n=== ĐÁNH GIÁ ĐỘ BỀN VỮNG & ABLATION (MỤC 2.5) ===")
    conditions: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "Chuẩn": lambda im: to_uint8_rgb(im),
        "Thiếu sáng": lambda im: degrade_low_light(to_uint8_rgb(im)),
        "Nhiễu Gaussian": lambda im: degrade_noise(to_uint8_rgb(im)),
        "Làm mờ Blur": lambda im: degrade_blur(to_uint8_rgb(im)),
        "Độ phân giải thấp": lambda im: degrade_low_res(to_uint8_rgb(im)),
    }

    cond_names = list(conditions.keys())
    accs_raw: List[float] = []
    accs_prop: List[float] = []

    print(f"{'Điều kiện ảnh':<20} | {'Gốc (Acc)':>10} | {'Cải tiến (Acc)':>14}")
    print("-" * 52)
    for cname, fn in conditions.items():
        x_deg = np.array([fn(im) for im in x_test])
        a_r, _, _ = eval_fr_classifier(tr_raw_embs, y_train[tr_raw_idx], x_deg, y_test, preprocess=False)
        a_p, _, _ = eval_fr_classifier(tr_prep_embs, y_train[tr_prep_idx], x_deg, y_test, preprocess=True)
        accs_raw.append(a_r)
        accs_prop.append(a_p)
        print(f"{cname:<20} | {a_r:>10.4f} | {a_p:>14.4f}")

    # Vẽ biểu đồ so sánh độ bền vững
    x_pos = np.arange(len(cond_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x_pos - width / 2, accs_raw, width, label="Gốc (không tiền xử lý)", color="#94a3b8")
    ax.bar(x_pos + width / 2, accs_prop, width, label="Cải tiến (Gaussian + CLAHE)", color="#1d4ed8")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cond_names, rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("So sánh độ bền vững giữa mô hình gốc và cải tiến")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("benchmark_robustness.png", dpi=150)
    plt.close(fig)
    print("\nĐã lưu biểu đồ độ bền vững tại: benchmark_robustness.png")


if __name__ == "__main__":
    main()
