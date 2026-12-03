"""Đánh giá hiệu năng mô hình face_recognition (dlib 128-d) trên dataset LFW."""

import argparse
import time
from typing import List

import face_recognition
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_pairs
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)


def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    return img


def encode_pair_image(img: np.ndarray) -> np.ndarray | None:
    """Chuyển ảnh LFW sang uint8 RGB và trích xuất vector 128 chiều."""
    rgb = to_uint8_rgb(img)
    locs = face_recognition.face_locations(rgb, model="hog")
    if not locs:
        return None
    encs = face_recognition.face_encodings(rgb, known_face_locations=[locs[0]])
    return encs[0] if encs else None


def save_sample_cases(pairs_kept, y_true, y_pred, dists, output_path: str) -> None:
    """Lưu ảnh minh họa 4 trường hợp: TP, TN, FP, FN để phân tích định tính."""
    cases = [
        ("TP (Đúng - Cùng người)", np.where((y_true == 1) & (y_pred == 1))[0]),
        ("TN (Đúng - Khác người)", np.where((y_true == 0) & (y_pred == 0))[0]),
        ("FP (Sai - Nhận nhầm)", np.where((y_true == 0) & (y_pred == 1))[0]),
        ("FN (Sai - Bỏ sót)", np.where((y_true == 1) & (y_pred == 0))[0]),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(6.5, 10))
    for row_idx, (title, indices) in enumerate(cases):
        if len(indices) == 0:
            for col in range(2):
                axes[row_idx, col].axis("off")
            axes[row_idx, 0].set_title(f"{title}: Không có mẫu")
            continue

        pick = indices[0]
        img1 = to_uint8_rgb(pairs_kept[pick][0])
        img2 = to_uint8_rgb(pairs_kept[pick][1])
        axes[row_idx, 0].imshow(img1)
        axes[row_idx, 1].imshow(img2)
        axes[row_idx, 0].set_title(f"{title}\nd={dists[pick]:.3f}", fontsize=9)
        axes[row_idx, 1].set_title("Ảnh đối chiếu", fontsize=9)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate(max_pairs: int, output_plot: str) -> None:
    print("Đang tải/nạp tập dữ liệu LFW (pairs test)...")
    lfw = fetch_lfw_pairs(subset="test", color=True, resize=1.0)
    pairs = lfw.pairs
    targets = lfw.target  # 1 = cùng một người, 0 = khác người

    if 0 < max_pairs < len(pairs):
        pos_idx = np.where(targets == 1)[0][: max_pairs // 2]
        neg_idx = np.where(targets == 0)[0][: max_pairs - len(pos_idx)]
        selected = np.concatenate([pos_idx, neg_idx])
        pairs = pairs[selected]
        targets = targets[selected]

    distances: List[float] = []
    valid_labels: List[int] = []
    kept_pairs = []
    skipped = 0

    t_start = time.perf_counter()
    print(f"Đang trích xuất đặc trưng cho {len(pairs)} cặp ảnh LFW...")
    for idx, (pair, label) in enumerate(zip(pairs, targets), start=1):
        e1 = encode_pair_image(pair[0])
        e2 = encode_pair_image(pair[1])
        if e1 is None or e2 is None:
            skipped += 1
            continue
        dist = float(face_recognition.face_distance([e1], e2)[0])
        distances.append(dist)
        valid_labels.append(int(label))
        kept_pairs.append(pair)
        if idx % 50 == 0:
            print(f"  Đã xử lý {idx}/{len(pairs)} cặp...")

    elapsed = time.perf_counter() - t_start
    avg_ms = (elapsed * 1000.0) / max(1, len(pairs))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    y_true = np.array(valid_labels)
    dists = np.array(distances)
    print(
        f"\nHoàn tất: {len(y_true)} cặp hợp lệ, bỏ qua {skipped} cặp. "
        f"Tốc độ: {avg_ms:.1f} ms/cặp (~{fps:.2f} pairs/s)\n"
    )

    print(
        f"{'Ngưỡng':>8} | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | "
        f"{'F1-Score':>8} | {'FAR':>8} | {'FRR':>8}"
    )
    print("-" * 76)

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    best_th, best_acc = 0.50, 0.0
    for th in thresholds:
        y_pred = (dists <= th).astype(int)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        neg_mask = y_true == 0
        pos_mask = y_true == 1
        far = float(np.mean(y_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
        frr = float(np.mean(y_pred[pos_mask] == 0)) if np.any(pos_mask) else 0.0

        print(
            f"{th:>8.2f} | {acc:>8.4f} | {prec:>9.4f} | {rec:>8.4f} | "
            f"{f1:>8.4f} | {far:>8.4f} | {frr:>8.4f}"
        )
        if acc > best_acc:
            best_acc = acc
            best_th = th

    fpr, tpr, _ = roc_curve(y_true, -dists)
    roc_auc = auc(fpr, tpr)
    print(f"\nROC AUC = {roc_auc:.4f} | Ngưỡng tối ưu = {best_th:.2f} (Accuracy = {best_acc:.4f})")

    # 1. Biểu đồ ROC và phân bố khoảng cách
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color="#1d4ed8", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linestyle="--")
    axes[0].set_title("Đường cong ROC trên tập LFW")
    axes[0].set_xlabel("False Positive Rate (FAR)")
    axes[0].set_ylabel("True Positive Rate (1 - FRR)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].hist(dists[y_true == 1], bins=25, alpha=0.65, color="#16a34a", label="Cùng người (Positive)")
    axes[1].hist(dists[y_true == 0], bins=25, alpha=0.65, color="#dc2626", label="Khác người (Negative)")
    axes[1].axvline(best_th, color="#0f172a", linestyle="--", label=f"Ngưỡng {best_th:.2f}")
    axes[1].set_title("Phân bố khoảng cách Euclidean")
    axes[1].set_xlabel("Face Distance")
    axes[1].set_ylabel("Số lượng cặp")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_plot, dpi=150)
    plt.close(fig)
    print(f"Đã lưu biểu đồ ROC tại: {output_plot}")

    # 2. Ma trận nhầm lẫn tại ngưỡng tối ưu
    best_pred = (dists <= best_th).astype(int)
    cm = confusion_matrix(y_true, best_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Khác người", "Cùng người"])
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax_cm, cmap="Blues", values_format="d")
    ax_cm.set_title(f"Confusion Matrix (ngưỡng = {best_th:.2f})")
    plt.tight_layout()
    plt.savefig("lfw_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)
    print("Đã lưu ma trận nhầm lẫn tại: lfw_confusion_matrix.png")

    # 3. Lưu ảnh minh họa ca đúng / sai (TP, TN, FP, FN)
    save_sample_cases(kept_pairs, y_true, best_pred, dists, "lfw_cases.png")
    print("Đã lưu ảnh minh họa đúng/sai tại: lfw_cases.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá face_recognition trên LFW")
    parser.add_argument("--max-pairs", type=int, default=200, help="Số cặp LFW tối đa (0 = toàn bộ)")
    parser.add_argument("--plot", type=str, default="lfw_evaluation.png", help="Đường dẫn ảnh biểu đồ")
    args = parser.parse_args()
    evaluate(max_pairs=args.max_pairs, output_plot=args.plot)
