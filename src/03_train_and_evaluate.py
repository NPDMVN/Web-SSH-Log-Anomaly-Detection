"""
Bước 03: Huấn luyện, tinh chỉnh ngưỡng và đánh giá 4 thuật toán Học máy không giám sát:
  1. Isolation Forest
  2. PCA (Reconstruction Error)
  3. K-Means (Khoảng cách tới tâm cụm)
  4. DBSCAN (Khoảng cách tới vùng lõi mật độ cao)

Cách chia tập và sử dụng nhãn:
  - Chỉ dùng các cửa sổ nhãn 0 trong tập huấn luyện để khớp StandardScaler và mô hình.
  - Chọn ngưỡng trên tập xác thực có nhãn, sau đó đánh giá trên tập kiểm thử.
  - Web dùng dữ liệu nền từ cả fox và harrison. Các phép đối chứng chỉ dùng fox
    để huấn luyện nằm trong 05_kiem_chung.py. Nhãn SSH do quy tắc tạo ra.

Sinh ra:
  - outputs/figures/Hinh_3_1_kien_truc_he_thong.png
  - outputs/figures/Hinh_3_2_chon_tham_so_kmeans_pca.png
  - outputs/tables/web_results.csv, outputs/tables/ssh_results.csv
  - outputs/tables/experiment_details.json
  - outputs/tables/web_test_predictions.csv, outputs/tables/ssh_test_predictions.csv
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dinh_dang_hinh import luu_hinh
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score, auc, precision_recall_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 16 đặc trưng Web sau khi loại bỏ 2 đặc trưng đa cộng tuyến |r| > 0.99 (unique_url_count, err_4xx_ratio)
WEB_FEATURES = [
    "req_count", "active_span", "req_per_active_sec", "iat_mean", "iat_std",
    "unique_url_ratio", "err_404_ratio", "err_401_403_ratio", "err_5xx_ratio",
    "url_len_mean", "url_entropy_mean", "post_head_ratio",
    "sensitive_path_ratio", "resp_bytes_mean", "resp_bytes_std", "unique_ua_count",
]
WEB_LOG_COLS = ["req_count", "req_per_active_sec", "url_len_mean", "resp_bytes_mean", "resp_bytes_std", "unique_ua_count"]

# 14 đặc trưng SSH
SSH_FEATURES = [
    "event_count", "active_span", "event_rate", "iat_mean", "iat_std",
    "failed_pwd_count", "invalid_user_count", "pam_fail_count",
    "disconnect_count", "no_ident_count", "rev_dns_fail_count",
    "unique_user_count", "fail_ratio", "disconnect_ratio",
]
SSH_LOG_COLS = ["event_count", "event_rate", "failed_pwd_count", "invalid_user_count", "pam_fail_count", "disconnect_count", "unique_user_count"]


def preprocess_matrix(df: pd.DataFrame, features: list[str], log_cols: list[str]) -> np.ndarray:
    sub = df[features].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in log_cols:
        if col in sub.columns:
            sub[col] = np.log1p(np.maximum(sub[col].values, 0.0))
    return sub.values.astype(np.float64)


def select_threshold_on_val(y_val: np.ndarray, scores_val: np.ndarray, max_fpr: float = 0.015) -> float:
    """
    Chọn ngưỡng quyết định trên tập Validation:
    Ưu tiên tối đa F1-Score trong vùng thỏa mãn ràng buộc FPR <= max_fpr.
    Nếu không ngưỡng nào đạt FPR <= max_fpr, chọn ngưỡng tối đa F1 trên toàn miền.
    """
    cand_q = np.unique(np.concatenate([
        np.quantile(scores_val[y_val == 0], np.linspace(0.90, 0.9995, 120)),
        np.quantile(scores_val, np.linspace(0.50, 0.999, 120)),
    ]))
    best_thr = float(cand_q[0])
    best_f1 = -1.0
    fallback_thr = best_thr
    fallback_f1 = -1.0

    for thr in cand_q:
        preds = (scores_val >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > fallback_f1:
            fallback_f1 = f1
            fallback_thr = float(thr)
        if fpr <= max_fpr and f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return best_thr if best_f1 >= 0 else fallback_thr


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, scores)), 4),
        "AP": round(float(average_precision_score(y_true, scores)), 4),
        "PR_AUC": round(float(auc(*precision_recall_curve(y_true, scores)[:2][::-1])), 4),
        "FPR": round(float(fpr), 4),
        "Threshold": round(float(threshold), 6),
    }


def benchmark_inference(score_fn, X_test: np.ndarray, repeats: int = 5) -> tuple[np.ndarray, float, float]:
    """Đo thời gian suy luận chính xác (trung bình nhiều lần chạy)."""
    scores = None
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        scores = score_fn(X_test)
        times.append(time.perf_counter() - t0)
    mean_sec = float(np.mean(times))
    ms_per_1k = (mean_sec / len(X_test)) * 1000.0 * 1000.0
    us_per_sample = (mean_sec / len(X_test)) * 1e6
    return scores, round(ms_per_1k, 3), round(us_per_sample, 2)


def draw_architecture_diagram() -> None:
    """Quy trình từ nhật ký thô đến quyết định cảnh báo."""
    fig, ax = plt.subplots(figsize=(10.8, 3.65))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.65)
    ax.axis('off')
    stages = [
        ('Gom sự kiện', 'Web theo máy và IP\nSSH theo IP', '10 giây và 60 giây'),
        ('Tạo đặc trưng', 'Đếm, tính tỷ lệ\nvà khoảng thời gian', '16 biến và 14 biến'),
        ('Huấn luyện', 'Chuẩn hóa và học\ntừ cửa sổ nhãn 0', '4 mô hình mỗi dịch vụ'),
        ('Đánh giá', 'Chọn ngưỡng rồi\nkiểm thử riêng', 'F1, FPR và thời gian'),
    ]
    for i, (title, desc, note) in enumerate(stages):
        x=.06+2.74*i
        ax.add_patch(plt.Rectangle((x,1.48),2.42,2.08,facecolor='#f2f6f9',edgecolor='#8aa3b5'))
        ax.add_patch(plt.Rectangle((x,2.91),2.42,.65,facecolor='#224d68',edgecolor='none'))
        ax.text(x+1.21,3.235,title,ha='center',va='center',size=13,weight='bold',color='white')
        ax.text(x+1.21,2.36,desc,ha='center',va='center',size=12.4,linespacing=1.25)
        ax.text(x+1.21,1.76,note,ha='center',va='center',size=11.4,color='#164863')
        if i<3:
            ax.annotate('',xy=(x+2.75,2.46),xytext=(x+2.41,2.46),
                        arrowprops={'arrowstyle':'-|>','color':'#25445a','linewidth':1.6})
    ax.text(.07,.95,'Web',ha='left',va='center',weight='bold',color='#224d68',size=12.8)
    ax.text(.07,.34,'SSH',ha='left',va='center',weight='bold',color='#224d68',size=12.8)
    ax.text(.95,.95,'Chọn ngưỡng trên fox (FPR ≤ 1.5%). Kiểm thử trên ngày cuối của harrison.',va='center',size=12.6)
    ax.text(.95,.34,'Chọn ngưỡng trên 40 cửa sổ âm và 6,698 cửa sổ dương (FPR ≤ 5%).',va='center',size=12.6)
    fig.tight_layout(pad=.1)
    luu_hinh(fig, FIGURES_DIR / 'Hinh_3_1_kien_truc_he_thong.png')
    plt.close(fig)


def run_suite(
    domain_name: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_fpr: float = 0.015,
    plot_tuning: bool = False,
) -> tuple[pd.DataFrame, dict, dict]:
    """Chạy 4 thuật toán không giám sát trên 1 miền dữ liệu (Web hoặc SSH)."""
    print(f"\n================ THỰC NGHIỆM MIỀN: {domain_name.upper()} ================")
    print(f"Train={X_train.shape} (clean) | Val={X_val.shape} (pos={y_val.sum()}) | Test={X_test.shape} (pos={y_test.sum()})")

    # Chuẩn hóa StandardScaler chỉ fit trên X_train
    scaler = StandardScaler().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    results = []
    test_scores_map = {}
    test_preds_map = {}
    hyperparams = {}

    # -------------------------------------------------------------------------
    # 1. ISOLATION FOREST (dùng trực tiếp dữ liệu log1p chưa nhất thiết scale, nhưng scale hay không kết quả cây tương đương; dùng X_tr_s để đồng nhất pipeline)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    iforest = IsolationForest(
        n_estimators=200,
        max_samples=min(256, len(X_tr_s)),
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    iforest.fit(X_tr_s)
    train_t = round(time.perf_counter() - t0, 4)

    val_scores = -iforest.decision_function(X_va_s)
    thr = select_threshold_on_val(y_val, val_scores, max_fpr=max_fpr)
    te_scores, ms_1k, us_1 = benchmark_inference(lambda x: -iforest.decision_function(x), X_te_s)
    m = compute_metrics(y_test, te_scores, thr)
    m.update({"Model": "Isolation Forest", "Train_Time_s": train_t, "Infer_ms_per_1k": ms_1k, "Infer_us_per_sample": us_1})
    results.append(m)
    test_scores_map["Isolation Forest"] = te_scores
    test_preds_map["Isolation Forest"] = (te_scores >= thr).astype(int)
    hyperparams["Isolation Forest"] = {
        "n_estimators": 200,
        "max_samples": int(min(256, len(X_tr_s))),
        "contamination": "auto",
        "random_state": 42,
        "val_threshold": m["Threshold"],
    }
    print(f"  [Isolation Forest] F1={m['F1_Score']:.4f} | Prec={m['Precision']:.4f} | Rec={m['Recall']:.4f} | PR-AUC={m['PR_AUC']:.4f} | FPR={m['FPR']:.4f} | Inf={ms_1k} ms/1k")

    # -------------------------------------------------------------------------
    # 2. PCA — RECONSTRUCTION ERROR
    # -------------------------------------------------------------------------
    pca_full = PCA(random_state=42).fit(X_tr_s)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    # Chọn số thành phần giữ ~75-85% phương sai để lỗi tái tạo nhạy với thành phần bất thường
    # (nếu giữ gần 100% phương sai thì mọi biến đổi đều tái tạo được, mất độ nhạy bất thường)
    best_n_comp = int(np.searchsorted(cum_var, 0.80) + 1)
    best_n_comp = max(2, min(best_n_comp, X_tr_s.shape[1] - 2))

    t0 = time.perf_counter()
    pca = PCA(n_components=best_n_comp, random_state=42).fit(X_tr_s)
    train_t = round(time.perf_counter() - t0, 4)

    def pca_re_score(x: np.ndarray) -> np.ndarray:
        recon = pca.inverse_transform(pca.transform(x))
        return np.mean((x - recon) ** 2, axis=1)

    val_scores = pca_re_score(X_va_s)
    thr = select_threshold_on_val(y_val, val_scores, max_fpr=max_fpr)
    te_scores, ms_1k, us_1 = benchmark_inference(pca_re_score, X_te_s)
    m = compute_metrics(y_test, te_scores, thr)
    m.update({"Model": "PCA (Reconstruction Error)", "Train_Time_s": train_t, "Infer_ms_per_1k": ms_1k, "Infer_us_per_sample": us_1})
    results.append(m)
    test_scores_map["PCA (Reconstruction Error)"] = te_scores
    test_preds_map["PCA (Reconstruction Error)"] = (te_scores >= thr).astype(int)
    hyperparams["PCA (Reconstruction Error)"] = {
        "n_components": best_n_comp,
        "explained_variance_ratio_sum": round(float(cum_var[best_n_comp - 1]), 4),
        "val_threshold": m["Threshold"],
    }
    print(f"  [PCA-RE (k={best_n_comp})]    F1={m['F1_Score']:.4f} | Prec={m['Precision']:.4f} | Rec={m['Recall']:.4f} | PR-AUC={m['PR_AUC']:.4f} | FPR={m['FPR']:.4f} | Inf={ms_1k} ms/1k")

    # -------------------------------------------------------------------------
    # 3. K-MEANS (KHOẢNG CÁCH TỚI TÂM CỤM — ELBOW & SILHOUETTE)
    # -------------------------------------------------------------------------
    k_range = list(range(2, min(11, max(4, len(X_tr_s) // 10))))
    inertias = []
    silhouettes = []
    rng = np.random.default_rng(42)
    sil_idx = rng.choice(len(X_tr_s), size=min(4000, len(X_tr_s)), replace=False)
    X_sil = X_tr_s[sil_idx]

    for k in k_range:
        km_tmp = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X_tr_s)
        inertias.append(float(km_tmp.inertia_))
        lbl_sil = km_tmp.predict(X_sil)
        silhouettes.append(float(silhouette_score(X_sil, lbl_sil)) if len(set(lbl_sil)) > 1 else 0.0)

    best_k = k_range[int(np.argmax(silhouettes))]

    t0 = time.perf_counter()
    kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=42).fit(X_tr_s)
    train_t = round(time.perf_counter() - t0, 4)

    def kmeans_dist_score(x: np.ndarray) -> np.ndarray:
        return np.min(kmeans.transform(x), axis=1)

    val_scores = kmeans_dist_score(X_va_s)
    thr = select_threshold_on_val(y_val, val_scores, max_fpr=max_fpr)
    te_scores, ms_1k, us_1 = benchmark_inference(kmeans_dist_score, X_te_s)
    m = compute_metrics(y_test, te_scores, thr)
    m.update({"Model": "K-Means (Centroid Distance)", "Train_Time_s": train_t, "Infer_ms_per_1k": ms_1k, "Infer_us_per_sample": us_1})
    results.append(m)
    test_scores_map["K-Means (Centroid Distance)"] = te_scores
    test_preds_map["K-Means (Centroid Distance)"] = (te_scores >= thr).astype(int)
    hyperparams["K-Means (Centroid Distance)"] = {
        "n_clusters": int(best_k),
        "init": "k-means++",
        "n_init": 10,
        "best_silhouette": round(float(max(silhouettes)), 4),
        "k_range": k_range,
        "inertias": [round(x, 1) for x in inertias],
        "silhouettes": [round(x, 4) for x in silhouettes],
        "val_threshold": m["Threshold"],
    }
    print(f"  [K-Means (K={best_k})]     F1={m['F1_Score']:.4f} | Prec={m['Precision']:.4f} | Rec={m['Recall']:.4f} | PR-AUC={m['PR_AUC']:.4f} | FPR={m['FPR']:.4f} | Inf={ms_1k} ms/1k")

    # Vẽ Hình 3.2 cho miền Web chính
    if plot_tuning:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.65))
        # (a) Elbow
        axes[0].plot(k_range, [v / 1000.0 for v in inertias], marker="o", color="#2E86AB", lw=2)
        axes[0].axvline(best_k, color="#D64550", linestyle="--", lw=1.4, label=f"K chọn = {best_k}")
        axes[0].set_title("(a) Đồ thị khuỷu tay")
        axes[0].set_xlabel("Số cụm K")
        axes[0].set_ylabel("Inertia (×10³)")
        axes[0].legend(fontsize=11)
        axes[0].grid(linestyle="--", alpha=0.4)

        # (b) Silhouette
        axes[1].plot(k_range, silhouettes, marker="s", color="#2A9D8F", lw=2)
        axes[1].axvline(best_k, color="#D64550", linestyle="--", lw=1.4, label=f"Cao nhất = {max(silhouettes):.4f}")
        axes[1].set_title("(b) Chỉ số Silhouette")
        axes[1].set_xlabel("Số cụm K")
        axes[1].set_ylabel("Silhouette")
        axes[1].legend(fontsize=11)
        axes[1].grid(linestyle="--", alpha=0.4)

        # (c) PCA Cumulative Variance
        comps = np.arange(1, len(cum_var) + 1)
        axes[2].plot(comps, cum_var * 100, marker="^", color="#6A4C93", lw=2)
        axes[2].axhline(80, color="#888", linestyle=":", lw=1.2)
        axes[2].axvline(best_n_comp, color="#D64550", linestyle="--", lw=1.4,
                        label=f"k = {best_n_comp} ({cum_var[best_n_comp-1]*100:.1f}%)")
        axes[2].set_title("(c) Phương sai tích lũy")
        axes[2].set_xlabel("Số thành phần chính")
        axes[2].set_ylabel("Phương sai tích lũy (%)")
        axes[2].set_xticks([1,4,7,10,13,16])
        axes[2].legend(fontsize=11, loc="lower right")
        axes[2].grid(linestyle="--", alpha=0.4)

        plt.tight_layout()
        luu_hinh(fig, FIGURES_DIR / "Hinh_3_2_chon_tham_so_kmeans_pca.png")
        plt.close(fig)

    # -------------------------------------------------------------------------
    # 4. DBSCAN (KHOẢNG CÁCH TỚI CÁC ĐIỂM LÕI MẬT ĐỘ CAO)
    # -------------------------------------------------------------------------
    min_samples = 15 if len(X_tr_s) > 1000 else 5
    # Để DBSCAN chạy nhanh ổn định, dùng tập đại diện tối đa 12.000 mẫu sạch cho việc xác định core points
    if len(X_tr_s) > 12000:
        db_idx = rng.choice(len(X_tr_s), size=12000, replace=False)
        X_db_tr = X_tr_s[db_idx]
    else:
        X_db_tr = X_tr_s

    # Chọn eps ban đầu bằng k-distance (phân vị 95% trên X_db_tr)
    nn_k = NearestNeighbors(n_neighbors=min_samples, n_jobs=-1).fit(X_db_tr)
    k_dists, _ = nn_k.kneighbors(X_db_tr)
    eps_init = float(np.quantile(k_dists[:, -1], 0.95))
    eps_init = max(eps_init, 0.5)

    t0 = time.perf_counter()
    dbscan = DBSCAN(eps=eps_init, min_samples=min_samples, n_jobs=-1).fit(X_db_tr)
    core_mask = np.zeros(len(X_db_tr), dtype=bool)
    if len(dbscan.core_sample_indices_) > 0:
        core_mask[dbscan.core_sample_indices_] = True
        core_points = X_db_tr[core_mask]
    else:
        core_points = X_db_tr
    core_nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(core_points)
    train_t = round(time.perf_counter() - t0, 4)

    def dbscan_core_dist_score(x: np.ndarray) -> np.ndarray:
        d, _ = core_nn.kneighbors(x)
        return d[:, 0]

    val_scores = dbscan_core_dist_score(X_va_s)
    thr = select_threshold_on_val(y_val, val_scores, max_fpr=max_fpr)
    te_scores, ms_1k, us_1 = benchmark_inference(dbscan_core_dist_score, X_te_s)
    m = compute_metrics(y_test, te_scores, thr)
    m.update({"Model": "DBSCAN (Core Distance)", "Train_Time_s": train_t, "Infer_ms_per_1k": ms_1k, "Infer_us_per_sample": us_1})
    results.append(m)
    test_scores_map["DBSCAN (Core Distance)"] = te_scores
    test_preds_map["DBSCAN (Core Distance)"] = (te_scores >= thr).astype(int)
    n_clusters_db = len(set(dbscan.labels_) - {-1})
    noise_pct_db = round(float(np.mean(dbscan.labels_ == -1) * 100), 2)
    hyperparams["DBSCAN (Core Distance)"] = {
        "eps_train": round(eps_init, 4),
        "min_samples": min_samples,
        "train_subset_size": int(len(X_db_tr)),
        "core_samples_count": int(len(core_points)),
        "clusters_found": int(n_clusters_db),
        "train_noise_pct": noise_pct_db,
        "val_threshold_eps_eval": m["Threshold"],
    }
    print(f"  [DBSCAN (eps={eps_init:.2f})]  F1={m['F1_Score']:.4f} | Prec={m['Precision']:.4f} | Rec={m['Recall']:.4f} | PR-AUC={m['PR_AUC']:.4f} | FPR={m['FPR']:.4f} | Inf={ms_1k} ms/1k")

    res_df = pd.DataFrame(results)
    meta = {
        "hyperparameters": hyperparams,
        "scaler_mean": [round(float(x), 4) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 4) for x in scaler.scale_],
    }
    return res_df, meta, {"scores": test_scores_map, "preds": test_preds_map}


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    draw_architecture_diagram()

    # =========================================================================
    # THỰC NGHIỆM 1: WEB LOG (AIT-LDS v2.1: Train sạch -> Val fox -> Test harrison)
    # =========================================================================
    df_web = pd.read_csv(PROCESSED_DIR / "web_windows.csv")
    df_w_tr = df_web[df_web["split"] == "train"].reset_index(drop=True)
    df_w_va = df_web[df_web["split"] == "val"].reset_index(drop=True)
    df_w_te = df_web[df_web["split"] == "test"].reset_index(drop=True)

    X_w_tr = preprocess_matrix(df_w_tr, WEB_FEATURES, WEB_LOG_COLS)
    X_w_va = preprocess_matrix(df_w_va, WEB_FEATURES, WEB_LOG_COLS)
    X_w_te = preprocess_matrix(df_w_te, WEB_FEATURES, WEB_LOG_COLS)

    web_res, web_meta, web_pred_obj = run_suite(
        "Web Log (AIT-LDS v2.1)",
        X_w_tr, X_w_va, df_w_va["label"].values,
        X_w_te, df_w_te["label"].values,
        max_fpr=0.015,
        plot_tuning=True,
    )
    web_res.to_csv(TABLES_DIR / "web_results.csv", index=False)

    # Lưu kết quả dự đoán trên tập Test Web để phục vụ Error Analysis & ROC/PR Curve
    web_te_out = df_w_te[["scenario", "host", "src_ip", "window_start", "attack_type", "label"] + WEB_FEATURES].copy()
    for m_name, sc in web_pred_obj["scores"].items():
        slug = m_name.split()[0].lower().replace("-", "")
        web_te_out[f"score_{slug}"] = sc
        web_te_out[f"pred_{slug}"] = web_pred_obj["preds"][m_name]
    web_te_out.to_csv(TABLES_DIR / "web_test_predictions.csv", index=False)

    # =========================================================================
    # THỰC NGHIỆM 2: SSH LOG (Loghub OpenSSH — chia theo trục thời gian)
    # =========================================================================
    df_ssh = pd.read_csv(PROCESSED_DIR / "ssh_windows.csv").sort_values("window_start").reset_index(drop=True)
    norm_ssh = df_ssh[df_ssh["label"] == 0].reset_index(drop=True)
    atk_ssh = df_ssh[df_ssh["label"] == 1].reset_index(drop=True)

    # Chia theo thứ tự thời gian trên tập bình thường: 60% đầu Train (sạch), 20% giữa Val, 20% cuối Test
    n_norm = len(norm_ssh)
    n_tr_end = int(n_norm * 0.60)
    n_va_end = int(n_norm * 0.80)

    ts_va_start = int(norm_ssh.iloc[n_tr_end]["window_start"])
    ts_te_start = int(norm_ssh.iloc[n_va_end]["window_start"])

    df_s_tr = norm_ssh.iloc[:n_tr_end].copy()
    df_s_va = pd.concat([
        norm_ssh.iloc[n_tr_end:n_va_end],
        atk_ssh[(atk_ssh["window_start"] >= ts_va_start) & (atk_ssh["window_start"] < ts_te_start)],
    ], ignore_index=True)
    df_s_te = pd.concat([
        norm_ssh.iloc[n_va_end:],
        atk_ssh[atk_ssh["window_start"] >= ts_te_start],
    ], ignore_index=True)

    X_s_tr = preprocess_matrix(df_s_tr, SSH_FEATURES, SSH_LOG_COLS)
    X_s_va = preprocess_matrix(df_s_va, SSH_FEATURES, SSH_LOG_COLS)
    X_s_te = preprocess_matrix(df_s_te, SSH_FEATURES, SSH_LOG_COLS)

    ssh_res, ssh_meta, ssh_pred_obj = run_suite(
        "SSH Log (Loghub OpenSSH)",
        X_s_tr, X_s_va, df_s_va["label"].values,
        X_s_te, df_s_te["label"].values,
        max_fpr=0.05,
        plot_tuning=False,
    )
    ssh_res.to_csv(TABLES_DIR / "ssh_results.csv", index=False)

    ssh_te_out = df_s_te[["src_ip", "window_start", "attack_type", "label"] + SSH_FEATURES].copy()
    for m_name, sc in ssh_pred_obj["scores"].items():
        slug = m_name.split()[0].lower().replace("-", "")
        ssh_te_out[f"score_{slug}"] = sc
        ssh_te_out[f"pred_{slug}"] = ssh_pred_obj["preds"][m_name]
    ssh_te_out.to_csv(TABLES_DIR / "ssh_test_predictions.csv", index=False)

    details = {
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "processor": platform.processor(),
        },
        "web_features_used": WEB_FEATURES,
        "web_splits_final": {
            "train_normal": int(len(df_w_tr)),
            "val_total": int(len(df_w_va)),
            "val_attack": int(df_w_va["label"].sum()),
            "test_total": int(len(df_w_te)),
            "test_attack": int(df_w_te["label"].sum()),
        },
        "web_meta": web_meta,
        "web_results": web_res.to_dict(orient="records"),
        "ssh_features_used": SSH_FEATURES,
        "ssh_splits_final": {
            "train_normal": int(len(df_s_tr)),
            "val_total": int(len(df_s_va)),
            "val_normal": int((df_s_va["label"] == 0).sum()),
            "val_attack": int((df_s_va["label"] == 1).sum()),
            "test_total": int(len(df_s_te)),
            "test_normal": int((df_s_te["label"] == 0).sum()),
            "test_attack": int((df_s_te["label"] == 1).sum()),
        },
        "ssh_meta": ssh_meta,
        "ssh_results": ssh_res.to_dict(orient="records"),
    }
    with open(TABLES_DIR / "experiment_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)
    print("\nĐã hoàn tất toàn bộ thực nghiệm và lưu kết quả vào outputs/tables/experiment_details.json")


if __name__ == "__main__":
    main()
