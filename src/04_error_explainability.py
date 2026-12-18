"""
Bước 04: Phân tích chuyên sâu kết quả thực nghiệm cho Chương 4:
  - Hình 4.1: Đường cong ROC và Precision-Recall (PR) so sánh 4 thuật toán (Web & SSH)
  - Hình 4.2: Ma trận nhầm lẫn (Confusion Matrix) của mô hình tốt nhất (Web & SSH)
  - Hình 4.3: Tính giải thích (Explainability) — Z-score độ lệch đặc trưng bất thường & Feature Importance
  - Hình 4.4: Đánh đổi giữa F1-Score, FPR và Thời gian suy luận (Inference Time)
  - outputs/tables/error_analysis.json: Thống kê chi tiết tỷ lệ phát hiện theo từng loại tấn công và phân tích FP/FN
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dinh_dang_hinh import luu_hinh
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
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

MODEL_SPECS = [
    ("Isolation Forest", "isolation", "#D64550", "-"),
    ("PCA (Reconstruction Error)", "pca", "#2E86AB", "--"),
    ("K-Means (Centroid Distance)", "kmeans", "#2A9D8F", "-."),
    ("DBSCAN (Core Distance)", "dbscan", "#6A4C93", ":"),
]

WEB_FEATURES = [
    "req_count", "active_span", "req_per_active_sec", "iat_mean", "iat_std",
    "unique_url_ratio", "err_404_ratio", "err_401_403_ratio", "err_5xx_ratio",
    "url_len_mean", "url_entropy_mean", "post_head_ratio",
    "sensitive_path_ratio", "resp_bytes_mean", "resp_bytes_std", "unique_ua_count",
]
WEB_LOG_COLS = ["req_count", "req_per_active_sec", "url_len_mean", "resp_bytes_mean", "resp_bytes_std", "unique_ua_count"]

SSH_FEATURES = [
    "event_count", "active_span", "event_rate", "iat_mean", "iat_std",
    "failed_pwd_count", "invalid_user_count", "pam_fail_count",
    "disconnect_count", "no_ident_count", "rev_dns_fail_count",
    "unique_user_count", "fail_ratio", "disconnect_ratio",
]
SSH_LOG_COLS = ["event_count", "event_rate", "failed_pwd_count", "invalid_user_count", "pam_fail_count", "disconnect_count", "unique_user_count"]


def plot_roc_pr(web_pred: pd.DataFrame, ssh_pred: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.65))

    for row_idx, (df_p, title_prefix) in enumerate([
        (web_pred, "Web (harrison)"),
        (ssh_pred, "SSH (nhãn quy tắc)"),
    ]):
        y_true = df_p["label"].values
        ax_roc, ax_pr = axes[row_idx, 0], axes[row_idx, 1]

        for label, slug, color, ls in MODEL_SPECS:
            sc = df_p[f"score_{slug}"].values
            fpr, tpr, _ = roc_curve(y_true, sc)
            roc_auc = roc_auc_score(y_true, sc)
            ax_roc.plot(fpr, tpr, color=color, linestyle=ls, lw=2.0, label=f"{label.split(' (')[0]} ({roc_auc:.4f})")

            prec, rec, _ = precision_recall_curve(y_true, sc)
            from sklearn.metrics import auc
            pr_auc = auc(rec, prec)
            ax_pr.plot(rec, prec, color=color, linestyle=ls, lw=2.0, label=f"{label.split(' (')[0]} ({pr_auc:.4f})")

        ax_roc.plot([0, 1], [0, 1], color="#888", linestyle="--", lw=1.0, alpha=0.6)
        ax_roc.set_title(f"ROC, {title_prefix}")
        ax_roc.set_xlabel("FPR")
        ax_roc.set_ylabel("Recall")
        ax_roc.legend(fontsize=11, loc="lower right")
        ax_roc.grid(linestyle="--", alpha=0.35)

        baseline = float(np.mean(y_true))
        ax_pr.axhline(baseline, color="#888", linestyle="--", lw=1.0, alpha=0.6, label=f"Tỷ lệ dương ({baseline:.3f})")
        ax_pr.set_title(f"Precision-Recall, {title_prefix}")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(fontsize=11, loc="lower left")
        ax_pr.grid(linestyle="--", alpha=0.35)

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_4_1_roc_pr_curves.png")
    plt.close(fig)


def plot_confusion_matrices(
    web_pred: pd.DataFrame, web_best_model: str, web_best_slug: str,
    ssh_pred: pd.DataFrame, ssh_best_model: str, ssh_best_slug: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.9))

    for ax, df_p, m_name, slug, tag in [
        (axes[0], web_pred, web_best_model, web_best_slug, "(a) Web, harrison"),
        (axes[1], ssh_pred, ssh_best_model, ssh_best_slug, "(b) SSH, nhãn theo quy tắc"),
    ]:
        y_true = df_p["label"].values
        y_hat = df_p[f"pred_{slug}"].values
        cm = confusion_matrix(y_true, y_hat, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        cell_tags = [["TN", "FP\n(Báo động giả)"], ["FN\n(Bỏ lọt)", "TP"]]
        for i in range(2):
            for j in range(2):
                color = "white" if cm_pct[i, j] > 55 else "#111111"
                ax.text(
                    j, i, f"{cell_tags[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)",
                    ha="center", va="center", color=color, fontsize=12.3, fontweight="bold"
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Dự đoán\nBình thường (0)", "Dự đoán\nCảnh báo (1)"], fontsize=11.5)
        ax.set_yticklabels(["Tham chiếu\nNhãn 0", "Tham chiếu\nNhãn 1"], fontsize=11.5)
        ax.set_title(f"{tag}\n{m_name}", pad=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ (%)")

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_4_2_confusion_matrix.png")
    plt.close(fig)


def plot_explainability(df_web_all: pd.DataFrame, web_pred: pd.DataFrame, ssh_pred: pd.DataFrame) -> dict:
    # 1. Z-score độ lệch chuẩn đặc trưng Web trên các mẫu tấn công (so với phân phối Train sạch)
    df_tr = df_web_all[df_web_all["split"] == "train"].copy()
    tr_mat = df_tr[WEB_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    te_mat = web_pred[WEB_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for c in WEB_LOG_COLS:
        tr_mat[c] = np.log1p(np.maximum(tr_mat[c].values, 0.0))
        te_mat[c] = np.log1p(np.maximum(te_mat[c].values, 0.0))

    scaler = StandardScaler().fit(tr_mat.values)
    Z_te = scaler.transform(te_mat.values)
    atk_mask = web_pred["label"].values == 1
    mean_abs_z = pd.Series(np.mean(np.abs(Z_te[atk_mask]), axis=0), index=WEB_FEATURES).sort_values(ascending=True)

    # 2. Random Forest Surrogate Feature Importance (hậu nghiệm giải thích đặc trưng cốt lõi trên Web & SSH)
    rf_w = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_w.fit(te_mat.values, web_pred["label"].values)
    imp_w = pd.Series(rf_w.feature_importances_, index=WEB_FEATURES).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.25))

    top_z = mean_abs_z.tail(10)
    axes[0].barh(top_z.index, top_z.values, color="#D64550", edgecolor="#222", linewidth=0.5)
    for idx, val in enumerate(top_z.values):
        axes[0].text(val + 0.12, idx, f"{val:.2f}", va="center", fontsize=10.8, fontweight="bold")
    axes[0].set_xlim(0, top_z.max() * 1.18)
    axes[0].set_xlabel("Trung bình |Z| của các cửa sổ tấn công")
    axes[0].set_title("(a) Độ lệch chuẩn hóa")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    top_imp = imp_w.tail(10)
    axes[1].barh(top_imp.index, top_imp.values * 100, color="#2E86AB", edgecolor="#222", linewidth=0.5)
    for idx, val in enumerate(top_imp.values * 100):
        axes[1].text(val + 0.4, idx, f"{val:.1f}%", va="center", fontsize=10.8, fontweight="bold")
    axes[1].set_xlim(0, top_imp.max() * 124)
    axes[1].set_xlabel("Mức giảm độ hỗn tạp (%)")
    axes[1].set_title("(b) Độ quan trọng theo Random Forest")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_4_3_explainability.png")
    plt.close(fig)

    # Cũng tính độ quan trọng hậu nghiệm cho SSH để đưa vào phân tích văn bản
    ssh_mat = ssh_pred[SSH_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for c in SSH_LOG_COLS:
        ssh_mat[c] = np.log1p(np.maximum(ssh_mat[c].values, 0.0))
    rf_s = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_s.fit(ssh_mat.values, ssh_pred["label"].values)
    imp_s = pd.Series(rf_s.feature_importances_, index=SSH_FEATURES).sort_values(ascending=False)

    return {
        "web_top_zscore": {k: round(float(v), 3) for k, v in mean_abs_z.sort_values(ascending=False).head(8).items()},
        "web_top_rf_importance_pct": {k: round(float(v * 100), 2) for k, v in imp_w.sort_values(ascending=False).head(8).items()},
        "ssh_top_rf_importance_pct": {k: round(float(v * 100), 2) for k, v in imp_s.head(8).items()},
    }


def plot_tradeoff(web_res: pd.DataFrame) -> None:
    """Đối chiếu ba chỉ số phát hiện với thời gian chấm điểm theo lô."""
    names = ["Isolation Forest", "PCA-RE", "K-Means", "DBSCAN"]
    idx = np.arange(4)
    fig, (a,b) = plt.subplots(1, 2, figsize=(11.4, 4.85), gridspec_kw={'width_ratios':[1.12,1]})
    for field, color, symbol, offset, label in [
        ('Precision','#225a80','o',-.17,'Precision'),
        ('Recall','#aa4021','s',0,'Recall'),
        ('F1_Score','#237665','D',.17,'F1')]:
        a.scatter(web_res[field]*100, idx+offset, c=color, s=60, marker=symbol, label=label, zorder=4)
    a.set_xlim(79,101)
    a.set_xticks([80,85,90,95,100])
    a.set_xlabel('Tỷ lệ (%)')
    a.set_title('(a) Kết quả phát hiện',pad=10)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.21),ncol=3,frameon=False,fontsize=11.5,
             handletextpad=.2, columnspacing=.75)
    values=web_res['Infer_ms_per_1k'].values
    b.set_xscale('log')
    b.set_xlim(.1,40)
    b.set_xticks([.1,1,10],labels=['0,1','1','10'])
    for y,v in zip(idx,values):
        b.hlines(y,.1,v,color='#6f93a8',linewidth=2.4)
        b.scatter(v,y,color='#164967',s=66,zorder=3)
        b.annotate(f'{v:.3f}', (v,y),xytext=(9,0),textcoords='offset points',va='center',
                   ha='left',size=12.4,weight='bold',color='#16394f')
    b.set_xlabel('Mili giây trên 1,000 cửa sổ (thang logarit)')
    b.set_title('(b) Thời gian suy luận',pad=10)
    for ax in (a,b):
        ax.set_yticks(idx, labels=names)
        ax.set_ylim(3.5,-.5)
        ax.grid(True,axis='x',linestyle=':',alpha=.55)
        ax.tick_params(labelsize=12)
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    luu_hinh(fig, FIGURES_DIR / 'Hinh_4_4_tradeoff_realtime.png')
    plt.close(fig)


def analyze_errors_by_attack_type(df_pred: pd.DataFrame, best_slug: str) -> dict:
    col_pred = f"pred_{best_slug}"
    breakdown = {}
    for atype, grp in df_pred.groupby("attack_type"):
        total = int(len(grp))
        flagged = int(grp[col_pred].sum())
        rate = round(flagged * 100.0 / max(total, 1), 2)
        breakdown[atype] = {"total": total, "flagged_as_attack": flagged, "rate_pct": rate}

    fp_df = df_pred[(df_pred["label"] == 0) & (df_pred[col_pred] == 1)]
    fn_df = df_pred[(df_pred["label"] == 1) & (df_pred[col_pred] == 0)]

    fp_summary = {
        "count": int(len(fp_df)),
        "by_host": fp_df["host"].value_counts().to_dict() if "host" in fp_df.columns else {},
        "mean_req_or_event": round(float(fp_df["req_count" if "req_count" in df_pred.columns else "event_count"].mean()), 2) if len(fp_df) > 0 else 0.0,
    }
    fn_summary = {
        "count": int(len(fn_df)),
        "by_attack_type": fn_df["attack_type"].value_counts().to_dict(),
    }
    return {"by_attack_type": breakdown, "fp_summary": fp_summary, "fn_summary": fn_summary}


def main() -> None:
    df_web_all = pd.read_csv(PROCESSED_DIR / "web_windows.csv")
    web_res = pd.read_csv(TABLES_DIR / "web_results.csv")
    ssh_res = pd.read_csv(TABLES_DIR / "ssh_results.csv")
    web_pred = pd.read_csv(TABLES_DIR / "web_test_predictions.csv")
    ssh_pred = pd.read_csv(TABLES_DIR / "ssh_test_predictions.csv")

    # Tìm mô hình tốt nhất theo F1-Score (ưu tiên PR-AUC nếu hòa)
    web_best_row = web_res.sort_values(["F1_Score", "PR_AUC"], ascending=False).iloc[0]
    ssh_best_row = ssh_res.sort_values(["F1_Score", "PR_AUC"], ascending=False).iloc[0]

    slug_of = lambda m: m.split()[0].lower().replace("-", "")
    web_best_name, web_best_slug = str(web_best_row["Model"]), slug_of(str(web_best_row["Model"]))
    ssh_best_name, ssh_best_slug = str(ssh_best_row["Model"]), slug_of(str(ssh_best_row["Model"]))

    plot_roc_pr(web_pred, ssh_pred)
    plot_confusion_matrices(web_pred, web_best_name, web_best_slug, ssh_pred, ssh_best_name, ssh_best_slug)
    explain_info = plot_explainability(df_web_all, web_pred, ssh_pred)
    plot_tradeoff(web_res)

    web_err = analyze_errors_by_attack_type(web_pred, web_best_slug)
    ssh_err = analyze_errors_by_attack_type(ssh_pred, ssh_best_slug)

    # Bổ sung so sánh tỷ lệ phát hiện từng loại tấn công trên Web của cả 4 thuật toán
    web_detection_matrix = {}
    for m_name, slug, _, _ in MODEL_SPECS:
        web_detection_matrix[m_name] = analyze_errors_by_attack_type(web_pred, slug)["by_attack_type"]

    err_out = {
        "web_best_model": web_best_name,
        "ssh_best_model": ssh_best_name,
        "web_error_analysis_best": web_err,
        "web_detection_all_models": web_detection_matrix,
        "ssh_error_analysis_best": ssh_err,
        "explainability": explain_info,
    }
    with open(TABLES_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(err_out, f, ensure_ascii=False, indent=2)

    print("Đã hoàn thành bước 04 (phân tích lỗi và giải thích kết quả).")
    print(f"  Web Best Model: {web_best_name} | Breakdown: {web_err['by_attack_type']}")
    print(f"  SSH Best Model: {ssh_best_name} | Breakdown: {ssh_err['by_attack_type']}")


if __name__ == "__main__":
    main()
