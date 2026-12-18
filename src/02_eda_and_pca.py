"""
Bước 02: Khám phá dữ liệu (EDA), kiểm tra thiếu/vô cực/trùng lặp, phân tích mất cân bằng nhãn
và trực quan hóa không gian đặc trưng bằng PCA 2D cho Chương 2 của Tiểu luận.
Sinh ra:
  - outputs/figures/Hinh_2_1_phan_bo_nhan.png
  - outputs/figures/Hinh_2_2_phan_phoi_dac_trung.png
  - outputs/figures/Hinh_2_3_ma_tran_tuong_quan.png
  - outputs/figures/Hinh_2_4_pca_2d.png
  - outputs/tables/eda_stats.json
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
import seaborn as sns
from sklearn.decomposition import PCA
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

WEB_FEATURES_ALL = [
    "req_count", "active_span", "req_per_active_sec", "iat_mean", "iat_std",
    "unique_url_count", "unique_url_ratio", "err_4xx_ratio", "err_404_ratio",
    "err_401_403_ratio", "err_5xx_ratio", "url_len_mean", "url_entropy_mean",
    "post_head_ratio", "sensitive_path_ratio", "resp_bytes_mean",
    "resp_bytes_std", "unique_ua_count",
]

SSH_FEATURES_ALL = [
    "event_count", "active_span", "event_rate", "iat_mean", "iat_std",
    "failed_pwd_count", "invalid_user_count", "pam_fail_count",
    "disconnect_count", "no_ident_count", "rev_dns_fail_count",
    "unique_user_count", "fail_ratio", "disconnect_ratio",
]


def plot_class_distribution(df_web: pd.DataFrame, df_ssh: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4))

    # Panel A: Web Log (AIT-LDS v2.1)
    web_order = ["normal", "dirb_scan", "wpscan", "webshell_rce", "service_scan", "other_attack"]
    web_labels_vi = {
        "normal": "Bình\nthường",
        "dirb_scan": "Dirb",
        "wpscan": "WPScan",
        "webshell_rce": "Webshell",
        "service_scan": "Thăm dò\ndịch vụ",
        "other_attack": "Khác",
    }
    vc_web = df_web["attack_type"].value_counts()
    cats_w = [c for c in web_order if c in vc_web.index]
    vals_w = [int(vc_web[c]) for c in cats_w]
    colors_w = ["#2E86AB" if c == "normal" else "#D64550" for c in cats_w]
    bars1 = axes[0].bar([web_labels_vi[c] for c in cats_w], vals_w, color=colors_w, edgecolor="#222", linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Số cửa sổ")
    axes[0].set_title("(a) Web, cửa sổ 10 giây")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    total_w = len(df_web)
    for bar, v in zip(bars1, vals_w):
        pct = v * 100 / total_w
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, v * 1.15,
            f"{v:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=10.8, fontweight="bold"
        )
    axes[0].set_ylim(1, max(vals_w) * 8)

    # Panel B: SSH Log (Loghub OpenSSH)
    ssh_order = ["normal_ssh", "ssh_bruteforce_high", "ssh_bruteforce_probe", "ssh_banner_scan"]
    ssh_labels_vi = {
        "normal_ssh": "Nhãn 0\n(tham chiếu)",
        "ssh_bruteforce_high": "Nhiều lỗi\nxác thực",
        "ssh_bruteforce_probe": "Nghi dò\ntài khoản",
        "ssh_banner_scan": "Thiếu chuỗi\nnhận dạng",
    }
    vc_ssh = df_ssh["attack_type"].value_counts()
    cats_s = [c for c in ssh_order if c in vc_ssh.index]
    vals_s = [int(vc_ssh[c]) for c in cats_s]
    colors_s = ["#2E86AB" if c == "normal_ssh" else "#E07A5F" for c in cats_s]
    bars2 = axes[1].bar([ssh_labels_vi[c] for c in cats_s], vals_s, color=colors_s, edgecolor="#222", linewidth=0.6)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Số cửa sổ")
    axes[1].set_title("(b) SSH, cửa sổ 60 giây")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    total_s = len(df_ssh)
    for bar, v in zip(bars2, vals_s):
        pct = v * 100 / total_s
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, v * 1.15,
            f"{v:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=10.8, fontweight="bold"
        )
    axes[1].set_ylim(1, max(vals_s) * 8)

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_2_1_phan_bo_nhan.png")
    plt.close(fig)


def plot_feature_distributions(df_web: pd.DataFrame, df_ssh: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))

    web_plot = df_web.copy()
    web_plot["Nhóm"] = web_plot["label"].map({0: "Bình thường", 1: "Tấn công Web"})
    web_plot["log_req_count"] = np.log1p(web_plot["req_count"])
    web_plot["log_unique_url"] = np.log1p(web_plot["unique_url_count"])

    ssh_plot = df_ssh.copy()
    ssh_plot["Nhóm"] = ssh_plot["label"].map({0: "Nhãn 0", 1: "Nhãn 1"})
    ssh_plot["log_failed_pwd"] = np.log1p(ssh_plot["failed_pwd_count"])

    palette_w = {"Bình thường": "#2E86AB", "Tấn công Web": "#D64550"}
    palette_s = {"Nhãn 0": "#2E86AB", "Nhãn 1": "#E07A5F"}

    specs = [
        (axes[0, 0], web_plot, "log_req_count", "ln(1 + số yêu cầu)", "Web, số yêu cầu", palette_w),
        (axes[0, 1], web_plot, "err_404_ratio", "err_404_ratio", "Web, tỷ lệ lỗi 404", palette_w),
        (axes[0, 2], web_plot, "url_entropy_mean", "Entropy trung bình (bit)", "Web, entropy của URL", palette_w),
        (axes[1, 0], web_plot, "log_unique_url", "ln(1 + số URL)", "Web, số URL khác nhau", palette_w),
        (axes[1, 1], ssh_plot, "log_failed_pwd", "ln(1 + số lần sai)", "SSH, số lần sai mật khẩu", palette_s),
        (axes[1, 2], ssh_plot, "fail_ratio", "fail_ratio", "SSH, tỷ lệ lỗi xác thực", palette_s),
    ]

    for ax, df_src, col, ylabel, title, pal in specs:
        order = list(pal.keys())
        sns.boxplot(
            data=df_src, x="Nhóm", y=col, hue="Nhóm", order=order, hue_order=order, palette=pal,
            ax=ax, width=0.52, fliersize=2.2, legend=False,
            boxprops={"alpha": 0.85}
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Tỷ lệ" if ylabel.endswith("ratio") else ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_2_2_phan_phoi_dac_trung.png")
    plt.close(fig)


def plot_correlation_matrix(df_web: pd.DataFrame) -> list[tuple[str, str, float]]:
    corr = df_web[WEB_FEATURES_ALL].corr()
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.4,
        annot_kws={"size": 8.35}, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Tương quan giữa các đặc trưng Web", pad=12)
    plt.xticks(rotation=46, ha="right", fontsize=9.8)
    plt.yticks(fontsize=9.8)
    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_2_3_ma_tran_tuong_quan.png")
    plt.close(fig)

    high_pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = float(corr.iloc[i, j])
            if abs(v) >= 0.85:
                high_pairs.append((cols[i], cols[j], round(v, 4)))
    return high_pairs


def plot_pca_2d(df_web: pd.DataFrame, df_ssh: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4))

    # Web PCA 2D: fit scaler & PCA chỉ trên tập Train sạch (chống Data Leakage)
    train_web = df_web[df_web["split"] == "train"]
    eval_web = df_web[df_web["split"].isin(["val", "test"])].copy()

    scaler_w = StandardScaler().fit(np.log1p(np.maximum(train_web[WEB_FEATURES_ALL].values, 0)))
    X_train_w = scaler_w.transform(np.log1p(np.maximum(train_web[WEB_FEATURES_ALL].values, 0)))
    X_eval_w = scaler_w.transform(np.log1p(np.maximum(eval_web[WEB_FEATURES_ALL].values, 0)))

    pca_w = PCA(n_components=2, random_state=42).fit(X_train_w)
    Z_eval_w = pca_w.transform(X_eval_w)
    eval_web["PC1"] = Z_eval_w[:, 0]
    eval_web["PC2"] = Z_eval_w[:, 1]

    # Lấy mẫu tối đa 4000 điểm bình thường để hình rõ nét không che khuất điểm tấn công
    norm_w = eval_web[eval_web["label"] == 0].sample(min(4000, int((eval_web["label"] == 0).sum())), random_state=42)
    atk_w = eval_web[eval_web["label"] == 1]

    axes[0].scatter(norm_w["PC1"], norm_w["PC2"], c="#2E86AB", alpha=0.25, s=14, label=f"Bình thường (n={len(norm_w):,})")
    style_map = {
        "dirb_scan": ("#D64550", "o", "Dirb"),
        "wpscan": ("#F4A261", "^", "WPScan"),
        "webshell_rce": ("#6A0DAD", "D", "Webshell"),
        "service_scan": ("#2A9D8F", "s", "Thăm dò dịch vụ"),
    }
    for atype, (col, mk, lbl) in style_map.items():
        sub = atk_w[atk_w["attack_type"] == atype]
        if len(sub) > 0:
            axes[0].scatter(sub["PC1"], sub["PC2"], c=col, marker=mk, alpha=0.85, s=34, edgecolor="#111", linewidth=0.35, label=f"{lbl} (n={len(sub)})")
    axes[0].set_xlabel(f"PC1 ({pca_w.explained_variance_ratio_[0]*100:.1f}% phương sai)")
    axes[0].set_ylabel(f"PC2 ({pca_w.explained_variance_ratio_[1]*100:.1f}% phương sai)")
    axes[0].set_title("(a) Web, tập xác thực và kiểm thử")
    axes[0].legend(fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, columnspacing=.8, handletextpad=.3, markerscale=1.2)
    axes[0].grid(linestyle="--", alpha=0.35)

    # SSH PCA 2D
    X_ssh = np.log1p(np.maximum(df_ssh[SSH_FEATURES_ALL].values, 0))
    scaler_s = StandardScaler().fit(X_ssh)
    pca_s = PCA(n_components=2, random_state=42).fit(scaler_s.transform(X_ssh))
    Z_ssh = pca_s.transform(scaler_s.transform(X_ssh))
    ssh_tmp = df_ssh.copy()
    ssh_tmp["PC1"] = Z_ssh[:, 0]
    ssh_tmp["PC2"] = Z_ssh[:, 1]

    ssh_styles = [
        ("ssh_bruteforce_high", "#E07A5F", "o", 0.25, 14, "Nhiều lỗi xác thực"),
        ("ssh_bruteforce_probe", "#F4A261", "^", 0.45, 18, "Nghi dò tài khoản"),
        ("ssh_banner_scan", "#6A0DAD", "s", 0.70, 26, "Thiếu nhận dạng"),
        ("normal_ssh", "#1D3557", "D", 0.90, 36, "Nhãn 0"),
    ]
    for atype, col, mk, alp, sz, lbl in ssh_styles:
        sub = ssh_tmp[ssh_tmp["attack_type"] == atype]
        if len(sub) > 2500:
            sub = sub.sample(2500, random_state=42)
        if len(sub) > 0:
            axes[1].scatter(sub["PC1"], sub["PC2"], c=col, marker=mk, alpha=alp, s=sz,
                            edgecolor="#fff" if atype == "normal_ssh" else "none", linewidth=0.4,
                            label=f"{lbl} (n={len(sub):,})")
    axes[1].set_xlabel(f"PC1 ({pca_s.explained_variance_ratio_[0]*100:.1f}% phương sai)")
    axes[1].set_ylabel(f"PC2 ({pca_s.explained_variance_ratio_[1]*100:.1f}% phương sai)")
    axes[1].set_title("(b) SSH, nhãn theo quy tắc")
    axes[1].legend(fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, columnspacing=.8, handletextpad=.3, markerscale=1.2)
    axes[1].grid(linestyle="--", alpha=0.35)

    plt.tight_layout()
    luu_hinh(fig, FIGURES_DIR / "Hinh_2_4_pca_2d.png")
    plt.close(fig)

    return {
        "web_pca2_var_ratio": [round(float(x), 4) for x in pca_w.explained_variance_ratio_],
        "ssh_pca2_var_ratio": [round(float(x), 4) for x in pca_s.explained_variance_ratio_],
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df_web = pd.read_csv(PROCESSED_DIR / "web_windows.csv")
    df_ssh = pd.read_csv(PROCESSED_DIR / "ssh_windows.csv")

    # Kiểm tra chất lượng dữ liệu (NaN, Inf, trùng lặp đặc trưng)
    web_nulls = int(df_web[WEB_FEATURES_ALL].isnull().sum().sum())
    web_infs = int(np.isinf(df_web[WEB_FEATURES_ALL].values).sum())
    web_dups = int(df_web.duplicated(subset=WEB_FEATURES_ALL + ["label"]).sum())

    ssh_nulls = int(df_ssh[SSH_FEATURES_ALL].isnull().sum().sum())
    ssh_infs = int(np.isinf(df_ssh[SSH_FEATURES_ALL].values).sum())
    ssh_dups = int(df_ssh.duplicated(subset=SSH_FEATURES_ALL + ["label"]).sum())

    plot_class_distribution(df_web, df_ssh)
    plot_feature_distributions(df_web, df_ssh)
    high_corr_pairs = plot_correlation_matrix(df_web)
    pca_info = plot_pca_2d(df_web, df_ssh)

    # Thống kê trung bình / trung vị theo nhóm Normal vs Attack
    web_group_means = df_web.groupby("label")[WEB_FEATURES_ALL].mean().round(4).to_dict()
    ssh_group_means = df_ssh.groupby("label")[SSH_FEATURES_ALL].mean().round(4).to_dict()

    eda_out = {
        "web_shape": list(df_web.shape),
        "ssh_shape": list(df_ssh.shape),
        "web_data_quality": {"nulls": web_nulls, "infs": web_infs, "feature_duplicates": web_dups},
        "ssh_data_quality": {"nulls": ssh_nulls, "infs": ssh_infs, "feature_duplicates": ssh_dups},
        "web_high_corr_pairs_ge_085": high_corr_pairs,
        "pca_2d_variance": pca_info,
        "web_group_means": web_group_means,
        "ssh_group_means": ssh_group_means,
    }
    with open(TABLES_DIR / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(eda_out, f, ensure_ascii=False, indent=2)

    print("Hoàn thành EDA & PCA 2D!")
    print("High correlation pairs (Web):", high_corr_pairs)
    print("PCA 2D variance:", pca_info)


if __name__ == "__main__":
    main()
