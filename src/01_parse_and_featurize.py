"""
Bước 01: Phân tách nhật ký thô (Apache Access Logs từ AIT-LDS v2.1: fox & harrison,
và SSH.log từ Loghub) và trích xuất bảng đặc trưng số theo cửa sổ thời gian.
Xuất ra:
  - data/processed/web_windows.csv
  - data/processed/ssh_windows.csv
  - outputs/tables/dataset_summary.json
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

# Cửa sổ thời gian
LOCAL_TZ = timezone(timedelta(hours=7))
WEB_WINDOW_SEC = 10   # 10 giây cho phát hiện sớm quét lỗ hổng Web (WPScan/Dirb)
SSH_WINDOW_SEC = 60   # 60 giây cho phát hiện tấn công SSH Brute-force

# Regex cho Apache Combined Log Format
WEB_LOG_RE = re.compile(
    r'^(\S+)\s+\S+\s+\S+\s+\[([^\]]+)\]\s+"(\S+)\s+([^"]*?)(?:\s+HTTP/[^"]*)?"\s+(\d{3})\s+(\S+)(?:\s+"[^"]*"\s+"([^"]*)")?'
)

SENSITIVE_PATH_RE = re.compile(
    r"(wp-login|wp-admin|wp-content/plugins|xmlrpc|\.env|\.git|/admin|phpmyadmin|"
    r"shell|cmd=|upload|passwd|shadow|\.\./|etc/|config|backup|\.sql|\.bak|login)",
    re.IGNORECASE,
)

# Regex cho OpenSSH syslog
SSH_TS_RE = re.compile(r"^([A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2})")
SSH_IP_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
SSH_USER_RE = re.compile(
    r"(?:Invalid user|Failed password for(?: invalid user)?|Accepted \S+ for)\s+([A-Za-z0-9_.\-]+)"
)


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def parse_apache_timestamp(ts_str: str) -> int:
    """Chuyển đổi nhanh chuỗi thời gian Apache '18/Jan/2022:12:17:47 +0000' sang epoch giây."""
    return int(datetime.strptime(ts_str[:20], "%d/%b/%Y:%H:%M:%S").replace(tzinfo=LOCAL_TZ).timestamp())


def load_label_map(label_file: Path) -> dict[int, list[str]]:
    """Đọc tệp nhãn JSONL của AIT-LDS v2.1: ánh xạ số dòng (1-based) -> danh sách nhãn."""
    mapping: dict[int, list[str]] = {}
    if not label_file.exists():
        return mapping
    with open(label_file, encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            mapping[int(obj["line"])] = obj.get("labels", [])
    return mapping


def classify_attack_family(labels_counter: Counter) -> str:
    """Xác định loại tấn công chính của một cửa sổ Web từ bộ nhãn AIT-LDS."""
    if not labels_counter:
        return "normal"
    if labels_counter.get("dirb", 0) > 0:
        return "dirb_scan"
    if labels_counter.get("wpscan", 0) > 0:
        return "wpscan"
    if labels_counter.get("service_scan", 0) > 0:
        return "service_scan"
    if labels_counter.get("webshell_upload", 0) > 0 or labels_counter.get("webshell_cmd", 0) > 0:
        return "webshell_rce"
    return "other_attack"


def process_web_scenario(scenario: str) -> tuple[pd.DataFrame, dict]:
    """Đọc và trích xuất đặc trưng cửa sổ 10s cho toàn bộ Apache Access Log của 1 kịch bản AIT-LDS."""
    scen_dir = RAW_DIR / scenario
    gather_dir = scen_dir / "gather"
    labels_dir = scen_dir / "labels"

    access_files = [
        p for p in sorted(gather_dir.rglob("*access.log*"))
        if p.stat().st_size > 0 and "other_vhosts" not in p.name.lower()
    ]

    # Lưu trạng thái gom nhóm theo (host, src_ip, bucket)
    buckets: dict[tuple[str, str, int], dict] = {}
    total_lines = 0
    parsed_lines = 0
    labeled_attack_lines = 0
    attack_label_dist = Counter()

    for log_path in access_files:
        rel = log_path.relative_to(gather_dir)
        host = rel.parts[0]
        label_path = labels_dir / rel
        label_map = load_label_map(label_path)

        with open(log_path, encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, 1):
                total_lines += 1
                m = WEB_LOG_RE.match(line)
                if not m:
                    continue
                parsed_lines += 1
                ip, ts_str, method, url, status_s, size_s, ua = m.groups()
                try:
                    ts = parse_apache_timestamp(ts_str)
                except ValueError:
                    continue

                status = int(status_s)
                resp_bytes = int(size_s) if size_s.isdigit() else 0
                ua = ua or "-"
                bucket_id = ts // WEB_WINDOW_SEC
                key = (host, ip, bucket_id)

                rec = buckets.get(key)
                if rec is None:
                    rec = {
                        "timestamps": [],
                        "urls": set(),
                        "uas": set(),
                        "req_count": 0,
                        "err_4xx": 0,
                        "err_404": 0,
                        "err_401_403": 0,
                        "err_5xx": 0,
                        "url_len_sum": 0,
                        "url_ent_sum": 0.0,
                        "post_head_cnt": 0,
                        "sensitive_cnt": 0,
                        "bytes_sum": 0,
                        "bytes_sq_sum": 0.0,
                        "attack_lines": 0,
                        "attack_labels": Counter(),
                    }
                    buckets[key] = rec

                rec["timestamps"].append(ts)
                rec["urls"].add(url)
                rec["uas"].add(ua)
                rec["req_count"] += 1
                if 400 <= status < 500:
                    rec["err_4xx"] += 1
                if status == 404:
                    rec["err_404"] += 1
                if status in (401, 403):
                    rec["err_401_403"] += 1
                if status >= 500:
                    rec["err_5xx"] += 1
                rec["url_len_sum"] += len(url)
                rec["url_ent_sum"] += shannon_entropy(url)
                if method.upper() in ("POST", "HEAD", "OPTIONS", "PUT", "DELETE"):
                    rec["post_head_cnt"] += 1
                if SENSITIVE_PATH_RE.search(url):
                    rec["sensitive_cnt"] += 1
                rec["bytes_sum"] += resp_bytes
                rec["bytes_sq_sum"] += float(resp_bytes) ** 2

                lbs = label_map.get(line_no)
                if lbs:
                    rec["attack_lines"] += 1
                    labeled_attack_lines += 1
                    for lb in lbs:
                        rec["attack_labels"][lb] += 1
                        attack_label_dist[lb] += 1

    rows = []
    for (host, ip, bucket_id), rec in buckets.items():
        n = rec["req_count"]
        ts_list = sorted(rec["timestamps"])
        if len(ts_list) > 1:
            diffs = np.diff(ts_list)
            iat_mean = float(np.mean(diffs))
            iat_std = float(np.std(diffs))
            active_span = float(ts_list[-1] - ts_list[0])
        else:
            iat_mean = float(WEB_WINDOW_SEC)
            iat_std = 0.0
            active_span = 0.0

        bytes_mean = rec["bytes_sum"] / n
        bytes_var = max(0.0, (rec["bytes_sq_sum"] / n) - (bytes_mean ** 2))
        bytes_std = math.sqrt(bytes_var)

        label = 1 if rec["attack_lines"] > 0 else 0
        attack_type = classify_attack_family(rec["attack_labels"]) if label == 1 else "normal"

        rows.append({
            "scenario": scenario,
            "host": host,
            "src_ip": ip,
            "window_start": bucket_id * WEB_WINDOW_SEC,
            "req_count": n,
            "active_span": active_span,
            "req_per_active_sec": n / max(active_span, 1.0),
            "iat_mean": iat_mean,
            "iat_std": iat_std,
            "unique_url_count": len(rec["urls"]),
            "unique_url_ratio": len(rec["urls"]) / n,
            "err_4xx_ratio": rec["err_4xx"] / n,
            "err_404_ratio": rec["err_404"] / n,
            "err_401_403_ratio": rec["err_401_403"] / n,
            "err_5xx_ratio": rec["err_5xx"] / n,
            "url_len_mean": rec["url_len_sum"] / n,
            "url_entropy_mean": rec["url_ent_sum"] / n,
            "post_head_ratio": rec["post_head_cnt"] / n,
            "sensitive_path_ratio": rec["sensitive_cnt"] / n,
            "resp_bytes_mean": bytes_mean,
            "resp_bytes_std": bytes_std,
            "unique_ua_count": len(rec["uas"]),
            "attack_lines": rec["attack_lines"],
            "attack_type": attack_type,
            "label": label,
        })

    df = pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)
    stats = {
        "scenario": scenario,
        "access_files_count": len(access_files),
        "total_raw_lines": total_lines,
        "parsed_lines": parsed_lines,
        "labeled_attack_lines": labeled_attack_lines,
        "total_windows": int(len(df)),
        "normal_windows": int((df["label"] == 0).sum()),
        "attack_windows": int((df["label"] == 1).sum()),
        "attack_window_pct": round(float((df["label"] == 1).mean() * 100), 3),
        "attack_types_windows": df["attack_type"].value_counts().to_dict(),
        "raw_attack_label_lines": dict(attack_label_dist),
        "time_min": datetime.fromtimestamp(int(df["window_start"].min()), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "time_max": datetime.fromtimestamp(int(df["window_start"].max()), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df, stats


def process_ssh_log() -> tuple[pd.DataFrame, dict]:
    """Đọc và trích xuất đặc trưng cửa sổ 60s cho bộ Loghub SSH.log."""
    ssh_path = RAW_DIR / "openssh" / "SSH.log"
    buckets: dict[tuple[str, int], dict] = {}
    ip_ever_accepted: set[str] = set()
    total_lines = 0
    parsed_lines = 0

    # Vòng 1: thu thập tập IP có phiên đăng nhập thành công thực sự
    with open(ssh_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Accepted password" in line or "Accepted publickey" in line:
                m_ip = SSH_IP_RE.search(line)
                if m_ip:
                    ip_ever_accepted.add(m_ip.group(1))

    # Vòng 2: parse và gom cửa sổ 60 giây theo IP nguồn
    with open(ssh_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total_lines += 1
            m_ts = SSH_TS_RE.match(line)
            m_ip = SSH_IP_RE.search(line)
            if not m_ts or not m_ip:
                continue
            ts_str = m_ts.group(1)
            year = 2015 if ts_str.startswith("Dec") else 2016
            try:
                ts = int(datetime.strptime(f"{year} {ts_str}", "%Y %b %d %H:%M:%S").replace(tzinfo=LOCAL_TZ).timestamp())
            except ValueError:
                continue
            parsed_lines += 1
            ip = m_ip.group(1)
            bucket_id = ts // SSH_WINDOW_SEC
            key = (ip, bucket_id)

            rec = buckets.get(key)
            if rec is None:
                rec = {
                    "timestamps": [],
                    "users": set(),
                    "event_count": 0,
                    "failed_pwd": 0,
                    "failed_invalid": 0,
                    "invalid_user": 0,
                    "pam_fail": 0,
                    "disconnect": 0,
                    "no_ident": 0,
                    "rev_dns_fail": 0,
                    "accepted": 0,
                }
                buckets[key] = rec

            rec["timestamps"].append(ts)
            rec["event_count"] += 1

            m_u = SSH_USER_RE.search(line)
            if m_u:
                rec["users"].add(m_u.group(1))

            if "Accepted password" in line or "Accepted publickey" in line:
                rec["accepted"] += 1
            elif "Failed password for invalid user" in line:
                rec["failed_pwd"] += 1
                rec["failed_invalid"] += 1
            elif "Failed password" in line:
                rec["failed_pwd"] += 1
            elif "Invalid user" in line:
                rec["invalid_user"] += 1
            elif "authentication failure" in line:
                rec["pam_fail"] += 1
            elif "Did not receive identification string" in line:
                rec["no_ident"] += 1
            elif "reverse mapping checking" in line:
                rec["rev_dns_fail"] += 1
            elif "Disconnected from" in line or "Received disconnect" in line or "Connection closed" in line:
                rec["disconnect"] += 1

    rows = []
    for (ip, bucket_id), rec in buckets.items():
        n = rec["event_count"]
        ts_list = sorted(rec["timestamps"])
        if len(ts_list) > 1:
            diffs = np.diff(ts_list)
            iat_mean = float(np.mean(diffs))
            iat_std = float(np.std(diffs))
            active_span = float(ts_list[-1] - ts_list[0])
        else:
            iat_mean = float(SSH_WINDOW_SEC)
            iat_std = 0.0
            active_span = 0.0

        total_fail_signals = rec["failed_pwd"] + rec["invalid_user"] + rec["pam_fail"]

        # Nhãn suy diễn hồi cứu, có sử dụng IP từng thành công trên toàn tệp.
        # 0 (normal): IP có phiên Accepted trong cửa sổ hoặc thuộc IP quản trị hợp lệ không dò quét
        # 1 (attack): IP chưa từng được xác thực thành công và phát sinh hành vi brute-force/scan rõ rệt
        # -1 (ambiguous): các dòng ngắt kết nối đơn lẻ không đủ tín hiệu để gán nhãn kiểm thử chắc chắn
        if rec["accepted"] > 0 and rec["invalid_user"] == 0 and rec["failed_pwd"] <= 2:
            label = 0
            attack_type = "normal_ssh"
        elif ip in ip_ever_accepted and total_fail_signals <= 1 and rec["no_ident"] == 0 and rec["rev_dns_fail"] == 0:
            label = 0
            attack_type = "normal_ssh"
        elif ip not in ip_ever_accepted and (
            total_fail_signals >= 3 or rec["failed_invalid"] >= 1 or rec["no_ident"] >= 1 or rec["rev_dns_fail"] >= 1
        ):
            label = 1
            if rec["failed_pwd"] + rec["pam_fail"] >= 5:
                attack_type = "ssh_bruteforce_high"
            elif rec["no_ident"] >= 1:
                attack_type = "ssh_banner_scan"
            else:
                attack_type = "ssh_bruteforce_probe"
        else:
            label = -1
            attack_type = "ambiguous"

        rows.append({
            "src_ip": ip,
            "window_start": bucket_id * SSH_WINDOW_SEC,
            "event_count": n,
            "active_span": active_span,
            "event_rate": n / max(active_span, 1.0),
            "iat_mean": iat_mean,
            "iat_std": iat_std,
            "failed_pwd_count": rec["failed_pwd"],
            "invalid_user_count": rec["invalid_user"],
            "pam_fail_count": rec["pam_fail"],
            "disconnect_count": rec["disconnect"],
            "no_ident_count": rec["no_ident"],
            "rev_dns_fail_count": rec["rev_dns_fail"],
            "unique_user_count": len(rec["users"]),
            "fail_ratio": total_fail_signals / n,
            "disconnect_ratio": rec["disconnect"] / n,
            "attack_type": attack_type,
            "label": label,
        })

    df_all = pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)
    df_clean = df_all[df_all["label"].isin([0, 1])].reset_index(drop=True)
    stats = {
        "total_raw_lines": total_lines,
        "parsed_lines": parsed_lines,
        "total_windows_all": int(len(df_all)),
        "ambiguous_dropped": int((df_all["label"] == -1).sum()),
        "total_windows_labeled": int(len(df_clean)),
        "normal_windows": int((df_clean["label"] == 0).sum()),
        "attack_windows": int((df_clean["label"] == 1).sum()),
        "attack_window_pct": round(float((df_clean["label"] == 1).mean() * 100), 3),
        "attack_types_windows": df_clean["attack_type"].value_counts().to_dict(),
    }
    return df_clean, stats


def mask_sources(frame, prefix):
    """Thay địa chỉ sau khi gom cửa sổ, trước khi ghi dữ liệu ra đĩa."""
    codes, _ = pd.factorize(frame["src_ip"], sort=False, use_na_sentinel=False)
    frame["src_ip"] = [f"{prefix}-{i+1:04d}" for i in codes]


def main() -> None:
    for scenario in ("fox", "harrison"):
        base = RAW_DIR / scenario
        if not (base / "labels").is_dir() or not any((base / "gather").rglob("*access.log*")):
            raise FileNotFoundError(f"Thiếu nhật ký hoặc nhãn của {scenario}. Xem README.md.")
    if not (RAW_DIR / "openssh" / "SSH.log").is_file():
        raise FileNotFoundError("Thiếu data/raw/openssh/SSH.log. Xem README.md.")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Đang phân tách và trích xuất đặc trưng Web Log (AIT-LDS v2.1 - fox)...")
    df_fox, stats_fox = process_web_scenario("fox")
    print("   Xong fox:", json.dumps(stats_fox, ensure_ascii=False))

    web_dfs = [df_fox]
    web_stats = {"fox": stats_fox}

    harrison_gather = RAW_DIR / "harrison" / "gather"
    if harrison_gather.exists() and any(harrison_gather.rglob("*access.log*")):
        print("2. Đang phân tách và trích xuất đặc trưng Web Log (AIT-LDS v2.1 - harrison)...")
        df_har, stats_har = process_web_scenario("harrison")
        print("   Xong harrison:", json.dumps(stats_har, ensure_ascii=False))
        web_dfs.append(df_har)
        web_stats["harrison"] = stats_har

    df_web = pd.concat(web_dfs, ignore_index=True)

    # Đánh dấu phân tập theo trục thời gian & kịch bản (chống rò rỉ dữ liệu):
    # - Train: các ngày sạch trước khi tấn công bắt đầu ở fox & harrison
    # - Val  : giai đoạn có tấn công & sau tấn công của fox (từ 2022-01-18 00:00 UTC+7)
    # - Test : giai đoạn có tấn công & sau tấn công của harrison (từ 2022-02-08 00:00 UTC+7)
    fox_split_ts = int(datetime(2022, 1, 18, 0, 0, 0).replace(tzinfo=LOCAL_TZ).timestamp())
    har_split_ts = int(datetime(2022, 2, 8, 0, 0, 0).replace(tzinfo=LOCAL_TZ).timestamp())

    splits = []
    for row in df_web.itertuples(index=False):
        if row.scenario == "fox":
            splits.append("train" if row.window_start < fox_split_ts else "val")
        else:
            splits.append("train" if row.window_start < har_split_ts else "test")
    df_web["split"] = splits

    # Xác minh không có bất kỳ mẫu tấn công nào lọt vào tập Train
    train_attacks = int(((df_web["split"] == "train") & (df_web["label"] == 1)).sum())
    print(f"   Kiểm tra sạch tập Train Web: attack_in_train = {train_attacks}")
    assert train_attacks == 0, "Phát hiện mẫu tấn công lọt vào tập Train!"

    web_out = PROCESSED_DIR / "web_windows.csv"
    mask_sources(df_web, "WEB")
    df_web.to_csv(web_out, index=False)
    print(f"   Đã lưu {web_out} ({len(df_web):,} hàng, {df_web.shape[1]} cột)")

    print("3. Đang phân tách và trích xuất đặc trưng SSH Log (Loghub OpenSSH)...")
    df_ssh, stats_ssh = process_ssh_log()
    ssh_out = PROCESSED_DIR / "ssh_windows.csv"
    mask_sources(df_ssh, "SSH")
    df_ssh.to_csv(ssh_out, index=False)
    print("   Xong SSH:", json.dumps(stats_ssh, ensure_ascii=False))
    print(f"   Đã lưu {ssh_out} ({len(df_ssh):,} hàng, {df_ssh.shape[1]} cột)")

    summary = {
        "web": web_stats,
        "web_splits": df_web.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
        "ssh": stats_ssh,
    }
    with open(TABLES_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nĐã lưu tóm tắt dữ liệu tại outputs/tables/dataset_summary.json")


if __name__ == "__main__":
    main()
