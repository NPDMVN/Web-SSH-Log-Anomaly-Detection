# Phát hiện bất thường trong nhật ký Web và SSH

Một đợt quét thư mục có thể tạo ra hàng nghìn yêu cầu trong vài giây. Một lệnh qua webshell đôi khi chỉ để lại một dòng. Nếu chỉ đếm số yêu cầu, ta sẽ bỏ sót những hành vi nào? Dự án này đối chiếu **Isolation Forest, PCA, K-Means và DBSCAN** với dữ liệu Apache và OpenSSH. Riêng với Web, dự án còn so sánh các mô hình với quy tắc đếm yêu cầu.

**Học phần Chuyên đề chuyên sâu ANKGM 1** · Khoa Công nghệ Thông tin, Trường Đại học Nguyễn Tất Thành

[Tải mã nguồn và dữ liệu (.zip)](https://github.com/NPDMVN/Web-SSH-Log-Anomaly-Detection/archive/refs/heads/main.zip) · [Chương trình kiểm chứng](kiem_tra_nhanh.py) · [Bảng kết quả](outputs/tables/) · [Biểu đồ](outputs/figures/) · [Nguồn dữ liệu](DATA_SOURCES.md)

## Kết quả chính

| Tập kiểm thử | Phương pháp | Phát hiện đúng | Báo nhầm | Bỏ sót | F1 | Tỷ lệ báo động giả |
|---|---|---:|---:|---:|---:|---:|
| Web · harrison | PCA theo sai số tái tạo (PCA-RE) | 163 | 3 | 9 | 96,45% | 0,05% |
| Web · harrison | Đếm từ 517 yêu cầu trong 10 giây | 161 | 0 | 11 | 96,70% | 0,00% |
| SSH · OpenSSH | DBSCAN theo khoảng cách tới điểm lõi | 735 | 1 | 1 | 99,86% | 2,44% |

**Web.** PCA-RE phát hiện thêm hai cửa sổ, đều ở cuối đợt quét. Cả hai phương pháp cùng báo ở cửa sổ thứ nhất của Dirb và thứ hai của WPScan. Cả hai đều bỏ sót sáu cửa sổ webshell. Trong 172 cửa sổ tấn công, có tới 158 cửa sổ thuộc cùng một đợt quét Dirb.

**SSH.** Có 736 cửa sổ nghi vấn và chỉ 41 cửa sổ mang nhãn 0. Nhãn tham chiếu được suy ra từ lịch sử IP và dấu hiệu xác thực trong chính nhật ký. F1 trên tập này phản ánh mức khớp với quy tắc gán nhãn. Muốn đánh giá trên hệ thống thật cần đối chiếu với sự cố đã được xác minh.

![Ma trận nhầm lẫn trên hai tập kiểm thử. Mỗi hàng là một nhãn tham chiếu.](outputs/figures/Hinh_4_2_confusion_matrix.png)

## Kiểm tra nhanh từ dữ liệu có sẵn

Tải và giải nén [bản ZIP](https://github.com/NPDMVN/Web-SSH-Log-Anomaly-Detection/archive/refs/heads/main.zip) rồi mở terminal tại thư mục chứa `requirements.txt`, hoặc dùng Git.

```bash
git clone https://github.com/NPDMVN/Web-SSH-Log-Anomaly-Detection.git
cd Web-SSH-Log-Anomaly-Detection
```

Thực nghiệm gốc dùng Python 3.14.7 trên Windows 11 (64 bit), CPU Intel Core i7-13700HX và 24 GB RAM. Các phiên bản thư viện được cố định trong [requirements.txt](requirements.txt). Bước kiểm tra nhanh chạy trên CPU, đọc hai bảng CSV và các kết quả đi kèm. Sau khi cài thư viện, có thể chạy ngoại tuyến.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe kiem_tra_nhanh.py
```

**macOS hoặc Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python kiem_tra_nhanh.py
```

Tệp [kiem_tra_nhanh.py](kiem_tra_nhanh.py) gồm ba phần tương ứng với phụ lục của tiểu luận.

- **A** kiểm tra dữ liệu đầu vào và cách chia tập (Bảng 2.3).
- **B** huấn luyện PCA và kiểm tra tác động của từng ngưỡng cảnh báo (Bảng 4.4).
- **C** đối chiếu dự đoán, so sánh PCA với quy tắc đếm yêu cầu và xác định vị trí cảnh báo đầu tiên (Bảng 4.5–4.6).

Nếu một điều kiện sai, chương trình dừng với `AssertionError`. Khi chạy thành công, kết quả có các dòng dưới đây. Các cột lần lượt là cấu hình, ngưỡng, F1, TP, FP và FN.

```text
mixed16 2.635923 0.9645 163 3 9
fox18 2.555873 0.9645 163 3 9
count 517.0 0.967 161 0 11
```

## Dữ liệu và cách chia tập

| Nguồn | Đơn vị phân tích | Số cửa sổ | Huấn luyện | Xác thực | Kiểm thử |
|---|---|---:|---:|---:|---:|
| [Apache](data/processed/web_windows.csv) | Kịch bản, máy chủ, nguồn, 10 giây | 50.590 | 35.794 | 9.014 | 5.782 |
| [OpenSSH](data/processed/ssh_windows.csv) | Nguồn, 60 giây | 21.338 | 120 | 6.738 | 777 |

- **Web** dùng các cửa sổ nhãn 0 của cả `fox` và `harrison` để huấn luyện, phần sau của `fox` để chọn ngưỡng và ngày cuối của `harrison` để kiểm thử. Mô hình chính dùng 16 biến. Phép đối chứng giữ cả 18 biến và chỉ học từ `fox` để kiểm tra ảnh hưởng của cách chọn biến và dữ liệu nền.
- **SSH** có 22.325 cửa sổ ban đầu. Sau khi loại 987 cửa sổ thiếu căn cứ gán nhãn, còn 21.338 cửa sổ. Các mốc phân chia dựa trên 201 cửa sổ nhãn 0 theo thời gian. Có 13.703 cửa sổ nhãn 1 trước mốc xác thực được loại khỏi cả ba tập, nên ba cột cuối cộng lại là 7.635.
- Cột `src_ip` chứa mã thay thế dạng `WEB-0001` hoặc `SSH-0001`. Mã nhất quán trong từng dịch vụ và tệp dự đoán tương ứng. Kho không chứa bảng ánh xạ, địa chỉ IP gốc hay nhật ký thô. Mô hình không dùng mã định danh nguồn, tên máy chủ, nhãn hoặc cột chia tập làm đặc trưng.

![Quy trình gom nhóm, tạo đặc trưng, huấn luyện và đánh giá](outputs/figures/Hinh_3_1_kien_truc_he_thong.png)

Bộ chuẩn hóa và mô hình được khớp trên tập huấn luyện. Ngưỡng của mỗi mô hình được chọn trên tập xác thực có nhãn theo F1, với mức FPR mục tiêu 1,5% cho Web và 5% cho SSH. Các ngưỡng sau đó được giữ cố định khi kiểm thử.

**Nếu chưa có mẫu tấn công để chọn ngưỡng thì sao?** Phép thử `normal_only_web` dùng 16.263 cửa sổ bình thường của `fox` để học PCA với 18 biến, rồi lấy phân vị 98,5% của sai số trên 8.888 cửa sổ bình thường. Tại ngưỡng 1,455901, mô hình phát hiện 164 cửa sổ tấn công trên `harrison` nhưng báo nhầm 155 lần. So với `fox18`, mô hình phát hiện thêm một cửa sổ và tăng 152 báo động giả.

## Huấn luyện lại và đối chiếu với tiểu luận

Với hai bảng CSV có sẵn trong [data/processed](data/processed/), chạy lần lượt các bước **02 đến 05**, sau đó chạy `kiem_tra_nhanh.py` để đối chiếu kết quả. Chỉ cần [bước 01](src/01_parse_and_featurize.py) khi muốn [tạo lại hai bảng từ nhật ký gốc](DATA_SOURCES.md).

Các lệnh dưới đây dùng môi trường Python vừa cài và ghi đè các tệp kết quả trong `outputs/`. Hãy dùng một bản sao nếu muốn giữ số đo thời gian ban đầu.

```powershell
.\.venv\Scripts\python.exe src\02_eda_and_pca.py
.\.venv\Scripts\python.exe src\03_train_and_evaluate.py
.\.venv\Scripts\python.exe src\04_error_explainability.py
.\.venv\Scripts\python.exe src\05_kiem_chung.py
.\.venv\Scripts\python.exe kiem_tra_nhanh.py
```

Trên macOS và Linux, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` và dùng dấu `/` trong đường dẫn.

| Bước và chương trình | Đối chiếu trong tiểu luận | Kết quả cần xem |
|---|---|---|
| [01 · Trích xuất đặc trưng](src/01_parse_and_featurize.py) | Bảng 2.1–2.3, Phụ lục A | [Thống kê dữ liệu](outputs/tables/dataset_summary.json), hai bảng [Web](data/processed/web_windows.csv) và [SSH](data/processed/ssh_windows.csv) |
| [02 · Khám phá dữ liệu và PCA](src/02_eda_and_pca.py) | Hình 2.1–2.4 | [Thống kê đặc trưng](outputs/tables/eda_stats.json), [biểu đồ](outputs/figures/) |
| [03 · Huấn luyện và đánh giá](src/03_train_and_evaluate.py) | Bảng 3.2, 4.1–4.2, Hình 3.1–3.2 | [Tham số và ngưỡng](outputs/tables/experiment_details.json), kết quả [Web](outputs/tables/web_results.csv) và [SSH](outputs/tables/ssh_results.csv) |
| [04 · Phân tích lỗi](src/04_error_explainability.py) | Bảng 4.3, Hình 4.1–4.4 | [Lỗi theo nhóm hành vi](outputs/tables/error_analysis.json), [biểu đồ](outputs/figures/) |
| [05 · Kiểm tra dự đoán và đối chứng](src/05_kiem_chung.py) | Bảng 4.5–4.6, mục 4.3, Phụ lục C | [Kết quả đối chứng](outputs/tables/kiem_chung.json), dự đoán [Web](outputs/tables/web_test_predictions.csv) và [SSH](outputs/tables/ssh_test_predictions.csv) |

Các bước 02, 03 và 04 dùng chung [dinh_dang_hinh.py](src/dinh_dang_hinh.py) để định dạng biểu đồ. Tệp này được nạp tự động.

`PR_AUC` là diện tích dưới đường Precision–Recall tính theo quy tắc hình thang. `AP` là Average Precision. `Infer_ms_per_1k` và `Infer_us_per_sample` cùng đo thời gian chấm điểm theo lô, với cách làm tròn khác nhau. Thời gian thực thi phụ thuộc vào máy và tải hệ thống.

## Nguồn và điều kiện sử dụng

Dữ liệu Web được trích từ [AIT Log Data Set V2.1](https://doi.org/10.5281/zenodo.19483937). Dữ liệu SSH đến từ [Loghub](https://github.com/logpai/loghub) của LogPAI, được mô tả trong [Zhu và cộng sự, ISSRE 2023](https://doi.org/10.1109/ISSRE59848.2023.00071). Xem [nguồn, giấy phép và cách tạo lại CSV từ nhật ký gốc](DATA_SOURCES.md) trước khi sử dụng lại dữ liệu.
