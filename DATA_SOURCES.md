# Nguồn dữ liệu và cách tạo lại các bảng đặc trưng

Gói thực nghiệm đã có hai bảng đặc trưng và các dự đoán. Chỉ cần tải nhật ký gốc nếu muốn chạy lại [bước 01 để trích xuất đặc trưng](src/01_parse_and_featurize.py). Mỗi bộ dữ liệu có nguồn và điều kiện sử dụng riêng.

## Web · AIT Log Data Set V2.1

**Tác giả** — Max Landauer, Florian Skopik, Maximilian Frank, Wolfgang Hotwagner, Markus Wurzenberger và Andreas Rauber (2026). [AIT Log Data Set V2.1, Zenodo](https://doi.org/10.5281/zenodo.19483937).

Hai kịch bản mô phỏng `fox` và `harrison` cung cấp 1.071.227 dòng nhật ký Apache. Chương trình ghép dòng với nhãn, gom theo máy chủ, nguồn và khoảng 10 giây, tính đặc trưng, thay IP bằng mã và chia tập theo thời gian.

Dữ liệu Web đã biến đổi trong [web_windows.csv](data/processed/web_windows.csv) và [web_test_predictions.csv](outputs/tables/web_test_predictions.csv) được chia sẻ theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), cùng giấy phép với nguồn AIT-LDS. Khi sử dụng lại, ghi công tác giả, dẫn nguồn, nêu thay đổi, chỉ sử dụng phi thương mại và chia sẻ bản chuyển thể theo cùng điều kiện.

- Landauer và cộng sự (2021). [Have It Your Way: Generating Customized Log Datasets With a Model-Driven Simulation Testbed](https://doi.org/10.1109/TR.2020.3031317). IEEE Transactions on Reliability, 70(1), 402–415.
- Landauer và cộng sự (2023). [Maintainable Log Datasets for Evaluation of Intrusion Detection Systems](https://doi.org/10.1109/TDSC.2022.3201582). IEEE Transactions on Dependable and Secure Computing, 20(4), 3466–3482.

## SSH · Loghub

**Nguồn** — [LogPAI, Loghub](https://github.com/logpai/loghub), [bản lưu trên Zenodo năm 2021](https://doi.org/10.5281/zenodo.3227177), tệp `SSH.tar.gz`. Bản ghi Zenodo ghi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Giữ thông báo của LogPAI bên dưới khi phân phối lại.

**Bài báo** — Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu và Michael R. Lyu (2023). [Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics](https://doi.org/10.1109/ISSRE59848.2023.00071). IEEE ISSRE, 355–366.

Tệp `SSH.log` có 655.146 ký tự xuống dòng và một dòng cuối không có ký tự kết thúc. Chương trình đọc đủ 655.147 dòng, tính thống kê theo nguồn và khoảng 60 giây rồi gán nhãn theo quy tắc. Các bản [ssh_windows.csv](data/processed/ssh_windows.csv) và [ssh_test_predictions.csv](outputs/tables/ssh_test_predictions.csv) chứa mã định danh nguồn thay cho địa chỉ IP. Các trường định danh không được dùng để học mô hình.

### Thông báo gốc của LogPAI

> Loghub License: The datasets are freely available for research or academic work, subject to the following condition: For any usage or distribution of the loghub datasets, please refer to the loghub repository URL (https://github.com/logpai/loghub) and cite the loghub paper (Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics) where applicable. The above license notice shall be included in all copies of the datasets.

## Tạo lại dữ liệu từ nhật ký thô

1. Giải nén hai kịch bản AIT-LDS. Giữ nguyên đường dẫn con trong `gather` và `labels` để nhãn khớp với tên tệp và số dòng.
2. Giải nén `SSH.tar.gz` và đặt tệp `SSH.log` theo cây thư mục bên dưới.
3. Dùng môi trường Python đã cài theo [README](README.md) để chạy bước 01 bằng lệnh bên dưới. Sau đó chạy lần lượt các bước 02 đến 05 và `kiem_tra_nhanh.py` như trong README. Nên dùng một bản sao vì các lệnh này sẽ ghi đè dữ liệu và kết quả cũ.

```text
data/raw/
├── fox/
│   ├── gather/
│   └── labels/
├── harrison/
│   ├── gather/
│   └── labels/
└── openssh/
    └── SSH.log
```

```powershell
.\.venv\Scripts\python.exe src\01_parse_and_featurize.py
```

Để tái lập các mốc `window_start` của thực nghiệm, bước 01 dùng múi giờ UTC+7. Các mã định danh nguồn được gán theo thứ tự xuất hiện sau khi gom nhóm, riêng cho Web và SSH. Chúng dùng để đối chiếu các cửa sổ trong cùng bản dữ liệu. Nếu chạy lại bước 01 thì cần tạo lại cả các tệp dự đoán tương ứng.

Thư mục `data/raw/` nằm trong `.gitignore`. Không đưa nhật ký gốc hay bảng đối chiếu mã với địa chỉ thật vào kho công khai.
