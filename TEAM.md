# Thành viên nhóm (Bài cá nhân)

Bài làm cá nhân trên repo riêng theo mẫu `K5-L3-Track4-DAY18-NguyenBaoTrung-2A202604013-2DPerceptionVisionApp`.

| Họ và tên | MSSV | Vai trò | Phần việc |
|---|---|---|---|
| Nguyễn Bảo Trung | 2A202604013 | Cá nhân | Chuẩn bị dữ liệu sạch MD5, train Stage 1 & 2 trên Colab, xây app 2 tầng & báo cáo |

## Đóng góp cá nhân (INDIVIDUAL)

### NguyenBaoTrung-2A202604013

- Hoàn thành toàn bộ pipeline chuẩn bị dữ liệu không rò rỉ (`scripts/prepare_data.py`), notebook huấn luyện & đo test (`notebooks/train_day18_colab.ipynb`), ứng dụng 2 tầng (`src/pipeline.py`, `src/app.py`) và báo cáo `REPORT.md`.
- Điều học được: cần kiểm tra kênh màu RGB/BGR khi truyền mảng NumPy vào `YOLO.predict()`, đồng thời kiểm tra `CenterCrop` mặc định khi xử lý ảnh dọc X-quang nha khoa để không cắt mất vùng mốc giải phẫu quan trọng.
