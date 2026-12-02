# PerioVision 2-Stage: Tách răng & Sàng lọc mức tiêu xương kẽ răng (%RBL)

## 1. Ý tưởng

- **Người dùng và tình huống:** Bác sĩ Răng Hàm Mặt hoặc kỹ thuật viên chẩn đoán hình ảnh nha khoa khi đọc nhanh phim X-quang cận chóp (periapical) tại phòng khám cần đếm số răng, khoanh vùng các vách xương kẽ răng có nguy cơ tiêu xương nha chu theo 3 mức (`< 15%`, `15–33%`, `> 33%`), đồng thời lọc ra những vách nhập nhằng để bác sĩ ưu tiên kiểm tra lại bằng mắt.
- **Chỉ số kỳ vọng đặt ra trước khi đo trên dữ liệu chưa thấy (`Lab-Test`):**
  - **Stage 1 (Tách từng răng):** Recall khớp từng răng ở `IoU ≥ 0.50` đạt **≥ 0.85** trên cả hàm trên và hàm dưới, vượt mốc baseline tách răng trước đây của dự án nghiên cứu liên quan (`pd-s141-2`: `0.778` hàm trên / `0.769` hàm dưới).
  - **Stage 2 (Phân loại 3 mức `%RBL` theo vách):** `Macro-F1 ≥ 0.70`, `Recall(> 33%) ≥ 0.75` ở mức sàng lọc tự động, và sau khi áp dụng luật gắn cờ ca tin cậy thấp (`cls_conf` chọn trên `Lab-Val`), độ chính xác trên tập giữ lại tự tin đạt **≥ 0.80**.

## 2. Dữ liệu (data card)

- **Nguồn gốc công khai & giấy phép:** Ảnh X-quang cận chóp và mask từng răng lấy từ bộ dữ liệu công khai **DenPAR** (Rasnayaka et al., *Scientific Data* 12:1615, 2025, DOI `10.1038/s41597-025-05906-9`, giấy phép **CC BY 4.0**). Bộ DenPAR gốc đã được ẩn danh toàn bộ thông tin bệnh nhân (chỉ giữ mã phim số và ảnh cắt chuẩn hoá, không chứa tên hay thông tin định danh cá nhân).
- **Phần tự xây dựng & tiền xử lý trong bài này:**
  1. Chuyển toàn bộ `Masks (Tooth-wise)` thành nhãn polygon chuẩn YOLO-seg bằng [`scripts/prepare_data.py`](scripts/prepare_data.py).
  2. Dẫn xuất nhãn phân loại 3 mức `%RBL` theo từng vách kẽ răng từ bảng đo mốc giải phẫu (CEJ, mào xương ổ, chóp răng) bằng công thức `rbl_max = max(rblA, rblB)` theo chuẩn phân tầng nha chu (`0_low: < 15%`, `1_moderate: 15–33%`, `2_severe: > 33%`). Chỉ giữ các vách đạt cờ hợp lệ `in_use == 1` (đã loại `494` vách Training và `140` vách Validation chất lượng kém/bị che chắn) và có ít nhất một phía đo được `%RBL`.
  3. Tổng hợp ảnh đầu vào Stage 2 kích thước `448 × 704` (`compose_strip_rgb` trong [`src/strip_utils.py`](src/strip_utils.py)): phủ màu mờ 20% lên 2 mask răng (lam cho răng A, vàng hổ phách cho răng B) để mô hình nhận diện cặp răng đang xét, đồng thời **giữ nguyên 100% giá trị xám gốc tại vùng xương ổ kẽ răng**.
  4. **Lọc trùng MD5 & chống rò rỉ dữ liệu:** Loại **3 phim** `Training` trùng MD5 với `Validation` (`1029`, `29`, `903`) và **5 phim** trùng MD5 nội bộ trong `Training` (`1100`, `1217`, `1257`, `315`, `4`), giảm `650 → 642` phim `Training` duy nhất (lọc bỏ `18` vách thuộc các phim trùng và `55` vách bị `NaN` ở cả `rblA`, `rblB`).
  5. **Ranh giới bảo toàn tập test ngoài:** Bộ dữ liệu gốc còn có `DenPAR/Testing` (`200` phim) được giữ đóng băng hoàn toàn cho dự án nghiên cứu chính bên ngoài lab, tuyệt đối không đọc hay chạm vào trong bài này.
- **Cách chia tập & kiểm soát nhãn:** Chia theo `film_id` (`seed=141`, tỷ lệ `80/20`) trên `642` phim `Training` sạch thành `Lab-Train` và `Lab-Val` (mọi vách cùng phim nằm chung một tập), giữ toàn bộ `DenPAR/Validation` (`150` phim) làm `Lab-Test` (held-out). Tính nhất quán chia tập được kiểm tra bằng script tự động (0 trùng MD5/film giữa các tập trong [`docs/splits_manifest.json`](docs/splits_manifest.json)). Về nhãn: mask răng kế thừa từ DenPAR đã được bác sĩ nha khoa kiểm định, bảng `%RBL` đã lọc theo `in_use == 1` và kiểm tra NaN tự động; trong khuôn khổ 2 giờ lab chưa gán hay rà soát thủ công lại từng vách trong toàn bộ `361` vách `Lab-Test` (chỉ kiểm tra trực quan trên các ca mẫu và các ca lỗi như `film 31` còn sót mảnh mask phụ).

| Tập | Nguồn | Số phim | Mask răng (polygon) | Vách hợp lệ (`R0`) | `< 15%` (`0_low`) | `15–33%` (`1_moderate`) | `> 33%` (`2_severe`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Lab-Train` | 80% `DenPAR/Training` sạch | 514 | 2.272 | 1.319 | 590 | 396 | 333 |
| `Lab-Val` | 20% `DenPAR/Training` sạch | 128 | 576 | 315 | 160 | 85 | 70 |
| `Lab-Test` | 100% `DenPAR/Validation` | 150 | 655 | 361 | 153 | 122 | 86 |

*(Trong nhánh thử nghiệm `Base`, chỉ `Lab-Train` được nhân bản có định danh lớp `2_severe` từ `333` lên `590` mẫu để cân bằng lớp đa số; `Lab-Val` và `Lab-Test` giữ nguyên 100% không đổi.)*

## 3. Model và train

- **Kiến trúc 2 tầng & lý do chọn:**
  - **Stage 1 (`yolo26n-seg.pt`, `6.59 MB`):** Mô hình instance segmentation kích thước nano (`imgsz=640`, `epochs=50`, `batch=16`, `patience=15`, `seed=141`) đủ nhẹ để chạy suy luận cục bộ CPU/edge và xuất ONNX `< 15 MB` thay thế bộ tách răng cũ.
  - **Stage 2 (`yolo26n-cls.pt`, `3.19 MB`):** Phân loại 3 mức `%RBL` trên dải vách kẽ răng (`imgsz=256`, `epochs=40`, `batch=32`, `patience=12`, `seed=141`). Chỉ bật lật ngang (`fliplr=0.5`) và **tắt lật dọc (`flipud=0.0`)** vì hướng thân răng–chóp răng mang ý nghĩa giải phẫu bắt buộc (mọi phim hàm trên đã được chuẩn hoá lật dọc thống nhất hướng).
- **Nơi train & chọn ngưỡng trên `Lab-Val`:**
  - Huấn luyện trọn vòng bằng [`notebooks/train_day18_colab.ipynb`](notebooks/train_day18_colab.ipynb) trên **Google Colab GPU** (`ultralytics==8.4.225`).
  - Stage 1 đạt đỉnh `metrics/mAP50(M) = 0.9861` ở epoch `33` (`val` cuối epoch `50`: `0.9856`, thời gian train `452.2 s`). Quét ngưỡng `seg_conf` trên `Lab-Val` ([`docs/val-seg-conf-sweep.json`](docs/val-seg-conf-sweep.json)) cho `F1` cao nhất ở **`seg_conf = 0.45`** (`Precision = 0.9805`, `Recall = 0.9618`, `F1 = 0.9711`).
  - Stage 2 `R0` đạt đỉnh `val accuracy_top1 = 0.7778` ở epoch `18` (dừng sớm ở epoch `30`, `76.2 s`); bản `Base` đạt đỉnh `0.7683` ở epoch `17` (dừng sớm ở epoch `29`, `85.0 s`). Dựa trên `Macro-F1` trên `Lab-Val` (`0.7456` vs `0.7451`), chọn **`R0`** làm mô hình cuối (`models/cls_final.pt`) và quét ngưỡng gắn cờ trên `Lab-Val` chọn **`cls_conf = 0.70`** (tăng độ chính xác nhóm tin cậy lên `0.8571` với tỷ lệ gắn cờ `28.89% ≤ 35%`).
- **Đường dẫn log:** [`docs/seg-train-log.csv`](docs/seg-train-log.csv), [`docs/cls-r0-train-log.csv`](docs/cls-r0-train-log.csv), [`docs/cls-base-train-log.csv`](docs/cls-base-train-log.csv), [`docs/val-seg-conf-sweep.json`](docs/val-seg-conf-sweep.json), [`docs/val-experiment-r0-vs-base.json`](docs/val-experiment-r0-vs-base.json).

## 4. Đo trung thực

Kết quả test: Macro-F1 = 0.6445

Toàn bộ chỉ số dưới đây được đo **đúng 1 lần cuối** trên tập held-out **`Lab-Test`** (`DenPAR/Validation`, `150` phim, `655` răng, `361` vách hợp lệ) sau khi đã khoá weights và ngưỡng (`seg_conf = 0.45`, `cls_conf = 0.70`). Log đầy đủ lưu tại [`docs/test-metrics.txt`](docs/test-metrics.txt) và [`docs/test-metrics.json`](docs/test-metrics.json).

| Tầng | Chỉ số trên `Lab-Test` | Kết quả đạt được | Đối chiếu với kỳ vọng Mục 1 |
|---|---|---:|---|
| Stage 1 (`yolo26n-seg`) | Mask `mAP50` / `mAP50-95` | **0.9827** / **0.8645** | Độ khớp mask rất cao trên `150` phim |
| Stage 1 (`yolo26n-seg`) | IoU ≥ 0.50 `Precision` / `Recall` / `F1` | **0.9812** / **0.9542** / **0.9675** | **Vượt** mốc `≥ 0.85` (`TP=625, FP=12, FN=30`) |
| Stage 1 theo hàm | Recall `upper` / `lower` (IoU ≥ 0.50) | **0.9540** / **0.9531** | **Vượt** baseline `pd-s141-2` (`0.778` / `0.769`) |
| Stage 2 (`yolo26n-cls`, `R0`) | `Accuracy` / `Macro-F1` / `QWK` | **0.6648** / **0.6445** / **0.6821** | **Chưa đạt** kỳ vọng `Macro-F1 ≥ 0.70` (CM: `[[135,17,1],[59,45,18],[9,17,60]]`) |
| Stage 2 nhóm nặng (`> 33%`) | `F1(>33%)` / `Recall(>33%)` / `Precision(>33%)` | **0.7273** / **0.6977** / **0.7595** | **Chưa đạt** kỳ vọng `Recall(>33%) ≥ 0.75` (trên `86` vách nặng) |
| Cơ chế gắn cờ lâm sàng | Độ chính xác phần tự tin (`cls_conf=0.70`, `margin=0.15`) | **0.8045** (trên `220/361` vách) | **Đạt** mốc `≥ 0.80`; gắn cờ `141` vách (`39.06%`), tỷ lệ sai trong nhóm gắn cờ `55.32%` |

### Phân tích lỗi gần ngưỡng vs. xa ngưỡng trên `Lab-Test`

Để kiểm tra xem mô hình Stage 2 sai chủ yếu do **thiếu mẫu hình thái tiêu xương nặng** hay do **nhiễu nhãn quanh biên cắt `15%` và `33%`**, báo cáo tách **121/361** ca dự đoán sai (`33.52%`, lưu tại [`docs/p3-boundary-error-analysis.json`](docs/p3-boundary-error-analysis.json)) theo khoảng cách từ giá trị `%RBL` thật tới hai ngưỡng cắt:

| Vùng khoảng cách tới `15%` / `33%` | Tổng số vách | Số vách sai | Tỷ lệ lỗi |
|---|---:|---:|---:|
| Gần ngưỡng (`≤ 3.0` điểm %) | 97 | 50 | **51.55%** |
| Xa ngưỡng (`> 3.0` điểm %) | 264 | 71 | **26.89%** |
| Gần ngưỡng (`≤ 5.0` điểm %) | 149 | 65 | **43.62%** |
| Xa ngưỡng (`> 5.0` điểm %) | 212 | 56 | **26.42%** |

Tỷ lệ lỗi vùng sát biên `≤ 3%` cao gần gấp đôi vùng xa ngưỡng (`51.55%` vs `26.89%`), tập trung mạnh nhất ở lớp trung gian `1_moderate` (`63.11%` lỗi, trong đó `59/77` ca bị đoán tụt xuống `0_low`), cho thấy nhiễu phân lớp tại biên cắt cứng `15%`/`33%` rất lớn. Tuy nhiên vẫn còn `26/86` ca lỗi ở lớp nặng `2_severe` (`30.23%`), chứng tỏ dữ liệu/kiến trúc hiện tại cũng còn hụt ở nhóm tổn thương nặng.

### Phân tích 4 lỗi thật trên `Lab-Test` (kèm ảnh)

1. **Lỗi đúng biên cắt `33.0%` (`Validation_1210_0`, hàm dưới, R47–R46):** `%RBL` thực đo đúng `33.0%` (`min_dist = 0.0%`), thuộc nhãn `1_moderate` (`15–33%`), nhưng mô hình dự đoán `2_severe` (`p_severe = 0.91`). Quan sát ảnh cho thấy phần xương vách tụt xuống khá sâu dưới đường CEJ răng hàm lớn, nên nhãn rời rạc tại đúng biên `33.0%` gây lệch lớp ngay cả khi hình thái rất gần mức nặng.
   ![Lỗi gần ngưỡng 33% Validation_1210_0](docs/errors/err_cls_near_1_Validation_1210_0.png)

2. **Lỗi sát biên `15.0%` kết hợp mất góc ảnh (`Validation_66_0`, hàm dưới, R22–R21):** `%RBL = 14.9%` (`min_dist = 0.1%`, nhãn `0_low`), bị đoán sang `1_moderate` (`p_moderate = 0.52`, `p_low = 0.35`). Răng bên trái bị cắt sát mép trắng của phim khiến mốc CEJ khó quan sát; rất đáng chú ý là **luật gắn cờ đã bắt đúng ca này** (`needs_review = True`).
   ![Lỗi gần ngưỡng 15% Validation_66_0](docs/errors/err_cls_near_2_Validation_66_0.png)

3. **Lỗi nặng xa ngưỡng do mất xương bất đối xứng (`Validation_41_0`, hàm dưới, R47–R46):** `rblA = 17.4%` nhưng `rblB = 70.7%` (`rbl_max = 70.7%`, `2_severe`), bị đoán nhầm thành `0_low` (`p_low = 0.53`, `p_moderate = 0.36`, `p_severe = 0.11`). Hai thân răng nằm sát nhau tạo khe hẹp phía cổ răng và vùng chóp có vệt sáng trắng ở đáy phim làm bộ phân loại bám theo phía ít tiêu xương (`17.4%`), nhưng **cơ chế gắn cờ vẫn chặn được** (`max_prob = 0.53 < 0.70`).
   ![Lỗi xa ngưỡng Validation_41_0](docs/errors/err_cls_other_1_Validation_41_0.png)

4. **Lỗi tách răng ở mép phim (`film_1174`, Stage 1):** Đạt `TP=2, FP=1, FN=2`. Ở rìa trái có mảnh răng bị tách làm hai contour đỏ chồng nhau, còn ở rìa phải có một phần răng mảnh nằm sát mép phim bị bỏ sót (`FN`).
   ![Lỗi tách răng Stage 1 film 1174](docs/errors/err_seg_1_film_1174.png)

- **Giới hạn của phép đo:** Stage 2 trong mục 4 được đo offline trên các dải strip chuẩn hoá sẵn (dùng mask GT và thông tin hàm đã biết), còn khi chạy app thực tế trên ảnh phim mới sẽ dùng vùng cắt sinh ra từ mask dự đoán của Stage 1; đồng thời lớp `1_moderate` hiện có recall thấp (`0.3689`) và Stage 2 chưa đạt kỳ vọng ban đầu nên app chỉ phù hợp làm công cụ hỗ trợ sàng lọc có gắn cờ bác sĩ kiểm lại, chưa dùng thay chẩn đoán độc lập.

## 5. App

Ứng dụng web Gradio tại [`src/app.py`](src/app.py) và pipeline [`src/pipeline.py`](src/pipeline.py) thực hiện nhiều bước hậu xử lý lâm sàng ngoài việc vẽ khung:
1. Chuẩn hoá tỉ lệ phim đầu vào nếu chiều cao nằm ngoài khoảng `[450, 1400]` px để tránh crop sai tỉ lệ giải phẫu trên phim độ phân giải lạ.
2. Chạy **Stage 1** (chuyển đúng thứ tự kênh BGR cho Ultralytics), khử các mask răng trùng lặp chồng lấn (`overlap > 0.45`), sắp xếp trái–phải, rồi chỉ ghép cặp răng kề nhau khi khoảng hở ngang `≤ 1.2×` bề rộng răng trung bình và không nằm chồng cùng cột dọc (`cx_dist ≥ 0.45× min_width` để chặn mảnh răng bị tách đôi tạo vách giả).
3. Tự động lật dọc phim hàm trên để đồng bộ hướng thân–chóp răng, cắt dải `448 × 704` quanh vách kẽ răng và phủ màu mờ hai răng kề nhau.
4. Chạy **Stage 2** tính phân bố xác suất 3 mức, **đếm số răng, số vách theo từng mức `<15% / 15–33% / >33%`**, đưa **cảnh báo tổng hợp toàn phim** và tự động gắn cờ **`Cần bác sĩ xem`** cho từng vách khi `max_prob < 0.70` hoặc hiệu xác suất top-1 trừ top-2 (`margin`) `< 0.15`.

Demo: docs/demo.gif

Minh hoạ chạy thật end-to-end với weights trong `models/` và pipeline đã sửa lỗi kênh màu & lọc mảnh chồng trên 3 phim thuộc `Lab-Test`:
- **Ca đúng (`01_ca_dung.png` — film `1225`, hàm dưới):** Phát hiện `4` vùng mask (chặn được mảnh tách đôi `T1-T2` cùng cột bên rìa trái nên chỉ đánh giá `2` vách thật `T2-T3`, `T3-T4`), dự đoán chính xác cả `2` vách ở mức nặng `> 33%` (`p=0.99` và `1.00`, khớp nhãn thật `60.9%` và `58.5%`), không gắn cờ thừa.
- **Ca gần ngưỡng (`02_ca_gan_nguong.png` — film `66`, hàm dưới):** Chặn thành công vách giả `T5-T6` ở mảnh tách đôi mép phải (còn `4` vách), bắt đúng 2 vách nặng `84.7%` (`V2`, `V3` đạt `0.90` và `0.99`), đồng thời gắn cờ `V1` (vách `14.9%` sát ngưỡng `15%`, `p_moderate=0.55 < 0.70`) để bác sĩ xem lại.
- **Ca sai có gắn cờ (`03_ca_loi.png` — film `70`, hàm dưới):** Vách `V1` có `%RBL = 63.4%` nhưng pipeline dự đoán `15–33%` (`p=0.58`), bỏ sót cảnh báo nặng toàn phim — tuy nhiên **cả 2 vách đều bị gắn cờ `Cần bác sĩ xem`** (`p_max = 0.58` và `0.66 < 0.70`), ngăn việc trả kết quả tự tin sai.

| Ca đúng (`film 1225`) | Ca gần ngưỡng (`film 66`) | Ca sai có gắn cờ (`film 70`) |
|---|---|---|
| ![Ca đúng film 1225](docs/demo/01_ca_dung.png) | ![Ca gần ngưỡng film 66](docs/demo/02_ca_gan_nguong.png) | ![Ca sai film 70](docs/demo/03_ca_loi.png) |

## 6. Thử nghiệm thêm (tuỳ chọn)

Trên cùng tập **`Lab-Val`** (`315` vách) với cùng kiến trúc `yolo26n-cls.pt` và siêu tham số (`imgsz=256`, `batch=32`, `seed=141`), bài làm so sánh phương án **`R0`** (dữ liệu gốc mất cân bằng: `590 / 396 / 333`) với **`Base`** (nhân bản oversampling lớp nặng `> 33%` trong `Lab-Train` lên `590 / 396 / 590`, giữ nguyên `Lab-Val`) để kiểm tra liệu tăng lặp mẫu nặng thật có cải thiện đáng kể hiệu năng hay không — số liệu ghi tại [`docs/val-experiment-r0-vs-base.json`](docs/val-experiment-r0-vs-base.json):

| Phương án trên `Lab-Val` | `Accuracy` | `Macro-F1` | `F1(>33%)` | `Recall(>33%)` | `Precision(>33%)` | `QWK` |
|---|---:|---:|---:|---:|---:|---:|
| **`R0`** (gốc) | **0.7778** | **0.7456** | **0.8286** | 0.8286 | **0.8286** | 0.7765 |
| **`Base`** (oversampling `> 33%`) | 0.7683 | 0.7451 | 0.8235 | **0.9000** | 0.7590 | **0.7811** |

Oversampling thuần túy giúp `Recall(>33%)` tăng mạnh từ `0.8286` lên `0.9000` (+7.14 điểm %) và nhích `QWK` (`0.7811`), nhưng đánh đổi bằng việc `Precision(>33%)` giảm từ `0.8286` xuống `0.7590` (tăng báo động giả từ lớp nhẹ/trung bình), khiến `Macro-F1` thấp hơn nhẹ so với `R0` (`0.7451` vs `0.7456`). Vì vậy `R0` được chọn để chốt đo trên `Lab-Test`.

## 7. Hạn chế và bước tiếp

- **Lệch phân phối vùng cắt (domain gap):** Stage 2 được train và đo offline trên dải strip chuẩn hoá sẵn (dùng mask GT và góc chuẩn hoá), trong khi app end-to-end cắt trực tiếp từ mask dự đoán của Stage 1 (có thể bị tách mảnh răng như `film 66` hoặc lệch trục răng nghiêng).
- **Nút thắt tiền xử lý Stage 2 (`CenterCrop` & augmentation mặc định của `ultralytics`):** Kiểm tra mã nguồn `classify_transforms` và `classify_augmentations` sau khi chốt phép đo cho thấy trên dải ảnh dọc `448 × 704`, pipeline mặc định chạy `Resize(256)` rồi `CenterCrop(256)` làm cắt mất ~36% chiều dọc (xén phần CEJ/thân răng phía trên và chóp răng phía dưới — hai mốc bắt buộc để ước lượng `%RBL`), đồng thời `scale=0.5`, `erasing=0.4` và `auto_augment="randaugment"` lúc train có thể che/cắt vùng xương ổ kẽ răng hoặc làm lệch màu mask 2 răng.
- **Chọn hàm thủ công & lớp trung bình yếu:** Người dùng hiện phải chọn đúng `Hàm dưới` / `Hàm trên` trên giao diện; lớp `1_moderate` (`15–33%`) có tỷ lệ nhầm cao quanh biên cắt `15%` và `33%`.
- **Bước tiếp nếu có thêm một tuần:**
  1. Pad vuông (letterbox) dải kẽ răng `448 × 704 → 704 × 704` trước khi đưa vào `YOLO-cls`, nâng `imgsz=384` và giữ augmentation bảo toàn giải phẫu (`erasing=0.0`, `auto_augment=None`, `hsv_h=0.0`, `hsv_s=0.0`, `scale=0.10`) để giữ nguyên 100% chiều dài CEJ–chóp răng.
  2. Bổ sung bộ phân loại tự động `upper/lower` (hoặc ước lượng góc trục răng) trước khi cắt dải để bỏ thao tác chọn tay.
  3. Fine-tune Stage 2 trên chính các dải cắt ra từ Stage 1 (`YOLO-seg`) kết hợp hồi quy giá trị `%RBL` liên tục thay vì chia 3 ngưỡng cứng ngay từ đầu.

## 8. Cách chạy lại

### Chạy ngay ứng dụng & kiểm thử sau khi clone (dùng trọng số `models/` và phim mẫu `samples/` có sẵn trong repo)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/app.py
```

Kiểm tra định dạng báo cáo và toàn bộ bộ test tự động từ gốc repo:

```bash
python verify.py
pytest -v tests/
```

*(Các đường dẫn trọng số & ngưỡng mặc định mà `src/app.py` đọc trực tiếp: `models/seg_final.pt`, `models/cls_final.pt`, `models/seg_conf.txt`, `models/cls_conf.txt`.)*

### Chuẩn bị lại dữ liệu & train lại từ đầu (khi có thư mục dữ liệu DenPAR + bảng mốc `%RBL` tại `<DATA_ROOT>`)

```bash
python scripts/prepare_data.py --p141-root <DATA_ROOT>
```

Lệnh trên xuất `dataset/` và `build/day18_denpar_data.zip`; sau đó mở [`notebooks/train_day18_colab.ipynb`](notebooks/train_day18_colab.ipynb) trên Google Colab GPU (Runtime T4/L4) để chạy **Run All**, rồi giải nén `models/` và `docs/` từ `day18_outputs.zip` về gốc repo.
