# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO tiền huấn luyện; các vòng train dùng cấu hình chuẩn `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh** cố định từ 3 đoạn ghi (`R04`, `R05`, `R06` — mỗi đoạn 10 ảnh), đã chốt mã băm `labels/test.sha256` = `c14d9ed794347063552a3013bd645c5be252bc48d4591d9027ae8c51cd1a918a` trước khi chạy baseline và train. Tổng **110 box** hợp lệ: **`car` 86**, **`truck` 12**, **`pedestrian` 12** (có 2 ảnh không có vật đạt tiêu chí là `d19_139.jpg` và `d19_267.jpg`; chiều cao box từ `16.0 px`, trung vị `28.0 px`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên có kiểm soát 20 ảnh trong 258 ảnh của `data/pool/images/`. Bộ chọn rải đều qua toàn bộ **7 đoạn ghi** của pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và cách nhau ít nhất 3 giây trong cùng đoạn ghi nhằm tránh frame liên tiếp trùng bối cảnh, phủ đa dạng ánh sáng/làn đường và không rò rỉ sang 3 đoạn ghi của tập test. Gán nhãn từ đầu thu được **53 box** (`car` 43, `truck` 4, `pedestrian` 6).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - **Xe motorhome / RV thân hộp cao (`Class C RV`) gán là `truck`**: Áp dụng nhất quán cho 2 xe RV thân hộp lớn trên tập test (`d19_272.jpg`) cũng như các xe camper/RV thân hộp cao trong tập train (`d19_085.jpg`, `d19_172.jpg`), vì thân thùng cao và kích thước tương đương xe tải hộp; các xe van chở khách hoặc camper thấp có kính hông đầy đủ giữ nhãn `car` (`d19_271.jpg`).
  - **Pickup gắn giá chở thang/đồ cố định (`utility rack`)**: Vẫn phân loại `car` theo `GUIDELINE.md` (`d19_151.jpg`), nhưng kéo box ôm trọn khung giá kim loại cố định gắn trên thùng và nóc cabin (chỉ bỏ anten mảnh).
  - **Rơ-moóc khung lưới đen che khuất xe kéo**: Khi nhìn từ sau chỉ thấy khung lưới mà không nhận diện được đầu xe kéo phía trước thì bỏ không gán (giữ nhất quán từ tập test, vòng 0 `d19_029.jpg`, vòng 1 `d19_102.jpg`, và đã xóa box dự đoán nhầm trên rơ-moóc này ở vòng 2 `d19_230.jpg`).
  - **Vật bị cột đèn, cây hoặc người che cắt đôi**: Giữ một box duy nhất bao trọn cả hai phần nhìn thấy (`d19_085.jpg`, `d19_192.jpg`, `d19_012.jpg`, `d19_094.jpg`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.638 | 0.816 | 0.727 | 0.769 | 0.857 | 0.279 | 0.777 |
| round0 | 20 | 0.635 | 0.897 | 0.709 | 0.792 | 0.924 | 0.354 | 0.627 |
| round1 | 35 | 0.666 | 0.884 | 0.764 | 0.820 | 0.927 | 0.415 | 0.655 |
| round2 | 50 | 0.733 | 0.852 | 0.836 | 0.844 | 0.939 | 0.475 | 0.785 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 47 / 20 / 0 / 11 / 4 | `d19_093.jpg` (`uncertainty = 0.9107`, 10 box ứng viên): có xe buýt nối khớp lớn khiến model gán nhầm thành `truck` (~0,5), kèm bóng tối mép trái làm sinh hai box chồng đè (`truck` và `car`) lên cùng một xe minivan. `d19_172.jpg` (`0.8839`) và `d19_151.jpg` (`0.8461`): nhiều xe đỗ xa sát ngưỡng 16 px, người đứng cạnh cột đèn và pickup lắp giá nóc cao. |
| round2 | 15 / 15 | 33 / 10 / 1 / 8 / 2 | `d19_207.jpg` (`uncertainty = 0.8509`, 6 box ứng viên): dãy xe đỗ bên lề bị cột đèn chia cắt và có bụi cây thấp che sát lốp (model kéo nhầm box xuống bụi cây cho xe `< 16 px`), kèm xe bị cắt mép trái. `d19_015.jpg` (`0.7922`) và `d19_230.jpg` (`0.7742`): cặp người đi bộ ngược sáng chiều và rơ-moóc khung lưới đen giữa đường dễ bị model dự đoán nhầm thành `car`. |

Không thực hiện vòng 3 (dừng sau khi hoàn thành và giải nén kết quả vòng 2; giữ `selections/round3.txt` và `prelabels/round3.xml` kèm theo).

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: So với `baseline` (`yolo26n.pt`, 0 ảnh train), sau 3 pha train tích lũy 50 ảnh (`round2`), **`mAP50` tăng +0,095** (từ `0.638` lên `0.733`), **`Recall` tăng +0,109** (`0.727` → `0.836`), và **`F1` tăng +0,075** (`0.769` → `0.844`). `Precision` tăng mạnh ở `round0` (`0.816` → `0.897`) rồi giảm nhẹ về `0.852` ở `round2` vì model bắt đầu dự đoán tích cực hơn cho các vật thể nhỏ và phức tạp (`FP` của `car` tăng từ 4 ở `round0` lên 13 ở `round2`, đổi lại tổng `FN` toàn bộ test giảm từ 30 xuống 18). Theo từng lớp: **`car`** tăng `0.857 → 0.939`, **`truck`** tăng `0.279 → 0.475`, và **`pedestrian`** giảm ở `round0` (`0.777 → 0.627`) trước khi hồi phục lên **`0.785`** ở `round2`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**:
  - **Cải thiện nhiều nhất**: **`truck`** (tăng **+0,196 AP50** từ `0.279` lên `0.475`; Precision tăng mạnh từ `0.333` lên `0.714`, giảm `FP` từ `10` xuống `2`). Baseline COCO nhận nhầm nhiều xe bán tải, van gia đình hoặc SUV thành `truck`; sau 50 ảnh gán đúng quy ước của lab, model học lọc bớt các nhầm lẫn này. Tuy vậy `truck` vẫn là lớp có AP50 tuyệt đối thấp nhất (`0.475`, `FN = 7/12`) do cả tập train chỉ có **14 box `truck`** (4 ở vòng 0, 5 ở vòng 1, 5 ở vòng 2), quá ít để bao phủ xe motorhome hoặc xe tải đặc thù ở góc lạ.
  - **Cải thiện ít nhất (và suy giảm tạm thời ở vòng đầu)**: **`pedestrian`** (chỉ tăng **+0,008 AP50** chung cuộc từ `0.777` lên `0.785`, từng tụt xuống `0.627` ở `round0`). Nguyên nhân: trọng số COCO gốc vốn nhận `person` rất tốt, trong khi 20 ảnh ngẫu nhiên vòng 0 chỉ chứa **6 box `pedestrian`** và cả 50 ảnh train cũng chỉ có **14 box `pedestrian`** (6 + 3 + 5). Khi fine-tune head phát hiện (`freeze=23`) trên ít mẫu lại phải bỏ người đi xe đạp, model bị suy giảm ở vòng 0–1 rồi mới vượt lại ở vòng 2 khi được bổ sung các ca người đi bộ khó/nhỏ/bóng râm (`d19_172.jpg`, `d19_192.jpg`, `d19_008.jpg`, `d19_263.jpg`).
- **Lỗi theo ID ảnh** (đối chiếu `results/round2/test_predictions.csv` và `results/round2/preview.jpg`):
  - **Ví dụ bỏ sót (`FN`) — `d19_253.jpg`**: Trong nhóm 3 người đi bộ trên vỉa hè, hai người đứng rất sát nhau ở `(260.0, 147.0, 267.0, 174.0)` và `(265.0, 146.0, 274.0, 176.0)`. Model chỉ dự đoán một box `pedestrian` (`conf = 0.84`) phủ người bên phải nên người bên trái (chỉ rộng `7 px`, cao `27 px`) bị **bỏ sót** do đặc trưng chồng lấp và bị NMS gộp chung. Ngoài ra ở **`d19_024.jpg`**, model bỏ sót `pedestrian` nhỏ trong bóng râm sát mép trái `(4.0, 151.0, 14.0, 175.0)` (`10×24 px`, tương phản thấp) và dự đoán xe van giao hàng trắng thân kín `(40.0, 145.0, 83.0, 173.0)` thành `car` (`conf = 0.541`, IoU `0.932` nhưng sai lớp → FN của `truck` và FP của `car`).
  - **Ví dụ nhận nhầm (`FP`) — `d19_253.jpg`**: Ở mép phải ảnh `(439.6, 123.3, 465.8, 180.2)`, model dự đoán **`pedestrian` (`conf = 0.674`)** cho một **người đang đạp xe đạp**. Quy tắc bài lab loại người đi xe đạp, nhưng do thiếu mẫu đối kháng (hard negative) người đi xe đạp trong 50 ảnh train nên thiên kiến `person` từ trọng số COCO vẫn tồn tại. Tương tự ở **`d19_184.jpg`**, phần đầu xe buýt/shuttle lớn cắt ở mép trái `(0.2, 130.5, 24.6, 173.6)` bị nhận nhầm thành `truck` (`conf = 0.418`) vì dáng hộp cao giống xe tải.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**: Vòng 0 lấy đều theo từng đoạn ghi nên nhiều khung cảnh thoáng và ít đối tượng (trung bình **2,65 box/ảnh**, 53 box / 20 ảnh). Ngược lại, vòng 1 và 2 do model chọn theo điểm bất định `1 - |2c - 1|` tập trung dày đặc vào các đoạn nhiều xe đỗ chồng, vật che khuất sau cột đèn/bụi cây, người đi bộ tối màu, xe buýt và rơ-moóc dễ gây nhầm lẫn — mật độ cao hơn hẳn (**5,20 box/ảnh** ở vòng 1 — 78 box/15 ảnh và **3,47 box/ảnh** ở vòng 2 — 52 box/15 ảnh), đánh trúng các ca biên mà model thực sự yếu thay vì học lặp lại các xe đơn giản.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**: Ba đoạn ghi test (`R04, R05, R06`, mỗi đoạn 10 ảnh) chỉ phản ánh vài tuyến phố ban ngày nắng xiên, chưa đại diện cho điều kiện đêm tối, mưa hay cao tốc. Đáng chú ý nhất là cỡ mẫu nhãn của hai lớp thiểu số rất nhỏ (**`truck`: 12 box**, **`pedestrian`: 12 box** so với `86` box `car`), nên sai lệch chỉ 1–2 vật thể (chẳng hạn 1 người đi bộ sát nhau trong `d19_253.jpg` hay 1 xe RV trong `d19_272.jpg`) đã làm biến động Recall hoặc AP50 của lớp đó khoảng `8%–15%`. Do đó không thể coi mức tăng/giảm vài phần trăm đơn lẻ trên lớp ít mẫu là đại diện ổn định tuyệt đối ngoài tập test này.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**: Tôi **dừng ở vòng 2** (tổng 50 ảnh train). Lý do: đã hoàn tất đầy đủ chu trình chính 2 vòng active learning với kết quả cải thiện rõ (`mAP50 = 0.733`, `F1 = 0.844`), đồng thời điểm bất định đỉnh trên tập pool chưa gán đã giảm liên tục từ `0.9107` (sau vòng 0) → `0.8509` (sau vòng 1) → `0.6620` (ứng viên cho vòng 3), cho thấy lượng ảnh thực sự bất định cao trong pool đã thu hẹp đáng kể. Nếu có thêm **hai giờ**:
  1. Gán nhãn và chạy thêm **vòng 3** từ `selections/round3.txt` (ưu tiên kiểm tra kỹ các ảnh có `truck` và `pedestrian`, kết hợp bổ sung ảnh chứa người đi xe đạp và xe buýt làm hard negative để giảm các FP như `d19_253.jpg` và `d19_184.jpg`).
  2. Thử nghiệm **lấy mẫu ưu tiên lớp thiểu số** (kết hợp uncertainty với ảnh có ứng viên `truck`/`pedestrian` ở vùng tin cậy `0,3–0,7`) thay vì chỉ xếp hạng theo top-3 uncertainty vốn dễ nghiêng về cảnh nhiều `car`.
  3. Trên nhánh thử nghiệm riêng (không dùng điểm test để chọn tham số tràn lan), thử **mở khóa thêm vài lớp backbone cuối** (giảm `freeze`) để model thích nghi tốt hơn với đặc trưng xe cỡ nhỏ sát ngưỡng `16 px` và phân biệt xe tải chuyên dụng với pickup/RV.
