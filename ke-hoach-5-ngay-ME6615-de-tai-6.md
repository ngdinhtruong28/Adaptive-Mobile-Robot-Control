# Kế hoạch 5 ngày – ME6615 Đề tài 6

Nhóm 3 người · Robot di động thích nghi với thay đổi tải và trượt bánh

## 1. Phương án đề xuất

Giả định: mỗi người làm 8–10 giờ/ngày, ít nhất một người đã quen ROS 2, máy cài sẵn Ubuntu 22.04. Nếu khác, cần chỉnh lại kế hoạch.

| Hạng mục | Lựa chọn |
| --- | --- |
| Robot | 4 bánh mecanum, 4 động cơ độc lập |
| Công cụ | ROS 2 Humble + Gazebo Fortress, URDF/Xacro, ros2_control (plugin ign_ros2_control/IgnitionSystem) |
| Vòng bánh | PID tự viết xuất mô men (effort interface), anti-windup, giới hạn mô men, 100 Hz |
| Baseline điều khiển | PID bám vị trí và hướng, xuất vx, vy, ω |
| Nâng cao | MPC (Python + OSQP), trạng thái x, y, θ, vx, vy, ω; đầu vào là lệnh vận tốc thân |
| AI 1 | MLP (PyTorch) học phần dư của mô hình đáp ứng vận tốc dùng trong MPC |
| AI 2 | MLP hoặc 1D-CNN phát hiện trượt; so với phương pháp đặt ngưỡng |
| Ước lượng | EKF của robot_localization (encoder + IMU), ghi rõ nguồn |

Câu hỏi kỹ thuật: mô hình lai vật lý–AI có giúp MPC bám quỹ đạo tốt hơn khi tải tăng và bánh trượt không?

Giả thuyết: khi tải tăng 50%, MPC + phần dư giảm sai số bám RMS ít nhất 30% so với PID. Để tách đóng góp của AI, so sánh 3 cấu hình: PID, MPC không AI, MPC + AI.

## 2. Thông số và yêu cầu ban đầu

Đây là số đề xuất, nhóm cần rà lại trong ngày 1.

- Robot 20 kg, tải danh định 0 kg, tải thử tối đa 10 kg (+50%).
- Bán kính bánh 0,075 m; nửa chiều dài cơ sở và nửa khoảng cách bánh đều 0,20 m.
- Tốc độ tối đa 1 m/s, giới hạn |vx| + |vy| + 0,4·|ω| ≤ 1 m/s (ω tính bằng rad/s), ứng với bánh khoảng 127 vòng/phút.
- Sơ bộ với 30 kg, gia tốc 0,5 m/s², dốc 5°, hệ số cản lăn 0,02: lực kéo khoảng 47 N, mô men lý tưởng khi đi thẳng khoảng 0,9 N·m mỗi bánh.
- Giả định hiệu suất con lăn khi đi ngang là 0,6 và hệ số an toàn 1,5: cần khoảng 2,2 N·m mỗi bánh.
- Chọn 4 động cơ DC 24 V có hộp số và encoder, mô men liên tục tại trục ra từ 3 N·m, tốc độ từ 150 vòng/phút khi có tải (kiểm tra lại bằng datasheet).

| Yêu cầu định lượng | Mục tiêu |
| --- | --- |
| Sai số bám RMS, tải danh định | ≤ 0,05 m |
| Sai số bám RMS, tải +50% | ≤ 0,08 m |
| Thời gian xác lập tốc độ bánh | ≤ 0,5 s |
| Độ trễ phát hiện trượt | ≤ 200 ms |
| F1 phát hiện trượt trên tập test | ≥ 0,90 |
| Thời gian tính MPC mỗi chu kỳ | < 50 ms (chu kỳ 20 Hz) |
| Thời gian chạy pin | ≥ 2 giờ |

## 3. Phân vai

| Người | Vai trò | Phụ trách | Chương báo cáo |
| --- | --- | --- | --- |
| A | Cơ khí, điện, mô phỏng | R2, R3, R4, R5, URDF, world Gazebo, EKF | 3, 4, 5 |
| B (nhóm trưởng) | Điều khiển, tích hợp | R1, R6, R8, node điều khiển, launch file, GitHub | 1, 2, 6, 8 |
| C | AI, dữ liệu | R7, rosbag, huấn luyện, node suy luận, đánh giá | 7, 9 |

Chương 10, slide và video làm chung.

## 4. Lịch từng ngày

### Ngày 1: Chốt thiết kế và giao diện

| Buổi | A | B | C |
| --- | --- | --- | --- |
| Sáng | Cả nhóm chốt yêu cầu, thông số, tên topic, đơn vị, tần số; dùng chung một môi trường | như A | như A |
| Chiều | URDF 4 bánh, ma sát dị hướng cho bánh | Repo, workspace, gz_ros2_control, quỹ đạo thẳng, ngang, tròn, số 8 | Định nghĩa đầu vào, đầu ra, nhãn AI; ma trận kịch bản dữ liệu |
| Tối | World có vùng sàn trơn, cảm biến IMU và encoder | Động học mecanum, thử lái bằng lệnh vận tốc | Script ghi rosbag và ground truth |

Xong khi: robot đi thẳng, đi ngang, xoay được và trượt khi vào vùng ma sát thấp.

### Ngày 2: Mô hình và baseline

| Buổi | A | B | C |
| --- | --- | --- | --- |
| Sáng | Thay đổi tải, nhiễu cảm biến, kiểm tra mô hình trượt | PID mô men từng bánh | Chạy thử pipeline với dữ liệu v0 |
| Chiều | Bond Graph, gán nhân quả, phương trình trạng thái | PID bám quỹ đạo, dựng MPC danh định | Chạy hàng loạt, sinh dữ liệu chính |
| Tối | Kiểm chứng Bond Graph bằng Python hoặc OpenModelica; cấu hình EKF | Ghi kết quả baseline | Baseline ngưỡng phát hiện trượt |

Xong khi: **mô phỏng được khóa trước 12 giờ**, PID bám được quỹ đạo, dữ liệu đã sinh xong. Nếu mecanum chưa trượt đúng trước trưa, chuyển sang vi sai trên Gazebo.

### Ngày 3: Huấn luyện AI và MPC

| Buổi | A | B | C |
| --- | --- | --- | --- |
| Sáng | Hoàn thiện EKF, đánh giá sai số so với ground truth | Hoàn thiện MPC và ràng buộc | Huấn luyện mô hình phần dư |
| Chiều | Tính chọn động cơ, driver, pin; kiểm tra bền trục | Nối EKF vào vòng kín | Huấn luyện bộ phát hiện trượt |
| Tối | Sơ đồ khối điện, giao tiếp | Chừa topic cho AI, đo thời gian tính MPC | Đánh giá trên test, viết node suy luận |

Xong khi: MPC chạy ổn định không cần AI, hai mô hình AI có số liệu test.

### Ngày 4: Tích hợp và thí nghiệm

| Buổi | A | B | C |
| --- | --- | --- | --- |
| Sáng | Hỗ trợ gỡ lỗi tích hợp | Ghép AI vào MPC, giới hạn đầu ra bù | Kiểm tra AI trong vòng kín |
| Chiều | Viết chương 3, 4, 5 | Chạy toàn bộ ma trận thí nghiệm | Vẽ đồ thị, lập bảng so sánh |
| Tối | Hoàn thiện hình vẽ | Viết chương 6, 8 | Viết chương 7 |

Xong khi: **khóa mã nguồn và kết quả**. Sau mốc này chỉ sửa lỗi sai kết quả.

### Ngày 5: Báo cáo và đóng gói

| Buổi | A | B | C |
| --- | --- | --- | --- |
| Sáng | Rà soát chương của C | Viết chương 1, 2; rà soát chương của A | Viết chương 9; rà soát chương của B |
| Chiều | Slide thiết kế và mô hình | Quay video 2–5 phút | README, dữ liệu, seed, phiên bản thư viện |
| Tối | Tập bảo vệ cả nhóm | Chạy lại từ bản clone sạch, nộp | Phụ lục khai báo dùng AI |

## 5. Kịch bản kiểm chứng

Mỗi kịch bản chạy cùng quỹ đạo, cùng seed cho cả 3 cấu hình.

| Kịch bản | Tải thêm | Mặt sàn | Mục đích |
| --- | --- | --- | --- |
| S1 | 0 kg | Khô | Danh định |
| S2 | 10 kg | Khô | Kiểm tra giả thuyết |
| S3 | 0 kg | Vùng trơn dưới các bánh một bên | Trượt lệch |
| S4 | 10 kg | Trơn cả bốn bánh | Trường hợp khó |
| S5 | Đổi 0 → 10 kg khi đang chạy | Khô | Khả năng thích nghi |

Chỉ tiêu: sai số bám RMS và cực đại, thời gian phục hồi, năng lượng, thời gian tính; precision, recall, F1 và độ trễ cho phát hiện trượt; RMSE cho phần dư.

## 6. Điểm dễ sai và phương án dự phòng

- Rò rỉ dữ liệu: chia train/val/test theo từng lần chạy, không trộn mẫu ngẫu nhiên. Giữ riêng vài mức tải và ma sát cho test. Không dùng vận tốc thật hay hệ số ma sát làm đầu vào AI.
- Lệnh vận tốc lý tưởng cho khớp có thể che mất ảnh hưởng của tải: vòng bánh phải điều khiển bằng mô men.
- Mecanum luôn trượt ở con lăn: gán nhãn trượt khi độ lệch giữa vận tốc thật và vận tốc tính từ encoder vượt ngưỡng.
- Ma sát dị hướng chỉ xấp xỉ con lăn: nêu rõ giới hạn này trong chương 9.
- Bond Graph: nếu coi trục cứng, các phần tử I ghép qua TF sẽ gây nhân quả đạo hàm. Gộp quán tính quy đổi hoặc thêm độ đàn hồi trục (C).
- MPC chưa chạy ổn vào trưa ngày 3: chuyển sang điều khiển thích nghi (đề bài cho phép).
- AI phần dư làm vòng kín xấu đi: giới hạn biên độ bù, tắt bù khi đầu vào ngoài miền huấn luyện, báo cáo trung thực.
- Không đạt mức 30%: vẫn báo cáo kết quả thật và phân tích nguyên nhân.

## 7. Danh sách nộp

- [ ] Báo cáo 20–30 trang đủ 10 mục
- [ ] ROS 2 package, launch file, code AI, URDF, README
- [ ] Dữ liệu hoặc script sinh, trọng số, log mô phỏng
- [ ] Video demo 2–5 phút
- [ ] Slide cho 10–12 phút trình bày
- [ ] Phụ lục khai báo cách dùng công cụ AI
- [ ] Nộp trước buổi bảo vệ ít nhất 3 ngày

Đề bài còn có mốc đề cương 3–5 trang ở tuần 4. Nếu chưa nộp, dùng mục 1–3 của kế hoạch này làm khung và hỏi giảng viên sớm.
