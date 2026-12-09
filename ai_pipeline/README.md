# Offline AI Pipeline (Người C)

Thư mục chứa các script xử lý dữ liệu, huấn luyện và đánh giá offline (không chạy trực tiếp trong vòng lặp ROS 2 real-time):

1. `01_record_bag.py` — Ngày 1 tối: Ghi `rosbag2` theo kịch bản và metadata (`mass`, `friction`, `seed`).
2. `02_bag_to_dataset.py` — Ngày 1 tối / Ngày 2 sáng: Đồng bộ `rosbag2` về lưới 20 Hz (residual) & 50 Hz (slip), gán nhãn trượt và tách `train/val/test` theo `run_id`.
3. `03_train_residual_mlp.py` — Ngày 3 sáng: Huấn luyện MLP phần dư động lực học + lưu weights & `scaler.json`.
4. `04_train_slip_detector.py` — Ngày 2 tối / Ngày 3 chiều: Baseline đặt ngưỡng + huấn luyện 1D-CNN/MLP phát hiện trượt.
5. `05_eval_and_plot.py` — Ngày 4 chiều: Tổng hợp chỉ tiêu S1–S5 cho `PID`, `MPC`, `MPC+AI` và xuất đồ thị vào `../results/`.

Tham khảo hợp đồng topic và thông số tại `configs/ai_contract.yaml`.
