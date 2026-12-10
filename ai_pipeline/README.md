# Offline AI Pipeline (Người C)

Thư mục chứa toàn bộ công cụ kiểm tra topic, ghi dữ liệu `rosbag2`, chuyển đổi dataset, huấn luyện và đánh giá offline.

## Quy trình thu thập dữ liệu (Khi A & B đã chạy được robot trong Gazebo)

### 1. Kiểm tra đủ topic & tần số trước khi ghi
```bash
source /opt/ros/humble/setup.bash
python3 ai_pipeline/00_preflight_check.py --allow-missing-cmd
```

### 2. Ghi thử 1 bag mẫu hoặc tự chạy kích thích `/cmd_vel`
* Ghi thủ công 45 giây (hoặc bỏ `--duration-s` để tự bấm `Ctrl+C`):
```bash
python3 ai_pipeline/01_record_bag.py \
  --run-id test_dry_01 --split train --extra-mass-kg 0.0 --surface dry --duration-s 45 --with-excitation
```
* Ghi hàng loạt theo ma trận [configs/data_collection_matrix.yaml](configs/data_collection_matrix.yaml):
```bash
python3 ai_pipeline/01b_batch_record.py --skip-existing --with-excitation
```

### 3. Chuyển `rosbag2` sang `.npz` và kiểm tra ngưỡng trượt
```bash
python3 ai_pipeline/02_bag_to_dataset.py
python3 ai_pipeline/02b_inspect_dataset.py
```
Kiểm tra đồ thị `results/figures/slip_threshold_calibration.png` để hiệu chuẩn `slip_vel_diff_thresh` trong `configs/ai_contract.yaml` trước khi train.

### 4. Huấn luyện & đánh giá (sau khi cài `requirements.txt`)
* `03_train_residual_mlp.py` — Train AI 1 (MLP phần dư) + xuất weights.
* `04_train_slip_detector.py` — Baseline ngưỡng + Train AI 2 (1D-CNN phát hiện trượt).
* `05_eval_and_plot.py` — Tổng hợp chỉ tiêu S1–S5 cho `PID`, `MPC`, `MPC+AI` vào `results/`.
