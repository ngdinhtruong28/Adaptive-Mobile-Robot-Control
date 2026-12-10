# Hướng dẫn chạy mô phỏng & thu thập dữ liệu (Gazebo Classic)

Tài liệu này hướng dẫn từng bước để **chạy mô phỏng Gazebo Classic**, **kiểm tra tín hiệu**, và **thu thập đầy đủ bộ `rosbag2`** phục vụ huấn luyện **AI 1 (Residual MLP)** và **AI 2 (Slip Detector)** theo [configs/data_collection_matrix.yaml](configs/data_collection_matrix.yaml).

> **Nguyên tắc chung:** Mở **2 terminal** song song:
> * **Terminal 1 (Sim):** Chạy Gazebo + Robot + EKF + Wheel PID (`sim_collect.launch.py`).
> * **Terminal 2 (Data):** Kiểm tra topic và chạy script ghi bag (`ai_pipeline/`).
>
> Mỗi terminal mới đều phải chạy lệnh kích hoạt môi trường trước:
> ```bash
> cd /home/ngdtruong/HumanoidGestureResearch/Adaptive-Mobile-Robot-Control
> source /opt/ros/humble/setup.bash
> source ros2_ws/install/setup.bash
> ```

---

## Phần 1: Kiểm tra trước khi thu hàng loạt (Làm 1 lần đầu)

### Bước 1.1. Bật Gazebo và kiểm tra đủ 6 topic
* **Terminal 1:**
  ```bash
  ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=0.0 surface:=dry gui:=true
  ```
* **Terminal 2:**
  ```bash
  python3 ai_pipeline/00_preflight_check.py --allow-missing-cmd
  ```
  Yêu cầu `odom_ekf`, `imu`, `joint_states`, `wheel_effort_cmd`, `ground_truth_odom` đều báo **`[OK]`** (tần số > 0 Hz).

### Bước 1.2. Thu 2 bag nháp để kiểm chứng chuyển động & hiệu chuẩn ngưỡng trượt
1. **Test sàn khô (Terminal 1 đang chạy `surface:=dry`):**
   ```bash
   python3 ai_pipeline/01_record_bag.py \
     --run-id test_dry_01 --split train --extra-mass-kg 0.0 --surface dry \
     --trajectory figure8 --duration-s 30 --with-excitation
   ```
   Quan sát Gazebo xem robot có chạy mượt hình số 8 (tiến, ngang, xoay) không.
2. **Test sàn trơn lệch:** Tắt Terminal 1 (`Ctrl+C`), bật lại với `surface:=one_side`:
   ```bash
   ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=0.0 surface:=one_side gui:=true
   ```
   Ở Terminal 2 ghi bag nháp thứ 2:
   ```bash
   python3 ai_pipeline/01_record_bag.py \
     --run-id test_slip_01 --split train --extra-mass-kg 0.0 --surface one_side \
     --trajectory figure8 --duration-s 30 --with-excitation
   ```
3. **Kiểm tra độ lệch trượt & xóa bag nháp:**
   ```bash
   python3 ai_pipeline/02_bag_to_dataset.py
   python3 ai_pipeline/02b_inspect_dataset.py
   ```
   * Xem phân bố `Dry ||v_gt - v_enc||` vs `Slick ||v_gt - v_enc||` (và ảnh `results/figures/slip_threshold_calibration.png`) để chỉnh `slip_vel_diff_thresh` trong [configs/ai_contract.yaml](configs/ai_contract.yaml) nếu cần.
   * Xóa bag nháp trước khi thu chính thức:
     ```bash
     rm -rf data/raw_bags/test_* data/processed/*.npz
     ```

*(Lưu ý: Nếu thấy bánh mecanum con lăn chạy giật hoặc không đi ngang được trên Gazebo ODE, thêm `drive_type:=diff` vào lệnh `ros2 launch` ở Terminal 1 và đổi `drive_type: diff` trong `configs/ai_contract.yaml`.)*

---

## Phần 2: Thu dữ liệu chính thức theo từng trường hợp

Khi thu chính thức, nên chạy Terminal 1 với **`gui:=false`** cho nhẹ máy và nhanh hơn.

### Cách A — Chạy tự động theo ma trận (Khuyên dùng)
Ở **Terminal 2**, chạy lệnh:
```bash
python3 ai_pipeline/01b_batch_record.py --skip-existing --with-excitation
```
Script sẽ lần lượt đi qua đủ **21 runs** (`train: 16`, `val: 3`, `test: 2`). Mỗi khi chuyển sang cặp `(extra_mass_kg, surface)` mới, script sẽ dừng và nhắc bạn khởi động lại Terminal 1 theo đúng thông số đó rồi mới bấm `ENTER` để ghi tiếp.

---

### Cách B — Chạy thủ công theo từng nhóm trường hợp

Nếu muốn tự chạy riêng từng trường hợp (khi cần thu bù hoặc chạy lại một mức tải/sàn):

#### Trường hợp 1: Tải danh định `0 kg` (`extra_mass_kg:=0.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=0.0 surface:=dry gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m0_dry_fig8_01 --with-excitation --no-prompt
     python3 ai_pipeline/01b_batch_record.py --run-id train_m0_dry_excit_02 --with-excitation --no-prompt
     ```
2. **Trượt một bên (`surface:=one_side`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=0.0 surface:=one_side gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m0_one_fig8_03 --with-excitation --no-prompt
     ```
3. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=0.0 surface:=all_slick gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m0_slick_excit_04 --with-excitation --no-prompt
     ```

#### Trường hợp 2: Tải nhẹ `3 kg` (`extra_mass_kg:=3.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=3.0 surface:=dry gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m3_dry_fig8_05 --with-excitation --no-prompt
     python3 ai_pipeline/01b_batch_record.py --run-id train_m3_dry_excit_06 --with-excitation --no-prompt
     ```
2. **Trượt một bên (`surface:=one_side`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=3.0 surface:=one_side gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m3_one_circle_07 --with-excitation --no-prompt
     ```
3. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=3.0 surface:=all_slick gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m3_slick_fig8_08 --with-excitation --no-prompt
     ```

#### Trường hợp 3: Tải trung bình `6 kg` (`extra_mass_kg:=6.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=6.0 surface:=dry gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m6_dry_fig8_09 --with-excitation --no-prompt
     python3 ai_pipeline/01b_batch_record.py --run-id train_m6_dry_excit_10 --with-excitation --no-prompt
     ```
2. **Trượt một bên (`surface:=one_side`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=6.0 surface:=one_side gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m6_one_fig8_11 --with-excitation --no-prompt
     ```
3. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=6.0 surface:=all_slick gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m6_slick_excit_12 --with-excitation --no-prompt
     ```

#### Trường hợp 4: Tải nặng tối đa +50% (`extra_mass_kg:=10.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=10.0 surface:=dry gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m10_dry_fig8_13 --with-excitation --no-prompt
     python3 ai_pipeline/01b_batch_record.py --run-id train_m10_dry_excit_14 --with-excitation --no-prompt
     ```
2. **Trượt một bên (`surface:=one_side`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=10.0 surface:=one_side gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m10_one_circle_15 --with-excitation --no-prompt
     ```
3. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=10.0 surface:=all_slick gui:=false`
   * Terminal 2:
     ```bash
     python3 ai_pipeline/01b_batch_record.py --run-id train_m10_slick_fig8_16 --with-excitation --no-prompt
     ```

#### Trường hợp 5: Tập Validation — Tải giữ riêng `5 kg` (`extra_mass_kg:=5.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=5.0 surface:=dry gui:=false`
   * Terminal 2: `python3 ai_pipeline/01b_batch_record.py --run-id val_m5_dry_fig8_01 --with-excitation --no-prompt`
2. **Trượt một bên (`surface:=one_side`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=5.0 surface:=one_side gui:=false`
   * Terminal 2: `python3 ai_pipeline/01b_batch_record.py --run-id val_m5_one_fig8_02 --with-excitation --no-prompt`
3. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=5.0 surface:=all_slick gui:=false`
   * Terminal 2: `python3 ai_pipeline/01b_batch_record.py --run-id val_m5_slick_excit_03 --with-excitation --no-prompt`

#### Trường hợp 6: Tập Test — Tải chưa từng thấy `8 kg` (`extra_mass_kg:=8.0`)
1. **Sàn khô (`surface:=dry`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=8.0 surface:=dry gui:=false`
   * Terminal 2: `python3 ai_pipeline/01b_batch_record.py --run-id test_m8_dry_fig8_01 --with-excitation --no-prompt`
2. **Trượt cả 4 bánh (`surface:=all_slick`):**
   * Terminal 1: `ros2 launch robot_bringup sim_collect.launch.py extra_mass_kg:=8.0 surface:=all_slick gui:=false`
   * Terminal 2: `python3 ai_pipeline/01b_batch_record.py --run-id test_m8_slick_fig8_02 --with-excitation --no-prompt`

---

## Phần 3: Kiểm tra & Đóng gói dataset sau khi thu xong

Chạy tại Terminal 2:
```bash
python3 ai_pipeline/02_bag_to_dataset.py
python3 ai_pipeline/02b_inspect_dataset.py
```

**Checklist đạt chuẩn trước khi chuyển sang train (`03` & `04`):**
* [ ] `Finite X=True, y=True` cho cả `residual_dataset.npz` và `slip_dataset.npz`.
* [ ] Đủ cả 3 tập `train` (16 runs), `val` (3 runs), `test` (2 runs), không trùng `run_id`.
* [ ] Tỷ lệ mẫu trượt (`slip_rate`) hợp lý (không bị `0%` hoặc `100%` toàn bộ tập).
* [ ] Đã cập nhật `slip_vel_diff_thresh` nếu biểu đồ `slip_threshold_calibration.png` cho thấy ngưỡng `0.08 m/s` chưa tối ưu.
