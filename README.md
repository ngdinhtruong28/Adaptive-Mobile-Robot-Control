# Adaptive Mobile Robot Control — ME6615 (Đề tài 6)

Robot di động 4 bánh mecanum thích nghi với thay đổi tải trọng và trượt bánh sử dụng **ROS 2 Humble**, **Gazebo Fortress**, **MPC (OSQP)**, **EKF (`robot_localization`)** và mô-đun **AI (MLP phần dư động lực học + 1D-CNN/MLP phát hiện trượt)**.

Tất cả mã nguồn, mô hình AI, dữ liệu, cấu hình và tài liệu của dự án được đóng gói trong thư mục `Adaptive-Mobile-Robot-Control/`, dùng chung ROS 2 Humble hệ thống (`/opt/ros/humble`) làm underlay.

## 1. Cấu trúc thư mục

```text
Adaptive-Mobile-Robot-Control/
├── README.md
├── requirements.txt             # Phụ thuộc Python cho AI & MPC (numpy<2 tương thích ROS 2 Humble)
├── .gitignore
├── ke-hoach-5-ngay-ME6615-de-tai-6.md
├── Đề-bài-tập-lớn-ME6615-Hệ-thống-cơ-điện-tử-thông-minh.docx
├── scripts/
│   └── check_env.sh             # Kiểm tra ROS 2 Humble, Gazebo, gói apt và Python libs
├── ros2_ws/
│   └── src/
│       ├── robot_description/   # [A] URDF/Xacro, meshes, thông số ros2_control & EKF
│       ├── robot_gazebo/        # [A] World Gazebo Fortress (vùng sàn trơn), spawn & bridge
│       ├── robot_control/       # [B] Wheel PID (100 Hz), Trajectory PID, MPC + OSQP (20 Hz)
│       ├── robot_ai/            # [C] Node suy luận AI 1 (residual) & AI 2 (slip) + safety guard
│       └── robot_bringup/       # [B] Launch files tích hợp cho các kịch bản S1–S5
├── ai_pipeline/                 # [C] Pipeline offline: rosbag -> dataset -> train -> eval/plot
│   ├── configs/
│   │   └── ai_contract.yaml     # Hợp đồng topic, tần số, siêu tham số & kịch bản S1–S5
│   ├── 01_record_bag.py
│   ├── 02_bag_to_dataset.py
│   ├── 03_train_residual_mlp.py
│   ├── 04_train_slip_detector.py
│   └── 05_eval_and_plot.py
├── data/
│   ├── raw_bags/                # Rosbag2 thô (ignored by git)
│   └── processed/               # Tập train/val/test đã tách theo run_id (ignored by git)
├── weights/                     # Trọng số mô hình (.pt/.onnx) & scaler.json
├── logs/                        # Log thí nghiệm S1–S5 cho PID, MPC, MPC+AI
├── results/
│   ├── figures/                 # Đồ thị xuất cho báo cáo Chương 7, 8
│   └── tables/                  # Bảng số liệu tổng hợp CSV/Markdown
└── docs/
    ├── report/                  # Hình vẽ, tài liệu báo cáo
    └── slides/                  # Slide bảo vệ & kịch bản demo
```

## 2. Yêu cầu hệ thống & Cài đặt môi trường

Chạy kiểm tra nhanh môi trường hiện tại:

```bash
chmod +x scripts/check_env.sh
./scripts/check_env.sh
```

### 2.1. Gói ROS 2 Humble (Ubuntu 22.04)

```bash
sudo apt update
sudo apt install -y \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-ign-ros2-control \
  ros-humble-robot-localization \
  ros-humble-ros-gz \
  ros-humble-rosbag2 \
  ros-humble-rosbag2-py \
  ros-humble-xacro
```

### 2.2. Thư viện Python cho AI & MPC

> **Lưu ý:** ROS 2 Humble sử dụng Python 3.10 hệ thống (`/usr/bin/python3`) và các extension C++ tương thích `numpy<2`. Nên cài từ `requirements.txt` (hoặc tạo `.venv` ngay trong thư mục này với `--system-site-packages`).

```bash
pip install -r requirements.txt
```

## 3. Build & Chạy ROS 2 Workspace

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## 4. Phân vai nhóm

| Thành viên | Phụ trách | Thư mục chính |
| --- | --- | --- |
| **A** | Cơ khí, điện, URDF, Gazebo world, EKF | `ros2_ws/src/robot_description`, `ros2_ws/src/robot_gazebo` |
| **B** | Điều khiển (Wheel PID, Baseline PID, MPC), launch | `ros2_ws/src/robot_control`, `ros2_ws/src/robot_bringup` |
| **C** | Dữ liệu, AI 1 (Residual MLP), AI 2 (Slip Detector), đánh giá | `ai_pipeline/`, `ros2_ws/src/robot_ai`, `weights/`, `results/` |

## 5. Tái lập kết quả (Reproducibility)

* **Random seeds:** (Cập nhật sau khi chốt pipeline Ngày 2–3)
* **Phiên bản thư viện:** Lưu từ `pip freeze` vào `weights/env_versions.txt` khi khóa kết quả Ngày 4.
# Adaptive-Mobile-Robot-Control
