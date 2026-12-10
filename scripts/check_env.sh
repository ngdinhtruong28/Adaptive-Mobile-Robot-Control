#!/usr/bin/env bash
set -e

echo "=== Checking OS & ROS 2 Humble ==="
lsb_release -ds || true

if [ -f /opt/ros/humble/setup.bash ]; then
  echo "[OK] Found /opt/ros/humble/setup.bash"
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
  command -v ros2 >/dev/null && echo "[OK] ros2 CLI available" || echo "[MISS] ros2 CLI"
else
  echo "[MISS] /opt/ros/humble/setup.bash not found"
fi

echo ""
echo "=== Checking required ROS 2 & Gazebo apt packages ==="
REQUIRED_PKGS=(
  "ros-humble-desktop"
  "ros-humble-gazebo-ros-pkgs"
  "ros-humble-gazebo-ros2-control"
  "ros-humble-ros2-control"
  "ros-humble-ros2-controllers"
  "ros-humble-robot-localization"
  "ros-humble-rosbag2"
  "ros-humble-rosbag2-py"
  "ros-humble-xacro"
)

for pkg in "${REQUIRED_PKGS[@]}"; do
  if dpkg -s "$pkg" >/dev/null 2>&1; then
    echo "[OK] $pkg"
  else
    echo "[MISS] $pkg  (install with: sudo apt install -y $pkg)"
  fi
done

echo ""
echo "=== Checking Python packages ==="
python3 - <<'EOF'
import sys
print("Python:", sys.version.split()[0], sys.executable)
for pkg in ["numpy", "scipy", "torch", "sklearn", "osqp", "pandas", "matplotlib", "yaml"]:
    try:
        m = __import__(pkg)
        print(f"[OK] {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"[MISS] {pkg}")
EOF
