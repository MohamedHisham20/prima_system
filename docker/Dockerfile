# =============================================================================
# PRIMA System – ROS 2 Humble Development Container
# =============================================================================
# Installs: depthai-ros v3, Nav2, RTAB-Map, rosbridge-suite, depthimage_to_laserscan
#
# Build:   docker compose build
# Run:     docker compose up
# Shell:   docker compose exec prima bash
# =============================================================================

FROM ros:humble-perception

ENV DEBIAN_FRONTEND=noninteractive

# ── System dependencies ─────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    git \
    wget \
    usbutils \
    && rm -rf /var/lib/apt/lists/*

# Install YOLOv8 requirements (Ultra-lightweight flags)
RUN pip3 install --no-cache-dir "numpy<2.0.0" \
    --no-binary opencv-python \
    ultralytics \
    deep-sort-realtime

# ── ROS 2 binary packages ──────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-nav2-bringup \
    ros-humble-nav2-simple-commander \
    ros-humble-rtabmap-ros \
    ros-humble-rosbridge-suite \
    ros-humble-depthimage-to-laserscan \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    ros-humble-rviz2 \
    && rm -rf /var/lib/apt/lists/*

# ── DepthAI ROS v3 (from ROS 2 Testing Repo) ─────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends ros2-testing-apt-source && \
    apt-get update && apt-get install -y --no-install-recommends ros-humble-depthai-ros-v3 && \
    rm -rf /var/lib/apt/lists/*

# ── USB rules for OAK-D cameras ────────────────────────────────────────────
RUN mkdir -p /etc/udev/rules.d/ && \
    echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' \
    > /etc/udev/rules.d/80-movidius.rules

# ── Workspace setup ────────────────────────────────────────────────────────
WORKDIR /ros2_ws

# Source ROS 2 on every shell
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "if [ -f /ros2_ws/install/setup.bash ]; then source /ros2_ws/install/setup.bash; fi" >> /root/.bashrc && \
    echo 'echo "🟢  PRIMA ROS 2 container ready.  Run: colcon build && source install/setup.bash"' >> /root/.bashrc

CMD ["bash"]
