# =====================================================================
# PRIMA System Makefile 
# Run from the root of the prima_system repository
# =====================================================================

# Point to the compose file inside the docker folder.
# If docker-compose.override.yml exists (Jetson only — gitignored), merge it in.
# NOTE: explicit -f flags disable Docker Compose's automatic override merging,
#       so we must include the override file manually when present.
OVERRIDE_FILE := docker/docker-compose.override.yml
COMPOSE_BASE  := docker compose -f docker/docker-compose.yml
COMPOSE       := $(COMPOSE_BASE) $(if $(wildcard $(OVERRIDE_FILE)),-f $(OVERRIDE_FILE))

.PHONY: build rebuild up up-clean down restart logs status shell shell-ros compile compile-cv clean launch-nav launch-slam start-slam rviz topics check-slam check-isaac

# ── 1. Container Lifecycle (Fatma's Docker Aliases) ──────────────────────────

build:
	$(COMPOSE) build

rebuild: # Replaces 'docker-rebuild'
	$(COMPOSE) up -d --build --force-recreate --remove-orphans

up: # Replaces 'docker-up'
	$(COMPOSE) up -d

up-clean: # Replaces 'docker-up-clean-orphans'
	$(COMPOSE) up -d --remove-orphans

down: # Replaces 'docker-down'
	$(COMPOSE) down

restart: # Replaces 'docker-restart'
	$(COMPOSE) down && $(COMPOSE) up -d

logs: # Replaces 'docker-logs'
	$(COMPOSE) logs -f prima

status: # Replaces 'docker-status'
	$(COMPOSE) ps

# ── 2. Shell Access ──────────────────────────────────────────────────────────

shell: # Replaces 'docker-shell' (Raw shell)
	$(COMPOSE) exec prima bash

shell-ros: # Replaces 'docker-enter' (Pre-sourced shell)
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && exec bash"

# ── 3. Compilation & Cache ───────────────────────────────────────────────────

compile:
	$(COMPOSE) exec prima bash -lc "colcon build --symlink-install"

compile-source:
	$(COMPOSE) exec prima bash -lc "colcon build --symlink-install && source /opt/ros/humble/setup.bash && source install/setup.bash"

compile-cv: # Replaces 'ros-build' (Fatma's scoped perception build)
	$(COMPOSE) exec prima bash -lc "colcon build --packages-select prima_cv prima_perception --symlink-install"

clean:
	$(COMPOSE) exec prima bash -lc "rm -rf build/* install/* log/*"

# ── 4. Launchers ─────────────────────────────────────────────────────────────

launch-nav:
	$(COMPOSE) exec prima bash -lc "export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$$LD_LIBRARY_PATH && source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 launch prima_navigation navigation_launch.py"

launch-slam: 
	$(COMPOSE) exec prima bash -lc "export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$$LD_LIBRARY_PATH && source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 launch prima_perception camera_slam.launch.py"

launch-bringup: 
	$(COMPOSE) exec prima bash -lc "export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$$LD_LIBRARY_PATH && source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 launch prima_bringup system.launch.py"

start-slam: # Replaces 'prima-start' (All-in-one boot, build, and launch)
	$(MAKE) up
	$(MAKE) compile-cv
	$(MAKE) launch-slam
	

# ── 5. Visualization ─────────────────────────────────────────────────────────

rviz: # Replaces 'slam-rviz'
	xhost +local:docker
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && rviz2"

rviz-planner: 
	xhost +local:docker
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && rviz2 -d /ros2_ws/src/prima_bringup/rviz/prima.rviz"

yolo-overlay:
# 	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 run rqt_image_view rqt_image_view"
# 	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && ros2 run rqt_image_view rqt_image_view"
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 run rqt_image_view rqt_image_view"



# ── 6. Diagnostics  ─────────────────────────────────

topics: # Replaces 'ros-topics'
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 topic list"

check-slam: # Replaces 'slam-check'
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 topic hz /visual_slam/tracking/odometry --once"

check-isaac: # Replaces 'isaac-check'
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && ros2 pkg list | grep isaac"

# --- 7. Composed commands ------
# ── The "One-Click" Developer Environment ──

dev: build up compile
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && exec bash"

# This runs: docker build -> docker up -> colcon build -> system.launch.py
bringup: build up compile
	$(COMPOSE) exec prima bash -lc "export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$$LD_LIBRARY_PATH && source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 launch prima_bringup system.launch.py"

bringup-fast: up compile
	$(COMPOSE) exec prima bash -lc "export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$$LD_LIBRARY_PATH && source /opt/ros/humble/setup.bash && source install/setup.bash && ros2 launch prima_bringup system.launch.py"

run-bionic-viewer:
	$(COMPOSE) exec prima bash -lc "source /opt/ros/humble/setup.bash && source install/setup.bash && python3 /ros2_ws/src/prima_navigation/prima_navigation/bionic_frame_saver.py"
