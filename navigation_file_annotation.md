# PRIMA Navigation Annotation

## Diagram

```mermaid
flowchart LR
  A[prima_perception: camera + SLAM] --> B[/map /odom /scan /tf/]
  B --> C[prima_bringup/system.launch.py]
  C --> D[prima_navigation/navigation.launch.py]
  D --> E[Nav2 bringup]
  D --> F[startup_goal_setter]
  F --> G[wait for map -> base_link TF]
  F --> H[compute goal 3 m ahead]
  H --> I[send goal to Nav2]
  E --> J[planner_server: NavFn + A*]
  E --> K[controller_server: DWB]
  J --> L[global path]
  K --> M[local velocity commands]
  L --> M
  M --> N[robot motion]
```

## File-by-file annotation

### `src/prima_bringup/package.xml`
- Declares the `prima_bringup` ROS 2 package.
- Says this package is responsible for system-level launch and RViz integration.
- Lists `prima_perception` and `prima_navigation` as runtime dependencies.
- Pulls in ROS launch, RViz, and `rclpy` dependencies needed by the launch files.

### `src/prima_bringup/setup.py`
- Installs the Python package and its data files into the ROS share directory.
- Copies launch files into `share/prima_bringup/launch`.
- Copies RViz config files into `share/prima_bringup/rviz`.
- Exposes no console entry points because this package only launches other nodes.

### `src/prima_bringup/launch/system.launch.py`
- Acts as the top-level orchestrator for the whole robot stack.
- Declares launch options for RViz, rosbridge, and the camera namespace.
- Starts `prima_perception` immediately so SLAM can begin building the map.
- Starts `prima_navigation` after an 8 second delay so Nav2 waits for TF and map data.
- Optionally launches RViz for visualization.
- Optionally launches rosbridge for the React/VR frontend.

### `src/prima_bringup/rviz/prima.rviz`
- RViz layout used for development and debugging.
- This file controls what panels, displays, and fixed frames appear in RViz.
- It is loaded by `system.launch.py` when `use_rviz:=true`.

### `src/prima_navigation/package.xml`
- Declares the `prima_navigation` ROS 2 package.
- Describes it as the Nav2 configuration package plus the startup goal setter node.
- Depends on `nav2_bringup` and `nav2_simple_commander` for navigation control.
- Depends on TF, geometry, `rclpy`, and launch packages for the node and launch file.

### `src/prima_navigation/setup.py`
- Installs the Python module `prima_navigation`.
- Installs launch files into `share/prima_navigation/launch`.
- Installs Nav2 YAML config into `share/prima_navigation/config`.
- Registers the executable `startup_goal_setter`.
- That entry point maps to `prima_navigation.startup_goal_setter:main`.

### `src/prima_navigation/setup.cfg`
- Tells setuptools where to place installed scripts.
- Ensures the executable lands in `lib/prima_navigation` during installation.

### `src/prima_navigation/resource/prima_navigation`
- Marker file required by ROS 2 ament Python packaging.
- Lets the ROS index know that the package exists.

### `src/prima_navigation/prima_navigation/__init__.py`
- Marks the directory as a Python package.
- Contains no runtime logic.

### `src/prima_navigation/prima_navigation/startup_goal_setter.py`
- Implements the one-shot node that waits for the TF tree and then sends a navigation goal.
- Polls for `map -> base_link` until SLAM and localization are ready.
- Reads the current pose in the map frame.
- Computes a goal 3 meters ahead of the starting heading.
- Waits for Nav2 to activate, sends the goal with `goToPose`, and monitors the result.
- This node does not plan paths itself; it only selects the destination.

### `src/prima_navigation/launch/navigation.launch.py`
- Launches Nav2 using the local YAML configuration file.
- Passes `nav2_params.yaml` into Nav2 bringup.
- Delays the `startup_goal_setter` node by 7 seconds so Nav2 is ready before the goal is sent.

### `src/prima_navigation/config/nav2_params.yaml`
- Holds the actual Nav2 behavior tuning.
- `bt_navigator` configures the behavior-tree navigator and the available BT plugins.
- `controller_server` configures the local controller.
- `FollowPath` uses `dwb_core::DWBLocalPlanner`, so DWB is the local planner/controller.
- `local_costmap` uses `/scan` and obstacle + inflation layers for nearby obstacle avoidance.
- `global_costmap` uses the static map from SLAM plus inflation.
- `planner_server` uses `nav2_navfn_planner/NavfnPlanner` with `use_astar: true`, so the global planner is NavFn in A* mode.
- `allow_unknown: true` lets the planner route through unexplored areas when needed.
- `smoother_server`, `behavior_server`, `waypoint_follower`, and `velocity_smoother` provide supporting navigation behavior.

## What the planner actually is

The global planner is NavFn with A* in `planner_server`. The local motion component is DWB. So the division is:

- NavFn A* computes the route on the grid map.
- DWB turns that route into safe velocity commands.
- `startup_goal_setter.py` only chooses the goal and submits it to Nav2.

## Short reading order

If you want to trace the system in order, read these files first:

1. `src/prima_bringup/launch/system.launch.py`
2. `src/prima_navigation/launch/navigation.launch.py`
3. `src/prima_navigation/config/nav2_params.yaml`
4. `src/prima_navigation/prima_navigation/startup_goal_setter.py`