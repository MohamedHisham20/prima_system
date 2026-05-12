
# Contributing to the PRIMA System

Welcome to the After Dawn team repository! To keep our development pipeline fast, clean, and stable across hardware, AI, and ROS 2 components, all team members (Nouran, Talal, Nada, Fatma, and Mohamed) must follow these standard operating procedures.

## 1. The "Golden Rules"
1. **The `main` branch is sacred.** The code in `main` must always compile perfectly and be ready to deploy to the Jetson. **Never push directly to `main`.**
2. **Always branch off `main`.** Before starting new work, pull the latest `main` branch and create your new feature branch from there.
3. **Open a Pull Request (PR).** When your code is ready, push your branch to GitHub and open a PR.
4. **The Two-Person Rule.** Before a PR can be merged into `main`, at least one other team member must review and approve the code. 

## 2. Branch Naming Convention
Every branch must follow this exact structure to keep the repository organized:
`prefix/component-action`

### Official Prefixes & Examples:
* **`feat/` (Feature):** Adding new code, ROS 2 nodes, or capabilities.
  * *Example:* `feat/yolo-object-detection` or `feat/nav2-global-planner`
* **`fix/` (Bugfix):** Repairing something that is broken in the codebase.
  * *Example:* `fix/rviz-tf-tree-crash` or `fix/oakd-camera-driver`
* **`sim/` (Simulation):** Work specifically focused on advancing the high-fidelity simulation logic (keep these highly isolated from physical Jetson/hardware tests).
  * *Example:* `sim/gazebo-human-model`
* **`chore/` (Maintenance):** Updating Makefiles, Dockerfiles, or dependencies where no actual ROS 2 code is changed.
  * *Example:* `chore/update-makefile-aliases`
* **`docs/` (Documentation):** Updating this README or adding inline code comments.
  * *Example:* `docs/setup-instructions`

## 3. Commit Message Standard
To maintain a clean and highly readable repository history, every commit must follow the Conventional Commits structure. A commit consists of a strict Title (first line) and a detailed Body (specifications).

### Format
```text
<type>(<scope>): <short description>

<Empty Line>

- Detailed specification of change 1
- Detailed specification of change 2
- Reason for the change

```

### Examples of Good Commits:

**Example 1: A Feature Commit**

```text
feat(teb): update footprint for human holonomic movement

- Changed footprint model from circle to polygon (0.3m x 0.5m)
- Set weight_kinematics_nh to 0.0 to allow Y-axis strafing
- Reverted min_y_velocity_threshold to 0.5 to restore command filtering

```

**Example 2: A Bugfix Commit**

```text
fix(tf2): add static publisher for oak-d camera

- Added static_transform_publisher to navigation_launch.py
- Linked base_link (floor) to oak-d_frame (head)
- Set Z-translation to 1.75m based on average human height
- Resolves the missing TF tree error that was crashing the RViz local costmap

```

## 4. Hardware Deployment (The Jetson Rule)

The Jetson Orin Nano is treated strictly as a deployment and testing machine. **Do not write new code or push directly from the Jetson.**

* Write your code and push feature branches from your **personal laptop**.
* To test on the hardware, sit at the Jetson and pull your specific branch:
```bash
git fetch origin
git checkout feat/your-branch-name
git pull origin feat/your-branch-name
make compile

```



## 5. Using the Makefile

We use a unified `Makefile` to prevent environment drift. Ensure you are running commands inside the Docker container via the `Makefile` rather than running ROS 2 commands directly on your host machine.

### Example Makefile Commands:

* `make up` — Boots the system and Docker container in the background.
* `make compile` — Compiles the ROS 2 workspace safely via symlink.
* `make launch-nav` — Launches the Nav2 and TEB pipeline.
* `make clean` — Safely wipes the build cache to prevent artifact collisions.
