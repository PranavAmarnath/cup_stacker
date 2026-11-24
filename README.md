# Cup Stacking Robot (EECS/ME C106A, Fall 2026)

UR7e + Robotiq Hand-E + wrist RealSense. Finds Solo cups scattered on the table, rights the
toppled ones, and nests them all on one stack. Scope: cups are upright or on their side, not touching.

```
src/cup_interfaces/    Cup.msg, CupArray.msg
src/cup_perception/    point cloud -> cups (upright / toppled, pose); fake_cups for the simulator
src/cup_manipulation/  grasp math, MoveIt helpers, task, launch + config/params.yaml
tools/                 offline scripts (synthetic scenes, clouds saved in the lab)
```

## How it works

- **Perception:** cloud → `base_link` → top-down height map → one blob per cup. Round = upright; trapezoid = toppled (the wider, taller end is the opening); anything else = unknown, never picked. The table height is measured every frame.
- **Stack:** found every scan as the tallest upright cup in the stack zone (position, height → cup count, checked after each placement). If the zone is empty, the first cup is set down at `stack_x/stack_y` and starts it.
- **Grasp:** pinch the cup's **wall** just below the rolled lip, one finger inside and one outside. The stock fingers' 20 mm straight tip grips; their jog keeps the upper finger off the lip. Upright cups: top-down, on the side away from neighbors. Toppled cups: in through the opening, on the left/right side of the wall so the camera mount stays up.
- **Toppled cups** (`toppled_mode: right_in_place`, default): lift, turn mouth-up, set down upright where it lay; the next pass stacks it as an upright cup. `right_and_stack` carries it straight to the stack instead.
- **Task loop:** scan → pick the next cup (upright first, farthest first) → check the whole pick and place with IK *before moving* → execute → scan again. Every move is collision-checked (held cup included); blocked cups are retried after another cup is stacked; planning retries 3×; if a step fails while holding a cup, it is set down on the table instead of dropped.
- **Stacking:** the cup is released ~3 cm above its nested height (the outer finger sits over the stack's lip) and its taper centers it.

## Phases (`phase:=<name>`, or 1–5)

| # | Name | Does |
|---|---|---|
| 1 | `one_upright` | one upright cup → stack |
| 2 | `all_upright` | all upright cups → stack |
| 3 | `plan_only` | detection + full planning in RViz, **arm doesn't move** (launch default) |
| 4 | `one_toppled` | right one toppled cup, then stack it |
| 5 | `all_cups` | everything |

`dry_run:=true` turns any phase into planning only. `-p test_fail_step:="to stack"` makes that step fail once, to rehearse recovery.

## Build and run (Cory 105)

In every terminal, from the `cup_stacker` folder: `distrobox enter ros2`, then `source install/setup.bash`. Build with `colcon build` (again after any edit, including `params.yaml`). One per terminal:
```bash
ros2 run ur7e_utils enable_comms
```
```bash
ros2 run ur7e_utils tuck
```
```bash
ros2 launch cup_manipulation bringup.launch.py phase:=plan_only
```
Launch args: `table_z:=-0.158` (this arm's TABLE_Z), `task:=false` (camera + perception + MoveIt only), `dump_dir:=$HOME/cup_clouds` (save clouds). With `task:=false`, run phases separately:
```bash
ros2 run cup_manipulation stack_task --ros-args --params-file $(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml -p phase:=one_upright
```
RViz: fixed frame `base_link`; add `/cup_markers`, `/grasp_plan`, `/grasp_wrist_poses`, image `/cup_debug_image` (the height map with detections, not the live video; that is `/camera/camera/color/image_raw`).

## First lab session checklist (`params.yaml`)

1. **TABLE_Z:** run `task:=false`; perception logs the measured table height. Note it per arm.
2. **Height and sideways calibration.** `gripper_length: 0.160` is Robotiq's spec. Lab 5's working 0.09 implies perception reads ~7 cm high, hence `perception_z_offset: -0.070`.
   - Height: freedrive the fingertips onto the table, then `ros2 run tf2_ros tf2_echo base_link wrist_3_link`. The real table is $z_\text{wrist} - 0.160$. Set the offset to (real − perceived).
   - Sideways: freedrive the fingertips to the middle of a detected upright cup's opening. Wrist xy should match its `/cups` center. If not, fix `camera_xyz` (Lab 5/7 disagree on the frame, so up to ~1.5 cm in x is plausible).
3. **Tuck pose:** after `tuck`, `tf2_echo base_link wrist_3_link` ≈ (0.12, 0.61, 0.43), tool down.
4. **Camera view:** with `task:=false`, check in RViz that the workspace (x −0.20…0.27, y 0.56…0.85) and stack zone (x 0.32…0.48, y 0.56…0.80) are inside the point cloud. These are estimates; fix the boxes if not. Tape a mark at ~(0.40, 0.66) for the stack.
5. **Gripper:** confirm the jaw arrow in `plan_only` points straight across the wall; measure the open finger gap → `gripper_stroke` (31 vs 50 mm); open the gripper before starting (`/toggle_gripper` only toggles).
6. **Obstacles:** compare Lab 5's computer box with the real computer in RViz (MotionPlanning → Scene Objects); fix `obstacle_boxes`. If it's right, it blocks the back of the workspace.
7. **Camera TF:** `tf2_echo base_link camera_depth_optical_frame` must print (bringup sets the RealSense `publish_tf:=false` so `camera_tf` is its only parent).
8. **Record clouds** (`dump_dir:=…`) in many layouts and tune perception at home with `tools/run_on_npy.py`.

Then run phases 3 → 1 → 2 → 4 → 5, slowly, hand on the E-stop.

## Test without the robot

Simulated UR7e + MoveIt + fake camera/gripper (`fake_cups`: synthetic scene → real detector → `/cups`; fake `/toggle_gripper` that moves the held cup with the gripper). Needs `ur_robot_driver`. One per terminal:
```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur7e robot_ip:=192.168.56.101 use_fake_hardware:=true initial_joint_controller:=joint_trajectory_controller launch_rviz:=false
```
```bash
ros2 launch cup_manipulation bringup.launch.py realsense:=false task:=false
```
```bash
ros2 run cup_perception fake_cups --ros-args --params-file $(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml -p scene:=random:6:1
```
```bash
ros2 run cup_manipulation stack_task --ros-args --params-file $(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml -p phase:=all_cups -p trajectory_controller:=joint_trajectory_controller -p perception_z_offset:=0.0
```
Verified on ur_robot_driver 2.16 / MoveIt 2.5.10 (some versions use `use_mock_hardware:=true`). `fake_cups` options: `scene:=default|random:<n>:<seed>`, `fake_stack_count:=0` (empty stack zone). It checks planning and reachability, not grasp physics.

## Offline (no robot)

```bash
pip install numpy scipy opencv-python pytest
pytest src/                                   # 26 tests: detector, grasp math, stack detection
python3 tools/synth_demo.py --random 6        # synthetic scene -> synth_debug.png
python3 tools/run_on_npy.py ~/cup_clouds/*.npy --table-z -0.16
```

## Known risks

- **Toppled cups** are only reachable near the robot: x < 0 (away from the stack), y ≈ 0.56–0.70, opening facing the robot or sideways. Facing away or toward the stack usually fails at `pre-grasp IK`.
- **Grip:** the thin Solo wall may slip or tilt in the side grip; watch the ~3 cm drops into the stack.
- **Perception on real clouds** is untested; the synthetic clouds are idealized.

Reused from the labs: Lab 5 camera TF, IK/planning services, `/toggle_gripper`, controller switch, wrist collision boxes and obstacles; Lab 3 straight-line moves and tuck pose.
