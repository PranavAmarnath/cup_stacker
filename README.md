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
- **Stack:** the first cup is set down upright at `stack_x/stack_y` (start with the spot empty) and the rest nest on it; the height is counted. The **stack strip** (`stack_zone_*`, x 0.40–0.58) is reserved for the stack: whatever is seen there is the stack, and its position is re-measured every scan (median of 3 frames), so it can be slid along y (reachable up to about y 0.65). Keep cups at x ≤ 0.34 (`workspace_x_max`). `detect_stack: true` also measures the height (unreliable, off).
- **Grasp:** pinch the cup's **wall** just below the rolled lip, one finger inside and one outside. The stock fingers' 20 mm straight tip grips; their jog keeps the upper finger off the lip. Upright cups: top-down, on the side away from neighbors. Toppled cups: in through the opening, on the left/right side of the wall so the camera mount stays up.
- **Toppled cups** (`toppled_mode: right_in_place`, default): lift, turn mouth-up, set down upright (below where it hangs, or the nearest free spot inside the workspace), then the next pass stacks it as an upright cup. `right_and_stack` carries it straight to the stack instead.
- **Task loop:** scan → pick the next cup (upright first, then closest to the stack) → check the whole pick and place with IK *before moving* → execute → scan again. Blocked cups are retried after another cup is stacked; if a step fails while holding a cup, it is set down on the table instead of dropped (if even that is impossible, the robot holds it and stops).
- **Motion (no random planner):** every move is a fixed motion, collision-checked (held cup included) before the arm moves, and refused rather than replaced by a detour. **PTP** = all joints interpolated together, start to goal (like MoveIt's Pilz PTP); used for the moves at carry height (scan → above the cup, across to above the stack or set-down spot, back to scan). **LIN** = straight line of the gripper (`/compute_cartesian_path`, like Pilz LIN); used near the cups (down to the pre-grasp, approach, lift, set down, release, retreat). Each PTP path is checked during planning; if IK returned an arm configuration whose path is blocked, IK is asked again. The cup being picked is in the collision scene until the straight-in approach, so the gripper can't sweep through it on the way.
- **Stacking:** the cup is released ~3 cm above its nested height (the outer finger sits over the stack's lip) and its taper centers it.

## Phases (`phase:=<name>`, or 1–5)

| # | Name | Does |
|---|---|---|
| 1 | `one_upright` | one upright cup → stack |
| 2 | `all_upright` | all upright cups → stack |
| 3 | `plan_only` | detection + full planning in RViz, **arm doesn't move** (launch default) |
| – | `scan_pose` | only moves the arm to `scan_joints`, then exits (setup) |
| 4 | `one_toppled` | right one toppled cup, then stack it |
| 5 | `all_cups` | everything |

`dry_run:=true` turns any phase into planning only. `-p test_fail_step:="to stack"` makes that step fail once, to rehearse recovery.

## Where to put things (relative to the gripper at the scan pose)

Move the arm to the scan pose (`phase:=scan_pose`, below) and mark **G** = the spot on the table
straight below the fingers (robot (0.14, 0.56)). Directions are as seen standing at the
workstation facing the robot (the camera mount points at you).

Workspace is y 0.60–0.82 (cup centers 0.65–0.77): **one row, ~4 cups**, ≥ 15 cm apart center to
center. Layout tested in the simulator (2 toppled + 2 upright, 4/4 stacked):

| What | Where, from G | Robot coords (x, y) |
|---|---|---|
| Stack mark (tape; keep clear, robot starts the stack here) | **31 cm to your left**, 10 cm toward you | (0.45, 0.66) |
| Toppled cup 1, opening facing the robot | 34 cm to your right, 12 cm toward you | (−0.20, 0.68) |
| Upright cup 1 | 19 cm to your right, 12 cm toward you | (−0.05, 0.68) |
| Toppled cup 2, opening facing the robot | 5 cm to your right, 12 cm toward you | (0.09, 0.68) |
| Upright cup 2 | 9 cm to your left, 14 cm toward you | (0.23, 0.70) |

Cups closer than ~15 cm merge into one blob, which is then picked as one upright cup.

The camera sees x −0.28…0.60, y 0.44…0.93 at cup-top height from this pose (Baymax); confirm with checklist step 4.

## Build and run (Cory 105)

Every terminal, first:
```bash
distrobox enter ros2
```
```bash
cd ~/ros_workspaces/cup_stacker && source install/setup.bash
```
Build (again after editing any file, including `params.yaml`):
```bash
colcon build && source install/setup.bash
```
Normal run, one command per terminal:
```bash
ros2 run ur7e_utils enable_comms
```
```bash
ros2 run ur7e_utils tuck
```
```bash
ros2 launch cup_manipulation bringup.launch.py phase:=plan_only
```
The task moves the arm to `scan_joints` (camera 0.75 m above the table, pointing down) to look at the table, and back there between cups. To pick a new scan pose: freedrive there, print it with the snippet in checklist step 1, paste it into `params.yaml`.
`bringup.launch.py` starts the camera, perception, MoveIt + RViz and the task. Options: `phase:=…` (which phase), `task:=false` (start everything **except** the task, so the arm never moves: used for checking and calibrating), `dump_dir:=$HOME/cup_clouds` (save the point cloud to that folder every 2 s), `table_z:=-0.158` (override TABLE_Z). With `task:=false` running, start the task by itself in another terminal (`P` is the config file):
```bash
P=$(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml
```
```bash
ros2 run cup_manipulation stack_task --ros-args --params-file $P -p phase:=plan_only
```
RViz: set Fixed Frame to `base_link`; Add → By topic: `/cup_markers`, `/grasp_plan`, `/camera/camera/depth/color/points`, image `/cup_debug_image` (top-down height map with detections).

## First lab session checklist

Setup for all steps: terminal 1 `enable_comms`, terminal 2 `tuck`, terminal 3:
```bash
ros2 launch cup_manipulation bringup.launch.py task:=false
```
then move to the scan pose (in terminal 4, with `P` set as above):
```bash
ros2 run cup_manipulation stack_task --ros-args --params-file $P -p phase:=scan_pose
```
Use terminal 4 for the commands below. After editing `src/cup_manipulation/config/params.yaml`, rebuild and restart terminal 3.

1. **Scan pose.** Expect translation ≈ (0.137, 0.559, 0.61) and the matrix's third row ≈ (0, 0, −1) (gripper straight down):
   ```bash
   ros2 run tf2_ros tf2_echo base_link wrist_3_link
   ```
   To choose a different scan pose: freedrive there (`ros2 run ur7e_utils freedrive`, Ctrl+C), print the joints in `scan_joints` order, paste the line into `params.yaml`, rebuild:
   ```bash
   python3 -c "
   import rclpy; from sensor_msgs.msg import JointState
   rclpy.init(); n = rclpy.create_node('print_joints'); m = []
   n.create_subscription(JointState, '/joint_states', m.append, 10)
   while not m: rclpy.spin_once(n, timeout_sec=0.5)
   d = dict(zip(m[0].name, m[0].position))
   order = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
   print('scan_joints: [' + ', '.join(f'{d[j]:.4f}' for j in order) + ']')"
   ```
2. **Camera TF.** Must print a transform (no errors):
   ```bash
   ros2 run tf2_ros tf2_echo base_link camera_depth_optical_frame
   ```
3. **TABLE_Z (perceived).** Note the number (≈ −0.16):
   ```bash
   ros2 topic echo /cups --field table_z --once
   ```
4. **Camera view.** Put one cup at each corner of the table in "Where to put things" and at the stack mark. In RViz each should get a marker, or count them with `ros2 topic echo /cups --once`. If a corner is missed, shrink `workspace_*` (or move the stack mark) in `params.yaml`.
5. **Height calibration.** Freedrive (hold the arm, it's free while this runs; Ctrl+C to stop) until the fingertips just touch the table:
   ```bash
   ros2 run ur7e_utils freedrive
   ```
   ```bash
   ros2 run tf2_ros tf2_echo base_link wrist_3_link
   ```
   Real table z = (wrist z) − 0.160. Set `perception_z_offset` = real table z − step 3's number (Baymax: −0.209 − (−0.141) = −0.068). Then rerun `phase:=scan_pose`.
6. **Sideways calibration.** Place an upright cup under the camera, read its center (`rim_center` x, y):
   ```bash
   ros2 topic echo /cups --once
   ```
   Freedrive the fingertips (midpoint between them) to the middle of that cup's opening, then `tf2_echo base_link wrist_3_link` as above: wrist x, y should match within ~5 mm. If off consistently, add the difference to `camera_xyz` (x, y). Then rerun `phase:=scan_pose`.
7. **Gripper.** Open it (the service only toggles; run again to close), measure the finger gap with calipers → `gripper_stroke`; leave it **open**:
   ```bash
   ros2 service call /toggle_gripper std_srvs/srv/Trigger {}
   ```
8. **Plan check (arm doesn't move).** With cups placed, run `plan_only` (command above, with `P`). In RViz the red jaw arrows must point straight across the cup wall (not along it); the blue lines are the planned fingertip paths. In RViz's MotionPlanning panel → Scene Objects, compare the `computer` box with the real computer; fix `obstacle_boxes` if needed.
9. **Record clouds for home.** Restart terminal 3 with recording on, move cups into different layouts (wait ~5 s each), Ctrl+C when done. Each file is a few MB; tune perception at home with `tools/run_on_npy.py`:
   ```bash
   ros2 launch cup_manipulation bringup.launch.py task:=false dump_dir:=$HOME/cup_clouds
   ```

Then run phases, slowly, hand on the E-stop: `-p phase:=one_upright` → `all_upright` → `one_toppled` → `all_cups`.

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
ros2 run cup_manipulation stack_task --ros-args --params-file $(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml -p phase:=all_cups -p trajectory_controller:=joint_trajectory_controller -p perception_z_offset:=0.0 -p "scan_joints:=[4.7296,-1.8401,-1.4291,-1.4021,1.5817,-3.1329]"
```
Verified on ur_robot_driver 2.16 / MoveIt 2.5.10 (some versions use `use_mock_hardware:=true`). `fake_cups` options: `scene:=default|random:<n>:<seed>`, `fake_stack_count:=N` (N starter cups, for `detect_stack: true`). It checks planning and reachability, not grasp physics.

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
