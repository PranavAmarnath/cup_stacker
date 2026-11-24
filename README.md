# Cup Stacking Robot (EECS/ME C106A, Fall 2026)

UR7e + Robotiq Hand-E + wrist RealSense. Finds Solo cups scattered on the table, rights the
toppled ones, and nests them all on one stack outside the workspace.

**Scope:** cups are upright or on their side, and not touching each other.

```
src/
  cup_interfaces/     Cup.msg, CupArray.msg
  cup_perception/     point cloud -> cups (upright / toppled, rim pose)
  cup_manipulation/   grasp math, MoveIt helpers, stacking task, launch + config
tools/                offline scripts (synthetic scenes, clouds saved in the lab)
```

## How it works

**Perception** (`cup_perception/cup_detector.py`, pure NumPy/OpenCV)
1. Transform the cloud to `base_link` (Lab 5 wrist camera TF).
2. Find the table height near `table_z` (TABLE_Z changes between arms, so it is measured every frame and you get a warning if the config is off by > 1.5 cm).
3. Build a top-down **height map** (3 mm pixels, value = height above table).
4. Threshold + OpenCV contours: one blob per cup.
5. Classify each blob:
   - round footprint → **upright**
   - trapezoid footprint → **toppled**. The rim end is the one that is both wider and taller.
   - anything else (e.g. two touching cups merged into one blob) → **unknown**, never picked.
6. Output rim center, opening axis (base → rim, tilted up by the cone half-angle for toppled cups) and rim radius.

The trapezoid idea works, but the 2D outline alone is weak: a slightly elongated round blob looks like a short trapezoid. Using the height map as well (width *and* height slope for which end is open, plus a length check against the cup size) makes it much more robust.

**Grasp** (`cup_manipulation/grasp_geometry.py`): one model for both cases. Pinch the cup wall just *below* the rolled lip (not the lip, which sticks out 3.5 mm), one finger inside and one outside, with the tool pointing *into* the cup. The finger ends go `rim_lip_height + lip_clearance + finger_pad_height` below the rim top (20.8 mm with a 15 mm pad), so the pad's top edge sits 2 mm under the lip, and the pinch is aimed at the wall's radius at mid-pad (≈44 mm, vs 48.75 mm at the lip). The stock Hand-E fingers already have this shape: the straight lower section grips, and the jog recesses the upper section away from the lip (needs a jog of ≥ ~5 mm). Bonus: the lip overhangs the pad, so a slipping cup catches on it.
- Upright: tool points down (Lab 5 orientation); the point on the wall is chosen away from neighboring cups and toward the robot.
- Toppled: tool comes in sideways through the opening and pinches the left or right side of the wall (whichever side keeps the camera mount facing up; left/right for the lab gripper). After lifting, rotating the tool to point down leaves the cup hanging mouth-up, i.e. the same grasp as an upright cup, so stacking code is shared.

**Stack**: found every scan as the tallest upright cup inside the stack zone; its center and measured top-rim height (→ cup count, checked after every placement) are used for placing. If the zone is empty, the first cup is set down upright at `stack_x/stack_y` and becomes the stack.

**Stacking**: the held cup's rim goes to (stack xy, stack top + nest pitch). It is released early (≈ finger depth + 1 cm above the stack's rim, ~3 cm with the stock fingers) because the outer finger hangs right over the stack's lip; the taper centers it.

**Task loop** (`stack_task.py`): scan pose → detect → next cup (all upright cups first, then toppled; farthest first within each) → IK-check the whole pick and place *before moving* → execute (straight-line approach/lift/lower, joint-space carry) → back to scan pose → detect again. Re-detecting after every cup makes it closed-loop: knocked or missed cups get picked up on the next pass. Other cups (including skipped ones), the stack and the held cup are in the MoveIt planning scene.
- **Toppled cups are righted in place** (`toppled_mode: right_in_place`, default): side pinch, lift, turn mouth-up, set down upright where it lay, release. The next pass sees an upright cup and, since upright cups go first, stacks it straight away with the top-down grasp. The side-grip hold is only the 90° turn, and every cup reaches the stack the same well-tested way. `right_and_stack` carries the side-gripped cup straight to the stack instead.
- **Blocked cups are retried later.** A cup is skipped after two failures *with the same cups on the table*; once another cup has been stacked it is tried again (toppled cups are often blocked by their neighbors until those are gone).
- **Planning retries:** joint-space planning (randomized RRTConnect) gets 3 attempts. IK answers are unwrapped to the joint angle nearest the current one (UR joints turn ±2π), so the planner is never asked for a full-turn spin, and kept 0.5 rad inside the joint limits so straight-line moves have room.
- **Everything is collision-checked**, including the moves next to cups. The held cup is in the model while carried, and taken out only for the last few cm into the stack, where it is meant to touch the stack's top cup. (In the sim, a version that skipped checks while lowering onto the stack drove the upper arm into the table.) Poses that carry the cup are IK-checked with the cup already attached.
- **Safe set-down:** if a step fails while holding a cup, the cup is lowered to the table under where it is, in its current orientation, before the gripper opens (not dropped from carry height). A toppled cup that was already turned mouth-up lands upright and is picked as an upright cup on the next pass; otherwise it goes back on its side. If lowering onto the stack fails, it is released over the stack.
- Rehearse a recovery with `-p test_fail_step:="to stack"` (any step name from the log); that step fails once on purpose.

## Phases (`phase:=<name>`)

| # | Name | Does | Moves the arm |
|---|---|---|---|
| 1 | `one_upright` | one upright cup → stack | yes |
| 2 | `all_upright` | all upright cups → stack, farthest first | yes |
| 3 | `plan_only` | detection + full grasp planning, shown in RViz (`/cup_markers`, `/grasp_plan`) | **no** |
| 4 | `one_toppled` | one toppled cup: side pinch, rotate mouth-up → stack | yes |
| 5 | `all_cups` | everything (upright + toppled) → stack | yes |

The numbers still work (`phase:=1`). `plan_only` is the launch default, so nothing moves unless you name a phase. `dry_run:=true` turns any phase into a planning-only run. Use it before every first real run.

## Build

Everything runs inside the lab's ROS 2 container. Enter it first, in every terminal:
```bash
distrobox enter ros2
```
Then, from the `cup_stacker` folder:
```bash
colcon build
```
Rerun `colcon build` after editing any file, including `params.yaml`.

## Run in Cory 105

One terminal each, all starting in the `cup_stacker` folder. In each one first run:
```bash
distrobox enter ros2
source install/setup.bash
```
Then, one per terminal:
```bash
ros2 run ur7e_utils enable_comms
ros2 run ur7e_utils tuck
ros2 launch cup_manipulation bringup.launch.py phase:=plan_only
```
The launch file starts the RealSense, perception, MoveIt + RViz and the task, like Lab 5's bringup. `plan_only` plans without moving; use another phase name to run it. Override this arm's TABLE_Z with `table_z:=-0.158` if it differs from `params.yaml`.

`task:=false` starts everything except the task (for tuning perception). Then run phases without restarting the camera and MoveIt:
```bash
P=$(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml
ros2 run cup_manipulation stack_task --ros-args --params-file $P -p phase:=one_upright
```

In RViz set the fixed frame to `base_link` and add `/cup_markers`, `/grasp_plan`, `/grasp_wrist_poses` and the image `/cup_debug_image`.

`/cup_debug_image` is **not** the live camera feed: it is the top-down height map built from the point cloud (2 Hz), with the detections drawn on it. The live color video is `/camera/camera/color/image_raw` (RViz Image display or `ros2 run rqt_image_view rqt_image_view`).

## First lab session checklist (do these before phase 1)

All go in `src/cup_manipulation/config/params.yaml`.

1. **TABLE_Z.** Run `task:=false`; perception logs the measured table height. Write it down per arm.
2. **gripper_length vs. camera height.** In Lab 5 the fingers stopped ~5 cm above the cube and lowering GRIPPER_LENGTH from 0.14 to 0.09 fixed it. Pointing down, a short gripper and a camera that reads 5 cm too high look the same, so that worked. For toppled cups the tool is horizontal, so `gripper_length` acts sideways and the two must be separated. Test (from the Lab 5 chat):
   - Measure the real flange-to-fingertip length $L$ with a ruler.
   - Freedrive until the fingertips just touch the table, then `ros2 run tf2_ros tf2_echo base_link wrist_3_link`. Real table height $= z_\text{wrist} - L$.
   - Robotiq's drawings settle the gripper side: 146 mm base-to-finger-tips + ~14 mm UR coupling ≈ **0.160 m** (Robotiq TCP: 157 mm). 0.09 is physically impossible (the body alone is 100.5 mm), so Lab 5's fix was cancelling a perception error of ≈ 0.07 m. `params.yaml` now has `gripper_length: 0.160`, `perception_z_offset: -0.070`, which is identical to Lab 5 for top-down picks. Confirm with the test below and adjust the offset.
   - **Sideways check (same session):** put an upright cup in the workspace, read its rim center from `/cups` (or the RViz marker), then freedrive the fingertips (centered between the open fingers) to the middle of its opening and `tf2_echo base_link wrist_3_link`. Fingertip xy = wrist xy (tool pointing down). A consistent xy difference means the camera offset is off: Lab 5 and Lab 7 use the same `(-0.025, 0.13, 0)` but for different frames (depth vs color optical, ~15 mm apart on a RealSense), so up to ~1.5 cm along x at tuck is plausible. Fix `camera_xyz`.
   - If that matches the TABLE_Z perception logs (≈ −0.16): set `gripper_length` to $L$, `perception_z_offset` 0.
   - If perception reads higher by some amount $\Delta$: set `gripper_length` to $L$ and `perception_z_offset` to $-\Delta$.
3. **jaw_axis_angle_deg.** Which `wrist_3_link` axis the fingers close along. Set to 0 (x): at tuck the fingers close left-right while the camera mount points toward you (`wrist_3_link` +y, per the Lab 5 TF and the UR7e kinematics). Confirm in phase 3 that the red jaw arrow in RViz is radial on the rim. Toppled cups are then pinched on the left or right rim so the mount faces up.
4. **Cup dimensions and nest_pitch.** Done (calipers): rim 97.5 mm across the lip, base 63.3 mm, height 120 mm, nest pitch 6.5 mm, lip 3.5 × 3.8 mm. Re-measure if you change cups.
5. **Camera view and stack zone.** The workspace and stack zone in `params.yaml` are fitted to an *estimated* camera view from the tuck pose (y ≥ 0.56). In `task:=false`, check in RViz / `/cup_debug_image` that the whole workspace and the stack zone are visible; adjust the boxes if not. Tape a mark at about (0.40, 0.66) and keep that area clear. The stack is found in the point cloud every scan (position, height, cup count), so it can start empty (the first cup is set down at `stack_x/stack_y` and starts it) or with any number of starter cups anywhere in the zone.
6. **Record clouds for home.** `ros2 launch cup_manipulation bringup.launch.py task:=false dump_dir:=$HOME/cup_clouds`, then arrange cups in many layouts (upright, toppled in all directions, close together but not touching). Copy the `.npy` files out and tune perception at home with `tools/run_on_npy.py`.
7. **Fingers.** The stock Hand-E fingers jog inward partway down. Measure (a) the length of the straight lower section, from the tip to where the jog starts → `finger_pad_height`, and (b) how far that section's inner face sits inward of the upper section's (the jog). If (b) ≥ ~5 mm the upper finger clears the 3.5 mm lip and no printed fingertips are needed. The log line `Grasp: finger ends … below the rim` shows the resulting depth.
8. **Gripper stroke.** Measure the fully open finger gap and set `gripper_stroke` (the robot usage guide says 31 mm, the Hand-E spec says 50 mm).
9. **Camera TF.** `ros2 run tf2_ros tf2_echo base_link camera_depth_optical_frame` must print a transform. bringup starts the RealSense with `publish_tf:=false` so `camera_tf` is the frame's only parent.
10. **Gripper state.** `/toggle_gripper` only toggles. Open the gripper before starting (or set `gripper_starts_open: false`).

## Test without the robot (fake hardware)

Runs the real task, MoveIt and planning-scene code against a simulated UR7e, with a fake camera
and gripper (`fake_cups`: synthetic scene → real detector → `/cups`, plus a fake
`/toggle_gripper` that "picks up" the cup nearest the fingertips). Do this before lab time;
it catches IK/planning/collision problems that the offline tests can't.

Needs `ur_robot_driver` in the container (`ros2 pkg prefix ur_robot_driver`). One terminal each:
```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur7e robot_ip:=192.168.56.101 use_fake_hardware:=true initial_joint_controller:=joint_trajectory_controller launch_rviz:=false
```
(verified with ur_robot_driver 2.16 / MoveIt 2.5.10 on Humble; some driver versions call it `use_mock_hardware:=true`)
```bash
ros2 launch cup_manipulation bringup.launch.py realsense:=false task:=false
```
```bash
P=$(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml
ros2 run cup_perception fake_cups --ros-args --params-file $P -p scene:=random:4:1
```
```bash
P=$(ros2 pkg prefix cup_manipulation)/share/cup_manipulation/config/params.yaml
ros2 run cup_manipulation stack_task --ros-args --params-file $P -p phase:=all_cups -p trajectory_controller:=joint_trajectory_controller -p perception_z_offset:=0.0
```
Pass: the log ends with `Finished: 4 cup(s) stacked` and `fake_cups` logs a pick within a few mm
of each rim center. Try several `scene:=random:<n>:<seed>` values and every phase. The fake
cups never move, so this checks reachability and planning, not grasp physics.

## Offline (no robot)

```bash
pip install numpy scipy opencv-python pytest
pytest src/                                  # 22 tests: detector, grasp math, detector->grasp
python3 tools/synth_demo.py --random 6       # synthetic scene -> synth_debug.png
python3 tools/run_on_npy.py ~/cup_clouds/*.npy --table-z -0.16
```

The synthetic clouds are idealized (no shadows, perfect overhead view, no reflections). They check the logic, not the tuning. Real clouds from step 6 are what matter.

## Known risks

- **The "computer" obstacle from Lab 5 blocks the back of the workspace.** In simulation, an upright cup at y = 0.72 was unplannable with Lab 5's computer box (y 0.875 to 1.125, up to z = 0.52) and fine without it. In the lab, check that box against the real computer in RViz (MotionPlanning → Scene Objects) and fix `obstacle_boxes`; if the box is right, keep cups nearer the robot (in the default scene y = 0.48 worked, y = 0.72 did not) and lower `workspace_y_max` to match.
- **Toppled cups whose mouth faces away from the robot near the far edge are out of reach.** Going in through the opening puts the wrist beyond the UR7e's 0.85 m reach (the log says `failed at: {'pre-grasp IK': 1}`). Turn those cups toward the robot, or keep toppled cups closer.

- **Upright cup grasp is the core risk.** A 16 oz Solo cup wall is thin and flexible; check that the Hand-E's closing force doesn't crush it and that the cup doesn't swing off when carried.
- **Toppled grasp** needs the camera mount to clear the table with the tool horizontal. The planner tries both wrist rolls and MoveIt rejects the one that hits the table. If neither works, lower `grasp_depth` or tilt the approach.
- **Camera view:** cups near the edge of the image are seen at a steep angle, which can hide the inside of an upright cup. Keep cups in the middle of the view, or add a second scan pose.

## Reused from the labs

- Lab 5: wrist camera static TF, point cloud transform, IK through `/compute_ik`, joint planning through `/plan_kinematic_path`, `/toggle_gripper`, controller switch, wrist collision boxes.
- Lab 3: straight-line moves through `/compute_cartesian_path`.
