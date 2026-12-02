# so101-sim2real

**A sim-to-real pipeline for the $110 SO-101 robot arm: a MuJoCo digital twin with servo-realistic actuators, system identification, domain-randomised robustness testing, and a Feetech STS3215 hardware backend that runs the same control code.**

> **Status: hardware-ready, validated in sim.** I don't own the arm yet. Everything below was measured in simulation. The hardware backend is written against the documented Feetech serial protocol and tested only against a byte-level mock of the servo bus. It has not been run on a physical arm.

![SO-101 twin doing a cube-to-bowl pick-and-place](media/pick_place.gif)

## Why this exists

Simulators usually drive joints with ideal position actuators. A $15 hobby servo isn't ideal: commands arrive late, the position is quantised to 4096 ticks, small errors fall inside a deadband, the gearbox has backlash, and torque drops as speed rises. A controller tuned on an ideal model can fail the first time it meets real hardware. This repo builds the twin so those effects are in it from the start. It then measures how a scripted manipulation policy holds up when the effects are randomised.

## Architecture

```mermaid
flowchart LR
    subgraph Control["Control code (backend-agnostic)"]
        PP[Scripted pick-and-place<br/>pick_place.py]
        TO[Leader-follower teleop<br/>teleop.py]
        SR[Step-response recorder<br/>scripts/record_step_response.py]
    end
    K[FK / DLS IK<br/>kinematics.py] --> PP
    PP --> R{{Robot interface<br/>robot.py}}
    TO --> R
    SR --> R
    R --> SIM[SimRobot<br/>sim.py]
    R --> REAL[RealRobot<br/>real.py]
    SIM --> SERVO[ServoBank: latency, ticks,<br/>deadband, backlash, PD, stall torque,<br/>back-EMF<br/>servo.py]
    SERVO --> MJ[(MuJoCo<br/>Menagerie SO-101)]
    REAL --> FT[Feetech protocol<br/>feetech.py]
    FT --> SER[(pyserial / MockServoBus)]
    SR -. logs .-> ID[System ID<br/>sysid.py]
    ID -. fitted ServoParams .-> SERVO
    DR[Domain randomisation<br/>randomization.py] -.-> SERVO
    DR -.-> MJ
```

The design rests on one interface. Control code only calls `read_joint_positions`, `write_joint_targets`, `set_torque_enabled` and `wait(dt)`. On `SimRobot`, `wait` integrates physics. On `RealRobot`, it sleeps to hold the control rate. The pick-and-place policy, teleop and the step-response recorder therefore run unchanged on either backend.

## How it works

| Piece | What it does |
|---|---|
| **Model** (`assets/so101/`) | Unmodified [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) SO-101 MJCF and meshes (Apache-2.0), derived from TheRobotStudio's [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) CAD. I added a scene with a 25 mm cube and a bowl. Joint names and limits were read from the XML. |
| **Servo model** (`servo.py`) | Replaces the ideal `<position>` actuators with torque motors driven by a per-joint STS3215 model. It covers command latency (integer physics steps), 4096-tick quantisation of goals and encoder readings, a deadband in ticks, PD with stall-torque saturation, back-EMF (a linear torque-speed curve that disappears when torque is off), and gear backlash. Backlash means no torque is transmitted while the motor crosses the lash after a reversal. |
| **Kinematics** (`kinematics.py`) | FK comes from MuJoCo itself. IK is damped least squares over pan/lift/elbow/wrist-flex for **position + approach direction**, with wrist roll as a direct input. The arm has 5 DOF, so the approach azimuth is tied to the pan angle. If you ask for an unreachable orientation, IK returns the least-squares compromise and reports the residual. There is a test for that case. |
| **Pick-and-place** (`pick_place.py`) | Scripted: open the gripper, go to a via-point, make a straight-line Cartesian descent, grasp, lift, transfer, place, retreat. Wrist roll lines the jaws up with the cube faces. An optional closed-loop step measures steady-state sag with the encoders and pre-compensates it. The correction is bounded so the arm never pushes harder into an obstacle. |
| **System ID** (`sysid.py`) | Fits `kp`, `kd` and `latency` of a joint so the twin reproduces step-response logs (goal sent and encoder read at 100 Hz). It runs a coarse grid, then Nelder-Mead, then a latency hill-climb. The same function accepts logs from the real arm. |
| **Domain randomisation** (`randomization.py`) | Per joint: kp ×0.5–1.5, kd ×0.5–2, stall torque ×0.6–1.1, no-load speed ×0.7–1.1, latency 0–40 ms, deadband 0–4 ticks, backlash 0–2°, joint friction/damping ×0.5–2, armature ×0.7–1.3. For the cube: mass 10–80 g and friction 0.5–1.2. |
| **Hardware** (`feetech.py`, `real.py`, `mock_serial.py`) | Feetech packet protocol (PING/READ/WRITE/SYNC_READ/SYNC_WRITE, checksums, little-endian registers, sign-magnitude fields) and the STS3215 control table. `RealRobot` adds tick↔rad calibration and the same servo settings LeRobot uses (P=16, gripper torque limit 50 %). `MockServoBus` emulates the servos byte-for-byte for tests. |
| **Teleop** (`teleop.py`) | Leader-follower mirroring as in LeRobot setups. The leader has torque off and its readings are rate-limited and streamed to the follower. It is tested with a mock-serial leader driving the simulated follower. |

## Results (all simulation)

Every number below comes from `results/*.json`, generated by the scripts listed under *How to run*.

### Pick-and-place robustness (cube to bowl, 60 episodes per condition)

Each seed draws a random cube position (x 0.17–0.27 m, y 0.04–0.16 m) and yaw. The **same seeds** are used in every condition, so the conditions differ only in dynamics and noise. Success means the cube ends at rest inside the bowl's inner wall. The 95 % intervals are Wilson intervals.

| Condition | Success | 95 % CI | Cube lifted |
|---|---|---|---|
| Nominal servo params, sag compensation on | **59/60 (98 %)** | 91–100 % | 100 % |
| Nominal, open-loop (no sag compensation) | 59/60 (98 %) | 91–100 % | 100 % |
| **Domain-randomised** dynamics, sag compensation on | **55/60 (92 %)** | 82–96 % | 97 % |
| Domain-randomised, open-loop | 58/60 (97 %) | 89–99 % | 100 % |
| Domain-randomised + 5 mm σ cube-position error | 54/60 (90 %) | 80–95 % | 95 % |

300 episodes took 1215 s wall-clock on 2 worker processes (the machine was heavily shared). No episode hit a simulator instability. Divergence is detected and would be counted as a failure, never silently reset.

What I read from this:
- **Two failure modes.** Either the cube is dropped or bounces out after being lifted, or it isn't grasped at all (3 of 60 randomised episodes, 5 of 60 with perception noise). Missed grasps only appear under randomisation or perception noise.
- **The encoder-based sag compensation did not help.** Under DR it was 92 % with it vs 97 % without. The confidence intervals overlap, so this is no measurable benefit rather than a proven harm. The servos' own P loop plus the bounded correction leaves residual errors below what matters for a 25 mm cube. I report it as measured rather than tuning it until it looked good.
- **Placement is biased.** The median cube-to-bowl-centre distance is 24–32 mm (bowl inner radius 52 mm). The place target is the tool-frame site at the fixed-jaw side, not the grasp centre, so the cube lands off-centre. That bias eats into the margin and is the next thing to fix.

### System identification on synthetic logs (`scripts/sysid_demo.py --trials 4`)

Four random "true" servos (kp 15–45 N·m/rad, kd 0.3–1.5, latency 0–30 ms). Each uses two small steps (+0.06 / −0.12 rad) on `elbow_flex`, sampled at 100 Hz, with ±1-tick Gaussian encoder noise on top of quantisation.

| | median error | worst error |
|---|---|---|
| kp | 2.9 % | 13.2 % |
| kd | 8.4 % | 21.3 % |
| latency | – | 2 ms (= 1 physics step) |

Fitted twins reproduce the logs to 0.0014–0.0020 rad RMSE (about 1–1.3 encoder ticks). The test suite also recovers a known servo (kp 22, kd 0.9, latency 16 ms) within 15 % / 30 % / 1 step.

### Tests

`pytest -q`: 18 tests covering the servo model, FK/IK round trip and the unreachable-orientation case, nominal pick-and-place, DR restore, sysid recovery, the Feetech packet format, mock-bus read/write/sync, bad-checksum handling, `RealRobot` against the mock, and mock-leader → sim-follower teleop. The whole suite took about 75 s here because the machine was heavily shared (load average over 200). The sysid test dominates, at 50 s under that load.

## What failed and how I fixed it

1. **Randomising cube mass made the simulation explode (cubes flew 60 m).** I first suspected contact stiffness and tried a smaller timestep, stiffer `solref`/`solimp`, `noslip`, pyramidal cones and lower `condim`. None of them fixed it. Ablating the DR groups pointed at the cube mass alone. MuJoCo precomputes `body_invweight0`/`dof_invweight0` at compile time and uses them to scale constraint regularisation, so editing `body_mass` at runtime leaves them stale. The fix was one line: `mj_setConst(model, data)` after applying a DR sample. Unstable episodes went from 17/30 to 0/30. I also added explicit divergence detection, because MuJoCo otherwise auto-resets and the episode just looks like a quiet failure.
2. **The arm was about 2× too sluggish under DR.** The elbow lagged its command by 0.8 rad. Menagerie's joint `damping=0.6` already *is* the motor's back-EMF (2.94 N·m stall ÷ 0.6 = 4.9 rad/s no-load), and my servo model also derated torque with speed, so back-EMF was counted twice. Now back-EMF lives only in the servo model (and vanishes when torque is off, as on a back-driven leader arm). The MJCF keeps a small mechanical damping. Quick DR check: 24/30 → 28/30.
3. **The opening jaw swept the cube away.** On the first approach, the gripper opened during the joint-space move. With slower randomised servos, the tip passed 2 cm above the table and the jaw knocked the cube off. The fix: open first, approach through a higher via-point, and make straight-line Cartesian descents with IK solved every tick.
4. **Gripper squeeze vs contacts.** Commanding the gripper past contact at full 2.94 N·m stall torque on a 30 g cube is unrealistic. LeRobot caps the SO-101 gripper at 50 % torque for that reason, so the twin (and `RealRobot`) do the same.
5. **The sag-compensation loop could push into obstacles.** It integrates the measured error. When the jaw was blocked by the cube, it kept pushing harder. The total correction is now clipped to ±0.06 rad. Even so, it gives no measurable benefit (see results).
6. **Sysid confused kp and latency.** With large steps the servo saturates, so kp is barely observable and a coarse latency grid let the fit trade one parameter for the other (kp off by 28 %). The fix was small-amplitude steps that stay in the linear region, plus a latency hill-climb in physics-step increments.

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,hardware]"

pytest -q                                          # 18 tests (sim + mock hardware)
python scripts/make_gif.py                         # media/pick_place.gif
python scripts/evaluate_robustness.py --episodes 60 --workers 2   # results/robustness.json
python scripts/sysid_demo.py --trials 4            # results/sysid.json
python scripts/record_step_response.py --sim --joint elbow_flex   # same recorder the arm will use
```

### On the real arm (once I have it). These steps are untested.

1. Build the SO-101 follower (and optionally a leader) following [TheRobotStudio's guide](https://github.com/TheRobotStudio/SO-ARM100). Set servo IDs 1–6 from base to gripper, as LeRobot does.
2. `python scripts/calibrate_real.py --port /dev/ttyACM0` (find the port with `ls /dev/tty.usbmodem*` on macOS). With torque off, pose the arm like `media/calibration_pose.png`, then nudge each joint in the sim-positive direction so the script records the direction signs.
3. **System ID:** `python scripts/record_step_response.py --port /dev/ttyACM0 --calib calib.json --joint elbow_flex`, then `python scripts/sysid_demo.py --logs step_logs.json`. Put the fitted `ServoParams` into `SimRobot` and re-run the robustness evaluation around the *identified* values.
4. **Pick-and-place:** construct `RealRobot("/dev/ttyACM0", Calibration.load(...))` and pass it to `ScriptedPickPlace`. The cube pose has to come from a fixture or a camera, because the twin uses ground truth.
5. **Teleop:** `teleop(RealRobot(leader_port), RealRobot(follower_port), duration=60)`. The follower can also be `SimRobot()` to drive the twin from a real leader.

## Bill of materials (approximate, check current prices)

| Item | Qty | Notes / link |
|---|---|---|
| Feetech STS3215 servo (12 V, 1/345 gear) | 6 per arm | Follower arm. A leader arm uses mixed gear ratios, see the SO-101 BOM |
| Waveshare / Feetech serial bus servo driver board (USB) | 1 per arm | |
| 12 V 5 A power supply (5 V 3 A for 7.4 V servos) | 1 per arm | |
| 3D-printed SO-101 parts (PLA) | 1 set | STL files in [SO-ARM100 repo](https://github.com/TheRobotStudio/SO-ARM100) |
| USB-C cable, table clamps, screws | – | Listed in the official BOM |
| Kit option | – | Pre-assembled or kit versions are listed in the [SO-ARM100 README](https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts) (follower ≈ $110–130 in parts) |

## Next steps

- Buy and build the arm. Record step responses on every joint and replace the placeholder `ServoParams` with identified ones. Extend sysid to the torque limit, deadband and backlash using large reversing steps.
- Compare twin and hardware on the same open-loop trajectories and report the tracking-error gap before and after identification.
- Add a wrist/overhead camera and AprilTag cube pose estimation, so the policy no longer needs ground truth.
- Train a learned policy (ACT / diffusion via LeRobot) on teleop demos in the twin, with this DR, and test zero-shot transfer.

## Credits and licences

- Code: MIT (see `LICENSE`).
- SO-101 model: [MuJoCo Menagerie `robotstudio_so101`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101), Apache-2.0 (licence kept in `src/so101_sim2real/assets/so101/LICENSE`), originally from [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100). Vendored at Menagerie commit `79a68d4`. One unused mesh was dropped.
- Servo settings (P coefficient 16, 50 % gripper torque) follow [LeRobot](https://github.com/huggingface/lerobot)'s SO-101 configuration. The packet format follows Feetech's published STS protocol.
