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
| **Edge case: miscalibrated arms** (`arm_errors.py`, `calibration.py`, `gapnet.py`, `visual_servo.py`, `edge_eval.py`) | Hidden per-arm joint offsets and unobserved horn play, a camera-based calibration routine with backlash-inverse feed-forward, a learned GapONet-style residual model, and wrist-camera visual servoing. See [Edge case](#edge-case-miscalibrated-arms-with-play). |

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

`pytest -q`: 28 tests. The 10 added for the edge case cover horn play being invisible to the encoder, the hidden-offset wrapper, the direction tracker's hysteresis, the backlash-inverse feed-forward, offset recovery by the camera calibration, GapNet learning a context-dependent residual (plus save/load), blob detection, and a rendered visual-servo episode that rescues a miscalibrated pick (skipped when no OpenGL context is available). The original 18 cover the servo model, FK/IK round trip and the unreachable-orientation case, nominal pick-and-place, DR restore, sysid recovery, the Feetech packet format, mock-bus read/write/sync, bad-checksum handling, `RealRobot` against the mock, and mock-leader → sim-follower teleop. The whole suite took about 75 s here because the machine was heavily shared (load average over 200). The sysid test dominates, at 50 s under that load.

## Edge case: miscalibrated arms with play

![Before/after: the same miscalibrated arm misses open-loop, then picks after calibration + visual servoing](media/edge_case_calibration.gif)

*Left: arm 0 of the evaluation set (offsets +2.5/+2.1/+2.7/+2.8/−1.4°, play 1.1–2.8°) running the open-loop policy. The tool tip lands 31 mm from the cube centre and the jaws close beside it. Right: the same arm and cube after the camera calibration with backlash feed-forward and wrist-camera visual servoing (inset). Tip-to-cube error at the grasp: 2.6 mm. I picked this arm because it shows the miss clearly. The tables below cover all 50 arms.*

### The problem

Every SO-101 is assembled by hand. The servo horn sits on a 25-tooth spline, and the calibration pose is set by eye. So each joint's zero is off by a degree or three, and by a different amount on every arm. The encoder still agrees with the command, so nothing in the joint loop notices. The error only shows up at the end effector, where the offsets of five joints add up along a 35 cm chain. The arm also has play between the encoder-side shaft and the link (spline, horn screws, printed-part fit). The encoder can't see that play either. Where the link ends up depends on gravity load and on the direction of the last move.

I added both effects to the twin:
- `ServoParams.horn_play`: lash after the encoder. It sits in series with the gear backlash the encoder *does* see.
- `MiscalibratedRobot`: reads and commands pass through hidden per-joint offsets.

A "real" arm in this study is the twin with hidden offsets of 1–3° (random sign), play of 1–3°, and the existing domain randomisation of servo gains, latency, deadband, gear backlash and friction. The controller only knows the nominal twin. To isolate the effect, the cube position is ground truth in every condition, and the sag compensation from the main policy is off.

**How fast it breaks, with no fix** (`scripts/evaluate_edge_cases.py sweep`: 20 arms per cell, 8 static poses and 2 pick attempts per arm, offsets of exactly the given magnitude with random sign):

| Offset \ play | 0° | 1° | 2° | 3° |
|---|---|---|---|---|
| **0°** | 4.9 mm · 40/40 | 8.6 mm · 40/40 | 12.4 mm · 40/40 | 15.7 mm · 40/40 |
| **1°** | 6.9 mm · 40/40 | 9.7 mm · 40/40 | 13.2 mm · 40/40 | 16.4 mm · 39/40 |
| **2°** | 14.6 mm · 32/40 | 13.7 mm · 34/40 | 15.5 mm · 36/40 | 18.2 mm · 30/40 |
| **3°** | 22.3 mm · 22/40 | 21.2 mm · 19/40 | 21.0 mm · 15/40 | 22.0 mm · 15/40 |

Each cell gives the median static tool-tip error and the picks (cube lifted). The 4.9 mm in the error-free cell is servo sag under gravity: the STS3215 is a P-only position servo and the gains are randomised. Play on its own grows the tip error but costs no picks. Gravity pre-loads the pitch joints, so most of the play turns into a consistent downward sag that the 25 mm cube tolerates. Offsets are what break the task. Past 2° the tip lands beside the cube often enough that one jaw comes down on top of it.

### Fixes

| Fix | What it does | Cost on a real arm |
|---|---|---|
| **a. Camera calibration** (`calibration.py`) | Fixed camera plus a tag on the gripper with two marker points (tool tip, and one off the roll axis). The arm visits 12 fixed joint poses. Each pose is approached twice, from below and from above (a 4° pre-load move), which gives 24 measurements. A least-squares fit over FK gives `link = reported + offset − s·half_play`, where `s` is the approach direction. `CalibratedRobot` then shifts every command by the offset plus a backlash-inverse feed-forward (half-play in the direction of motion). *Offsets only* uses just the 12 "from below" measurements and no feed-forward. | About 30 s of motion, no model of the arm beyond the CAD |
| **b. GapNet** (`gapnet.py`) | A learned residual model in the spirit of NVIDIA's GapONet, with a DeepONet structure. The branch net takes the same 24 calibration measurements as the arm's fingerprint. The trunk net takes the commanded joints and the sign of the last commanded motion per joint (command history). The output is the tool-tip residual `achieved − FK(command)`. It was trained on 400 randomised training arms × 40 settled poses, about 17 M physics steps, with camera-noise targets. `GapCorrectedRobot` solves IK for `target − predicted residual` on every command. Pure numpy. | The same 24 measurements, plus a model trained in sim |
| **c. Wrist-camera visual servoing** (`visual_servo.py`) | Image-based servoing with the Menagerie `wrist_cam` (160×120 render). The twin renders the image it *expects* at the hover pose (teach image) and, by finite differences, the image Jacobian of the cube blob (centroid, √area) with respect to tool x/y/z. The real image is then servoed to match. There are two stages, at 6 cm and at 2 cm above the grasp, because a rotated camera still sees a matching image when the tool is displaced by (distance to cube) × (rotation error). Each stage stops below 0.8 px or after 8 iterations. | A wrist camera, and the colour/shape of the object |

The marker camera is **not rendered**. I modelled tag detection as a 3D point measurement with 0.5 mm σ across the view ray and 2 mm σ along it. The wrist camera **is** rendered, and the cube is found with a colour threshold.

### Results: 50 random "real" arms × 2 cube poses per condition

`python scripts/evaluate_edge_cases.py main --arms 50 --trials 2` (then merged into `results/edge_cases_final.json`, see *What failed* items 5–6). Every condition uses the same 50 arms and the same cube poses. "Pick" means the cube was lifted. "Placed" means it ended at rest in the bowl. The tip-to-cube error is measured just before the jaws close. The static tip error is measured at 10 random hover poses per arm (500 per row), each reached by a plain joint-space move.

| Condition | Static tip error, median / p90 | Pick (cube lifted) | 95 % CI | Placed in bowl | Tip-to-cube xy error at grasp, median / p90 |
|---|---|---|---|---|---|
| Reference: same arms without offsets/play | 5.1 / 7.8 mm | 100/100 (100%) | 96%–100% | 90/100 (90%) | 4.1 / 6.1 mm |
| No fix | 14.0 / 29.0 mm | 81/100 (81%) | 72%–87% | 73/100 (73%) | 13.4 / 27.8 mm |
| Calibration, offsets only (12 poses) | 7.0 / 10.5 mm | 100/100 (100%) | 96%–100% | 98/100 (98%) | 7.6 / 11.0 mm |
| Calibration, offsets + play, backlash feed-forward (24 poses) | 6.5 / 10.5 mm | 100/100 (100%) | 96%–100% | 99/100 (99%) | 4.4 / 8.0 mm |
| GapNet residual model (same 24 measurements) | 5.4 / 10.9 mm | 99/100 (99%) | 95%–100% | 91/100 (91%) | 3.2 / 7.1 mm |
| No fix **+ wrist visual servo** | – | 100/100 (100%) | 96%–100% | 98/100 (98%) | 4.9 / 8.5 mm |
| Calibration, offsets only (12 poses) **+ wrist visual servo** | – | 100/100 (100%) | 96%–100% | 91/100 (91%) | 5.3 / 6.9 mm |
| Calibration, offsets + play, backlash feed-forward (24 poses) **+ wrist visual servo** | – | 100/100 (100%) | 96%–100% | 92/100 (92%) | 4.4 / 6.7 mm |
| GapNet residual model (same 24 measurements) **+ wrist visual servo** | – | 95/100 (95%) | 89%–98% | 90/100 (90%) | 3.4 / 8.8 mm |

Calibration accuracy (median |estimated − true| per joint, pan/lift/elbow/wrist-flex/roll): offsets only 0.75/0.97/0.99/0.38/0.65°, full fit 0.11/0.98/1.10/0.36/0.19°. The ~1° on lift and elbow is not really error. Those joints are held on one side of their play by gravity, and they sag a little. The fit folds both effects into an *effective* offset, which is the number the controller needs. Post-fit marker RMS is 2.7–2.8 mm.

What I read from this:
- **Uncorrected, 1 pick in 5 fails** (81/100 picks, 95 % CI 72–87 %). The median tip-to-cube error is 13 mm, and 28 mm at p90.
- **Every fix restores the pick rate to the error-free reference** (100/100 for calibration and visual servoing, 99/100 for GapNet). They differ in how precisely they put the tool. Calibration with the backlash feed-forward brings the grasp error to the same level as an error-free arm (4.4 vs 4.1 mm median). Offsets alone leave 7.6 mm, because play in the gravity-free joints (pan, roll) depends on the approach direction.
- **Visual servoing alone matches calibration** (100/100 picks, 4.9 mm median) without any model of the error. That is the point of closing the loop on the image. Combined with calibration it gives the tightest tail (p90 6.7 mm). It costs about 3× the episode time (two servo stages, roughly 25 renders).
- **GapNet is the most precise on average and the least predictable.** It has the lowest median grasp error (3.2 mm) and a static tip error at the level of an error-free arm (5.4 mm median). It learns the gravity sag too, which no offset model can. But it has a long tail: the worst static pose was 90.7 mm off, against 15.4 mm for the least-squares fit. It is also the only fix that interacts badly with visual servoing (95/100 picks, item 5 below). For a real arm I would pick the 24-pose least-squares calibration (a 10-parameter physical model with no tail and nothing to train), then add visual servoing where the object pose matters.
- **Placing is a different failure.** Roughly 1 in 10 lifted cubes is dropped or bounces out during the transfer, even on the error-free arm (90/100 placed). That is the main README's pre-existing failure mode, and these fixes don't address it. I have no explanation for the calibration-only conditions placing 98–99 % against the reference's 90 %. At 100 episodes each that gap is borderline, and I'm not claiming it.

### What failed and how I fixed it (edge case)

1. **The static error test reported 30 cm errors on a perfect arm.** Two bugs. Random targets were sometimes unreachable with a top-down approach, and I measured against the requested target instead of a reachable one. The scene's cube and bowl were also still in the workspace, so some joint moves crashed into them. Now targets are resampled until IK succeeds, and calibration and data collection park the cube and bowl out of reach.
2. **The play-aware calibration fit returned exactly zero.** `scipy.optimize.least_squares` (TRF) started on the lower bound of the play parameters (0) and never moved. The fix was to start strictly inside the bounds (0.5°).
3. **Single-stage visual servoing converged to 0.5 px and still missed by 12–24 mm.** Joint offsets *rotate* the wrist camera, and a rotated camera sees the same image when the tool is displaced by (camera-to-cube distance) × (rotation). The fix was a second servo stage 2 cm above the grasp, which shrinks that lever arm. Grasp error fell to 3–8 mm on the four arms I was testing with.
4. **GapNet overfit.** The first training run (400 epochs, weight decay 1e-5) reached 1.8 mm train RMSE but 6.6 mm on 40 held-out arms. With 150 epochs and weight decay 1e-3 it gets 5.9 mm (18.7 mm without the model). It still has a long tail. The worst static error over 500 evaluation poses was 88.6 mm (90.7 mm in the re-run), against 15.4 mm for the physics-based fit. A small network trained on 400 arms extrapolates poorly to poses and arms at the edge of its data.
5. **GapNet + visual servoing made picks *worse* (90/100).** Two corrections in series fought each other. Every small servo move flipped the sign of the "last motion" input (hysteresis was 0.06°), so the predicted play correction jumped every few ticks and the servo never converged (final error up to 12 px). In the failures the jaw came down on top of the cube. I widened the hysteresis to 1.1°, about the size of the play itself and in line with the ≥4° approach moves in the training data, and re-ran both GapNet conditions on all 50 arms (results in the table). After the fix: 95/100 picks and 3.4 mm median error. That is better, but still the only combination below 100 %. A cleaner design would freeze the learned correction while the image loop is active, so that only one loop owns the tool position. The first-version numbers are in `results/edge_cases.json`.
6. **A fix that only worked on hand-picked failures.** VS episodes placed less often than calibration alone, and the VS grasp sat ~4 mm higher, because VS removes the sag the grasp height was tuned with. I re-ran 10 episodes containing 5 such failures with the VS grasp lowered by 4 mm, and all 10 succeeded. Across all 50 arms it changed placement by 93→98 %, 90→91 % and 94→92 % (no-fix, offsets, full + VS). In other words, it did nothing measurable. The per-episode outcome of the transfer is chaotic, and re-running selected failures with any change flips some of them. I kept the 4 mm bias (it is neutral) and report the full re-run. Both versions are in `results/`: `edge_cases.json` is the first full run and `edge_vs_v2.json` / `edge_gapnet_v2.json` are the re-runs. `edge_cases_final.json` is what the table shows: the non-VS conditions from the first run, VS from the re-run, and GapNet from its re-run.

Limits of this study: the "real" arm is still the twin, so the model structure GapNet and the calibration assume (rigid links, offsets, play) is the true structure here. Link flex, encoder non-linearity and a camera that is itself miscalibrated are not modelled. The marker camera is idealised as 3D points with Gaussian noise. The cube pose is ground truth.

Compute: the 50-arm evaluation took 1739 s + 1033 s + 701 s wall on 3/2/3 worker processes, and GapNet data collection took 4778 s on 2 workers. The machine was shared with other heavy jobs (load average 25–80), so these times are not benchmarks. One calibration routine is about 31 s of arm motion (24 settles × 1.3 s, simulated time).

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

pytest -q                                          # 28 tests (sim + mock hardware), ~50 s here
python scripts/make_gif.py                         # media/pick_place.gif
python scripts/evaluate_robustness.py --episodes 60 --workers 2   # results/robustness.json
python scripts/sysid_demo.py --trials 4            # results/sysid.json
python scripts/record_step_response.py --sim --joint elbow_flex   # same recorder the arm will use

# Edge case: miscalibrated arms with play
python scripts/evaluate_edge_cases.py sweep --arms 20 --workers 2          # results/edge_sweep.json
python scripts/train_gapnet.py --arms 400 --queries 40 --workers 2        # results/gapnet_model.npz (+ data/, not committed)
python scripts/evaluate_edge_cases.py main --arms 50 --trials 2 --workers 3   # results/edge_cases.json
python scripts/make_edge_gif.py --every 5                                  # media/edge_case_calibration.gif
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
