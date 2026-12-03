# MambaBack · SO-101 ball pickup and toss

MambaBack uses a wrist camera to locate an orange ping-pong ball and a red cup. The deployment controller picks up the ball and aims the recorded simulation swing at a reachable cup. The separate Group 9 station controller repeats a measured forward toss and inspects the cup after release. The repository also includes the original Isaac Lab experiments and their recorded trajectories.

## Wrist camera and arm

The hardware code uses Python 3.12, LeRobot with the Feetech SDK, NumPy, SciPy, and headless OpenCV. From the repository root, load the project-local directories in each new terminal. The environments, installation caches, and temporary build files are stored inside the checkout.

```sh
source scripts/local_env.sh
python3.12 -m venv .venv-arm
source .venv-arm/bin/activate
python -m pip install -r requirements-arm.txt
```

On Intel macOS, the project used the conda-forge CPU builds of PyTorch and torchvision. In a new Conda environment, use the following setup instead.

```sh
source scripts/local_env.sh
conda create --prefix "$CONDA_ENVS_PATH/so101-arm" --override-channels -c conda-forge python=3.12 pytorch=2.10.0 torchvision=0.25.0 'numpy>=2,<2.3' pip
conda activate "$CONDA_ENVS_PATH/so101-arm"
python -m pip install -c constraints-macos-intel.txt -r requirements-arm.txt
```

Run the offline tests from the root. They use a simulated servo bus and synthetic camera frames.

```sh
python -m unittest discover -s hardware -p 'test_*.py'
python -m unittest discover -s tests
```

**Identify the hardware.** The port listing supplies the controller path and USB serial. Set `PORT` and `ARM_SERIAL` in your shell to the values for the connected controller. The probe reads the live joint calibration and servo state. Store its output in the ignored `local/` directory.

```sh
python -m serial.tools.list_ports -v
python hardware/probe_so101.py --port "$PORT" --usb-serial "$ARM_SERIAL" --output local/probe.json
python hardware/sim_deploy.py camera-check --camera 0 --color orange
```

Open `hardware/vision/camera_0.jpg`. Confirm that this is the wrist camera and that the circle follows the ball. Choose the matching index and use `--color white` for a white ball.

### Calibrate the wrist view and teach the grasp

**Calibrate the wrist camera.** The team's `group9.json` holds the six motors' IDs, encoder offsets, and joint ranges. It is specific to that arm. An offline conversion can take that file through `--calibration`. Live deployment reads the calibration from the motors. The camera needs its own file for the current mount, camera index, and resolution.

The repository includes the Group 9 visual calibration in `hardware/vision/vision_calibration.json`. It matches the team's motor calibration and includes both ball views, a taught grasp and the red cup reference. It uses wrist camera 0 at 640 × 480 and a gripper closing target of 2409 ticks. Other installations can generate the file for their own arm and camera.

To recalibrate, secure the base, clear the sweep of the arm, and follow the prompt to place the ball directly beneath the open fingertips. Set `GRIP_CLOSED_RAW` to the measured closing target for this gripper and ball, in encoder ticks. Use the wrist camera index identified above.

```sh
python hardware/sim_deploy.py vision-calibrate --port "$PORT" --usb-serial "$ARM_SERIAL" --camera 0 --color orange --grip-closed-raw "$GRIP_CLOSED_RAW"
```

Calibration measures how the ball's pixel coordinates change during small radial and tangential arm movements at two heights. If a test movement falls outside the arm's reach, it retries with a smaller step. A completed run saves `hardware/vision/vision_calibration.json`.

To teach the pickup offset, place the ball in reach, support the arm when prompted and guide the open fingers around the ball's middle. For cup calibration, place the cup straight ahead and enter the measured distance from the base rotation axis to the cup center. Both commands extend the saved visual calibration.

```sh
python hardware/sim_deploy.py grasp-calibrate --port "$PORT" --usb-serial "$ARM_SERIAL"
python hardware/sim_deploy.py cup-calibrate --port "$PORT" --usb-serial "$ARM_SERIAL"
```

### Find the cup and aim the simulation swing

`find-cup` moves the wrist camera to locate the red cup by its body color. It reports the direction and distance and evaluates whether the recorded swing can reach it. The default search covers both sides of the base. Use `--cup-search front` to survey the area straight ahead.

```sh
python hardware/sim_deploy.py find-cup --port "$PORT" --usb-serial "$ARM_SERIAL"
```

`cup-throw` locates the cup, checks the predicted landing against the motor limits, then finds and picks up the ball. It rotates the recorded swing about the base and adjusts its speed. For the bundled episode and default limits, the model predicts landings about 8–28 cm from the base rotation axis. A completed command reports the swing and returns the arm to its zero pose. The archive contains cup-localization images. Physical confirmation of a landing requires a separate observation of the cup.

```sh
python hardware/sim_deploy.py cup-throw --port "$PORT" --usb-serial "$ARM_SERIAL"
```

**Run the fixed simulation swing.** The following command starts physical search, pickup, and the original side-facing swing. Set up its landing area and keep the operator clear of the arm. The controller uses the saved camera settings, checks reach and grip contact, then executes the swing.

```sh
python hardware/sim_deploy.py vision --port "$PORT" --usb-serial "$ARM_SERIAL"
```

To inspect the recorded swing offline, supply a motor calibration and the measured closing target for this gripper. This example takes both from shell variables.

```sh
python hardware/sim_deploy.py convert --calibration "$ARM_CALIBRATION" --grip-closed-raw "$GRIP_CLOSED_RAW"
```

### Repeat the Group 9 red-cup trial

The December 1 physical trial placed the ball inside the near cup. This controller uses its own station profile and three post-release images to check the outcome. Start with the powered arm in the open-gripper observation pose where the previous cycle ended. Use the same wrist-camera mount, the orange 40 mm ball, and the nearer red cup with a light interior. Empty the target cup and put the ball at the pickup mark, about 21 cm forward and 6 cm to the side of the base rotation axis. The station profile stores the motor calibration, both cup views, and the measured wrist-camera response at two pickup heights.

```sh
python hardware/cup_station.py check --port "$PORT" --usb-serial "$ARM_SERIAL" --camera 0
python hardware/cup_station.py run --port "$PORT" --usb-serial "$ARM_SERIAL" --camera 0 --record-video
```

`check` reads the encoders and camera with the arm stationary. A slightly shifted cup can trigger a request for a second view in the check output. During `run`, the arm takes that view, estimates how far the cup moved on the table and verifies the adjusted release path. The controller measures the ball at two heights, verifies it between the jaws after lifting, checks the target rim again before release, and shoots once. Each run saves landing frames and an outcome in a new directory under `hardware/logs/`. The optional `--record-video` also saves the wrist view throughout the cycle. Keep the cup stationary during the cycle.

To replay the first successful trial offline, point `TRIAL_DIR` to the saved December 1 evidence directory containing the wrist images, encoder snapshots and lock measurements. The replay executes the same perception and stage decisions. Several pre-release stages have one archived image each, which the replay reuses. Its landing check uses three separate exposures.

```sh
python hardware/cup_station.py replay --evidence "$TRIAL_DIR"
```

On macOS or Linux, `./scripts/run_cup_station.sh run` starts the same station cycle with video recording. The launcher also accepts `check` and `replay`. Export `PORT` and `ARM_SERIAL` for hardware or `TRIAL_DIR` for replay. You can store these values in an untracked `local/station.env`.

## Simulation

The original simulation ran on a Windows NVIDIA workstation with Python 3.11, CUDA PyTorch 2.7, Isaac Sim 5.1 and Isaac Lab 2.3. The simulator uses DirectX on Windows. The arm environment above runs independently on the Mac.

From PowerShell, run the setup script to install the simulator in `.venv/`, check out LeIsaac, and download the SO-101 USD model. The bootstrap tools, downloaded Python, package caches, and temporary build files go under `work/`. Review and accept NVIDIA's Isaac Sim terms when prompted. Use `demo` to record a physical rollout of the scripted grasp and toss. The PPO evaluation compares the bundled policy and fixed throw parameters on identical initial positions.

```powershell
.\setup.ps1
.\run.ps1 -Mode demo
.\run.ps1 -Mode ppo-evaluate -Episodes 256 -SeedStart 50000
```

The default deployment trajectory, the behavior-cloning and PPO weights, the three ASAP checkpoints, and the optimized long-throw parameters are included under `artifacts/`. To train the fixed-cup behavior-cloning policy, run the `demo`, `collect`, and `train` modes in that order. Start a separate PPO training run with `.\run.ps1 -Mode ppo-train -RunDir artifacts/ppo/run_new`.

### Motion reference for the optional long-throw and tracking experiments

The optional experiments use a right-arm clip from the ASAP project. The retargeting script maps frames 77–95 onto the SO-101's joints. To recreate the reference on the simulation machine, download the pinned input and verify its hash before retargeting.

```powershell
$motion = 'assets/asap/Kobe_level1_smpl.npz'
$source = 'https://raw.githubusercontent.com/LeCAR-Lab/ASAP/df5320cc47dd8cad97961bdfabfe402dd62ad999/humanoidverse/data/motions/raw_tairantestbed_smpl/video_Kobe_level1_amass.npz'
Invoke-WebRequest -Uri $source -OutFile $motion
if ((Get-FileHash $motion -Algorithm SHA256).Hash.ToLower() -ne '63e708d3ddcc5ebb7b923711a5a30ffb8ddc2aa7150435a2b76a153f808b89ad') { throw 'Motion file hash mismatch' }
.\run_asap.ps1 -Stage retarget
.\run_kobe_throw.ps1 -Stage video
```

To train the tracking policy, run `.\run_asap.ps1 -Stage all -RunDir artifacts/asap/run_new` after retargeting. `kobe_throw/` contains the long-throw parameter search. `asap_so101/` contains the retargeting, tracking, and simulated dynamics-adaptation experiments.

## Sources

- The robot USD is the LightwheelAI SO-101 follower. The setup script checks its SHA-256 against `64a877c3b82cdc4a48ab8a1f321a2dd3ef7c55d4b10bce222b58c530d978ae58`. [Robot asset](https://huggingface.co/LightwheelAI/leisaac_env/blob/main/assets/robots/so101_follower.usd)
- The simulation uses LeIsaac revision `24d3bcd3f1e4585740fc79921782c41617237812`. Its Apache 2.0 software license is in `licenses/LeIsaac_LICENSE.txt`. [LeIsaac](https://github.com/LightwheelAI/leisaac)
- The upstream ASAP software license is in `licenses/ASAP_LICENSE.txt`. The original motion stays with its upstream source. [Motion source and revision](https://github.com/LeCAR-Lab/ASAP/blob/df5320cc47dd8cad97961bdfabfe402dd62ad999/humanoidverse/data/motions/raw_tairantestbed_smpl/video_Kobe_level1_amass.npz)
- Hardware communication uses Hugging Face LeRobot. [LeRobot](https://github.com/huggingface/lerobot)
