# Autonomous drone capture with a UR10 robotic arm

**Drone Capture v1.2.1 · Single-agent PPO · Isaac Sim 5.1 · Isaac Lab 2.3.1**

A single policy controls a quadcopter and a UR10 arm in simulation. The goal is to approach the end-effector from above, match its motion and hold a stable capture position while avoiding the arm. This version establishes the baseline for studying hardware-induced latency. It does not inject delay or physically attach the drone.

## Run directly with Isaac Lab

Use the existing project checkout with the registered task, project quadcopter asset, PPO YAML and editable packages pointing to this checkout. This update assumes those files are already present. The launcher is optional. No separate simulator window or installation command is required.

Open Anaconda PowerShell and adjust these paths to your checkout.

~~~powershell
conda activate "$HOME\miniconda3\envs\env_isaaclab_5.1"
Set-Location "$HOME\Desktop\IsaacLab"
$task = "Isaac-Arm-Drone-Communication-Direct-v0"
~~~

Train a new policy using standard skrl.

~~~powershell
python scripts/reinforcement_learning/skrl/train.py --task $task --algorithm PPO --num_envs 4000 --seed 123 --headless
~~~

Play a specific trained policy, replacing the example path. Skip training if you have a compatible checkpoint.

~~~powershell
$ckpt = "C:\path\to\checkpoints\best_agent.pt"
python scripts/reinforcement_learning/skrl/play.py --task $task --algorithm PPO --num_envs 20 --seed 123 --checkpoint "$ckpt"
~~~

In a fresh shell the default is hybrid PPO with 37 observations, tuned hold input and wind off. Standard play.py enables the terminal grid and debug overlays. For v1.1 hybrid weights set `$env:DRONE_CAPTURE_STRICT_INPUT = "1"` before playback and remove it afterwards with `Remove-Item Env:DRONE_CAPTURE_STRICT_INPUT`. Direct training writes skrl logs and checkpoints. Only launcher training updates latest-training.json. Pass --checkpoint explicitly when switching between workflows.

## Repository layout

- [Task](../source/isaaclab_tasks/isaaclab_tasks/direct/arm_drone_communication/) contains all simulation, observation, reward and visualization code. Edit it directly. Both workflows use it on the next launch.
- [Checks](../scripts/drone_capture/) contains standalone math and Isaac Sim preflight scripts.
- [Launcher](../tools/drone_capture/drone_capture.py) provides optional checks, run organization and playback presets. It never copies or overwrites task files.

## Optional launcher

~~~powershell
$pack = Join-Path $PWD "tools\drone_capture"
python "$pack\drone_capture.py" check
~~~

### Play the latest trained policy

~~~powershell
python "$pack\drone_capture.py" play --envs 20 --visible 4
~~~

This requires a successful launcher training on this machine or a specified checkpoint. It runs 20 environments with safety overlays on the first four. The terminal grid reports up to 20 environments. For a clean recording, run one environment.

~~~powershell
python "$pack\drone_capture.py" play --envs 1 --visible 1 --presentation
~~~

Gold indicates a qualifying streak. Pink means the virtual magnet is active. Fireworks mark the first lock of the episode. Add `--no-fireworks` to suppress the burst. A later crash invalidates a clean capture even if the burst appeared.

### Train a fresh baseline

~~~powershell
python "$pack\drone_capture.py" train --mode hybrid --envs 4000 --seed 123
~~~

The launcher runs mathematical tests and a 20-environment headless contact check before starting headless PPO training. Reduce `--envs` if GPU memory is limited. The training duration comes from the task’s `agents/skrl_ppo_cfg.yaml`. The launcher selects a fresh best_agent.pt when available and otherwise selects the newest fresh checkpoint. Avoid simultaneous training jobs in the same experiment folder.

### Compare conditions

~~~powershell
python "$pack\drone_capture.py" play --envs 20 --visible 4 --seed 123 --wind
python "$pack\drone_capture.py" play --envs 20 --visible 4 --seed 123 --strict
~~~

Wind is off by default for each command. Add `--wind` separately to training or playback when desired. The default configured base force range is 0.30–0.45 N plus gusts. A calibrated aerodynamic model would be needed to convert force to wind speed.

## Which version should I run?

| Policy | Playback options |
|---|---|
| v1.2 hybrid PPO, 37 inputs | Use the latest-training record or specify `--mode hybrid --obs 37 --input-profile tuned` for an external default v1.2 checkpoint. |
| v1.1 hybrid PPO, 37 inputs | Use `--mode hybrid --obs 37 --input-profile strict`. Add `--strict` to score with the original thresholds. |
| Legacy single-agent PPO, 27 inputs | Use `--mode monitor --obs 27` with a compatible 27-input checkpoint. Monitoring uses different termination behaviour. |
| Older MAPPO experiments | Separate task `Isaac-Dronemultiagent-Marl-Direct-v0`. Use the matching historical checkout and skrl configuration. The Drone Capture launcher runs PPO only. |

For a specific checkpoint, replace the example path with the actual file. A local latest-training record is unnecessary in this case.

~~~powershell
$ckpt = "C:\path\to\checkpoints\best_agent.pt"
python "$pack\drone_capture.py" play --checkpoint "$ckpt" --mode hybrid --obs 37 --input-profile tuned --envs 20 --visible 4
~~~

The input profile controls the hold-progress value the policy sees. The strict scoring flag controls the success criteria. Unknown checkpoints default to the strict input profile. The launcher uses `--checkpoint` for playback only. Its train command starts a fresh run. The standard skrl scripts use `--num_envs`, while this launcher uses `--envs`.

## Capture and evaluation

The simulation runs at 120 Hz and the policy acts at 60 Hz. Episodes last up to 8 seconds. The hybrid policy outputs four drone commands and six arm targets.

| Requirement | v1.2 default | v1.1 strict |
|---|---:|---:|
| End-effector distance | < 0.25 m | < 0.25 m |
| Relative speed | < 1.25 m/s | < 0.75 m/s |
| Drone and plate alignment cosine | > 0.85 | > 0.90 |
| Continuous qualifying time | 15 steps (0.25 s) | 60 steps (1 s) |

Both profiles require positive estimated clearance, a drone on the intended side of the plate, an upward plate normal component above 0.70 and no collision or crash. A missed condition resets the streak. Hybrid mode records a clean capture when the drone locks at least once and finishes without failure. It can lose lock before the end. Use the best uninterrupted hold to assess stability.

In debug view, grey outlines approximate arm links, yellow shows the warning margin, orange marks the underside exclusion zone, cyan indicates approach and recovery directions, and red marks arm contact. These overlays have no physical effect.

## Logs and TensorBoard

Run TensorBoard from the checkout in a second activated terminal.

~~~powershell
tensorboard --logdir ".\logs\skrl\Arm_Drone_Communication"
~~~

Open http://localhost:6006. Training capture and collision rates accumulate across completed episodes, including early exploration. Evaluate a saved checkpoint separately. Compare the same seed, number of environments, wind settings and playback duration. Keep startup failures in the results.

| Location | Contents |
|---|---|
| `logs/skrl/Arm_Drone_Communication/<experiment>/` | TensorBoard events and checkpoints |
| `$HOME/DroneCapture-runs/<run>/` | math.log, preflight.log, train.log and training.json after success |
| `$HOME/DroneCapture-runs/<run>/playbacks/<timestamp>/play.log` | Playback grid, interruption counts and episode summaries |
| `$HOME/DroneCapture-runs/latest-training.json` | Last successful launcher training |
| `$HOME/DroneCapture-runs/external/` | Playback logs for unregistered checkpoints |

Each episode line reports `best`, `v1.1_best` and `clean`. Both streaks are measured on the same flight. A strict streak of at least 60 steps meets the original hold requirement. Interruption reasons may overlap.

To group old loose logs, stop active runs and preview the move. Run the second command only after reviewing the proposed destinations.

~~~powershell
python "$pack\drone_capture.py" organize --dry-run
python "$pack\drone_capture.py" organize
~~~

The organizer leaves model checkpoints, TensorBoard events and unrelated files in place. No log deletion is needed.
