# Drone capture experiments

These experiments use the existing tuned IsaacLab checkout on the research/hardware-induced-latency branch of StefanBanioi/Drones. They assume the registered Isaac-Arm-Drone-Communication-Direct-v0 task, robot assets, Isaac Sim 5.1 and the skrl trainer used by the December baseline. This directory is additive. It does not replace the simulator installation, task or assets.

## Start here

Use PowerShell from the IsaacLab root. Keep this folder at experiments/drone_capture. Run one training job at a time so the launcher can identify its new checkpoint.

    conda activate env_isaaclab_5.1
    Set-Location "$HOME\Desktop\IsaacLab"
    python experiments/drone_capture/run.py C

Automatic stages are queue tests, math tests, Isaac contact checks, PPO training, fixed-delay evaluation and summary validation. Look for [Policy C] ACTIVE and the initial counts. A successful run ends with completed and a ZIP path. A partial archive is also saved on most failures. If training finished but evaluation failed, restart just the evaluation.

    python experiments/drone_capture/run.py C --evaluate-only
    python experiments/drone_capture/benchmark/compare.py
    python experiments/drone_capture/replay/watch.py --policies A B C --steps 2 3

Use --checkpoint followed by a trusted local best_agent.pt path inside this checkout to evaluate a specific model. The latest lookup uses the newest training record for the chosen policy with accessible weights. If a training process stopped before a checkpoint was recorded, check logs/skrl and use the explicit path. Confirm the selected YAML still matches the trained model.

## Experiment index

| Folder | Question or test |
| --- | --- |
| [A](A/README.md) | How far can immediate training generalize to delayed commands? |
| [B](B/README.md) | Does two-step training restore capture at 33.33 ms? |
| [C](C/README.md) | Does one random delay per episode extend robustness to 50 ms? |
| [benchmark](benchmark/README.md) | Compare all five fixed evaluation delays and post-lock failures. |
| [replay](replay/README.md) | Watch policies sequentially and inspect per-step traces. |
| [startup](startup/README.md) | Inspect paired first and second spawns from earlier diagnostic runs. |
| [checks](checks/README.md) | Validate queue timing, geometry, reset logic and contact filters. |
| [shared](shared/README.md) | How the training adapter works. |

All three policies use 37 observations, ten coordinated commands across the two robots, hybrid reward, wind off, 4,000 environments, 450 PPO iterations of 32 decisions and training seed 123 by default. The five evaluation delays correspond to 0, 16.67, 33.33, 50 and 100 ms. Each has 300 starts. The archived runs share the same PPO settings. A and B have one training seed each. Claims about repeatability require independent training runs.

![Recorded A and B outcomes](benchmark/comparison.png)

## Storage and Git

Every run writes into its own timestamped results directory in the appropriate experiment. A and B include the original episode and summary CSVs, PPO YAML, portable metadata and selected log lines. The checkpoint paths are relative to the repository. New runs retain their metadata, configuration, logs and evaluation results. The sibling ZIP is for sharing manually and may contain local paths in logs. The original weights and TensorBoard files remain in the checkout under logs/skrl/Arm_Drone_Communication. The viewer reads those weights. Replay settings and traces remain local.

Git tracks the experiment code, documentation and compact result records. Local logs, replay traces, ZIPs, videos and weights are ignored. A local save does not publish to GitHub. From the project root, check the branch and review the staged experiment paths before committing. Push only the intended branch to your fork.

    git branch --show-current
    git remote get-url origin
    git add -- experiments/drone_capture
    git diff --cached --stat -- experiments/drone_capture
    git commit --only -m "Add drone delay experiments and results" -- experiments/drone_capture
    git push origin research/hardware-induced-latency

Repeat the scoped Git commands for later runs, using a new message. Keep the existing task code and assets available to anyone reproducing the experiments. The results are simulation evidence, not measurements of hardware latency.
