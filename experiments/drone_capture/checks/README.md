# Checks · queue, geometry and simulator

From the IsaacLab root use

    python experiments/drone_capture/run.py checks

The same checks run before each training job. The runner archives their logs in checks/results or the relevant policy run. The diagnostic scene uses progress mode, while training and evaluation use hybrid mode.

For separate debugging use

    python experiments/drone_capture/checks/check_delay_queue.py --numpy-only
    python experiments/drone_capture/checks/check_delay_queue.py
    python experiments/drone_capture/checks/check_math.py
    python experiments/drone_capture/checks/check_isaac.py --headless --num_envs 20

The first compares the ring with independent reference queues. The second adds actual Torch checks for A, B and C on CPU and available CUDA devices. The math test exercises geometric clearance, motion, lock qualification, contact precedence, recovery and resets. The simulator test induces arm contact, altitude violations and floor drops, checks hover controls and inspects sensor cleanup. Use the tuned task with a total simulated mass of 0.7614 kg.

