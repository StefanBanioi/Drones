# Training integration

Run through run.py from the repository root. The adapter compiles a private in-memory copy of the installed skrl trainer, redirecting its single gym.make call. It leaves the original trainer and task on disk unchanged. Only the training subprocess hooks the pre-physics and per-row reset methods. See checks/check_delay_queue.py for timing and reset tests.

