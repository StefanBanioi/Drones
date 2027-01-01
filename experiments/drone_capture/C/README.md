# C · Random delay per episode

Can training across multiple delays improve capture at 50 ms while preserving performance at 0 and 33.33 ms?

    python experiments/drone_capture/run.py C
    python experiments/drone_capture/run.py C --evaluate-only
    python experiments/drone_capture/benchmark/compare.py

Run the first command once from the IsaacLab root. It tests, trains from scratch, evaluates and archives the run. The second command is only for repeating evaluation. For independent replications use --seed 456 or --seed 789 on a new training run.

Each environment independently samples an integer from 0, 1, 2, 3 and 6 with equal probability on reset. The delay remains constant until that row resets. These are control steps at 60 Hz. Probability applies to episodes. Longer episodes can occupy more training transitions. A dedicated Torch generator uses the training seed plus 1000003. The first-batch counts appear in train.log.

A seven-slot ring holds ten commands per row and step. After writing the current command the adapter reads slot (cursor - delay) mod 7. A resetting row clears its entire history to hover. The network still receives 37 features, without the queue or delay. This tests robust control under unknown fixed latency per episode. It does not simulate per-packet jitter.

Results appear in C/results. Compare clean captures and arm contacts at every delay, including the no-delay cost. Report any lock separately from a clean capture. A single training seed is exploratory. No C outcomes are bundled.
