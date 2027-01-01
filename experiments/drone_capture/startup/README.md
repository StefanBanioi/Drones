# First-spawn diagnostic

    python experiments/drone_capture/startup/analyze.py
    python experiments/drone_capture/replay/watch.py --policies A A --steps 0 --speed 0

The first command reanalyzes the archived paired-spawn telemetry from the December debugging runs. Each original probe repeated the initial requested poses in the second episode across 20 environments. Compare initial angular speeds and raw end codes. Session 3 is incomplete. The analyzer accepts an optional path to another log with the same PAIR fields.

The second command is a current single-environment reset check with a repeated seed. Compare the first rows of both episodes in the replay trace. The retired diagnostic task used a different 20-environment probe. These startup logs are excluded from all capture-rate estimates.
