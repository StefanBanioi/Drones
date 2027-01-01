# Visual comparison

Run from the IsaacLab root. These commands require the local weights referenced by the run metadata.

    python experiments/drone_capture/replay/watch.py --policies A B --steps 2 3
    python experiments/drone_capture/replay/watch.py --policies B C --steps 3 --speed 1
    python experiments/drone_capture/replay/watch.py --policies B --steps 3 --speed 0.25 --seed 202

Only use C after training. The viewer cycles through policies for each delay. Override a single policy with --checkpoint PATH. It compares initial observations and root positions between replays. A single environment does not necessarily reproduce the corresponding batch row.

The default 1x setting targets real time and has no start or end hold. Use --speed 0 to remove pacing. Rendering and device synchronization can limit speed. Wall time excludes simulator startup and checkpoint loading. The display reports elapsed simulation and real time. At 60 Hz a full episode is 480 decisions. The simulator can reset before the last pose is drawn.

Each replay writes settings.txt and trace.csv to replay/results under a new timestamp. Angular speed is measured before the action, distance and contact after it. Issued commands are raw means. Applied commands include the task clamp. A recorded lock followed by arm contact remains a failure.
