# B · Fixed two-step delay

From the IsaacLab root run

    python experiments/drone_capture/run.py B
    python experiments/drone_capture/run.py B --evaluate-only

The first command trains a fresh policy. The second only repeats the sweep. The shared history applies commands two control periods late throughout training. Reset rows start with hover thrust, zero moments and default joint targets. Evaluation uses the same fixed-delay sweep as A, in a new process.

The January 1 run achieved 298/300 clean captures at 33.33 ms. At 50 ms, 71/300 locked at least once. All 71 later hit the arm. See B/results for the episodes and benchmark/compare.py for the calculation. The shared ring implements the original two-entry FIFO behaviour for B.
