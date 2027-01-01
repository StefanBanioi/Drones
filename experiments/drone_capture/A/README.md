# A · Immediate control

From the IsaacLab root with the project environment active, run

    python experiments/drone_capture/run.py A
    python experiments/drone_capture/run.py A --evaluate-only

The first command trains a fresh baseline with no queue, then evaluates it. The second uses the newest available A checkpoint and skips training. Each invocation creates a distinct folder in A/results.

In the recorded December 30 run, 294 of 300 episodes succeeded at zero delay and 279 at one step. At two, three and six steps, none succeeded. This establishes the reference for B and C. Repeating A will not replace that reference.
