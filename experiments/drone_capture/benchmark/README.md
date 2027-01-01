# Fixed-delay sweep and comparison

    python experiments/drone_capture/run.py B --evaluate-only
    python experiments/drone_capture/benchmark/compare.py

The first command launches evaluate.py with a selected checkpoint. Substitute A or C as needed. The second requires only Python and reads all completed A/B/C results, including the bundled records. The PNG is a static A/B comparison.

The evaluator tests 0, 1, 2, 3 and 6 control steps with seeds 101, 202 and 303, 100 first episodes each. It compares initial observations and robot positions within one sweep. Cross-policy equality of all simulator states cannot be inferred from these CSVs. A fresh process prevents applying the training queue twice.

Lock requires 15 consecutive qualifying steps. The non-strict task checks distance below 0.25 m, relative speed below 1.25 m/s, alignment above 0.85, plate vertical component above 0.70, positive approach height and gap, and no contact or crash. Clean capture requires a lock and survival to the horizon. Arm hits take precedence. Other failures combine ground and flight-limit events. Trace timing is simulated time.

The comparison counts locked-then-hit episodes and gives the median interval between first lock and arm contact. This is conditional on both events.
