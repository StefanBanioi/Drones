"""One training run followed by a fixed-delay evaluation. Use --evaluate-only to retry."""

import argparse
import csv
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "tools/drone_capture"))
import drone_capture as dc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Use the launcher's latest tuned checkpoint",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Skip training and evaluate this tuned 37-input checkpoint",
    )
    args = parser.parse_args()
    spec = importlib.util.find_spec("isaaclab_tasks")
    dc.require(
        spec
        and spec.origin
        and Path(spec.origin).resolve().parent == dc.TASK_DIR.parents[1].resolve(),
        "Activate the IsaacLab environment for this checkout.",
    )
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        DRONE_CAPTURE_VIS="0",
        DRONE_CAPTURE_GRID="0",
        DRONE_CAPTURE_WIND="0",
        DRONE_CAPTURE_MODE="hybrid",
        DRONE_CAPTURE_OBS="37",
        DRONE_CAPTURE_STRICT="0",
        DRONE_CAPTURE_STRICT_INPUT="0",
        DRONE_CAPTURE_FIREWORKS="0",
    )
    latest = dc.OUTPUT / "latest-training.json"
    config = dc.TASK_DIR / "agents/skrl_ppo_cfg.yaml"
    agent = yaml.safe_load(config.read_text(encoding="utf-8"))["agent"]
    evaluate = args.evaluate_only or args.checkpoint is not None
    session = dc.OUTPUT / ("evaluations" if evaluate else "") / dc.STAMP
    session.mkdir(parents=True)
    print("Working folder", session, flush=True)
    cfg = session / "skrl_ppo_cfg.yaml"
    cfg.write_bytes(config.read_bytes())
    try:
        if evaluate:
            if args.checkpoint:
                ck = args.checkpoint.resolve()
            else:
                record = dc.metadata(latest)
                dc.require(
                    record.get("obs") == 37
                    and record.get("input_profile") == "tuned"
                    and record.get("mode") == "hybrid",
                    "No matching latest training. Provide --checkpoint explicitly.",
                )
                ck = Path(record["checkpoint"])
        else:
            steps = 14400
            rollout = int(agent["rollouts"])
            train = dc.SKRL / "train.py"
            src = train.read_text(encoding="utf-8")
            dc.require(
                "--max_iterations" in src
                and "rollouts" in src
                and rollout > 0
                and steps % rollout == 0,
                "Check local skrl iteration conversion.",
            )
            dc.run(
                dc.CHECKS / "check_math.py",
                [],
                "math",
                env,
                "PASS cpu x 4000",
                destination=session,
            )
            dc.run(
                dc.CHECKS / "check_isaac.py",
                ["--headless", "--num_envs", "20"],
                "preflight",
                env,
                "[DroneCapture CHECK] PASS",
                destination=session,
            )
            folder = root / "logs/skrl" / agent["experiment"]["directory"]
            before = set(folder.glob("*"))
            dc.run(
                train,
                [
                    "--task",
                    dc.TASK,
                    "--algorithm",
                    "PPO",
                    "--num_envs",
                    "4000",
                    "--seed",
                    "123",
                    "--headless",
                    "--max_iterations",
                    str(steps // rollout),
                ],
                "train",
                env,
                "14400/14400",
                destination=session,
            )
            fresh = [
                p
                for p in folder.glob("*/checkpoints/best_agent.pt")
                if p.parent.parent not in before and p.stat().st_size
            ]
            dc.require(
                len(fresh) == 1,
                f"Expected exactly one new best_agent.pt under {folder}. Retry with --checkpoint.",
            )
            ck = fresh[0]
            record = {
                "run": dc.STAMP,
                "input_profile": "tuned",
                "mode": "hybrid",
                "obs": 37,
                "wind": False,
                "seed": 123,
                "steps": steps,
                "envs": 4000,
                "rollouts": rollout,
                "checkpoint": str(ck),
            }
            payload = json.dumps(record, indent=2)
            (session / "training.json").write_text(payload, encoding="utf-8")
            tmp = session / "latest.tmp"
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(latest)
        dc.require(ck.is_file(), f"Missing checkpoint {ck}")
        dc.run(
            dc.CHECKS / "evaluate_delay.py",
            [
                "--headless",
                "--task",
                dc.TASK,
                "--config",
                str(cfg),
                "--checkpoint",
                str(ck),
                "--out",
                str(session),
            ],
            "evaluation",
            env,
            "[DC RESULT] PASS",
            destination=session,
        )
        with (session / "summary.csv").open(encoding="utf-8") as f:
            report = [r for r in csv.DictReader(f) if r["seed"] == "all"]
        dc.require(
            len(report) == 5 and all(int(r["episodes"]) == 300 for r in report),
            "Incomplete results",
        )
        for r in report:
            print(
                f"{r['delay_ms']:>9} ms  capture {float(r['capture_pct']):5.1f}%  arm {float(r['arm_pct']):5.1f}%"
            )
        if any(float(r["max_start_diff"]) > 1e-4 for r in report):
            print("WARNING Initial states differed. Treat as unpaired.")
        print("Evaluation completed. Checkpoint", ck)
    finally:
        dst = Path.home() / "Downloads"
        if not dst.is_dir():
            dst = dc.OUTPUT
        path = dst / f"DroneCapture-results-{dc.STAMP}.zip"
        with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
            for p in session.iterdir():
                if p.suffix in {".csv", ".yaml", ".json", ".log"}:
                    z.write(p, p.name)
        print("Session archive (includes partial results on failure)", path, flush=True)


if __name__ == "__main__":
    main()
