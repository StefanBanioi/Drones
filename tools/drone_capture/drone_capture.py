"""Local helper. Run from the IsaacLab root in the active IsaacLab Conda environment."""

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "scripts/drone_capture"
TASK = "Isaac-Arm-Drone-Communication-Direct-v0"
TASK_DIR = ROOT / "source/isaaclab_tasks/isaaclab_tasks/direct/arm_drone_communication"
SKRL = ROOT / "scripts/reinforcement_learning/skrl"
OUTPUT = Path.home() / "DroneCapture-runs"
STAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


DATE = r"\d{8}-\d{6}-\d{6}"


def metadata(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(record, dict) and isinstance(record.get("checkpoint"), str):
            return record
    except (OSError, ValueError):
        pass
    return {}


def catalog():
    found = {}
    for path in sorted(OUTPUT.glob("*-training.json")) + sorted(OUTPUT.glob("*/training.json")):
        old = re.fullmatch(f"({DATE})-training.json", path.name)
        if not old and path.name != "training.json":
            continue
        record = metadata(path)
        if record:
            folder = OUTPUT / old[1] if old else path.parent
            found[Path(record["checkpoint"]).resolve()] = (folder, record)
    return found


def organize(dry):
    known = catalog()
    count = 0
    for src in sorted(OUTPUT.iterdir()):
        if src.is_symlink():
            continue
        m = re.fullmatch(rf"({DATE})-(math\.log|preflight\.log|train\.log|training\.json|play\.log)", src.name)
        if m and src.is_file():
            dst = OUTPUT / m[1] / m[2]
            if m[2] == "play.log":
                with src.open(encoding="utf-8-sig", errors="replace") as stream:
                    ck = stream.readline().partition("--checkpoint ")[2].strip().strip('"')
                folder = known.get(Path(ck).resolve(), (OUTPUT / "unmatched",))[0] if ck else OUTPUT / "unmatched"
                dst = folder / "playbacks" / m[1] / "play.log"
        elif src.is_dir() and re.fullmatch("backup-" + DATE, src.name):
            dst = OUTPUT / "backups" / src.name[7:]
        else:
            continue
        if dst.exists() or dst.is_symlink() or not dst.resolve().is_relative_to(OUTPUT.resolve()):
            print("Skipped", src)
            continue
        print(src.name, "->", dst.relative_to(OUTPUT))
        if not dry:
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
        count += 1
    print("Planned" if dry else "Moved", count, "items.")


def run(script, args, label, env, sentinel=None, *, destination=None):
    cmd = [sys.executable, "-u", str(script), *args]
    print(subprocess.list2cmdline(cmd), flush=True)
    path = (destination or OUTPUT) / f"{label}.log"
    ok = not sentinel
    with path.open("w", encoding="utf-8") as log:
        log.write(subprocess.list2cmdline(cmd) + "\n")
        log.write(json.dumps({k: v for k, v in env.items() if k.startswith("DRONE_CAPTURE_")}) + "\n")
        with subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            try:
                for line in proc.stdout:
                    if sentinel and sentinel in line:
                        ok = True
                    print(line.rstrip(), flush=True)
                    log.write(line)
                    log.flush()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                raise
            rc = proc.wait()
            footer = f"[DroneCapture runner] {label} exit={rc} (0x{rc & 0xFFFFFFFF:08X}) verified={ok}"
            print(footer, flush=True)
            log.write("\n" + footer + "\n")
    require(rc == 0 and ok, f"{label} failed (exit {rc}). See {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "play", "organize"])
    parser.add_argument("--mode", choices=["monitor", "contact", "clearance", "direction", "hybrid", "progress"])
    parser.add_argument("--envs", type=int)
    parser.add_argument("--obs", type=int, choices=[27, 37])
    parser.add_argument("--wind", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--visible", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Evaluate or train using v1.1 thresholds")
    parser.add_argument("--presentation", action="store_true", help="Hide geometry and approach overlays")
    parser.add_argument("--no-fireworks", action="store_true")
    parser.add_argument(
        "--input-profile",
        choices=["strict", "tuned"],
        help="Override checkpoint feature 37 for unregistered checkpoints",
    )
    args = parser.parse_args()
    require(not args.dry_run or args.action == "organize", "--dry-run only applies to organize")
    require(args.visible > 0 and (args.envs is None or args.envs > 0), "Environment counts must be positive")
    require(args.action == "play" or not args.input_profile, "--input-profile is for playback only")
    require(
        (TASK_DIR / "__init__.py").is_file() and (SKRL / "train.py").is_file(),
        "Missing registered task or skrl scripts. Place this launcher in tools/drone_capture inside the project checkout.",
    )
    OUTPUT.mkdir(exist_ok=True)
    print("Session files:", OUTPUT)
    if args.action == "organize":
        organize(args.dry_run)
        return
    spec = importlib.util.find_spec("isaaclab_tasks")
    require(
        spec and spec.origin and Path(spec.origin).resolve().parent == TASK_DIR.parents[1].resolve(),
        "The active Python environment points to another IsaacLab checkout.",
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.update(DRONE_CAPTURE_VIS="0", DRONE_CAPTURE_GRID="0", DRONE_CAPTURE_WIND=str(int(args.wind)), DRONE_CAPTURE_VIS_ENVS=str(args.visible))
    env.update(
        DRONE_CAPTURE_STRICT=str(int(args.strict)),
        DRONE_CAPTURE_STRICT_INPUT="0",
        DRONE_CAPTURE_FIREWORKS=str(int(not args.no_fireworks)),
        DRONE_CAPTURE_PRESENT=str(int(args.presentation)),
    )
    session = OUTPUT / STAMP if args.action == "train" else OUTPUT / "checks" / STAMP
    if args.action in ("train", "check"):
        session.mkdir(parents=True)
        print("Run folder:", session)
        run(CHECKS / "check_math.py", [], "math", env, "PASS cpu x 4000", destination=session)
        run(
            CHECKS / "check_isaac.py",
            ["--headless", "--num_envs", str(args.envs or 20) if args.action == "check" else "20"],
            "preflight",
            env,
            "[DroneCapture CHECK] PASS",
            destination=session,
        )
        if args.action == "check":
            return
    recent = OUTPUT / "latest-training.json"
    previous = {}
    if args.action == "play" and not args.checkpoint:
        require(recent.exists(), "Use --checkpoint with a .pt path or train first.")
        previous = json.loads(recent.read_text())
        args.checkpoint = Path(previous["checkpoint"])
    if args.action == "play":
        known = catalog()
        checkpoint = args.checkpoint.resolve()
        folder, previous = known.get(
            checkpoint, (OUTPUT / "external" / hashlib.sha256(str(checkpoint).encode()).hexdigest()[:16], previous)
        )
        session = folder / "playbacks" / STAMP
        profile = args.input_profile or previous.get("input_profile", "strict")
        if previous.get("input_profile") == "strict":
            env["DRONE_CAPTURE_STRICT"] = "1"
        env["DRONE_CAPTURE_STRICT_INPUT"] = str(int(profile == "strict"))
        print("Playback folder:", session)
    mode = args.mode or previous.get("mode", "hybrid")
    obs = args.obs or previous.get("obs", 27 if mode == "monitor" else 37)
    env.update(DRONE_CAPTURE_MODE=mode, DRONE_CAPTURE_OBS=str(obs))
    choices = [
        "--task",
        TASK,
        "--algorithm",
        "PPO",
        "--num_envs",
        str(args.envs or (4000 if args.action == "train" else 20)),
        "--seed",
        str(args.seed),
    ]
    if args.action == "play":
        require(args.checkpoint.is_file(), f"Missing checkpoint {args.checkpoint}")
        session.mkdir(parents=True)
        env.update(DRONE_CAPTURE_VIS="1", DRONE_CAPTURE_GRID="1")
        run(
            SKRL / "play.py",
            choices + ["--checkpoint", str(args.checkpoint.resolve())],
            "play",
            env,
            destination=session,
        )
        return
    require(mode != "monitor", "Monitor mode is for legacy playback.")
    import yaml

    config = yaml.safe_load((TASK_DIR / "agents/skrl_ppo_cfg.yaml").read_text(encoding="utf-8"))
    agent = config["agent"]
    if mode == "progress":
        require(
            agent["discount_factor"] == 0.99 and not agent.get("time_limit_bootstrap", False),
            "Progress requires gamma=0.99 and time_limit_bootstrap=False.",
        )
    folder = ROOT / "logs/skrl" / agent["experiment"]["directory"]
    print(f"Starting full {mode} run with {obs} observations. PPO settings from agents/skrl_ppo_cfg.yaml.")
    start = time.time()
    run(SKRL / "train.py", choices + ["--headless"], "train", env, destination=session)
    candidates = [p for p in folder.glob("*/checkpoints/*.pt") if p.stat().st_mtime >= start - 1]
    require(candidates, f"No fresh checkpoints found under {folder}. Check the training log.")
    best = [p for p in candidates if p.name == "best_agent.pt"]
    ckpt = max(best or candidates, key=lambda p: p.stat().st_mtime)
    record = {
        "version": "1.2.1",
        "run": STAMP,
        "input_profile": "strict" if args.strict else "tuned",
        "mode": mode,
        "obs": obs,
        "seed": args.seed,
        "wind": args.wind,
        "checkpoint": str(ckpt),
    }
    payload = json.dumps(record, indent=2)
    (session / "training.json").write_text(payload, encoding="utf-8")
    tmp = session / "latest.tmp"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(recent)
    print("Training finished. Playback checkpoint:", ckpt)


if __name__ == "__main__":
    main()
