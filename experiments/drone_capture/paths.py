from pathlib import Path
import json
from datetime import datetime

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
CONFIG = ROOT / "source/isaaclab_tasks/isaaclab_tasks/direct/arm_drone_communication/agents/skrl_ppo_cfg.yaml"
TASK = "Isaac-Arm-Drone-Communication-Direct-v0"


def new_run(group):
    folder = BASE / group / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print("Output:", folder, flush=True)
    return folder


def latest(policy):
    for file in sorted((BASE/policy/"results").glob("*/run.json"), reverse=True):
        info = json.loads(file.read_text(encoding="utf-8"))
        if info.get("checkpoint") and info.get("type","train") == "train":
            ck = ROOT / info["checkpoint"]
            if ck.is_file():
                return ck
    raise FileNotFoundError(f"No local checkpoint for {policy}. Restore its logs/skrl folder or train it first.")
