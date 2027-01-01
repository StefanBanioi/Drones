"""In-memory adapter for the installed Isaac Lab skrl trainer."""
import ast
import sys
from pathlib import Path
from delay import attach

TRAIN = Path(__file__).resolve().parents[3] / "scripts/reinforcement_learning/skrl/train.py"


def training_code(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "gym.make"]
    if len(calls) != 1:
        raise RuntimeError("Expected one gym.make call in the skrl trainer")
    calls[0].func = ast.Name(id="make_delay_task", ctx=ast.Load())
    return compile(ast.fix_missing_locations(tree), str(path), "exec", dont_inherit=True)


def make_delay_task(*args, **kwargs):
    import gymnasium as gym
    return attach(gym.make(*args, **kwargs), experiment_policy, experiment_seed)


if __name__ == "__main__":
    experiment_policy, experiment_seed = sys.argv[1], int(sys.argv[2])
    sys.argv[:3] = [str(TRAIN)]
    sys.path[0] = str(TRAIN.parent)
    __file__ = str(TRAIN)
    exec(training_code(TRAIN), globals())
