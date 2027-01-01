"""Run without Kit, including a real Torch check before local training."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from delay import History, attach, DELAYS


def test_history():
    import numpy as np
    rng = np.random.default_rng(42)
    n = 15
    neutral = np.zeros(10)
    neutral[0] = 2/1.9 - 1
    ages = np.tile(DELAYS, 3)
    h = History(np.empty((7, n, 10)), neutral, ages.copy(), np.arange(n))
    queues = [[neutral]*d for d in ages]
    for t in range(120):
        if t in (8, 24, 53, 96):
            ids = np.arange(n) if t == 53 else np.array([0, 3, 10, 12])
            ages[ids] = rng.choice(DELAYS, len(ids))
            h.reset(ids, ages[ids])
            for i in ids:
                queues[i] = [neutral]*ages[i]
        x = rng.normal(size=(n, 10))
        for q, x_i in zip(queues, x):
            q.append(x_i.copy())
        actual = h.step(x)
        x[:] = 0
        np.testing.assert_array_equal(actual, [q.pop(0) for q in queues])
        np.testing.assert_array_equal(h.ages, ages)
    print("PASS ring vs independent queues, wraparound, partial and full resets")


def test_torch(device):
    import torch
    n = 4000
    def new(policy):
        e = SimpleNamespace(_actions=torch.zeros(n, 10, device=device), step_dt=1/60,
            cfg=SimpleNamespace(thrust_to_weight=1.9, observation_space=37),
            _pre_physics_step=lambda a:a, _reset_idx=lambda ids:None)
        return attach(SimpleNamespace(unwrapped=e), policy, 123).unwrapped
    a, b, c = (new(p) for p in "ABC")
    h = c._experiment_history
    assert torch.equal(h.ages, new("C")._experiment_history.ages)
    assert set(h.ages.tolist()) == set(DELAYS)
    original = h.ages.clone()
    x = torch.ones_like(c._actions)
    assert a._pre_physics_step(x) is x
    for t in range(10):
        y = c._pre_physics_step(x*(t+1))
        expected = torch.where((original > t)[:,None], h.neutral, x*(t+1-original[:,None]))
        assert torch.equal(y,expected)
        assert torch.equal(b._pre_physics_step(x*(t+1)), h.neutral.expand_as(x) if t<2 else x*(t-1))
    assert torch.equal(original,h.ages)
    ids = torch.arange(0,n,2,device=device)
    c._reset_idx(ids)
    assert torch.equal(h.ages[1::2], original[1::2])
    assert (h.ages[ids]!=original[ids]).any()
    assert (h.data[:,ids] == h.neutral).all()
    assert (h.data[:,1::2,1] > 0).all()
    c._reset_idx(None)
    assert (h.data == h.neutral).all()
    print("PASS torch",device)


if __name__ == "__main__":
    test_history()
    if "--numpy-only" not in sys.argv:
        import torch
        test_torch("cpu")
        if torch.cuda.is_available():
            test_torch("cuda:0")
    print("PASS queue checks")
