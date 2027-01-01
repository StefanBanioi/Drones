"""Standalone torch checks. No simulator, USD or installation needed."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "source/isaaclab_tasks/isaaclab_tasks/direct/arm_drone_communication"))
import arm_drone_safety as st

torch.set_num_threads(2)
cfg = NS(
    prediction_s=0.1,
    warning=0.15,
    critical=0.05,
    cone_radius=0.15,
    cone_height=0.45,
    cone_slope=0.577,
    cone_blend=0.03,
    capture_radius=0.25,
    capture_speed=0.75,
    capture_cos=0.9,
    plate_cos=0.7,
    goal_gain=50.0,
    escape_gain=10.0,
    gamma=0.99,
    near_cost=12.0,
    closing_cost=12.0,
    cone_cost=6.0,
    spin_cost=6.0,
    spin_ref=4.0,
    time_cost=1.0,
    arm_penalty=-300.0,
    died_penalty=-100.0,
    win_bonus=300.0,
)


def state(n, device="cpu"):
    robot = torch.zeros(n, 5, 13, device=device)
    robot[:, :, 3] = 1.0
    robot[:, :, 2] = 0.2
    links = torch.zeros(n, 8, 13, device=device)
    links[..., 3] = 1.0
    links[..., 1] = -1.0
    ends = torch.zeros(2, 8, 3, device=device)
    ends[1, :, 0] = 1.0
    target = torch.zeros(n, 13, device=device)
    target[:, 3] = 2**-0.5
    target[:, 5] = -(2**-0.5)
    x = torch.zeros(n, 3, device=device)
    x[:, 0] = 1.0
    return (
        robot,
        links,
        ends,
        torch.full((8,), 0.05, device=device),
        torch.full((5,), 0.05, device=device),
        target,
        x,
    )


def assess_live(args):
    robot, links, ends, radii, sizes, target, x = args
    tips = links[..., :3] + ends[1]
    return st.assess(cfg, robot, links, tips, radii, sizes, target, x)


def check(device):
    for n in [1, 20, 4000]:
        args = state(n, device)
        robot, links, _, _, _, target, _ = args
        s = assess_live(args)
        hold = torch.zeros(n, dtype=torch.long, device=device)
        off = hold.bool()
        assert st.features(s, robot[:, 0, 3:7], hold, 60).shape == (n, 10)
        assert s.gap.shape == (n,) and s.gap.min() > 0.15
        for _ in range(59):
            hold, code = st.transition(cfg, s, hold, 60, off, off, off)
        assert (code == 0).all()
        for hit, crash, limit, expected in [(off, off, ~off, 1), (~off, ~off, ~off, -2), (off, ~off, ~off, -1)]:
            _, outcome = st.transition(cfg, s, hold, 60, hit, crash, limit)
            assert (outcome == expected).all()
            r = st.shaped_reward(cfg, s, outcome, st.potential(cfg, s), hold.float(), 1 / 60)
            assert torch.isfinite(sum(r.values())).all()
        # Tuned gate. The same marginal trajectory must fail under v1.1.
        tuned = NS(**{**vars(cfg), "capture_speed": 1.25, "capture_cos": 0.85})
        near = NS(
            **{**vars(s), "speed": torch.full_like(s.speed, 1.05), "alignment": torch.full_like(s.alignment, 0.87)}
        )
        test = torch.zeros_like(hold)
        assert not st.transition(cfg, near, test, 60, off, off, off)[0].any()
        for step in range(15):
            test, result = st.transition(tuned, near, test, 15, off, off, off)
            assert (result == int(step == 14)).all()
        for field, value in (
            ("speed", 1.25),
            ("alignment", 0.85),
            ("distance", 0.25),
            ("gap", 0.0),
            ("height", 0.0),
        ):
            blocked = NS(**{**vars(near), field: torch.full_like(s.speed, value)})
            assert not st.transition(tuned, blocked, test, 15, off, off, off)[0].any()
        assert (st.transition(tuned, near, test - 1, 15, ~off, off, ~off)[1] == -2).all()
        robot[:, :, 2] = -0.2
        under = assess_live(args)
        assert under.under.all() and (under.cone > 0.99).all()
        counter, outcome = st.transition(cfg, under, hold, 60, off, off, ~off)
        assert (counter == 0).all() and (outcome == 2).all()
        robot[:, :, 0] = 0.5
        links[:, :, 1] = -0.2
        links[:, :, 2] = -0.2
        links[:, :, 12] = 2.0
        near = assess_live(args)
        assert torch.allclose(near.closing, torch.ones_like(near.closing))
        assert torch.allclose(near.gap, near.gap.new_full((n,), 0.10), atol=1e-5)
        assert near.predicted.max() < 0.0001
        links[:, :, 12] = -2.0
        assert (assess_live(args).closing == 0).all()
        shift = torch.rand(n, 1, 3, device=device) * 100.0
        robot[..., :3] += shift
        links[..., :3] += shift
        target[..., :3] += shift[:, 0]
        assert torch.allclose(assess_live(args).gap, near.gap, atol=1e-5)
        hist = torch.zeros(n, 2, 1, 8, 3, device=device)
        hist[0, 1, 0, 0, 2] = 12.0
        flags, peak, impulse = st.contact_summary([hist], 1 / 120, 0)
        assert flags.sum() == 1 and peak[0] == 12 and abs(impulse[0] - 0.1) < 1e-6
        active, stable, duration, entered, success = st.recovery(off, counter, counter, ~off, off, off, 12)
        assert entered.all() and not success.any()
        for i in range(12):
            active, stable, duration, entered, success = st.recovery(active, stable, duration, off, ~off, off, 12)
            assert not entered.any() and (success == (i == 11)).all()
        print(f"PASS {device} x {n} geometry, moving arm, capture, collision, recovery, reset priorities")


if __name__ == "__main__":
    check("cpu")
    if torch.cuda.is_available():
        check("cuda:0")
