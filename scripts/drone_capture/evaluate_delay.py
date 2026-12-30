"""Fixed joint command delay benchmark. Run via tonight.py in the project checkout."""

import argparse
import csv
from collections import deque
from pathlib import Path
from statistics import mean

SEEDS = (101, 202, 303)
DELAYS = (0, 1, 2, 3, 6)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def summarize(rows):
    results = []
    for delay in sorted({r["steps"] for r in rows}):
        group = [r for r in rows if r["steps"] == delay]
        for seed in ["all", *sorted({r["seed"] for r in group})]:
            batch = [r for r in group if seed == "all" or r["seed"] == seed]
            times = [r["first_lock_s"] for r in batch if r["result"] == "capture"]
            results.append(
                dict(
                    steps=delay,
                    delay_ms=batch[0]["delay_ms"],
                    seed=seed,
                    episodes=len(batch),
                    **{
                        k + "_pct": 100 * mean(r["result"] == k for r in batch)
                        for k in ("capture", "arm", "crash", "timeout")
                    },
                    ever_locked_pct=100 * mean(r["first_lock_s"] != "" for r in batch),
                    capture_time_s=mean(times) if times else "",
                    mean_min_gap_m=mean(r["min_gap_m"] for r in batch),
                    mean_return=mean(r["episode_return"] for r in batch),
                    max_start_diff=max(r["start_diff"] for r in batch),
                )
            )
    return results


def trial(raw, agent, seed, delay, reference):
    import torch

    e = raw.unwrapped
    n, device, dt = e.num_envs, e.device, e.step_dt
    torch.manual_seed(seed)
    obs = raw.reset(seed=seed)[0]["policy"]
    initial = torch.cat(
        [obs, e._DroneRobot.data.root_pos_w, e._finalUr10.data.root_pos_w], 1
    ).clone()
    diff = (
        (initial - reference).abs().amax(1)
        if reference is not None
        else torch.zeros(n, device=device)
    )
    neutral = obs.new_zeros(n, 10)
    neutral[:, 0] = 2 / e.cfg.thrust_to_weight - 1
    fifo = deque([neutral] * delay)
    active = torch.ones(n, dtype=torch.bool, device=device)
    finite = torch.isfinite(initial).all()
    first, total, duration, code = obs.new_zeros(4, n).unbind()
    gap = obs.new_full((n,), float("inf"))
    for t in range(e.max_episode_length):
        cmd = agent.act(obs, timestep=t, timesteps=e.max_episode_length)[-1][
            "mean_actions"
        ]
        fifo.append(cmd.clone())
        applied = torch.where(active[:, None], fifo.popleft(), neutral)
        state, reward, term, trunc, _ = raw.step(applied)
        obs = state["policy"]
        # The task preserves the pre-reset snapshot even when DirectRLEnv auto-resets.
        s = e._snapshot
        finite &= (
            torch.isfinite(obs).all()
            & torch.isfinite(cmd).all()
            & torch.isfinite(reward).all()
            & torch.isfinite(s.gap).all()
        )
        first = torch.where(active & s.locked & (first == 0), (t + 1) * dt, first)
        gap = torch.where(active, torch.minimum(gap, s.gap), gap)
        total = total + torch.where(active, reward.reshape(-1), 0.0)
        done = active & (term.reshape(-1) | trunc.reshape(-1))
        duration = torch.where(done, (t + 1) * dt, duration)
        result = torch.where(
            s.hit, 1, torch.where(s.crash, 2, torch.where(first > 0, 3, 4))
        )
        code = torch.where(done, result, code)
        active = active & ~done
        if (t + 1) % 60 == 0 and not active.any().item():
            break
    if active.any().item() or not finite.item():
        raise RuntimeError("Incomplete episode batch or nonfinite simulation data")
    batch = torch.stack((code, first, gap, total, duration, diff), 1).cpu().tolist()
    rows = [
        {
            "seed": seed,
            "env": i,
            "steps": delay,
            "delay_ms": round(1000 * delay * dt, 4),
            "result": ("invalid", "arm", "crash", "capture", "timeout")[int(c)],
            "first_lock_s": f or "",
            "min_gap_m": g,
            "episode_return": r,
            "duration_s": d,
            "start_diff": d0,
        }
        for i, (c, f, g, r, d, d0) in enumerate(batch)
    ]
    return rows, initial


def policy(raw, path):
    import yaml
    from skrl.envs.wrappers.torch import wrap_env
    from skrl.utils.runner.torch import Runner

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
    cfg["agent"]["random_timesteps"] = 0
    cfg["trainer"]["close_environment_at_exit"] = False
    runner = Runner(wrap_env(raw, wrapper="isaaclab-single-agent"), cfg)
    return runner.agent


def main(args):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = SEEDS[0]
    raw = gym.make(args.task, cfg=cfg)
    try:
        agent = policy(raw, args.config)
        agent.load(str(args.checkpoint))
        agent.set_running_mode("eval")
        agent.set_mode("eval")
        rows = []
        with torch.no_grad():
            for seed in SEEDS:
                ref = None
                for d in DELAYS:
                    batch, initial = trial(raw, agent, seed, d, ref)
                    if ref is None:
                        ref = initial
                    rows.extend(batch)
                    write(args.out / "episodes.csv", rows)
                    write(args.out / "summary.csv", summarize(rows))
                    stats = summarize(batch)[0]
                    print(
                        f"[delay] seed={seed} steps={d} capture={stats['capture_pct']:.1f}% arm={stats['arm_pct']:.1f}%",
                        flush=True,
                    )
                    if stats["max_start_diff"] > 1e-4:
                        print(
                            "WARNING reset mismatch. Interpret as unpaired.", flush=True
                        )
    finally:
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int, default=100)
    for name in ("config", "checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        main(args)
        print("[DC RESULT] PASS", flush=True)
    finally:
        launcher.app.close()
