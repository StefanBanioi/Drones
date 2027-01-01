"""Run from the IsaacLab root via python <path-to-this-script> --headless."""

import argparse
import faulthandler
import os
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=20)
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
os.environ.update(DRONE_CAPTURE_VIS="0", DRONE_CAPTURE_GRID="0", DRONE_CAPTURE_WIND="0", DRONE_CAPTURE_MODE="progress", DRONE_CAPTURE_OBS="37")
launcher = AppLauncher(args)
app = launcher.app

faulthandler.enable(file=sys.__stderr__)

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-Arm-Drone-Communication-Direct-v0"


def check(ok, msg):
    if not bool(ok):
        raise RuntimeError("[DroneCapture CHECK] " + msg)


def place(e, roots):
    e._DroneRobot.write_root_pose_to_sim(roots[:, :7])
    e._DroneRobot.write_root_velocity_to_sim(roots[:, 7:])
    e.sim.forward()


def drop_probe(env, action, floor):
    """Use raw physics ticks in a fresh scene state so the RL boundary cannot reset a falling body."""
    e = env.unwrapped
    env.reset(seed=123)
    origins = e._terrain.env_origins
    roots = e._DroneRobot.data.default_root_state.clone()
    roots[:, :3] += origins
    roots[:, :2] += 1.45
    roots[:, 7:] = 0.0
    roots[floor, 2] = origins[floor, 2] + 0.18
    roots[floor, 9] = -0.5
    place(e, roots)
    command = action.clone()
    command[floor, 0] = -1.0  # free fall. Non-drop controls keep hover thrust.
    e._pre_physics_step(command)
    filtered = torch.zeros_like(floor)
    upward = torch.zeros_like(floor)
    arm_contact = torch.zeros_like(floor)
    min_z = torch.full_like(roots[:, 2], float("inf"))
    peak = torch.zeros_like(min_z)
    threshold = e.cfg.contact_threshold_n
    for _ in range(round(0.30 / e.physics_dt)):
        e._apply_action()
        e.scene.write_data_to_sim()
        e.sim.step(render=False)
        e.scene.update(dt=e.physics_dt)
        z = e._DroneRobot.data.root_pos_w[:, 2] - origins[:, 2]
        min_z = torch.minimum(min_z, z)
        # One sensor per reporting body. Only current samples, no stale history.
        for sensor in e._ground_sensors:
            data = sensor.data
            filtered |= data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2)) > threshold
            normal_z = data.net_forces_w[..., 2].amax(dim=1)
            peak = torch.maximum(peak, normal_z)
            upward |= (normal_z > threshold) & (z.abs() < 0.12)
        for sensor in e._arm_sensors:
            arm_contact |= sensor.data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2)) > threshold
    isolated = (filtered | upward) & ~arm_contact
    print(
        f"[DroneCapture CHECK] drop group {floor.sum().item()} | plane filter {filtered[floor].sum().item()} "
        f"| upward near floor {upward[floor].sum().item()} | confirmed {isolated[floor].sum().item()} "
        f"| arm contacts {arm_contact.sum().item()} | control hits {(filtered | upward)[~floor].sum().item()} "
        f"| min z {min_z[floor].min().item():+.4f} m | max Fz {peak[floor].max().item():.3f} N",
        flush=True,
    )
    check(not arm_contact.any() and not (filtered | upward)[~floor].any(), "Drop probe contaminated")
    check(isolated[floor].all(), "Missing physical impact on isolated drop. Inspect min z and max Fz.")
    if not filtered[floor].all():
        print(
            "[DroneCapture CHECK] WARNING: plane filter incomplete. Isolated drop verified via upward force. "
            "Safety/ground counts only filtered events. Altitude failures remain separate.",
            flush=True,
        )


@torch.no_grad()
def run():
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = 123
    env = gym.make(TASK, cfg=cfg)
    try:
        e = env.unwrapped
        print(f"[DroneCapture CHECK] {type(e).__module__} | {e.device} | {e.num_envs} environments")
        check(e.num_envs >= 3, "Use at least three environments")
        check(e.mode == "progress" and e.cfg.observation_space == 37, "Wrong task copy or config")
        check(abs(e._robot_weight - 0.7614 * 9.81) < 0.05, "Check the 3x Crazyflie scale and mass")
        obs, _ = env.reset(seed=123)
        check(obs["policy"].shape == (e.num_envs, 37), "Unexpected observation size")
        check(torch.isfinite(obs["policy"]).all(), "Nonfinite initial observations")
        action = torch.zeros(e.num_envs, 10, device=e.device)
        action[:, 0] = 2.0 / cfg.thrust_to_weight - 1
        g = e._geometry()
        check((g.gap > 0).all(), "Initial proxy overlap")
        # Test clearance at virtual capture heights with the default arm pose.
        # This is an analytical diagnostic, not a physical landing or a policy test.
        from isaaclab_tasks.direct.arm_drone_communication import (
            arm_drone_safety as safety,
        )

        drone = e._DroneRobot.data.body_link_pos_w[:, e._drone_ids]
        offsets = drone - drone[:, :1]
        for height in (0.19, 0.22, 0.245):
            candidate = offsets + (g.ee + g.up * height)[:, None]
            gap = safety.closest(candidate, g.a, g.b, e._radii, e._sizes)[0].amin()
            print(f"[DroneCapture CHECK] level drone at +{height:.3f} m along EE normal, minimum gap {gap.item():+.4f} m")
        print(f"[DroneCapture CHECK] initial EE normal z={g.up[0, 2].item():+.3f}. Arm may reorient during play.")
        # Groups 0, 1, 2 exercise arm contact, the ordinary altitude rule, and hover.
        ids = torch.arange(e.num_envs, device=e.device)
        arm, low, ref = ids % 3 == 0, ids % 3 == 1, ids % 3 == 2
        k = int((g.b[0] - g.a[0]).norm(dim=-1).argmax().item())
        print("[DroneCapture CHECK] simulating contact on", e._names[k])
        roots = e._DroneRobot.data.default_root_state.clone()
        roots[:, :3] += e._terrain.env_origins
        roots[:, :2] += 1.45
        roots[low, 2] = e._terrain.env_origins[low, 2] + e.cfg.flight_z_min - 0.05
        roots[arm, :3] = 0.5 * (g.a[arm, k] + g.b[arm, k])
        place(e, roots)
        _, reward, term, trunc, _ = env.step(action)
        s = e._snapshot
        print(
            f"[DroneCapture CHECK] arm reports {s.hit[arm].sum().item()}/{arm.sum().item()} | "
            f"altitude failures {(e._code[low] == -1).sum().item()}/{low.sum().item()} | "
            f"control failures {term[ref].sum().item()}",
            flush=True,
        )
        check(s.hit[arm].all() and (e._code[arm] == -2).all(), "Missing UR10 contact. Inspect filter paths.")
        check((e._code[low] == -1).all() and not s.floor[low].any(), "Altitude test failed")
        check(
            not s.hit[~arm].any() and not s.floor[ref].any() and not term[ref].any(),
            "False positive or cross-env event",
        )
        check(term[arm | low].all() and not trunc.any(), "Bad collision priority")
        check(torch.isfinite(reward).all(), "Nonfinite contact reward")
        check((e._hold[arm | low] == 0).all(), "Hold leaked through reset")
        drop_probe(env, action, low)
        env.reset(seed=123)
        # Repeated resets should not carry contact history into clear flight.
        obs, reward, _, _, _ = env.step(action)
        check(not e._snapshot.hit.any() and not e._snapshot.floor.any(), "Residual contact on reset")
        check(torch.isfinite(reward).all(), "Invalid hover reward")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        finite = torch.tensor(True, device=e.device)
        for _ in range(args.steps):
            obs, reward, _, _, _ = env.step(action.uniform_(-1, 1))
            finite &= torch.isfinite(obs["policy"]).all() & torch.isfinite(reward).all()
        check(finite, "Nonfinite observation or reward under random actions")
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
        print(f"[DroneCapture CHECK] {args.steps * e.num_envs / elapsed:.0f} env-steps/s | torch peak {peak:.0f} MiB")
    finally:
        env.close()


try:
    run()
except BaseException:
    print("[DroneCapture CHECK] Preflight failed", file=sys.__stderr__, flush=True)
    traceback.print_exc(file=sys.__stderr__)
    sys.__stderr__.flush()
    raise
else:
    print("[DroneCapture CHECK] PASS", flush=True)
finally:
    app.close()
