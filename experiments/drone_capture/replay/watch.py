"""GUI diagnostics for trained policies. Run from the IsaacLab root."""
import argparse
import csv
import os
import time
from collections import deque
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import TASK, CONFIG as CFG, latest, new_run
from benchmark.evaluate import policy

def replay(args, app):
    import torch
    import gymnasium as gym
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg


    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    cfg.seed = args.seed
    raw = gym.make(TASK, cfg=cfg)
    e = raw.unwrapped
    window = label = None
    try:
        agent = policy(raw, CFG)

        agent.set_running_mode("eval")
        agent.set_mode("eval")
        if not args.headless:
            try:
                import omni.ui as ui
                window = ui.Window("Drone Capture", width=620, height=105)
                with window.frame:
                    label = ui.Label("Preparing replay")
            except Exception as exc:
                print("Terminal telemetry only", exc)
        dest = new_run("replay")
        print("Replay folder", dest, flush=True)
        (dest / "settings.txt").write_text(str(args), encoding="utf-8")
        ref = None
        dt = e.step_dt
        with torch.no_grad(), (dest / "trace.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["policy","seed","delay_steps","step","time_s","wall_s","pre_omega_rad_s","post_distance_m","post_speed_m_s","post_gap_m","locked","event"]+
                         [f"{kind}_{i}" for kind in ("issued","applied") for i in range(10)])
            for d, name in ((d, name) for d in args.steps for name in args.policies):
                if not app.is_running():
                    return
                agent.load(str(args.files[name]))
                agent.set_running_mode("eval")
                agent.set_mode("eval")
                torch.manual_seed(args.seed)
                state = raw.reset(seed=args.seed)[0]["policy"]
                initial = torch.cat([state,e._DroneRobot.data.root_pos_w,e._finalUr10.data.root_pos_w],1).clone()
                if ref is None:
                    ref = initial
                if not torch.allclose(initial,ref,rtol=0,atol=1e-4):
                    raise RuntimeError("Initial state mismatch between replays")
                neutral = state.new_zeros(1,10)
                neutral[:,0] = 2/e.cfg.thrust_to_weight - 1
                queue = deque([neutral]*d)
                locked_once = False
                begin = time.perf_counter()
                for t in range(e.max_episode_length):
                    if not app.is_running():
                        return
                    omega = state[0,3:6].norm().item()
                    cmd = agent.act(state,timestep=t,timesteps=e.max_episode_length)[-1]["mean_actions"].clone()
                    queue.append(cmd)
                    applied = queue.popleft()
                    obs,_,term,trunc,_ = raw.step(applied)
                    state = obs["policy"]
                    s = e._snapshot
                    locked_once |= bool(s.locked[0])
                    done = bool((term | trunc).any())
                    if s.hit[0]:
                        event = "ARM CONTACT"
                    elif s.floor[0]:
                        event = "GROUND CONTACT"
                    elif s.crash[0]:
                        event = "OUT OF BOUNDS"
                    elif done:
                        event = "CLEAN CAPTURE" if locked_once else "TIMEOUT"
                    else:
                        event = "LOCKED" if s.locked[0] else "CHARGING" if s.charging[0] else "APPROACH"
                    elapsed = time.perf_counter()-begin
                    sim = (t+1)*dt
                    msg = f"Policy {name}  |  {1000*dt*d:.2f} ms  |  sim {sim:.2f}s / wall {elapsed:.2f}s  |  {event}\nDistance {s.distance.item():.2f} m  |  Gap {s.gap.item():.3f} m  |  Lock seen {locked_once}"
                    if label is not None:
                        label.text = msg
                    if done or t%10 == 0:
                        print(msg.replace("\n","  |  "),flush=True)
                    out.writerow([name,args.seed,d,t+1,sim,elapsed,omega,s.distance.item(),s.speed.item(),s.gap.item(),int(s.locked.item()),event]+
                                 cmd[0].tolist()+applied[0].clamp(-1,1).tolist())
                    if not args.headless and args.speed:
                        time.sleep(max(0,begin+sim/args.speed-time.perf_counter()))
                    if done:
                        stream.flush()
                        print(f"Finished {sim:.2f}s simulated in {time.perf_counter()-begin:.2f}s wall time")
                        break
    finally:
        if window is not None:
            window.visible = False
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,nargs="+",choices=range(7),default=[2,3])
    parser.add_argument("--seed",type=int,default=101)
    parser.add_argument("--policies",nargs="+",choices=["A","B","C"],default=["A","B"])
    parser.add_argument("--speed",type=float,default=1.0,help="0 for uncapped playback")
    parser.add_argument("--checkpoint",type=Path,help="Override a single policy's checkpoint")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.speed<0 or (args.checkpoint and len(args.policies)!=1):
        parser.error("Use nonnegative speed and only one policy for an explicit checkpoint")
    args.files = {p: args.checkpoint or latest(p) for p in args.policies}
    for path in [CFG,*args.files.values()]:
        if not path.is_file():
            parser.error(f"Missing file {path}")
    os.environ.update(DRONE_CAPTURE_VIS=str(int(not args.headless)),DRONE_CAPTURE_PRESENT="1",
                      DRONE_CAPTURE_WIND="0",DRONE_CAPTURE_MODE="hybrid",DRONE_CAPTURE_OBS="37",
                      DRONE_CAPTURE_STRICT="0",DRONE_CAPTURE_STRICT_INPUT="0",DRONE_CAPTURE_GRID="0")
    launcher = AppLauncher(args)
    try:
        replay(args, launcher.app)
    finally:
        launcher.app.close()
