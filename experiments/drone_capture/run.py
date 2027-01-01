"""One isolated process per stage. Evaluation never installs the training adapter."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import yaml
from paths import BASE, ROOT, CONFIG, TASK, latest, new_run


def stage(folder, name, script, args, markers):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", DRONE_CAPTURE_VIS="0",
               DRONE_CAPTURE_GRID="0", DRONE_CAPTURE_WIND="0", DRONE_CAPTURE_MODE="hybrid",
               DRONE_CAPTURE_OBS="37", DRONE_CAPTURE_STRICT="0",
               DRONE_CAPTURE_STRICT_INPUT="0", DRONE_CAPTURE_FIREWORKS="0",
               DRONE_CAPTURE_PRESENT="0")
    cmd = [sys.executable, "-u", str(BASE/script), *map(str,args)]
    missing = set(markers)
    print("Running",name, flush=True)
    with (folder/(name+".log")).open("w",encoding="utf-8") as log:
        log.write(subprocess.list2cmdline(cmd)+"\n")
        with subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding="utf-8",errors="replace") as proc:
            try:
                for line in proc.stdout:
                    print(line.rstrip(),flush=True)
                    log.write(line)
                    log.flush()
                    missing = {m for m in missing if m not in line}
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
            rc = proc.wait()
    if rc or missing:
        raise RuntimeError(f"{name} exited {rc}, missing {missing}. Check {folder/name}.log")


def validate(folder):
    with (folder/"episodes.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {(int(r["seed"]),int(r["env"]),int(r["steps"])) for r in rows}
    expected = {(s,i,d) for s in (101,202,303) for i in range(100) for d in (0,1,2,3,6)}
    if keys!=expected or len(rows)!=1500 or any(r["result"] not in ("capture","arm","crash","timeout") for r in rows):
        raise ValueError("Incomplete or duplicate episode records")
    with (folder/"summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    if len(summary)!=20:
        raise ValueError("Expected 20 summary rows")
    for item in summary:
        group = [r for r in rows if r["steps"]==item["steps"] and item["seed"] in ("all",r["seed"])]
        if len(group)!=int(item["episodes"]) or not group:
            raise ValueError("Bad summary group")
        for k in ("capture","arm","crash","timeout"):
            pct = 100*sum(r["result"]==k for r in group)/len(group)
            if abs(float(item[k+"_pct"])-pct)>1e-6:
                raise ValueError("Incorrect summary")
        if item["seed"]=="all":
            print(f"{float(item['delay_ms']):6.2f} ms  clean {float(item['capture_pct']):5.1f}%  arm {float(item['arm_pct']):5.1f}%")
    if any(float(r["start_diff"])>1e-4 for r in rows):
        print("WARNING: starting states differed within this run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy",choices=["A","B","C","checks"])
    parser.add_argument("--seed",type=int,default=123,help="Training seed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--evaluate-only",action="store_true")
    group.add_argument("--checkpoint",type=Path)
    args = parser.parse_args()
    p = args.policy
    evaluate = args.evaluate_only or args.checkpoint is not None
    if p=="checks" and evaluate:
        parser.error("Choose A, B or C to evaluate")
    spec = importlib.util.find_spec("isaaclab_tasks")
    if not spec or not spec.origin or Path(spec.origin).resolve().parent != CONFIG.parents[3].resolve():
        raise RuntimeError("Activate env_isaaclab_5.1 for this IsaacLab checkout")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    agent = config["agent"]
    if agent["rollouts"] != 32:
        raise RuntimeError("Expected the original 32-step PPO config")
    ck = args.checkpoint.resolve() if args.checkpoint else latest(p) if evaluate else None
    if ck and (not ck.is_file() or not ck.is_relative_to(ROOT)):
        parser.error("Supply an existing local checkpoint inside this checkout")
    out = new_run(p)
    cfg = out/"skrl_ppo_cfg.yaml"
    shutil.copyfile(CONFIG,cfg)
    info = dict(run=out.name,policy=p,type="evaluation" if evaluate else "checks" if p=="checks" else "train",
                status="running",mode="hybrid" if p!="checks" else "progress",wind=False,obs=37)
    try:
        info["git_head"] = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True,
                                                   stderr=subprocess.DEVNULL).strip()
        info["dirty_checkout"] = bool(subprocess.check_output(
            ["git","status","--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL))
    except (OSError,subprocess.CalledProcessError):
        info["git_head"] = None
    def save():
        (out/"run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    save()
    try:
        if not evaluate:
            stage(out,"queue","checks/check_delay_queue.py",[],["PASS queue checks"])
            stage(out,"math","checks/check_math.py",[],["PASS cpu x 4000"])
            stage(out,"preflight","checks/check_isaac.py",["--headless","--num_envs",20],["[DroneCapture CHECK] PASS"])
            if p=="checks":
                info["status"]="completed"
                return
            info.update(seed=args.seed,steps=14400,envs=4000,rollouts=32,
                        training_delay_steps={"A":0,"B":2,"C":[0,1,2,3,6]}[p])
            save()
            folder = ROOT/"logs/skrl"/agent["experiment"]["directory"]
            before = set(folder.glob("*"))
            stage(out,"train","shared/train.py",[p,args.seed,"--task",TASK,"--algorithm","PPO",
                "--num_envs",4000,"--seed",args.seed,"--headless","--max_iterations",450],
                [f"[Policy {p}] ACTIVE","14400/14400"])
            fresh = [f for f in folder.glob("*/checkpoints/best_agent.pt")
                     if f.parent.parent not in before and f.stat().st_size]
            if len(fresh)!=1:
                raise RuntimeError(f"Found {len(fresh)} new checkpoints. Retry with --checkpoint PATH")
            ck = fresh[0]
        info.update(checkpoint=ck.relative_to(ROOT).as_posix(),status="evaluating")
        save()
        stage(out,"evaluation","benchmark/evaluate.py",["--headless","--task",TASK,
             "--config",cfg,"--checkpoint",ck,"--out",out],["[DC RESULT] PASS"])
        validate(out)
        info["status"]="completed"
    finally:
        if info["status"]!="completed":
            info["status"]="incomplete"
        save()
        archive = out.with_suffix(".zip")
        with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
            for file in out.iterdir():
                if file.is_file():
                    z.write(file,file.name)
        print(info["status"],archive)


if __name__=="__main__":
    main()

