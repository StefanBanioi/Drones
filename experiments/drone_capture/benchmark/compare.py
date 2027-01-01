"""Recompute the table and post-lock contact counts from complete runs."""
import csv
import json
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parents[1]
for policy in "ABC":
    for meta in sorted((base/policy/"results").glob("*/run.json")):
        record = json.loads(meta.read_text(encoding="utf-8"))
        if record["status"]!="completed":
            continue
        with (meta.parent/"episodes.csv").open(encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        print(policy,meta.parent.name,"  clean   arm  other  timeout  locked-then-hit  median s to hit")
        for d in (0,1,2,3,6):
            rows = [r for r in data if int(r["steps"])==d]
            if len(rows)!=300 or len({(r["seed"],r["env"]) for r in rows})!=300:
                raise ValueError(f"Bad episode keys in {meta}")
            counts = [sum(r["result"]==k for r in rows) for k in ("capture","arm","crash","timeout")]
            times = [float(r["duration_s"])-float(r["first_lock_s"]) for r in rows
                     if r["first_lock_s"] and r["result"]=="arm"]
            print(f"{1000*d/60:7.2f} ms".ljust(25),*(f"{n:5d}" for n in counts),
                  f"{len(times):12d}",f"{median(times):15.3f}" if times else "")
