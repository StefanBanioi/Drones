"""Recount first and second spawns from archived startup diagnostics."""
from pathlib import Path
import collections
import statistics
import math
import re
import sys
files = [Path(f) for f in sys.argv[1:]] or sorted(Path(__file__).with_name("evidence").glob("*.txt"))
for f in files:
    records = {}
    for kind, i, t, values in re.findall(r'\[PAIR\] (\w+) step=\d+ env=(\d+) trial=(\d+) (.*)',f.read_text(errors="replace")):
        nums = list(map(float,values.split()))
        if kind=='motion' and nums[0]!=1:
            continue
        records[kind,int(i),int(t)] = nums
    print(f.name)
    ids = [i for i in range(20) if all((k,i,t) in records for k in ('motion','end') for t in (1,2))]
    print(len(ids),"complete pairs of 20")
    if len(ids)!=20:
        print("Incomplete diagnostic. Skipping aggregate comparison.")
        continue
    for t in (1,2):
        speed = [math.hypot(*records['motion',i,t][7:10]) for i in ids]
        labels = collections.Counter(tuple(records["end",i,t][1:3]) for i in ids)
        print("Trial",t,"median initial angular speed",round(statistics.median(speed),4),"end fields",dict(labels))
