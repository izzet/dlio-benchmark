#!/usr/bin/env python3
"""Post-run safety reducer for the LF TF arm. Exit 1 (FAIL) if any RT change landed mid-epoch,
any loader build lacks the epoch-only flag, or any rank's per-epoch step count differs from the
expected count or from other ranks. Usage: reduce_safety.py <log> [<log> ...]"""
import re, sys, json, collections
build = re.compile(r"LF_LOADER_BUILD rank=(\d+) epoch=(\d+) resume_step=(\d+) rt_old=(\S+) rt_new=(\S+) ct=(\S+) pf=(\S+) rt_epoch_only=(\S+)")
steps = re.compile(r"LF_EPOCH_STEPS rank=(\d+) epoch=(\d+) steps=(\d+) expected=(\S+)")
fails, rt_applies, per = [], [], collections.defaultdict(set)
nb = 0
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        m = build.search(line)
        if m:
            nb += 1
            r, e, rs, old, new, ct, pf, flag = m.groups()
            if flag != "1": fails.append(f"build without epoch-only flag: {line.strip()}")
            if old != "None" and old != new:
                rt_applies.append(dict(rank=int(r), epoch=int(e), resume_step=int(rs), rt_old=old, rt_new=new))
                if int(rs) != 0: fails.append(f"RT change mid-epoch: rank={r} epoch={e} step={rs} {old}->{new}")
            continue
        m = steps.search(line)
        if m:
            r, e, n, exp = m.groups()
            per[int(e)].add(int(n))
            if exp not in ("None",) and int(exp) != int(n):
                fails.append(f"rank {r} epoch {e}: steps {n} != expected {exp}")
for e, vals in sorted(per.items()):
    if len(vals) != 1: fails.append(f"epoch {e}: ranks disagree on step count {sorted(vals)}")
if nb == 0: fails.append("no LF_LOADER_BUILD lines found (logging not active)")
if not per: fails.append("no LF_EPOCH_STEPS lines found")
out = dict(status="FAIL" if fails else "PASS", builds=nb, rt_applies=rt_applies,
           epoch_step_counts={e: sorted(v) for e, v in per.items()}, failures=fails[:50])
print(json.dumps(out, indent=2)); sys.exit(1 if fails else 0)
