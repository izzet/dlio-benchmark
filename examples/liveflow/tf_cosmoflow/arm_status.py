#!/usr/bin/env python3
"""Classify one arm from its raw outputs (disclosed rule, never silent).
COMPLETE: all RANKS per_epoch_stats files hold epochs 1..EPOCHS with duration, rank-0 log has EPOCHS 'Ending epoch ... STEPS steps
completed' lines and 'Saved outputs'. rc/agent_rc are recorded as-is; a nonzero training rc with COMPLETE outputs is reported as
COMPLETE_TEARDOWN_RC (timing kept, disclosed). Usage: arm_status.py RUN_DIR RANKS EPOCHS STEPS ARM_KIND"""
import glob, json, os, re, sys
d, ranks, epochs, steps, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
def rc(name, key):
    try:
        return int(open(os.path.join(d, name)).read().strip().split("=")[-1])
    except Exception:
        return None
arm_rc, agent_rc = rc("arm.rc", "arm_rc"), rc("agent.rc", "agent_rc")
log = open(os.path.join(d, "dlio.log"), errors="replace").read() if os.path.exists(os.path.join(d, "dlio.log")) else ""
ends = re.findall(r"Ending epoch (\d+) - (\d+) steps completed in ([0-9.]+) s", log)
files = glob.glob(os.path.join(d, "dlio", "*_per_epoch_stats.json"))
bad = []
secs = {}
for f in files:
    try:
        j = json.load(open(f))
        for e in range(1, epochs + 1):
            secs.setdefault(e, []).append(float(j[str(e)]["duration"]))
    except Exception as ex:
        bad.append("%s: %s" % (os.path.basename(f), ex))
problems = []
if len(files) != ranks: problems.append("per_epoch_stats files %d != %d" % (len(files), ranks))
if bad: problems.append("unreadable stats: %s" % bad[:3])
if len(ends) != epochs or any(int(n) != steps for _, n, _ in ends): problems.append("rank0 epoch lines %s" % ends)
if "Saved outputs in" not in log: problems.append("no 'Saved outputs' line")
if kind == "loop" and agent_rc != 0: problems.append("agent_rc=%s (LF arm needs its agent)" % agent_rc)
status = "FAILED" if problems else ("COMPLETE" if arm_rc == 0 else "COMPLETE_TEARDOWN_RC")
out = dict(arm=os.path.basename(d), status=status, arm_rc=arm_rc, agent_rc=agent_rc, problems=problems,
           rank0_epoch_seconds=[float(s) for _, _, s in ends],
           rank_mean_epoch_seconds={e: sum(v) / len(v) for e, v in secs.items()},
           disclosure=("training rc nonzero after all steps finished and outputs saved; timing kept per disclosed rule"
                       if status == "COMPLETE_TEARDOWN_RC" else ""))
json.dump(out, open(os.path.join(d, "ARM-STATUS.json"), "w"), indent=2)
print(json.dumps(out))
sys.exit(0 if not problems else 1)
