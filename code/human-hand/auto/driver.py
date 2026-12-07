"""Idempotent recording-to-simulation driver."""
import argparse
import csv
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

try:
    from .scan import scan
except ImportError:  # Direct script execution.
    from scan import scan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, cwd, env):
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


def run_many(jobs):
    """Start independent GPU jobs together, then collect every return code."""
    procs = [subprocess.Popen(cmd, cwd=cwd, env=env) for cmd, cwd, env in jobs]
    return [p.wait() for p in procs]


def _gate(path):
    try: data = json.load(open(path))
    except (OSError, ValueError): return False, "missing calibration output"
    cams = data.get("cams", {})
    per_take = data.get("per_take", {})
    dark = [float(x.get("dark_ok", 0)) for x in cams.values()]
    bright = [float(x.get("bright_ok", 0)) for x in cams.values()]
    shifts = [float(x.get("corner_shift_px", float("inf"))) for values in per_take.values()
              for x in values.values()]
    low_dark = min(dark) if dark else 0
    low_bright = min(bright) if bright else 0
    high_shift = max(shifts) if shifts else float("inf")
    ok = low_dark >= .95 and low_bright >= .85       # camera moves between takes are handled per take (take_check)
    return ok, f"min_dark_ok={low_dark:.3f} min_bright_ok={low_bright:.3f} max_shift_px={high_shift:.3f}"


def _newest(folder):
    return max((os.path.getmtime(os.path.join(r, n)) for r, _, ns in os.walk(folder) for n in ns), default=0.0)


def _mirror(sim, shadow, session):
    base = os.path.join(sim, session)
    if not os.path.isdir(base): return
    for root, _, files in os.walk(base):
        if "shadow.npz" not in files: continue
        rel = os.path.relpath(root, base); pieces = rel.split(os.sep)
        bad = "有误" in pieces
        name = "__".join(x for x in pieces if x != "有误") + ".npz"
        target = os.path.join(shadow, session + ("_有误" if bad else ""), name)
        os.makedirs(os.path.dirname(target), exist_ok=True); shutil.copy2(os.path.join(root, "shadow.npz"), target)


def _batch_module():
    path = os.path.join(ROOT, "recon", "batch.py")
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("auto_batch", path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


def rebuild_csv(sim, session):
    """Replace batch's skipped-only CSV with durable per-take results."""
    batch = _batch_module(); rows = []
    base = os.path.join(sim, session)
    for root, _, files in os.walk(base):
        if "summary.json" not in files: continue
        try: value = json.load(open(os.path.join(root, "summary.json")))
        except ValueError: continue
        value.setdefault("take id", os.path.relpath(root, sim)); rows.append(batch._row(value))
    os.makedirs(sim, exist_ok=True)
    with open(os.path.join(sim, session + "_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=batch.COLUMNS); w.writeheader(); w.writerows(sorted(rows, key=lambda x: x["take id"]))


def _alerts(sim, session):
    found, f1 = [], []
    base = os.path.join(sim, session)
    for root, _, files in os.walk(base):
        if "summary.json" not in files: continue
        try: x = json.load(open(os.path.join(root, "summary.json")))
        except ValueError: continue
        if x.get("status") in ("failed", "timeout"): found.append(f"{session}: take {x.get('take id', root)} {x['status']}")
        value = x.get("per_note_f1_physical", x.get("physical_f1"))
        if isinstance(value, (int, float)): f1.append(value)
    if f1:
        import numpy as np
        if float(np.median(f1)) < .90: found.append(f"{session}: physical per-note F1 median {float(np.median(f1)):.3f} < 0.90")
    return found


def cycle(data, kp, sim, shadow, calib_dir, python=sys.executable, workers=14, gpus=("0",), report=".", dry_run=False,
          min_age_min=20, sessions=None, runner=None, many_runner=None, kp_python=None):
    runner = run if runner is None else runner
    many_runner = run_many if many_runner is None and runner is run else many_runner
    os.makedirs(report, exist_ok=True); lock_path = os.path.join(report, "driver.lock")
    started = time.time()
    lock = open(lock_path, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("busy"); lock.close(); return {"busy": True}
    actions, alerts, attempted, incomplete = [], [], set(), set()

    def record(s, step, rc):
        actions.append({"session": s, "step": step, "rc": rc})

    def report_one(s, env):
        cmd = [python, os.path.join(ROOT, "recon", "session_readme.py"), sim, s, "--shadow_root", shadow, "--data", data]
        rc = 0 if dry_run else runner(cmd, os.path.join(ROOT, "recon"), env)
        print(" ".join(cmd)); record(s, "report", rc)
        if rc: alerts.append(f"{s}: report returned {rc}")

    try:
        while True:
            rows = scan(data, kp, sim, calib_dir, min_age_s=min_age_min * 60)
            if sessions: rows = [x for x in rows if x["session"] in sessions]
            changed = False
            for row in rows:
                s, step = row["session"], row["next"]
                if step in ("wait", "done"): continue
                if (s, step) in attempted:
                    key = (s, step)
                    if key not in incomplete:
                        count = len(row["kp_missing"] if step == "kp" else row["sim_missing"] if step == "convert" else [step])
                        alerts.append(f"{s}: {step} still incomplete after running ({count} items)")
                        incomplete.add(key)
                    continue
                env = dict(os.environ)
                attempted.add((s, step))
                if step == "kp":
                    jobs = []
                    for i, gpu in enumerate(gpus):
                        cmd = [kp_python or python, os.path.join(ROOT, "vision", "kp_batch.py"), data, kp, "--shard", str(i), "--nshard", str(len(gpus)), "--device", "cuda", "--threads", "2", "--sessions", s]
                        job_env = dict(env); job_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                        jobs.append((cmd, os.path.join(ROOT, "vision"), job_env))
                    rcs = [0] * len(jobs) if dry_run else (many_runner(jobs) if many_runner else [runner(*job) for job in jobs])
                    for (cmd, _, _), rc in zip(jobs, rcs):
                        print(" ".join(cmd)); record(s, "kp", rc)
                        if rc: alerts.append(f"{s}: kp returned {rc}")
                elif step == "calib":
                    if not row["ref_calib"]: alerts.append(f"{s}: no reference calibration"); continue
                    out = os.path.join(report, s + ".calib.json"); vis = os.path.join(report, "calib_vis", s)
                    if os.path.isfile(out) and os.path.getmtime(out) > _newest(os.path.join(data, s)):
                        continue        # gate already failed on these files and was alerted; a human decides
                    cmd = [python, os.path.join(ROOT, "calib", "session_calib.py"), data, s, row["ref_calib"], out, "--vis_dir", vis, "--cams", *row["cams"]]
                    rc = 0 if dry_run else runner(cmd, os.path.join(ROOT, "calib"), env); print(" ".join(cmd)); record(s, step, rc)
                    if rc: alerts.append(f"{s}: calib returned {rc}"); continue
                    ok, detail = _gate(out)
                    if not ok: alerts.append(f"{s}: calib gate failed {detail}"); continue
                    os.makedirs(calib_dir, exist_ok=True); shutil.copy2(out, os.path.join(calib_dir, s + ".json"))
                    # takes where a camera sat elsewhere: own calibration or camera dropped (<s>.takes.json for batch.py)
                    cmd = [python, os.path.join(ROOT, "calib", "take_check.py"), data, s, os.path.join(calib_dir, s + ".json"),
                           os.path.join(report, s + ".take_check.tsv"), "--workers", str(workers),
                           "--overrides", os.path.join(calib_dir, s + ".takes.json")]
                    rc = 0 if dry_run else runner(cmd, os.path.join(ROOT, "calib"), env); print(" ".join(cmd)); record(s, "take_check", rc)
                    if rc: alerts.append(f"{s}: take_check returned {rc}")
                elif step == "convert":
                    cmd = [python, os.path.join(ROOT, "recon", "batch.py"), "--data", data, "--kp", kp, "--out", sim, "--session", s, "--workers", str(workers), "--timeout", "5400", "--only-missing", "--calib_dir", calib_dir]
                    rc = 0 if dry_run else runner(cmd, os.path.join(ROOT, "recon"), env); print(" ".join(cmd)); record(s, step, rc)
                    if rc: alerts.append(f"{s}: convert returned {rc}"); continue
                    _mirror(sim, shadow, s); rebuild_csv(sim, s); alerts.extend(_alerts(sim, s))
                    # Failed takes still deserve their session README.
                    after = scan(data, kp, sim, calib_dir, min_age_s=min_age_min * 60)
                    current = next((x for x in after if x["session"] == s), None)
                    if current and current["sim_missing"]:
                        report_one(s, env)
                else:
                    report_one(s, env)
                changed = True; break
            if dry_run or not changed: break
        rows = scan(data, kp, sim, calib_dir, min_age_s=min_age_min * 60)
        if sessions: rows = [x for x in rows if x["session"] in sessions]
        status = {"started_at": started, "finished_at": time.time(), "scan": rows, "actions": actions, "alerts": alerts}
        with open(os.path.join(report, "status.json"), "w") as f: json.dump(status, f, ensure_ascii=False, indent=2)
        if alerts:
            with open(os.path.join(report, "alerts.txt"), "a", encoding="utf-8") as f: f.write("\n".join(alerts) + "\n")
        return status
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()


def main():
    p = argparse.ArgumentParser()
    for name in ("data", "kp", "sim", "shadow", "calib_dir", "python", "report"): p.add_argument("--" + name, required=True)
    p.add_argument("--workers", type=int, default=14); p.add_argument("--gpus", default="0"); p.add_argument("--dry_run", action="store_true")
    p.add_argument("--min_age_min", type=float, default=20); p.add_argument("--sessions", nargs="*")
    p.add_argument("--kp_python", help="python (or wrapper script) with GPU onnxruntime for kp_batch; default --python")
    a = p.parse_args(); cycle(a.data, a.kp, a.sim, a.shadow, a.calib_dir, a.python, a.workers, tuple(a.gpus.split(",")), a.report, a.dry_run, a.min_age_min, a.sessions, kp_python=a.kp_python)


if __name__ == "__main__": main()
