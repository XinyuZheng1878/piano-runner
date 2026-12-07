"""Run all reconstructable takes in a session, isolating every take's failure."""
import argparse
import csv
import glob
import importlib
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import run_take

# Deliberately not imported here: this module is usable without controller-baseline.
to_shadow = None

COLUMNS = ["take id", "status", "reason", "frames", "ok_left", "ok_right",
           "reproj_px_median", "ik_err_mm_median", "move_mm_median",
           "heldout_abs_dy_mm", "heldout_abs_dz_mm", "kinematic_f1", "physical_f1",
           "shadow rows", "shadow fingertip_on_key_frac", "seconds"]


class TakeTimeout(Exception):
    pass


def _limit_threads():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"


def discover(data_root, session):
    """Return (relative-id, directory), including nested takes, in stable order."""
    base = os.path.join(data_root, session)
    found = []
    for root, dirs, files in os.walk(base):
        dirs.sort()
        if any(f.lower().endswith(".mid") for f in files):
            found.append((os.path.relpath(root, data_root), root))
    return sorted(found)


def _write_summary(path, result):
    def safe(x):
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, dict):
            return {str(k): safe(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [safe(v) for v in x]
        return x
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "summary.json"), "w") as f:
        json.dump(safe(result), f, indent=1, allow_nan=False)


def _skip(take_id, out_dir, reason, seconds=0.0):
    r = {"take id": take_id, "status": "skipped", "reason": reason, "seconds": seconds}
    _write_summary(out_dir, r)
    return r


def export_sim_data(out_dir, take_dir, cam):
    import export
    export.export(out_dir, take_dir, cam)


def _shadow_module():
    global to_shadow
    if to_shadow is None:
        to_shadow = importlib.import_module("to_shadow")
    return to_shadow


def _one(job):
    """Pool worker. The alarm is per worker task; maxtasksperchild prevents leaked simulator state."""
    _limit_threads()
    take_id, take_dir, kp_dir, out_dir, calib_path, cams, timeout = job
    started = time.monotonic()

    def expired(*_):
        raise TakeTimeout("per-take timeout")

    if timeout and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        human = run_take.run(calib_path, take_dir, kp_dir, out_dir, cams=cams, render=False)
        result = dict(human)
        result.update({"take id": take_id, "status": "ok", "reason": ""})
        export_sim_data(out_dir, take_dir, cams[0])        # sim_data.npz: the take as simulation data
        try:
            shadow = _shadow_module()
            out, ctx = shadow.convert(os.path.join(out_dir, "tri.npz"), take_dir, cam=cams[0])
            import numpy as np
            np.savez_compressed(os.path.join(out_dir, "shadow.npz"), **out)
            check = shadow.check(out, ctx)
            check["rows"] = int(len(out["ep"]))
            with open(os.path.join(out_dir, "shadow_check.json"), "w") as f:
                json.dump(check, f, indent=1)
            result["shadow"] = dict(status="ok", **check)
        except (ImportError, ModuleNotFoundError) as e:
            # The human reconstruction is still a useful result on nodes without seg_env.
            result["shadow"] = {"status": "unavailable", "reason": str(e)}
        except TakeTimeout:
            raise
        except Exception as e:
            result["shadow"] = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
        result["seconds"] = time.monotonic() - started
        _write_summary(out_dir, result)
        return result
    except TakeTimeout as e:
        result = {"take id": take_id, "status": "timeout", "reason": str(e), "seconds": time.monotonic() - started}
        _write_summary(out_dir, result)
        return result
    except Exception as e:
        result = {"take id": take_id, "status": "failed", "reason": f"{type(e).__name__}: {e}",
                  "seconds": time.monotonic() - started}
        _write_summary(out_dir, result)
        return result
    finally:
        if timeout and hasattr(signal, "SIGALRM"):
            signal.setitimer(signal.ITIMER_REAL, 0)


def _row(result):
    s = result.get("shadow", {})
    values = {"take id": result.get("take id", ""), "status": result.get("status", ""),
              "reason": result.get("reason", ""), "frames": result.get("frames", ""),
              "ok_left": result.get("ok_left", ""), "ok_right": result.get("ok_right", ""),
              "reproj_px_median": result.get("reproj_px_median", result.get("err_median_px", "")),
              "ik_err_mm_median": result.get("ik_err_mm_median", ""), "move_mm_median": result.get("move_mm_median", ""),
              "heldout_abs_dy_mm": result.get("heldout_abs_dy_mm", ""),
              "heldout_abs_dz_mm": result.get("heldout_abs_dz_mm", ""), "kinematic_f1": result.get("kinematic_f1", ""),
              "physical_f1": result.get("physical_f1", ""), "shadow rows": s.get("rows", ""),
              "shadow fingertip_on_key_frac": s.get("fingertip_on_key_frac", ""), "seconds": result.get("seconds", "")}
    return values


def load_overrides(calib_dir, session):
    """<calib_dir>/<session>.takes.json (calib/take_check.py): {take id: {cam: calibration | null}} for takes where a
    camera sat elsewhere than in the session calibration.  A calibration replaces the session one for that take;
    null drops the camera for that take."""
    p = os.path.join(calib_dir, f"{session}.takes.json")
    return json.load(open(p))["takes"] if os.path.exists(p) else {}


def write_take_calib(session_calib, ov, out_dir):
    cal = json.loads(json.dumps(session_calib))
    for c, v in ov.items():
        if v is not None and c in cal["cams"]:
            cal["cams"][c] = v
    os.makedirs(out_dir, exist_ok=True); p = os.path.join(out_dir, "calib_take.json")
    json.dump(cal, open(p, "w"), indent=1)
    return p


def run_batch(data_root, kp_root, out_root, session, workers=8, shard=0, nshard=1,
              only_missing=False, timeout=1800, calib_dir=None, redo_overrides=False):
    if not (0 <= shard < nshard):
        raise ValueError("shard must satisfy 0 <= shard < nshard")
    calib_dir = calib_dir or os.path.join(os.path.dirname(__file__), "..", "calib", "sessions")
    calib_path = os.path.join(calib_dir, f"{session}.json")
    with open(calib_path) as f:
        session_calib = json.load(f)
    calibrated = set(session_calib["cams"])
    overrides = load_overrides(calib_dir, session)
    results, jobs = [], []
    for number, (take_id, take_dir) in enumerate(discover(data_root, session)):
        if number % nshard != shard:
            continue
        out_dir = os.path.join(out_root, take_id)
        ov = overrides.get(take_id)
        if only_missing and not (redo_overrides and ov) and os.path.exists(os.path.join(out_dir, "summary.json")) and os.path.exists(os.path.join(out_dir, "shadow.npz")) and os.path.exists(os.path.join(out_dir, "sim_data.npz")):
            results.append({"take id": take_id, "status": "skipped", "reason": "already complete"})
            continue
        mids = sorted(glob.glob(os.path.join(take_dir, "*.mid")))
        if not mids:
            results.append(_skip(take_id, out_dir, "no .mid")); continue
        kp_dir = os.path.join(kp_root, take_id)
        cams = sorted(c for c in calibrated if os.path.exists(os.path.join(kp_dir, f"{c}.npz")))
        take_calib = calib_path
        if ov:
            kept = [c for c in cams if ov.get(c, "keep") is not None]      # None: camera unusable in this take
            if len(kept) < 2:                                              # too few left: keep the session calibration
                ov = {c: v for c, v in ov.items() if v is not None}
            else:
                cams = kept
            take_calib = write_take_calib(session_calib, ov, out_dir)
        if len(cams) < 2:
            results.append(_skip(take_id, out_dir, "fewer than 2 calibrated cameras with kp")); continue
        jobs.append((take_id, take_dir, kp_dir, out_dir, take_calib, cams, timeout))
    if jobs:
        # fork makes the worker entrypoint import-free and lets tests replace the expensive stages.
        # Linux is the deployment target; macOS also supports fork for this CLI workload.
        with mp.get_context("fork").Pool(processes=workers, initializer=_limit_threads, maxtasksperchild=1) as pool:
            results.extend(pool.imap_unordered(_one, jobs))
    results.sort(key=lambda r: r["take id"])
    os.makedirs(out_root, exist_ok=True)
    csv_path = os.path.join(out_root, f"{session}_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader(); writer.writerows(_row(r) for r in results)
    totals = {s: sum(r["status"] == s for r in results) for s in ("ok", "skipped", "failed", "timeout")}
    print("takes={total} ok={ok} skipped={skipped} failed={failed} timeout={timeout}".format(total=len(results), **totals), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--kp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--session", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--only-missing", action="store_true"); ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--calib_dir", default=None, help="folder of <session>.json (default: calib/sessions in this repo)")
    ap.add_argument("--redo_overrides", action="store_true", help="with --only-missing: redo takes listed in <session>.takes.json")
    a = ap.parse_args()
    run_batch(a.data, a.kp, a.out, a.session, a.workers, a.shard, a.nshard, a.only_missing, a.timeout, a.calib_dir, a.redo_overrides)


if __name__ == "__main__":
    main()
