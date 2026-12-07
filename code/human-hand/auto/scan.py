"""Find recording sessions that need conversion.  This module only reads."""
import argparse
import json
import os
import re
import time

DEFAULT_CAMS = ["CAM_1", "CAM_3", "CAM_5"]


def _cams(path):
    try:
        value = json.load(open(path, encoding="utf-8")).get("cams", DEFAULT_CAMS)
        return sorted(value) if isinstance(value, dict) else list(value)
    except (OSError, ValueError):
        return list(DEFAULT_CAMS)


def _takes(data_root, session):
    result = []
    base = os.path.join(data_root, session)
    for root, dirs, files in os.walk(base):
        dirs.sort()
        if any(x.lower().endswith(".mid") for x in files):
            result.append((os.path.relpath(root, data_root), root))
    return sorted(result)


def _gave_up(summary):
    """A take that failed, timed out or was skipped has been tried; it is reported, not retried every cycle."""
    try:
        return json.load(open(summary, encoding="utf-8")).get("status") in ("failed", "timeout", "skipped")
    except (OSError, ValueError):
        return False


def _video(take, cam):
    for ext in (".avi", ".mp4"):
        path = os.path.join(take, cam + ext)
        if os.path.isfile(path):
            return path
    return None


def _format(takes):
    return "meta" if takes and all(os.path.isfile(os.path.join(p, "meta.json")) for _, p in takes) else "avi"


def _ref(session, fmt, infos, calib_dir):
    eligible = [x["session"] for x in infos if x["format"] == fmt and
                os.path.isfile(os.path.join(calib_dir, x["session"] + ".json")) and x["session"] != session]
    earlier = [s for s in eligible if s < session]
    choice = max(earlier) if earlier else (min((s for s in eligible if s > session), default=None))
    return os.path.join(calib_dir, choice + ".json") if choice else None


def scan(data_root, kp_root, sim_root, calib_dir, now=None, min_age_s=1200):
    """Return date-named sessions and their first required operation."""
    now = time.time() if now is None else now
    sessions = [x for x in sorted(os.listdir(data_root)) if re.fullmatch(r"20\d{6}", x)
                and os.path.isdir(os.path.join(data_root, x))]
    infos = []
    for session in sessions:
        takes = _takes(data_root, session)
        infos.append({"session": session, "format": _format(takes), "_takes": takes})
    for info in infos:
        session, takes = info["session"], info.pop("_takes")
        calib_path = os.path.join(calib_dir, session + ".json")
        cams = _cams(calib_path) if os.path.isfile(calib_path) else list(DEFAULT_CAMS)
        files, missing = [], []
        complete_inputs = bool(takes)
        for take_id, take in takes:
            mids = [x for x in os.listdir(take) if x.lower().endswith(".mid")]
            complete_inputs &= bool(mids)
            for cam in cams:
                video = _video(take, cam)
                complete_inputs &= video is not None
                if video:
                    files.append(video)
                    out = os.path.join(kp_root, take_id, cam + ".npz")
                    if not os.path.isfile(out) or os.path.getmtime(out) < os.path.getmtime(video):
                        missing.append(os.path.relpath(video, data_root))
            for name in os.listdir(take):
                path = os.path.join(take, name)
                if os.path.isfile(path): files.append(path)
        # Include incidental files in the stability check, not only required inputs.
        base = os.path.join(data_root, session)
        for root, _, names in os.walk(base):
            files.extend(os.path.join(root, n) for n in names)
        stable = complete_inputs and all(now - os.path.getmtime(p) >= min_age_s for p in set(files))
        sim_missing = []
        summaries = []
        for take_id, _ in takes:
            out = os.path.join(sim_root, take_id)
            want = [os.path.join(out, x) for x in ("summary.json", "sim_data.npz", "shadow.npz")]
            if not all(os.path.isfile(x) for x in want) and not _gave_up(want[0]): sim_missing.append(take_id)
            if os.path.isfile(want[0]): summaries.append(want[0])
        readme = os.path.join(sim_root, session, "README.md")
        stale_report = bool(summaries) and (not os.path.isfile(readme) or
                         os.path.getmtime(readme) < max(os.path.getmtime(x) for x in summaries))
        info.update(takes=[x[0] for x in takes], stable=stable, cams=cams, kp_missing=sorted(missing),
                    calib="ok" if os.path.isfile(calib_path) else "missing", sim_missing=sim_missing,
                    ref_calib=None)
        info["next"] = ("wait" if not stable else "kp" if missing else "calib" if info["calib"] == "missing" else
                        "convert" if sim_missing else "report" if stale_report else "done")
    for info in infos:
        info["ref_calib"] = _ref(info["session"], info["format"], infos, calib_dir)
    return infos


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--kp", required=True)
    p.add_argument("--sim", required=True); p.add_argument("--calib_dir", required=True); p.add_argument("--json", action="store_true")
    a = p.parse_args(); rows = scan(a.data, a.kp, a.sim, a.calib_dir)
    if a.json: print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print("session     stable next     takes kp_missing calib")
        for r in rows: print(f"{r['session']}  {str(r['stable']):5}  {r['next']:7}  {len(r['takes']):5} {len(r['kp_missing']):10} {r['calib']}")


if __name__ == "__main__": main()
