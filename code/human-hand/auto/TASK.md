# Task: automatic "new recordings → simulation data" driver

Write only inside this folder (`human-hand/auto/`). Read anything in `human-hand/` (recon/, calib/, vision/) to
understand the existing tools; do not change them. Python 3.10, standard library + numpy only (no new dependencies).
Code comments in English, short. Deliverables: `auto/scan.py`, `auto/driver.py`, `auto/test_auto.py`, `auto/README.md`
(Chinese, a few lines: what it does, how to start it, where reports go).

## Background (how one session is converted today, by hand)
Data root `D/<session>/[<player>/][有误/]<take>/` holds per take: `*.mid`, camera videos `CAM_<n>.avi|.mp4`, a mic wav,
sometimes `meta.json` (sessions from 20261202 on; .mp4). Session names are dates `2026MMDD`; other folder names are ignored.
1. 2D keypoints (GPU): `vision/kp_batch.py <D> <K> --shard i --nshard n --device cuda --threads 2` → `K/<take id>/CAM_x.npz`.
   It currently only knows the sessions hard-coded in `CAMS`/`NEW`; the driver passes the cameras/sessions it wants
   through the new options described below (you may NOT edit kp_batch.py; I will add `--sessions S1 S2` and make unknown
   sessions default to CAM_1/3/5 myself — assume exactly that interface).
2. Calibration: `cd calib && python session_calib.py <D> <session> <ref.json> <out.json> --vis_dir <dir> --cams CAM_1 CAM_3 CAM_5`.
   Gate: every cam dark_ok >= 0.95 and bright_ok >= 0.85 (hands cover white keys), max corner_shift_px over `per_take` <= 5. Pass → copy to
   `calib/sessions/<session>.json`. ref = the nearest EARLIER session that already has `calib/sessions/<s>.json` and the
   same format (format = "meta" if its takes have meta.json, else "avi"); if none earlier, the nearest later one.
3. Convert: `cd recon && python batch.py --data D --kp K --out S --session <s> --workers W --timeout 5400 --only-missing`.
   Note `--only-missing` rewrites `S/<s>_summary.csv` with "skipped" rows for takes done earlier — the driver must then
   rebuild that csv from every take's `summary.json` (use `batch.COLUMNS` and `batch._row`, importing recon/batch.py).
4. Shadow mirror: every `S/<s>/**/shadow.npz` → `SH/<s>/<rel>.npz` (rel = take path inside the session with "有误/"
   removed and "/" → "__"), takes under a 有误 folder go to `SH/<s>_有误/` instead. Same as now in the jobs.
5. `cd recon && python session_readme.py S <s> --shadow_root SH` (README, posture columns, posture.tsv).

## scan.py — pure function, no side effects
`scan(data_root, kp_root, sim_root, calib_dir, now=None, min_age_s=1200) -> list[dict]`, one dict per session, sorted:
- `session`, `format` ("meta"|"avi"), `takes` (list of take ids relative to data_root, e.g. "20261105/哈农_..."),
- `stable` (bool): no file under the session changed within min_age_s AND every take has a .mid and the session's cams,
- `cams`: cams from `calib_dir/<s>.json` if it exists, else ["CAM_1","CAM_3","CAM_5"],
- `kp_missing`: videos (paths relative to data_root) of those cams with no `K/<take>/CAM_x.npz` or with an npz older than the video,
- `calib`: "ok" if `calib_dir/<s>.json` exists else "missing"; `ref_calib`: path chosen by the rule above or None,
- `sim_missing`: take ids lacking any of summary.json / sim_data.npz / shadow.npz under `S/<take id>/`,
- `next`: first needed step in order "wait" (not stable) | "kp" | "calib" | "convert" | "report" (sim done but
  `S/<s>/README.md` missing or older than the newest summary.json) | "done".
CLI: `python auto/scan.py --data D --kp K --sim S --calib_dir C [--json]` prints a table (or json).

## driver.py — one cycle, idempotent, safe to run every N minutes from cron/loop
`python auto/driver.py --data D --kp K --sim S --shadow SH --calib_dir C --python PY --workers 14 --gpus 3,4,5,6,7
 --report R [--dry_run] [--min_age_min 20] [--sessions ...]`
- Takes an exclusive lock `R/driver.lock` (fcntl); if held, print "busy" and exit 0.
- For each session from scan, runs steps until "done" or a failure, in order kp → calib → convert → report; re-scans
  after each step. kp: one kp_batch process per GPU (CUDA_VISIBLE_DEVICES=g, --shard i --nshard len(gpus) --sessions <s>),
  wait for all. calib gate failure → alert, skip this session's later steps (do not convert with a bad calibration).
- All commands go through one injectable `run(cmd: list[str], cwd: str, env: dict) -> int` so tests can fake them;
  `--dry_run` prints the commands instead of running.
- Writes `R/status.json` (scan result + what this cycle did + timestamps) and appends to `R/alerts.txt` one line per
  problem: calib gate failed (with the numbers), a step returned non-zero, a session's physical per-note F1 median
  < 0.90, any take with status failed/timeout. Exit code 0 even with alerts (alerts are for a human).
- Never deletes anything except its own temp files.

## Acceptance (I will run `python -m pytest -q auto/test_auto.py` and read the diff)
Tests build fake trees in tmp_path (empty files, os.utime for times, tiny json files); no GPU, no real videos. Cover:
1. scan: a session with a file changed 1 min ago → stable False, next "wait"; old files → stable True.
2. a take missing CAM_3 → session not stable; an extra non-date folder is ignored.
3. kp_missing includes a video whose npz is older than the video; next == "kp".
4. ref_calib: avi session picks the nearest earlier avi session with calib, a meta session picks the nearest meta one.
5. driver with a fake runner: from nothing to done, the commands are issued in order kp(×len(gpus)) → calib → convert
   → readme, and the fake runner creates the files each step would; a second cycle issues no commands.
6. calib gate failure (fake out.json with dark_ok 0.8) → alert line written, no batch.py command issued, calib not copied.
7. the summary csv is rebuilt from summary.json files (a "skipped" row is replaced by the real metrics).
8. shadow mirror naming, including a 有误 take and a player subfolder.
9. lock: a second driver while the lock is held exits 0 with "busy".
Keep it compact: no classes unless needed, no config files, no logging framework.
