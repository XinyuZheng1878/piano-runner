"""2D keypoints for many videos with one loaded model (GPU or CPU). Skips videos whose output already exists.

usage: python kp_batch.py <data_root> <out_root> --shard i --nshard k [--device cuda] [--mode performance]
Finds the calibrated cameras of every take: 20261024 -> CAM_3/4/5 (.avi); every other session -> CAM_1/3/5 (.avi / .mp4).
--sessions limits it to some session folders; by default every date-named folder is done.
Output: <out_root>/<take path relative to data_root>/CAM_x.npz (same content as kp2d.py).
"""
import argparse, glob, os, re, sys, time
import numpy as np
import cv2

NEW = ["20261105", "20261109", "20261111", "20261112", "20261119", "20261123", "20261125", "20261126", "20261203"]
CAMS = {"20261202": ["CAM_1", "CAM_3", "CAM_5"], "20261024": ["CAM_3", "CAM_4", "CAM_5"],
        **{s: ["CAM_1", "CAM_3", "CAM_5"] for s in NEW}}       # same rig as 20261202 from 20261105 on


def cams_of(session):
    return CAMS.get(session, ["CAM_1", "CAM_3", "CAM_5"])       # every new session so far uses the 20261202 rig


def jobs(root, sessions=None):
    """Videos of the calibrated cameras.  sessions: list of session folders; default: the known ones plus every
    date-named folder (2026MMDD) under root."""
    if sessions is None:
        found = [d for d in sorted(os.listdir(root)) if re.fullmatch(r"20\d{6}", d) and os.path.isdir(os.path.join(root, d))]
        sessions = list(dict.fromkeys(list(CAMS) + found))
    out = []
    for sess in sessions:
        cams = cams_of(sess)
        for f in sorted(glob.glob(os.path.join(root, sess, "**", "CAM_*.*"), recursive=True)):
            name = os.path.splitext(os.path.basename(f))[0]
            if name in cams and f.lower().endswith((".mp4", ".avi")):
                out.append(f)
    return out


def needs(video, out, min_age_s=1200, now=None):
    """Keypoints wanted for this video: the upload looks finished (unchanged for min_age_s) and there is no output
    yet, or the output is older than the video (made from a partly uploaded file)."""
    now = time.time() if now is None else now
    vt = os.path.getmtime(video)
    if now - vt < min_age_s:
        return False
    return not os.path.exists(out) or os.path.getmtime(out) < vt


def run_video(model, path, out):
    v = cv2.VideoCapture(path); n = int(v.get(7)) or 100000
    K = np.zeros((n, 133, 2), np.float32); S = np.zeros((n, 133), np.float32); i = 0
    while i < n:
        ok, fr = v.read()
        if not ok:
            break
        kp, sc = model(fr)
        if len(kp):
            j = int(np.argmax(sc[:, 91:].mean(1)))
            K[i], S[i] = kp[j], sc[j]
        i += 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", kp=K[:i], score=S[:i]); os.replace(out + ".tmp.npz", out)
    return i, float(S[:i, 91:].mean()) if i else 0.0


def load_model(mode, device):
    """rtmlib downloads its model files on first use; several processes starting together on one machine corrupt
    them.  One process at a time per machine (file lock); a corrupt download is deleted and fetched again."""
    import fcntl
    from rtmlib import Wholebody
    with open("/tmp/rtmlib_model.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for attempt in range(3):
            try:
                return Wholebody(mode=mode, backend="onnxruntime", device=device, to_openpose=False)
            except Exception as e:
                print("model load failed, re-downloading:", type(e).__name__, e, flush=True)
                for f in glob.glob(os.path.expanduser("~/.cache/rtmlib/hub/checkpoints/*")):
                    os.remove(f)
        raise RuntimeError("model could not be loaded")


def claim(out, stale_h=3.0):
    """Several processes / machines share one video list: a video is taken by creating <out>.lock first (it holds
    "host pid").  A lock is taken over when its process is gone (same host), when it is an old-format empty lock
    older than 30 min, or when it is older than stale_h hours."""
    import socket
    lock = out + ".lock"; os.makedirs(os.path.dirname(out), exist_ok=True); me = f"{socket.gethostname()} {os.getpid()}"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd); return True
    except FileExistsError:
        try:
            owner = open(lock).read().split(); age = time.time() - os.path.getmtime(lock)
        except OSError:
            return False
        dead = len(owner) == 2 and owner[0] == socket.gethostname() and not os.path.exists(f"/proc/{owner[1]}")
        if dead or (not owner and age > 1800) or age > stale_h * 3600:
            open(lock, "w").write(me); return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out_root")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--mode", default="performance")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reverse", action="store_true", help="work from the end of the list (a second machine can start from the other end)")
    ap.add_argument("--sessions", nargs="+", default=None, help="only these session folders (default: all date folders)")
    ap.add_argument("--min_age_min", type=float, default=20, help="skip videos changed in the last N minutes (still uploading)")
    a = ap.parse_args()
    import onnxruntime as _ort       # cap CPU threads of every session (OMP_NUM_THREADS does not limit onnxruntime)
    _IS = _ort.InferenceSession

    def _capped(*args, **kw):
        args = list(args)
        so = kw.get("sess_options") or (args[1] if len(args) > 1 else None) or _ort.SessionOptions()
        so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
        if len(args) > 1:
            args[1] = so
        else:
            kw["sess_options"] = so
        return _IS(*args, **kw)
    _ort.InferenceSession = _capped
    if a.device == "cuda":
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()          # CUDA / cuDNN from the nvidia-* wheels
        assert "CUDAExecutionProvider" in ort.get_available_providers(), ort.get_available_providers()
    model = load_model(a.mode, a.device)
    if a.device == "cuda":     # onnxruntime silently falls back to CPU when CUDA libraries are missing
        sess = getattr(model.pose_model, "session", None)
        used = sess.get_providers() if sess is not None else ["unknown"]
        print("providers", used, flush=True)
        assert used[0] in ("CUDAExecutionProvider", "unknown"), used
    todo = jobs(a.root, a.sessions)[a.shard::a.nshard]
    if a.reverse:
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    print(f"shard {a.shard}/{a.nshard}: {len(todo)} videos", flush=True)
    for f in todo:
        rel = os.path.relpath(f, a.root); out = os.path.join(a.out_root, os.path.splitext(rel)[0] + ".npz")
        if not needs(f, out, a.min_age_min * 60) or not claim(out):
            continue
        t = time.time()
        try:
            n, s = run_video(model, f, out)
            print(f"{rel}\t{n} frames\t{n / (time.time() - t):.1f} fps\thand score {s:.2f}", flush=True)
        except Exception as e:      # one bad file must not stop the shard
            print(f"{rel}\tERROR {e}", flush=True)
        finally:
            if os.path.exists(out + ".lock"):
                os.remove(out + ".lock")


if __name__ == "__main__":
    main()
