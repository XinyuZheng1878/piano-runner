"""Distil many clip specialists into one controller by behaviour cloning (supervised; uses the GPU if present).

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/train_bc.py \
           --demos <dir of *.npz> --clips controller-baseline/out/clips.json --out <run dir> \
           [--min-f1 0.6] [--epochs 50] [--hidden 1024,1024,1024] [--eval-clips 470,283] [--eval-unseen 20]
Only demos whose specialist reached --min-f1 (clean episodes) are used. Every --eval-every epochs the student
plays (a) up to 8 clips it was trained on and (b) --eval-unseen clips from pieces no specialist used, and the
frame F1 of each is written to <out>/progress.csv; the best student is saved as <out>/student.pt.
"""
import argparse, csv, glob, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import seg_env as E

WEIGHTS = {"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0}


class Student(nn.Module):
    def __init__(self, n_in, n_out, hidden):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]; d = h
        self.body = nn.Sequential(*layers); self.head = nn.Linear(d, n_out)
        self.register_buffer("mu", torch.zeros(n_in)); self.register_buffer("sd", torch.ones(n_in))

    def forward(self, x):
        return torch.tanh(self.head(self.body((x - self.mu) / self.sd)))


def play(student, clips, device):
    tp = fp = fn = 0; per = []
    for c in clips:
        env = E.make_seg_env([c], seed=11, weights=WEIGHTS, finger_ahead=True)
        obs, _ = env.reset(); task = E.inner_task(env); done = False; a = b = d = 0
        while not done:
            want = task._goal_state[0][:-1] > 0.5
            with torch.no_grad():
                act = student(torch.as_tensor(obs, device=device)[None]).cpu().numpy()[0]
            obs, r, te, tr, _ = env.step(act.astype(np.float32)); done = te or tr
            on = np.asarray(task.piano.activation, bool)
            a += int((on & want).sum()); b += int((on & ~want).sum()); d += int((~on & want).sum())
        env.close(); tp += a; fp += b; fn += d
        p, r = a / max(a + b, 1), a / max(a + d, 1); per.append(2 * p * r / max(p + r, 1e-9))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return round(2 * p * r / max(p + r, 1e-9), 4), [round(x, 3) for x in per]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-f1", type=float, default=0.6); ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", default="1024,1024,1024"); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-unseen", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips = json.load(open(a.clips))["clips"]
    O, A, used, skipped = [], [], [], []
    for f in sorted(glob.glob(f"{a.demos}/*.npz")):
        z = np.load(f)
        if float(z["f1_clean"]) < a.min_f1:
            skipped.append(int(z["clip"])); continue
        O.append(z["obs"]); A.append(z["act"]); used.append(int(z["clip"]))
    if not used:
        raise SystemExit(f"no specialist reached F1 {a.min_f1}; skipped {skipped}")
    O = torch.as_tensor(np.concatenate(O)); A = torch.as_tensor(np.concatenate(A))
    used_files = {clips[i]["file"] for i in used}
    unseen = [c for c in clips if c["file"] not in used_files]
    unseen = [unseen[i] for i in np.random.default_rng(0).choice(len(unseen), min(a.eval_unseen, len(unseen)), replace=False)]
    seen = [clips[i] for i in used[:8]]
    (out / "config.json").write_text(json.dumps(dict(vars(a), used=used, skipped=skipped, n_pairs=len(O)), indent=1))
    print(f"{len(used)} specialists, {len(O)} pairs, skipped {len(skipped)}; device {device}", flush=True)
    st = Student(O.shape[1], A.shape[1], [int(h) for h in a.hidden.split(",")]).to(device)
    st.mu.copy_(O.mean(0).to(device)); st.sd.copy_(O.std(0).clamp_min(1e-3).to(device))
    opt = torch.optim.AdamW(st.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Od, Ad = O.to(device), A.to(device); n = len(Od); best = -1; t0 = time.time()
    for ep in range(1, a.epochs + 1):
        st.train(); perm = torch.randperm(n, device=device); tot = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            loss = ((st(Od[idx]) - Ad[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        sched.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            st.eval()
            f_seen, per_seen = play(st, seen, device); f_unseen, per_unseen = play(st, unseen, device)
            row = dict(epoch=ep, minutes=round((time.time() - t0) / 60, 1), loss=round(tot / n, 5),
                       f1_seen=f_seen, f1_unseen=f_unseen)
            path = out / "progress.csv"; new = not path.exists()
            with open(path, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader() if new else None; w.writerow(row)
            print(row, "seen", per_seen, "unseen", per_unseen, flush=True)
            if f_unseen > best:
                best = f_unseen; torch.save(dict(state=st.state_dict(), hidden=a.hidden, n_in=O.shape[1], n_out=A.shape[1]), out / "student.pt")


if __name__ == "__main__":
    main()
