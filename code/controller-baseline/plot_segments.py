"""One example segment per category as a piano roll with the PIG finger numbers (right hand blue, left orange).

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/plot_segments.py
"""
import json, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import segments as S
from robopianist import music

font_manager.fontManager.addfont("/System/Library/Fonts/Hiragino Sans GB.ttc")
plt.rcParams["font.family"] = "Hiragino Sans GB"
NAME = {"single": "单指（手不动，一次一个音）", "chord": "和弦（手不动，几根手指同时按）",
        "shift": "换把位（一次一个音，手要移动）", "chord+shift": "和弦加换把位（同时发生）"}
d = json.load(open("controller-baseline/out/segments.json"))
rng = random.Random(1)
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, cat in zip(axes.flat, S.CATS):
    pool = [s for s in d["train_segments"] if s["category"] == cat and 6 <= s["n_notes"] <= 18]
    s = rng.choice(pool)
    notes, _ = S.notes_of(str(music._PIG_DIR / s["file"]))
    win = [n for n in notes if s["t0"] <= n[2] < s["t1"]]
    for p, f, a, b in win:
        c = "#3b6fd8" if f < 5 else "#e08a2c"
        ax.barh(p, min(b, s["t1"]) - a, left=a - s["t0"], height=0.8, color=c, alpha=0.85)
        ax.text(a - s["t0"] + 0.01, p, str(f % 5 + 1), va="center", fontsize=8, color="white", weight="bold")
    ax.set_title(f"{NAME[cat]}\n{s['file'].replace('.proto','')}  {s['t0']:.0f}–{s['t1']:.0f} s  (右手:{s['rh']} / 左手:{s['lh']})", fontsize=10)
    ax.set_xlim(0, S.WINDOW); ax.set_xlabel("秒"); ax.set_ylabel("音高（MIDI）")
fig.suptitle("PIG 片段示例：蓝 = 右手，橙 = 左手，数字 = 指法（1 拇指 … 5 小指）", fontsize=12)
fig.tight_layout(); fig.savefig("controller-baseline/out/segment_examples.png", dpi=110)
print("ok")
