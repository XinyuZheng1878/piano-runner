"""README.md for one converted recording session: what is where, how timing was found, how accurate each take is.

usage: python session_readme.py <sim_root> <session> [--shadow_root DIR]
Writes <sim_root>/<session>/README.md (per-take field description: DATA_README.md next to this file).
"""
import argparse, glob, json, os
import numpy as np


def rows(sim_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(sim_dir, "**", "summary.json"), recursive=True)):
        s = json.load(open(f)); rel = os.path.relpath(os.path.dirname(f), sim_dir)
        out.append(dict(take=rel, status=s.get("status", "ok"), f1=s.get("per_note_f1_physical"), reason=s.get("reason", ""),
                        timing=s.get("timing", "meta"), bad="有误" in rel.split(os.sep)))
    return out


def text(session, R, shadow_root=None):
    ok = [r for r in R if r["f1"] is not None]
    def stats(rs):
        f = np.array([r["f1"] for r in rs])
        return f"{len(rs)} 段，弹对率中位数 {np.median(f):.3f}，≥0.95 的 {int((f >= 0.95).sum())} 段，<0.90 的 {int((f < 0.9).sum())} 段" if len(f) else "0 段"
    clean = [r for r in ok if not r["bad"]]; bad = [r for r in ok if r["bad"]]
    timing = sorted({r["timing"] for r in ok})
    L = [f"# {session} 录制 → 仿真数据", "",
         f"- 共 {len(R)} 段，成功 {len(ok)} 段，失败 {len(R) - len(ok)} 段。",
         f"- 正常段：{stats(clean)}。"]
    if bad:
        L.append(f"- 「有误」段（录制时标记有误）：{stats(bad)}。")
    L += ["- 弹对率 = 物理仿真里按响的音和 MIDI 逐音对比的 F1（1 = 全对）。",
          "- 时间对齐：" + ("录制自带 meta.json。" if timing == ["meta"] else
                        "这场没有 meta.json，帧率、三台相机的起始差、视频和 MIDI 的时间差都从数据里估出来（每段的 sync.json）。"),
          "", "## 文件在哪", "",
          f"- 每段一个文件夹：`human/sim/{session}/<演奏者>/<曲目>/`，里面的 sim_data.npz 是主文件，字段说明见 DATA_README.md。",
          f"- 汇总表：`human/sim/{session}_summary.csv`。",
          f"- Shadow 机器手版本：`human/shadow/{session}/<演奏者>__<曲目>.npz`" + (f"，有误段在 `human/shadow/{session}_有误/`。" if bad else "。"),
          "", "## 每段弹对率（从低到高）", "", "| 段 | 弹对率 | 备注 |", "|---|---|---|"]
    for r in sorted(R, key=lambda r: (r["f1"] is not None, r["f1"] or 0)):
        f1 = "" if r["f1"] is None else f"{r['f1']:.3f}"; note = (r["status"] + " " + r["reason"]).strip() if r["f1"] is None else ""
        L.append(f"| {r['take']} | {f1} | {note} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sim_root"); ap.add_argument("session"); a = ap.parse_args()
    d = os.path.join(a.sim_root, a.session); R = rows(d)
    open(os.path.join(d, "README.md"), "w").write(text(a.session, R))
    import shutil; shutil.copy(os.path.join(os.path.dirname(__file__), "DATA_README.md"), d)
    print(os.path.join(d, "README.md"), len(R))


if __name__ == "__main__":
    main()
