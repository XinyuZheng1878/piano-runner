"""README.md for one converted recording session: what is where, how timing was found, how accurate each take is.

usage: python session_readme.py <sim_root> <session> [--shadow_root DIR]
Writes <sim_root>/<session>/README.md (per-take field description: DATA_README.md next to this file), adds the columns
posture / posture_kind (posture.py) to <sim_root>/<session>_summary.csv and writes <shadow_root>/<session>[_有误]/posture.tsv.
"""
import argparse, csv, glob, json, os
import numpy as np
from posture import posture


def rows(sim_dir, data_dir=None):
    out = []
    for f in sorted(glob.glob(os.path.join(sim_dir, "**", "summary.json"), recursive=True)):
        s = json.load(open(f)); rel = os.path.relpath(os.path.dirname(f), sim_dir)
        out.append(dict(take=rel, status=s.get("status", "ok"), f1=s.get("per_note_f1_physical"), reason=s.get("reason", ""),
                        timing=s.get("timing", "meta"), bad="有误" in rel.split(os.sep)))
        out[-1]["posture"], out[-1]["kind"] = posture(rel, os.path.join(data_dir, rel) if data_dir else None)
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
    kinds = {k: [r for r in R if r["kind"] == k] for k in ("错误", "正确", "未标注")}
    if kinds["错误"] or kinds["正确"]:
        labels = sorted({r["posture"] for r in kinds["错误"]})
        L.append(f"- **手型**：这场有故意弹错手型的录制，这些不是示范动作，做模仿学习要先筛掉。错误手型 {len(kinds['错误'])} 段"
                 f"（{'、'.join(labels)}），正确手型 {len(kinds['正确'])} 段，名字里没写手型的 {len(kinds['未标注'])} 段。"
                 f"汇总表的 posture_kind 列、shadow 文件夹里的 posture.tsv 都标了每段属于哪种。")
    L += ["- 弹对率 = 物理仿真里按响的音和 MIDI 逐音对比的 F1（1 = 全对）。",
          "- 时间对齐：" + ("录制自带 meta.json。" if timing == ["meta"] else
                        "这场没有 meta.json，帧率、三台相机的起始差、视频和 MIDI 的时间差都从数据里估出来（每段的 sync.json）。"),
          "", "## 文件在哪", "",
          f"- 每段一个文件夹：`human/sim/{session}/<演奏者>/<曲目>/`，里面的 sim_data.npz 是主文件，字段说明见 DATA_README.md。",
          f"- 汇总表：`human/sim/{session}_summary.csv`。",
          f"- Shadow 机器手版本：`human/shadow/{session}/<段名>.npz`（段名里的子文件夹用 __ 连接）" + (f"，有误段在 `human/shadow/{session}_有误/`。" if bad else "。"),
          "", "## 每段弹对率（从低到高）", "", "| 段 | 手型 | 弹对率 | 备注 |", "|---|---|---|---|"]
    for r in sorted(R, key=lambda r: (r["f1"] is not None, r["f1"] or 0)):
        f1 = "" if r["f1"] is None else f"{r['f1']:.3f}"; note = (r["status"] + " " + r["reason"]).strip() if r["f1"] is None else ""
        L.append(f"| {r['take']} | {r['posture']} | {f1} | {note} |")
    return "\n".join(L) + "\n"


def add_posture_columns(csv_path, data_root=None):
    if not os.path.exists(csv_path):
        return
    rows_ = list(csv.reader(open(csv_path, encoding="utf-8")))
    head = rows_[0]; keep = [i for i, h in enumerate(head) if h not in ("posture", "posture_kind")]
    out = [[head[i] for i in keep] + ["posture", "posture_kind"]]
    out += [[r[i] for i in keep] + list(posture(r[0], os.path.join(data_root, r[0]) if data_root else None)) for r in rows_[1:] if r]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(out)


def write_shadow_posture(R, shadow_root, session):
    for bad in (False, True):
        d = os.path.join(shadow_root, session + ("_有误" if bad else ""))
        rs = [r for r in R if r["bad"] == bad]
        if not os.path.isdir(d) or not rs:
            continue
        with open(os.path.join(d, "posture.tsv"), "w", encoding="utf-8") as f:
            f.write("file\tposture\tposture_kind\tper_note_f1_physical\n")
            for r in rs:
                name = r["take"].replace("有误/", "").replace("/", "__") + ".npz"
                f.write(f"{name}\t{r['posture']}\t{r['kind']}\t{'' if r['f1'] is None else round(r['f1'], 4)}\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sim_root"); ap.add_argument("session"); ap.add_argument("--shadow_root")
    ap.add_argument("--data", help="data root (reads meta.json intended_posture)")
    a = ap.parse_args()
    d = os.path.join(a.sim_root, a.session); R = rows(d, os.path.join(a.data, a.session) if a.data else None)
    open(os.path.join(d, "README.md"), "w").write(text(a.session, R))
    import shutil; shutil.copy(os.path.join(os.path.dirname(__file__), "DATA_README.md"), d)
    add_posture_columns(os.path.join(a.sim_root, f"{a.session}_summary.csv"), a.data)
    if a.shadow_root:
        write_shadow_posture(R, a.shadow_root, a.session)
    print(os.path.join(d, "README.md"), len(R))


if __name__ == "__main__":
    main()
