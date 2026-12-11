#!/usr/bin/env bash
# Unpack the 2026-12-11 handoff upload (branch handoff-upload) into $W/handoff_20261211.
# Only reads the branch and writes a new folder; touches nothing else.
set -euo pipefail
REPO=$(cd "$CODE/.." && pwd)
D=$W/handoff_20261211
mkdir -p "$D/_upload"
git -C "$REPO" fetch -q origin handoff-upload
git -C "$REPO" archive FETCH_HEAD | tar -x -C "$D/_upload"
cd "$D/_upload" && sha256sum -c SHA256SUMS
mkdir -p "$D/workspace" "$D/piano-timeline" "$D/claude_notes"
cat workspace.tgz.part_* | tar -xzf - -C "$D/workspace"
tar -xzf piano-timeline.tgz -C "$D/piano-timeline"
tar -xzf claude_notes.tgz -C "$D/claude_notes"
cat > "$D/README.txt" <<'TXT'
2026-12-11 交接上传（本机会话文件夹的完整副本）
workspace/       本机工作区：代码（code、diag、rm75-plan、fb_discuss、work…）、报告、视频、真人仿真数据样例、机器分配.md 等
                 未包含：envs/（conda 环境，可重建）、piano-runner/（即 $W/runner 等信箱克隆）、third_party 里可公开下载的 OmniPiano
piano-timeline/  机器时间线网页的生成脚本、周报和交接网页源文件（weekly/）
claude_notes/    Claude 的项目记忆笔记
_upload/         原始压缩包与校验和
PIG 指法数据和实验室真人数据仅限学术使用，不对外公开。
TXT
{ du -sh "$D"/*; echo; du -sh "$D"/workspace/* | sort -h | tail -25; echo; find "$D/workspace" -type f | wc -l; } | tee "$OUT/listing.txt"
