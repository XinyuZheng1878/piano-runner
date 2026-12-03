# 一段演奏的仿真数据（每个文件夹 = 一段演奏）

| 文件 | 内容 |
|---|---|
| `scene.xml`, `play.py` | 仿真场景和播放脚本（见下） |
| `sim_data.npz` | **人手仿真数据**（主文件）。每帧约 1/30 秒，时间和 MIDI 对齐 |
| `shadow.npz` | 同一段演奏换成 Shadow 机器手的关节角（给机器人/FB 训练用，20 帧/秒） |
| `tri.npz` | 多机位算出的 3D 手部关键点（原始 + 校正后） |
| `fit.npz` | 人手模型逐帧姿态（sim_data 的来源） |
| `summary.json` | 这段的质量数字：重建误差、运动学/物理回放的弹对率 |

`sim_data.npz` 里的字段：
- `time` 每帧时间（秒，MIDI 时钟）
- `qpos` MuJoCo 场景的完整状态（双手 + 88 个琴键），可直接 `data.qpos[:] = qpos[i]`
- `hand_qpos` (帧, 2 手[左,右], 27 关节) 关节角；`joint_names` 关节名
- `tips` (帧, 2, 5 指[拇..小], 3) 指尖位置（米，钢琴坐标）
- `keypoints` (帧, 2, 21, 3) 拟合所用的 3D 关键点
- `keys_midi` (帧, 88) 录音里哪些键在响；`keys_sim` (帧, 88) 物理回放里每个键按下的深度（0–1）
- `rest_lh`, `rest_rh` 这位演奏者的手型（骨长），用来搭人手模型；`fps`

在 Python 里读：
```python
import numpy as np; d = np.load("sim_data.npz"); d["hand_qpos"].shape
```
在仿真里打开播放：把整个文件夹下载到有屏幕的电脑上（服务器没有屏幕），然后在这个文件夹里运行
```
pip install mujoco numpy
mjpython play.py          # Mac；Windows/Linux 用 python play.py
python play.py --kinematic   # 不算物理，手直接摆到每帧记录的姿势
```
`scene.xml` 是这段用的仿真场景（钢琴 + 按这位演奏者手型搭的双手），也可以拖进 MuJoCo 自带的 simulate 程序单独查看。
