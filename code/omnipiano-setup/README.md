# OmniPiano 本地安装（macOS，已验证 2026-11-27）

[OmniPiano](https://omnipiano-docs.readthedocs.io/en/latest/) 是基于 RoboPianist + MuJoCo 的钢琴灵巧手基准，支持 1–5 只 Shadow 手、四条赛道（标准 / 抗干扰 / 安全 / 多智能体），另有大模型智能体评测。它的主指标 `episode_task/f1` 是逐帧的按键 F1。

## 安装

代码目前放在匿名审稿仓库，`git clone` 不可用，要下载 zip：

```bash
mkdir -p third_party/dl && curl -sL -o third_party/dl/omnipiano.zip https://anonymous.4open.science/api/repo/omnipiano-A37E/zip
mkdir -p third_party/omnipiano && unzip -q third_party/dl/omnipiano.zip -d third_party/omnipiano
```

OmniPiano 自带一份改过的 `robopianist`，必须装在**独立环境**里，不能和本仓库其他实验的环境混用。`pyaudio`、`pyfluidsynth` 只用来出声，评测用不到；macOS 上不装它们，改用本目录的 `pyaudio.py` / `fluidsynth.py` 替身：

```bash
uv venv envs/omni --python 3.10
uv pip install --python envs/omni/bin/python "dm_control>=1.0.16" "dm_env_wrappers>=0.0.11" "mujoco>=3.1.1" "mujoco_utils>=0.0.6" "note_seq>=0.0.5" "pretty_midi>=0.2.10" termcolor tqdm scikit-learn "shimmy[dm_control]" gymnasium "pettingzoo==1.24.3" numpy stable-baselines3 sb3-contrib tensorboard "openai>=1.0" Pillow moviepy
uv pip install --python envs/omni/bin/python --no-deps -e third_party/omnipiano
```

运行时加上 `PYTHONPATH=omnipiano-setup`，让替身生效。`fluidsynth.py` 是“静音”替身：所有调用都接受，返回空白音频，所以录制评测视频也能正常工作，只是没有声音。macOS 上渲染要设 `MUJOCO_GL=glfw`。

## 验证

```bash
PYTHONPATH=omnipiano-setup envs/omni/bin/python omnipiano-setup/smoke_eval.py runs/omnipiano_smoke
```

以下检查已通过，均为接口检查，不是成绩：

| 检查 | 结果 |
|---|---|
| `OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0` | 动作 45 维、范围 [-1, 1]；观测 1166 维；161 步一局，约 0.4 秒 |
| 单手 / 三手 Twinkle | 能创建，动作分别为 23 / 67 维 |
| 官方评测 `evaluate_policy()` + `write_eval_summary()` | 正常输出 JSON；全零动作 F1 0.04，随机动作 F1 0.05 |
| 曲库曲目（如 ForElise、PicturesGreatKiev 双手） | 预处理 PIG 后可用：观测同为 1166 维，随机动作 F1 约 0.01–0.02 |

## PIG 曲库（150 首）

PIG 指法数据集要在其官网注册并同意条款（仅限学术、非商业用途）后下载，不能放进 Git。解压后预处理：

```bash
cd third_party/omnipiano
PYTHONPATH=<repo>/omnipiano-setup <env>/bin/python -c "from robopianist.cli import main; main()" preprocess --dataset-dir <路径>/PianoFingeringDataset_v1.2
PYTHONPATH=<repo>/omnipiano-setup <env>/bin/python -c "from robopianist.cli import main; main()" --check-pig-exists   # -> PIG dataset is ready to use!
```

生成的 150 个 `.proto` 在 `omnipiano/envs/robopianist/music/data/pig_single_finger/`，之后官方曲库任务（如 `OmniPiano-ForElise-TwoHand-GeneralRL-v0`）即可创建。

## 不需要 PIG 的额外曲目（`local_tasks.py`）

OmniPiano 自带的 RoboPianist 里还有 5 首曲子不依赖 PIG：完整版小星星和夜曲（Rousseau 演奏，34 音 / 约 26 秒）、C 大调和 D 大调双手音阶、C 大调和弦进行。`local_tasks.register_all()` 用官方双手 Twinkle 任务的完整设置注册它们，只换曲目。任务 ID 以 `OmniPianoLocal-` 开头，以免和官方 ID 混淆。

## 学习基线：SAC，只用标准观测

```bash
cd third_party/omnipiano
OMP_NUM_THREADS=4 MUJOCO_GL=glfw PYTHONPATH=<repo>/omnipiano-setup <env>/bin/python examples/run_sb3_sac_template.py \
  --env OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0 --experiment-name sac_twinkle_2h_seed0 \
  --seed 0 --n-envs 4 --gradient-steps 4 --device cpu
```

- 官方 SAC 模板和论文默认参数：500 万步，UTD = 1。
- 速度：M4 CPU 上约 120–160 步/秒，跑满约 9–12 小时。
- 结果写到 `examples/logs/<名字>/eval_summary.json`，主指标是 `episode_task/f1_mean`。
- 已有结果（Twinkle 双手，seed 0）：训练到 125 万步时电脑关机中断；之前奖励从 60 万步起已基本持平。中断前最好的模型用官方评测（5 局）得 **F1 0.944**（精确率 0.984，召回率 0.957）。没有跑满 500 万步，不是论文协议下的正式成绩。
- 单独评测某个模型：`MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup <env>/bin/python omnipiano-setup/eval_checkpoint.py <model.zip> [任务ID] [局数]`

## 实时看仿真（`live_play.py`）

在 MuJoCo 仿真窗口里实时运行：策略每一步出动作、物理引擎真实推进，窗口里看到的就是仿真本身。鼠标左键拖动转视角、右键平移、滚轮缩放，空格暂停，Tab 收起侧边栏。琴键颜色同下面的视频；左上角显示时间、累计按对 / 按错 / 漏按和本局官方 F1。默认循环播放，关窗口即停止。macOS 上必须用 `mjpython` 启动。

```bash
MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup <env>/bin/mjpython omnipiano-setup/live_play.py \
  --policy sb3:<model.zip> [--env <任务ID>] [--slow 2]
```

## 录成视频（`render_play.py`）

把任一策略在任务里弹的一局渲染成带声音的 MP4：琴键蓝色 = 乐谱要按但没按，绿色 = 按对，红色 = 按错；底部字幕显示时间和累计按对 / 按错 / 漏按，结尾显示官方评分。颜色只画在画面上，不影响物理。声音按实际按下的键合成（本机没装音色库，是简单的钢琴近似音）。

```bash
MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup <env>/bin/python omnipiano-setup/render_play.py \
  --policy sb3:<model.zip> --env <任务ID> --out play.mp4 --title "标题"
```

## 数据采集：画面 + 本体感觉 + 按键 + 动作（`record_dataset.py`）

给以后从观测里学 latent state / latent action 准备原料。任何带 `predict(obs)` 的策略都能驱动：`random`、`zero`、`sb3:<模型路径>`（可加 `--noise`）。

```bash
MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup <env>/bin/python omnipiano-setup/record_dataset.py \
  --out data/omni_v1 --env <任务ID ...> --policy random --episodes 5
```

每局存一个 `.npz` 和一个 `.json`。每个时刻 t 的内容：

- **动作之前的状态**（彼此对齐）：
  - 两路相机画面 `img_egocentric`、`img_topdown`，128×128；
  - 标准观测 `obs`；
  - 当前乐谱要求 `goal_now`；
  - 关节读数 `joints`；
  - 指尖位置 `tip_pos`：这是仿真内部真值，**只用于分析和监督，不能作为策略输入**。
- **动作和它的结果**：`action`、`reward`，以及动作后的按键状态 `key_on`。

注意：OmniPiano 拼接观测时按字段名的**字母顺序**，不是声明顺序。`obs_layout()` 已按这个规则处理，`tests/test_record_dataset.py` 会检查切出来的字段和仿真内部数值一致。

已采的第一批：6 首曲子 × 5 局随机动作，约 6,900 步，压缩后 125 MB，每秒约 33 步（含渲染）。

## 还没做

- **不接本仓库的控制器**：`single-key-primitive/player.py` 直接读仿真内部的精确状态，不符合基准“只用观测”的设定，所以不用来上榜。
- **官方只支持 Linux**：以上是在 macOS (M4) 上跑通的。
