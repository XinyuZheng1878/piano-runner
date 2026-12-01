# 一个控制器练多种动作：普通强化学习 baseline

目标：用 PIG 片段训练**一个**控制器网络，由“接下来要按哪些键、用哪根手指”驱动，覆盖单指、和弦、换把位等各类动作；在官方 13 首完整曲目（不参与训练）上用官方 F1 评测。之后的 SuperMimic / BFM 只换训练方法，环境、奖励、评测都沿用这里。

## 文件

| 文件 | 作用 |
|---|---|
| `segments.py` | 把 PIG 切成 2 秒片段，按每只手的动作分类；官方评测用到的 13 首整首排除 |
| `plot_segments.py` | 每类画一个例子（`out/segment_examples.png`） |
| `seg_env.py` | 训练环境：每局换一个片段，指法作为输入，加了提前就位、平滑、闲置手指别抬高等奖励 |
| `probe_reward.py` | 第 2 关：用不弹琴的策略试奖励有没有漏洞 |
| `train_ppo.py` | PPO 训练，可断点续跑，定期在没练过的曲子的片段上测 F1 |

## 第 1 关：片段分类（2026-12-01）

每只手按 PIG 人工指法判断：同时起音 ≥2 个算“和弦”；由“键位 − 手指序号”推出的拇指位置在片段内移动超过 3 个白键算“换把位”。片段类别取两只手中较难的那个。

| | 片段数 | 单指 | 和弦 | 换把位 | 和弦+换把位 | 每秒音数（中位） |
|---|---:|---:|---:|---:|---:|---:|
| 训练（137 首） | 4639 | 11.0% | 17.4% | 23.8% | 47.7% | 8.5 |
| 评测（13 首，不训练） | 436 | 2.1% | 5.5% | 25.0% | 67.4% | 12.0 |

- 按单只手统计，四类比较均衡：27.6 / 19.7 / 21.2 / 31.5%。
- 评测曲目明显更难：更多换把位，速度约为训练集的 1.4 倍。

## 第 2 关：奖励漏洞检查

30 个随机片段，每步平均奖励（`out/probe_default.json` → `out/probe_fixed.json`）：

| 策略（都不会弹） | 原奖励 | 修正后 | F1 |
|---|---:|---:|---:|
| 不动 | 1.01 | 0.51 | 0 |
| 慢速乱动 | **1.45** | 0.44 | 0 |
| 乱动 | 0.32 | −0.67 | 0.03 |
| 全部推到最大 / 最小 | −0.23 / 0.66 | −0.73 / −0.84 | 0 |

发现两个漏洞并已修正：
1. 官方按键奖励有一半是“没按错就给分”，什么都不按也拿满这一半。改成按错扣分（`wrong_penalty=0.5`）。
2. 踏板奖励：PIG 片段没有踏板，“不踩”就白拿 1 分。训练中关掉。

修正后，不会弹的策略最多拿 0.5，来自“手指在键附近”的引导项；真正按对键每步还能多拿约 0.5，加上引导项满分约 2.4。

## 运行

```bash
PYTHONPATH=omnipiano-setup ../envs/omni/bin/python controller-baseline/segments.py
PYTHONPATH=omnipiano-setup:controller-baseline ../envs/omni/bin/python controller-baseline/probe_reward.py 30 '{"wrong_penalty": 0.5}'
# 第 3 关（只练单指）/ 第 4 关（单指+和弦）
PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/train_ppo.py --out runs/gate3 --cats single --steps 3e6 --envs 30
PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/train_ppo.py --out runs/gate4 --cats single,chord --steps 6e6 --envs 30 --adaptive
```
