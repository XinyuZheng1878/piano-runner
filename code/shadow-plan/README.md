# Shadow 手上的整段规划（RoboPianist / OmniPiano 仿真）

`phrase.py`：在 `controller-baseline/ik_nominal.py`（逐步规则规划）基础上，开弹前按整段乐谱规划每只手的左右滑动路线，
再按滑轨的反应模型提前给指令；手指仍用原来的逐步 IK，但滑轨位置固定为预测值，手的高度固定。

| 42 段平均 F1 | <6 音/秒 | 6–9 | 9–12 | ≥12 | 平均 | 比原程序好的段数 |
|---|---|---|---|---|---|---|
| 原规则规划（ik_nominal 默认） | 0.285 | 0.374 | 0.253 | 0.216 | 0.291 | — |
| 原规则规划 + 同样的按键时机参数 | 0.261 | 0.386 | 0.320 | 0.250 | 0.310 | 26 |
| 整段规划（phrase.py 默认） | 0.427 | 0.532 | 0.420 | 0.374 | **0.446** | 40 |

原程序丢音的主因：滑轨（3.8 kg，约 0.2 s 滞后）跟不上逐步 IK，44% 的音 IK 算对了但手没到。整段规划后滑轨误差中位数 < 1 mm。
拇指按下时指尖比悬空时偏约 2 cm，手位按"按下时"标定。参数（高度 ty、按键时机）只在 12 段上调过，其余 30 段同样提升。

运行：`PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/diag_shadow.py 470 --ctl=phrase:PhrasePlanner`
