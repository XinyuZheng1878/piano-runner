# 规划→控制 排查工具（RM75 + L20 仿真）

- `diagnose.py --clip N`：用 rm75-plan/plan.py 的规划跑一段曲子（real = 有速度上限，nolim = 无），逐音标注：
  plan_drop / plan_geom（规划位置没对准键）/ speed_limit / tracking / partial_press / no_press / late / hit；
  漏掉的帧分成 never / late_onset / gap_slid_off_front / gap_slid_sideways / gap_plan_lifted / gap_arm_moving；
  多出的帧分成 neighbour / idle_finger / other_hand / late_release。`--ik-w/--ik-press` 换规划里的 IK 做对照。
- `hover_check.py`：只看规划几何，手指伸直悬空和弯下按键时指尖横向偏了多少。
- `aggregate.py <out目录> real`：汇总多段的原因占比和按音乐特征分组的命中率。
本机运行：ros2_ws@847a79a 的 robopianist 放 PYTHONPATH 最前，再加 controller-baseline、stubs、rm75-plan；PIG_DIR 指向 pig_single_finger。
