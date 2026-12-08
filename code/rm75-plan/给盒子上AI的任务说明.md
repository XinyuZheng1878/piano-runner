# 任务说明：在这台 Jetson 上接通右臂和右手，让机器人弹出《小星星》

本文件给在这台 Jetson（英伟达小盒子）上工作的 AI 助手看。你和身边的操作员一起工作：
- 你负责查环境、装软件、编译、启动驱动、读输出；
- 操作员负责一切要动手的事：插线、拖动机械臂、按急停、输密码。

## 目标

在这台 Jetson 上把两个驱动跑起来，再用同一文件夹里的两个程序完成标定和演奏：
- 右臂驱动：睿尔曼 RM75-6FB 七轴机械臂；
- 右手驱动：灵心巧手 L20；
- `calib_piano.py`：标定钢琴位置；
- `play_real.py`：按曲子文件回放。

**完成标准：** 右手在真钢琴上弹出《小星星》，并把下面"汇报"一节列的内容交回。

## 已知事实（以实际检查为准，不符就报告）

**这台盒子**
- 是 Jetson，ARM64 架构，在学校网的地址是 10.12.42.84。
- 装的是 ROS 2 Jazzy，系统多半是 Ubuntu 24.04。团队代码原本针对 ROS 2 Humble / Ubuntu 22.04 写的。
- 盒子上目前没有团队代码。

**团队代码**
- 地址：https://github.com/changchuanyong/ros2_ws ，分支 `humble`。
- 只需要其中三个包，都在 `src/ros2_rm_robot/` 下：

| 包 | 类型 | 作用 |
|---|---|---|
| `rm_ros_interfaces` | 消息定义 | 其他两个包依赖它 |
| `rm_driver` | C++ | 机械臂驱动。自带睿尔曼 SDK 的 arm64 版：`lib/linux_arm64_c++_v1.1.5/libapi_cpp.so` |
| `rm_l20_driver` | Python | 灵巧手驱动。依赖 `pymodbus==3.5.1`、`pyserial`、`numpy<2` |

  MoveIt、Gazebo、MuJoCo 等其他包都不需要，不要编译。

**右臂**
- 地址 192.168.1.19，TCP 端口 8080。
- 关节状态以 UDP 主动上报到 `udp_ip:udp_port`。`udp_ip` 必须是**盒子自己**在 192.168.1.x 网段的地址。团队原来用的是 192.168.1.100，端口 8090。
- 驱动启动后要有这两个话题：
  - `/right_arm/joint_states`：7 个关节角，单位弧度；
  - `/right_arm/rm_driver/movej_canfd_cmd`：关节角直接下发，消息类型 `rm_ros_interfaces/msg/Jointpos`。

**右手**
- 通过 USB 转 RS485 接入，通常是 `/dev/ttyUSB0`。
- 序列号 `LHT20-011-266-R-B-1-D`。
- 驱动启动后要有这些话题：

| 话题 | 用途 |
|---|---|
| `/cb_right_hand_control_cmd` | 下发指令：20 个 0–255 的值 |
| `/cb_right_hand_state` | 手的状态 |
| `/right_l20_driver/command_written` | 驱动写入完成的确认 |

**本文件夹里还有**
- 四首曲子的指令文件（csv / npz）；
- `play_real.py`、`calib_piano.py`；
- `上机步骤.md`：给人看的完整流程；
- `真机回放说明.md`。

## 安全规则（必须遵守）

1. **任何会让机械臂运动的命令，执行前都要先说清"会怎么动"，等操作员明确同意后才执行。** 包括：
   - 带 `--execute` 的 `play_real.py`；
   - 任何向 `movej_canfd_cmd` 或其他运动接口发消息的命令。

   每一次都要单独确认，不能一次同意、后面都算。
2. 运动前确认三件事：急停在操作员手边；机械臂工作范围内没有人；操作员在看着。
3. 只给右臂、右手发指令，不碰左臂、左手。
4. 不修改机械臂控制器里的任何设置（IP、零位、限位、负载等）。
5. 要改这台盒子的网络设置（比如给网口配 192.168.1.x 地址）、或者要装系统软件包（apt），先告诉操作员要改什么、为什么，得到同意再做。
6. 需要密码时请操作员自己输入，你不要询问、记录或保存密码。
7. 不要删除盒子上已有的任何文件或文件夹。

## 步骤

每一步做完，把关键输出给操作员看，确认通过再往下走。

### 1. 核查环境

查这几样，记录结果：
- `uname -m`
- `lsb_release -a`
- `ls /opt/ros`
- `python3 --version`
- 能否访问 GitHub：`git ls-remote https://github.com/changchuanyong/ros2_ws.git humble`
- `ls /dev/ttyUSB*`
- `ip -4 addr`：看盒子有没有 192.168.1.x 的地址
- `ping -c 3 192.168.1.19`

### 2. 取代码

在主目录新建一个工作空间，比如 `~/rm_ws`，只拉 `humble` 分支。不要放进或覆盖已有的文件夹。

访问不了 GitHub 时告诉操作员。可以让他在别的电脑上下载仓库压缩包，用 U 盘拷过来。

### 3. 只编译需要的三个包

先加载 `/opt/ros/jazzy/setup.bash`，然后：

```bash
colcon build --packages-select rm_ros_interfaces rm_driver rm_l20_driver
```

- 因为 Humble 和 Jazzy 的差异编译报错时：只做让它在 Jazzy 上通过的最小修改，不改功能。每处修改都记下（文件、原因、改了什么）。
- Python 依赖：pymodbus 3.5.1、pyserial、numpy<2。Ubuntu 24.04 默认不让 pip 往系统里装包，优先用 `python3 -m pip install --user --break-system-packages ...`。用之前先告诉操作员。

编译通过后加载 `install/setup.bash`，确认：
- `ros2 pkg list` 里有这三个包；
- `ros2 interface show rm_ros_interfaces/msg/Jointpos` 能显示消息内容。

### 4. 接通右手

1. 请操作员给右手通电、插好 USB 线。
2. 给串口读写权限（需要 sudo，请操作员输密码）。
3. 启动驱动：

   ```bash
   ros2 run rm_l20_driver l20_rs485_driver --ros-args -r __node:=right_l20_driver -p hand_type:=right -p hand_joint:=L20-11 -p modbus:=/dev/ttyUSB0 -p expected_uid:=LHT20-011-266-R-B-1-D
   ```

**通过标准：**
- 驱动日志显示序列号匹配；
- `/cb_right_hand_state` 有数据；
- `/right_l20_driver/command_written` 这个话题存在。

### 5. 接通右臂

1. 盒子要和机械臂在同一网段（192.168.1.x）：
   - 如果第 1 步已经能 ping 通 192.168.1.19，用盒子在这个网段的地址作为 `udp_ip`；
   - 如果 ping 不通，告诉操作员需要用网线把盒子接到机械臂所在的交换机，并给这个网口配一个 192.168.1.x 的地址（比如 192.168.1.100）。按安全规则第 5 条先征得同意。
2. 启动右臂驱动。只启动驱动本身，不启动 MoveIt / RViz。参数要全部用 `-p` 写在命令里：带命名空间时 `rm_75_config.yaml` 里的参数不生效，端口会退回默认的 8081，导致一直连不上：

   ```bash
   ros2 run rm_driver rm_driver --ros-args -r __ns:=/right_arm \
     -p arm_ip:=192.168.1.19 -p tcp_port:=8080 -p arm_type:=RM_75 -p arm_dof:=7 \
     -p udp_ip:=<盒子在 192.168.1.x 的地址> -p udp_port:=8090 -p udp_cycle:=5 \
     -p udp_joint_speed_state:=true -p trajectory_mode:=0 -p radio:=0 \
     -p "arm_joints:=[right_joint1,right_joint2,right_joint3,right_joint4,right_joint5,right_joint6,right_joint7]"
   ```

**通过标准：**
- `/right_arm/joint_states` 有 7 个关节角，单位弧度；
- 持续在更新：`ros2 topic hz` 看频率，大约每秒 200 次；
- 请操作员用示教器稍微转一下某个关节，看数值跟着变。

### 6. 标定和演奏

把本文件夹拷到盒子上，按 `上机步骤.md` 的第 2 步（摆钢琴并标定）和第 3 步（第一次弹）执行：

- `python3 calib_piano.py record --hand-only` 只让右手摆起始手型，不动手臂，可以直接运行。
- `calib_piano.py record <键>` 和 `solve` 只读关节角，不让手臂动。拖动手臂由操作员用示教器完成。
- `play_real.py`：
  - 先不加 `--execute` 干运行；
  - 再按 `上机步骤.md` 的顺序逐档放开：抬高、不按、慢 4 倍 → 空按 → 逐步降低 → 逐步提速。
  - 每档都带上 `--written-topic /right_l20_driver/command_written`。
  - 每次加 `--execute` 前都按安全规则第 1 条确认。
- 第一次运动时注意看关节方向和仿真是否一致：手指应该依次停在 C C G G A A G 的正上方。方向反了或乱晃，立即 Ctrl-C，并记录现象。

## 汇报（做到哪一步就汇报到哪一步）

1. 第 1 步核查的全部输出。
2. 编译结果。为适配 Jazzy 做的每处修改：文件、原因、改了什么。
3. 两个驱动的启动命令和通过标准的检查输出。
4. `calib_piano.py solve` 的完整输出和 `calib_result.json`。
5. 每一档演奏的现象：哪些键响了、漏了、按错了；有没有报错或中途停止，以及停止原因。
6. 卡住的地方：报错原文、已经试过的办法。
