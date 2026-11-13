# redDog 训练参考项目调研：HIMLoco × rl_training × 现有 Project1

> **状态：早期调研（2026-11-04），不要作为实现依据。** 最终方案见 [design.md](design.md)。
> 文中“以 Project1 为基线”“M20 默认姿态”“130 N·m”“clip 1/2”“纯 MLP”等结论已被修正；
> 最终采用 K204 实际部署的 59 帧 HIM-59、76.4 N·m、clip ±100、0.8/1.4 内收姿态。
> 审阅日期：2026-11-04。范围：只读代码/配置 + 用 URDF/MJCF 做几何核对，没有修改训练代码。
> 路径约定：下文路径均相对 `/home/lekan/RLProjects`。
> 当前确认目标：平地 2 m/s、转弯 0.2 rad/s、2 m/s 上 20 cm 台阶。本文保留早期调研结论，正式参数以 `design.md` 为准。

---

## 0. 结论（先看这里）

1. **redDog 基本可以确认是 Deep Robotics M20 平台的定制改型**，不是 Go2W 级别。
   - 关节名、连杆名、网格文件名与 M20 完全一致（`fl_hipx_joint` / `fl_hipy_joint` / `fl_knee_joint` / `fl_wheel_joint`、`base_link`、`*_knee.STL`）；
   - 大腿/小腿都是 0.25 m，轮宽 0.054 m，轮径 0.09→0.095 m；
   - 轮力矩 21.6 N·m、轮速上限 79.3 rad/s 与 M20 配置逐项相同；
   - 旧 K204 部署策略的 `kp=80 / kd=2 / 轮 0.6` 与 rl_training 的 M20 资产配置逐项相同。
   与 M20 的差别主要是：髋关节前后间距更短（髋 x ±0.224 vs ±0.314）、轮距更宽（0.412 vs 0.214）、整机更重（41.1 vs 34.5 kg）、关节限位更窄（hipx ±0.34 vs -0.61…0.44）。
2. **主参考是 rl_training 的 `wheeled/deeprobotics_m20`，不是 `unitree_go2w`。**
   Go2W 是 19.5 kg、~0.36 m 腿长、0.086 m 轮径的小平台，和 41 kg / 0.5 m 腿 / 0.095 m 轮的红狗不在一个量级；它的默认姿态、执行器、动作尺度、奖励权重都不能平移。
3. **代码基线继续用 Project1，不要从 rl_training 起新仓库。**
   - Project1 已经跑通 IsaacLab 3.0 + RSL-RL 5.5.1 + HIM + TorchScript/ONNX 导出 + K204 部署链路；
   - rl_training 面向 IsaacLab 2.3.2 / IsaacSim 5.1 / Python 3.11 / RSL-RL 5.0.1，`mdp/__init__.py` 还在 import 2.x 的 `isaaclab_tasks.manager_based...` 路径，3.0 下直接 import 就会失败；M20 的 USD 资产还在空 submodule 里；
   - HIMLoco 是 Isaac Gym Preview 4 + Python 3.7，基本没有直接运行的可能。
   正确姿势是：**保留 Project1 的算法/部署壳，按 rl_training M20 重写环境层，按 HIMLoco 重写地形/课程/DR。**
4. **当前项目离目标最大的三个差距不是算法，是环境和接口：**
   - **没有真台阶**：`rough_env_cfg.py` 的台阶只有 0.01–0.05 m、踏面 0.6 m，本质是低障碍；2 m/s 上 20 cm 台阶必须先换地形；
   - **动作范围被 `clip_actions=1.0` 卡住**：knee 默认 -0.8536、scale 0.5，目标只能到 [-1.354, -0.354]，只占 URDF ±2.7 的 ~18%；日志里腿动作 `abs_max≈1` 已经说明在饱和；
   - **增益与部署不一致**：训练/新部署档是 `kp=400 / kd=10 / 轮 kd=5`，而旧 stair 策略档是 `kp=80 / kd=2 / 轮 0.6`，两者不可能同时代表同一台实机。
5. **当前目标**：2 m/s 平地和 2 m/s、20 cm 台阶作为正式验收目标。20 cm 台阶必须依靠抬腿和落脚进度课程，10 cm 只作为诊断阶段。

---

## 1. 本体核对

### 1.1 参数对照

| 项目 | redDog | M20 | Go2W |
| --- | --- | --- | --- |
| 整机质量 | **41.12 kg** | 34.49 kg | 19.52 kg |
| 机身质量 | 18.96 kg | 15.88 kg | 6.92 kg |
| 自由度 | 16（12 腿 + 4 轮） | 16 | 16 |
| 大腿 / 小腿 | 0.25 / 0.25 m | 0.25 / 0.25 m | ≈0.36 m（四连杆） |
| 轮半径 / 轮宽 | **0.095 / 0.054 m** | 0.09 / 0.054 m | 0.086 / 0.045 m |
| 髋 x | ±0.2241 m | ±0.3141 m | — |
| 轮距（默认站姿） | **0.412 m** | ≈0.214 m | — |
| 轴距（默认站姿） | **0.64 m** | — | — |
| 站高（默认姿态） | 0.550 m | 0.58 m（init） | ≈0.35 m |
| hipx 限位 | ±0.34 rad | -0.611…0.436 | — |
| hipy 限位 | ±1.65 rad | -2.583…2.286 | — |
| knee 限位 | ±2.7 rad | -2.792…2.809 | — |
| 腿关节力矩 | 130 N·m（URDF） | 76.4（M20）/ 140（M20S） | — |
| 轮力矩 / 轮速 | **21.6 N·m / 79.3 rad/s** | 21.6 / 79.3（M20S 28.5 / 104.45） | — |
| 关节轴约定 | 左腿 hipy=knee=-y，右腿 +y（**左右镜像**） | 四腿同为 -y | — |

> 数据来源：M20 / Go2W 取自 `robot_lab/source/robot_lab/data/Robots/...` 的 URDF；redDog 取自本仓 `assets/redDog` 的 URDF/MJCF。M20 的 USD 资产在 `deep_robotics_model` 空 submodule 里，未参与核对。redDog 的 URDF 只给了轮 effort 21.6，没有给轮 velocity；79.3 来自 M20 资产与 Project1 配置。
>
> 结论：力矩档位在 M20 与 M20S 之间（130），轮参数与 M20 完全一致。训练执行器上限用 130 / 21.6 / 79.3，配置结构照 M20，力矩档位可参考 M20S。

### 1.2 三个已用 FK 验证的结论（重要）

用 `assets/redDog/mjcf/redDog.xml` 设关节角做正运动学（URDF 与 MJCF 的轴/偏置一致）：

**(a) 默认姿态必须从 redDog 自己的 URDF 推，不能抄 M20。**

| 姿态 | 四轮 x | 四轮 y | 站高 |
| --- | --- | --- | --- |
| Project1 姿态（左 -0.4268/-0.8536，右取反） | +0.320 / -0.320 | ±0.2062 | **0.550 m** |
| 旧部署策略姿态（fl -0.8/-1.4，fr +，hl +，hr -） | +0.2818 / -0.2818 | ±0.2062 | 0.476 m |
| 直接抄 M20 init（前 -0.3/+0.6，后 +0.3/-0.6） | **+0.0503（fl）/ +0.5897（fr）** | ±0.2062 | 0.489 m |

本地 M20 URDF 是四腿同轴（hipy 全为 -y），redDog 是左右镜像；把 M20 的姿态直接套过来，前左轮会缩到 x=+0.05、前右轮到 x=+0.59，**左右完全不对称**。这是移植时最容易踩的坑。

**(b) 轮速符号左右相反。**
URDF 中 `fl/hl_wheel_joint` 轴为 `0 -1 0`，`fr/hr_wheel_joint` 轴为 `0 1 0`。同一个正的关节速度目标，左侧轮向前、右侧轮向后。策略可以学出左右反号，但：
- 左右镜像/对称奖励、动作镜像增强必须处理这个符号；
- 如果希望“网络输出同号 = 直行”，需要在动作 scale 上给右侧轮负号，并同步改部署。

**(c) 当前动作空间对台阶偏小。**
knee 目标 = -0.8536 + action × 0.5，action 被裁到 ±1 → 目标只能到 [-1.354, -0.354]。
在这个动作盒子里，单腿能把轮心相对机身抬高最多约 **+0.133 m**（hipy +0.35、knee -0.5 的角点）；0.20 m 台阶需要轮心至少抬 0.20 m，再留几厘米余量。日志里 `leg_action_abs_max_mean≈1` 与这个计算一致：**台阶训练前要先把动作范围放开**（clip 2–3，或增大 hipy/knee scale），并同步改部署的 `policy_action_clip_`。

### 1.3 和 Go2W 的关键区别

- 质量/惯量差一倍，轮径和腿长都不同，Go2W 的 PD、动作尺度、步态频率不能迁移；
- Go2W 关节命名是 `FR_hip_joint` / `FR_thigh_joint` / `FR_calf_joint` / `FR_foot_joint`，和 redDog 不是一套；
- Go2W 的轮是“foot”关节，语义上是脚，不是轮毂电机；
- redDog 的轮距/轴距比（0.412/0.64）与 Go2W 不同（Go2W 是更窄更短的小平台），转向侧滑和横向稳定性都不一样。
  → **Go2W 只适合看“轮足机器人环境怎么写”的工程结构，参数一律不要抄。**

---

## 2. rl_training 借鉴清单

### 2.1 为什么锁定 M20

- `rl_training/.../wheeled/deeprobotics_m20/rough_env_cfg.py` 的 `leg_joint_names` / `wheel_joint_names` 与 redDog **逐字一致**；
- `assets/deeprobotics.py` 的 M20 轮力矩 21.6 N·m 与 redDog 的 URDF 一致，轮速 79.3 rad/s 与 Project1 的轮速上限一致；armature 0.00243216 可作为轮转子惯量的参考；
- `K204_deploy.../parameters/k204_control_parameters.cpp` 里旧策略的 `kp=80/kd=2/轮 0.6` 与 M20 资产一致（对比：`him_control_parameters.cpp` 的新 HIM 档是 400/10/5）；
- M20S 只是力矩更大的同构型号（140/28.5），可作为 redDog 130 N·m 的力矩档位参考。

### 2.2 P0：直接借鉴（按价值排序）

| # | 文件/函数 | 借什么 | redDog 适配 |
| --- | --- | --- | --- |
| 1 | `rl_training/.../velocity/config/wheeled/deeprobotics_m20/rough_env_cfg.py` | 整套环境蓝图：关节分组、obs/action 尺度、events、rewards、commands、terminations | 只借结构与权重思路，不逐行复制；默认姿态/镜像符号必须重推 |
| 2 | `velocity/mdp/commands.py::UniformThresholdVelocityCommand` | **固定比例指令采样**：20% 零速、20% 纯偏航、2% 纯 x、2% 纯 y，不受课程影响 | 直接解决“2 m/s 样本只有 4.3%”和“0.2 rad/s 覆盖不足” |
| 3 | `velocity/mdp/rewards.py::joint_pos_penalty_except_turn_side_cmd` | 转弯时放开 hipy/knee 姿态惩罚；**高地形（台阶）自动把惩罚缩到 0.1** | 台阶上必须允许腿型大幅变化，这一项比手调权重有效 |
| 4 | `...::feet_air_time_ang_z_cmd_M20` | 有偏航指令时奖励“抬轮—落地”，并用离地高度门控，避免贴地拖行 | 用于原地 0.2 rad/s；权重别照抄 50，先 5–20 |
| 5 | `...::rotation_gait_status` / `RotationGaitSymmetry` | 原地转向时对角轮交替支撑、50% 占空比 | 只在 `abs(wz)>0.05` 且 `abs(vxy)<0.5` 生效；先做 A/B，不默认开 |
| 6 | `...::feet_slide_ang_z_cmd` | 原地转向时惩罚轮子横向擦地 | 和 4/5 配套；平直行驶不生效 |
| 7 | `...::get_gait_level_tensor` + `curriculums.py::terrain_levels_vel` | 用平均地形等级 `exp(mean-3)` 缩放步态类奖励：平地≈0，台阶等级≥3 时=1 | 非常契合“平地滚、台阶迈”的目标，建议保留 |
| 8 | `velocity/velocity_env_cfg.py::EventCfg` + `assets/deeprobotics.py` 执行器 | 摩擦 0.35–1.5、恢复 0–0.7、质量/惯量/COM、外力、执行器增益、`DelayedPDActuator`（delay 0–1、轮 armature） | 比 Project1 现有 DR 完整；恢复系数建议降到 0–0.3（橡胶轮+台阶） |
| 9 | M20 的终止条件 | `illegal_contact=None`，只保留 `bad_orientation_2`（重力投影 z>0 或 xy>0.7）+ timeout/出界 | 台阶训练必须放宽“腿碰地就终止”；建议保留机身接触终止但加力阈值 |
| 10 | `scripts/tools/export_onnx_fast.py` | ONNX 元数据（关节名、kp/kd、默认姿态、动作尺度） | 我们的 HIM 导出用 Project1 的，只借元数据格式 |

### 2.3 P1：值得试，但不要默认开

- **20% 高速环境保留**（HIMLoco 的做法）：前 20% env 用可扩展的 `lin_vel_x` 范围（其余 env 硬编码上限 1.0 m/s），课程升级时同时检查两组；比全局课程更不容易把 2 m/s 饿死。
- **`wheel_vel_penalty` / `joint_mirror` / `action_smooth_l2`**：M20 的 `joint_mirror` 用差值，且代码里每组只取第一个关节（实际只约束 hipx），对 redDog 左右反号的约定不成立；用 Project1 的 `leg_action_symmetry`（求和）代替。
- **`RandomPDActuator`**（`actuator/PDActuator.py`）：电机强度、位置偏置、力矩-转速饱和；如果实机电机有明显力矩-转速曲线，值得加。
- **`gait_level` 与地形等级耦合**：如果地形课程推进慢，步态奖励会一直为 0；要确认台阶等级能升上去。
- **`bad_orientation_penalty`**：rough 已有姿态和机身接触终止，使用有限权重可避免失败批次把 value 更新推向发散。

### 2.4 不要照搬

| 项 | 原因 |
| --- | --- |
| M20 默认姿态（前 -0.3/+0.6、后 +0.3/-0.6） | redDog 左右镜像轴，抄过来四轮不对称（见 §1.2a） |
| `joint_mirror` 的差值与 fl↔hr 配对 | redDog 对称姿态是 fl=-fr、hl=-hr；配对和符号都不对 |
| `feet_air_time_ang_z_M20.weight=50`、`flat_orientation_l2=-50`、`hipx/hipy/knee=-3/-1.5/-0.75`、`stand_still=-1` | 这些是和 M20 的质量/腿长/轮距一起调出来的；叠在 Project1 现有的姿态惩罚上会双重惩罚，先选一套 |
| `track_ang_vel_z_exp std=sqrt(0.5)=0.707` | 对 0.2 rad/s 太松：完全不转时奖励仍有 0.92，几乎没有梯度。0.2 rad/s 要用 0.05–0.15 的核 |
| 指令观测不缩放（M20 是原始 m/s） | Project1/部署是 (2, 2, 0.25)，必须保持一致，否则部署端 53 维语义变了 |
| M20 的 USD 资产 | `deep_robotics_model` submodule 是空的；redDog 用自己的 URDF |
| IsaacLab 2.3.2 的 import 与 RSL-RL 5.0.1 的 cfg 名 | 3.0 下 `isaaclab_tasks.manager_based...` 已改为 `core.velocity`；`RslRlPpoActorCriticCfg` 建议换 `RslRlMLPModelCfg` |

### 2.5 版本兼容性（实测）

- IsaacLab 3.0 仍有 `JointVelocityActionCfg`、`DelayedPDActuatorCfg`，这两块可以保留；
- `isaaclab.sim.PhysxCfg` 在 3.0 移到了 `isaaclab_physx.physics`（Project1 已经这么写）；
- `mdp/__init__.py` 里 `from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *` 在 3.0 会直接 ImportError；
- `UniformVelocityCommandCfg` 在 3.0 新增了 `cmd_kind` / `element_names` 字段，`UniformThresholdVelocityCommand` 需要适配；
- 结论：**把 rl_training 当“配置/函数参考”抄，不要 `pip install -e` 它。**

---

## 3. HIMLoco 借鉴清单

### 3.1 地形与课程（最高价值）

HIMLoco 的 `terrain.py` + `legged_robot_config.py`：

- 地形比例：`[平滑坡 0.1, 粗糙坡 0.2, 上台阶 0.3, 下台阶 0.3, 离散障碍 0.1]`，**台阶占 60%**；
- 台阶：`step_width=0.30`，`step_height=0.05+0.18*difficulty`（最高约 0.21 m）；
- 尺寸：8×8 m / 10 行 × 20 列，`max_init_terrain_level=5`；
- 地形等级判据：走出 `length/2` 升级；走不到 `|cmd|*T*0.5` 降级。

**好消息**：IsaacLab 3.0 自带的 `ROUGH_TERRAINS_CFG` 已经包含 `pyramid_stairs`（0.05–0.23、0.3 m 踏面）和 `pyramid_stairs_inv`，比例各 0.2，8×8 m / 10×20 —— 基本就是 HIMLoco 的地形。Project1 目前把它换成了 1–5 cm 的低台阶，**恢复自带台阶并把比例调到 0.25+0.25 即可，不需要移植 HIMLoco 的地形代码。**

建议：
- 上台阶用 `MeshInvertedPyramidStairsTerrainCfg`（中心低、向外爬），下台阶用 `MeshPyramidStairsTerrainCfg`；
- `step_height_range=(0.05, 0.18)`、`step_width=0.30`、`platform_width=1.5`、`border_width=0.5`；
- 台阶比例 0.4–0.6，boxes 降到 0–0.1；
- 从头训练 `max_init_terrain_level=0`，从平地 checkpoint 续训可设 3–5；
- 训练用金字塔台阶，**评估另外做一条直楼梯**（10 级、0.20/0.30），否则金字塔上“斜着上”会高估。

### 3.2 高速环境保留（直接解决 2 m/s 样本饥饿）

`legged_robot.py::_resample_commands` / `update_command_curriculum`：

- 前 20% env 用完整 `lin_vel_x` 范围，其余 env 上限 1.0 m/s；
- 课程升级要求两组都达到 80% 跟踪；
- 命令过小（`|vxy|<0.2`）清零。

Project1 的日志显示 1.5–2 m/s 样本只占 4.3–4.5%，原因不是采样器，而是 stage 课程一直停在 stage 6（vx 上限 1.5）。建议：
- 保留 stage 课程训练大多数 env，但**固定划出 15–20% 的 env 作为“高速桶”**，始终采样 1.5–2.0 m/s，并单独统计成功率；
- 同理划出“精度转向桶”：`|wz|∈[0.15,0.25]`，vx ∈ {0, 0.5, 1, 2}，单独统计 0.2 rad/s 误差；
- 评估必须分桶报告，不能只看全局均值。

### 3.3 台阶相关奖励（按轮子改造）

| HIMLoco 奖励 | 作用 | 轮足改造 |
| --- | --- | --- |
| `foot_clearance` | 摆动脚高度 + 横向速度门控，防止贴地拖 | 用轮心高度替代脚高；只在 `abs(vxy)>0.1` 时生效 |
| `stumble` | 水平接触力 > 5×垂直力时惩罚，防踢台阶立面 | 对 4 个轮 body 计算；台阶边缘最容易触发 |
| `feet_contact_forces` | 接触力 > 100 N 惩罚，抑制砸台阶 | 轮接触力阈值可更低（30–50 N） |
| `base_height` / `orientation` | 机身高度/姿态 | 台阶上不要用固定目标；用死区 + 地形相对高度 |
| `dof_pos_limits` | 关节限位软惩罚 | 保留，台阶上腿型变化大 |

### 3.4 域随机化（比 Project1 完整）

- 摩擦 0.2–1.25；恢复 0（建议 0–0.3）；连杆质量 0.9–1.1；机身载荷 -1…+2 kg；COM ±5 cm；
- 电机强度 0.9–1.1；kp/kd 0.9–1.1；初始关节位置 0.5–1.5×默认；
- 外力 ±30 N / 8 s；推 1 m/s / 16 s；动作延迟 0–15 ms（decimation 内插值）。

### 3.5 HIM 实现核对（Project1 已实现，只核对不重写）

`rsl_rl/modules/him_estimator.py` / `him_ppo.py` 与 Project1 `him.py` 的差异点：

| 项 | HIMLoco | Project1 | 建议 |
| --- | --- | --- | --- |
| 原型数 | 32 | 16 | 先保持 16；若 swap loss 不降再试 32 |
| 速度标签 | 下一时刻 `base_lin_vel`（`next_critic_obs`） | 当前 `v_t`（按论文定义） | 记录对比，不要同时改两个变量 |
| 响应目标 | 下一时刻去指令本体状态 + 真实速度 | 同 | 一致 |
| 估计器优化器 | 独立 Adam，lr 跟随 PPO | 独立 Adam，lr 按比例跟随 | 一致 |
| Sinkhorn | eps=0.05，3 次 | 同 | 一致 |
| 原型归一化 | 每步 normalize | 同 | 一致 |
| target 分支 | 与 encoder 一起被对比损失训练 | 同 | 一致 |

> 结论：HIM 算法本身不需要从 HIMLoco 再抄一遍；把上面几项写进回归测试即可。

### 3.6 不要借

- Isaac Gym / legged_gym 代码、`heading_command=True`（我们要 rad/s 速率指令，不是航向保持）、Go1 的 12 自由度奖励；
- HIMLoco 是 **CC BY-NC-SA 4.0**（非商用 + 相同方式共享），rl_training 是 BSD-3。若要商用，只借鉴设计，不复制代码。

---

## 4. 目标差距

| 目标 | 现状 | 差距 | 方案 |
| --- | --- | --- | --- |
| 平地 2 m/s | 默认 stage 上限 1.0；Drive 扩到 2.0 但停在 stage 6（1.5）；1.5–2 m/s 样本 4.3–4.5% | 高速样本不足；动作/轮速尺度与 clip 的耦合 | 固定 20% 高速桶；单独统计；确认 30 rad/s × clip 1 的轮速余量 |
| 转弯 0.2 rad/s | 偏航误差 0.06–0.10；课程阈值 0.08（占 0.2 的 40%） | 核太松、阈值不随指令缩放、缺专门样本 | 偏航核 std 0.05–0.15 或相对误差；精度转向桶；M20 的 turn-gated 项 A/B |
| 2 m/s 上 20 cm 台阶 | 地形只有 1–5 cm 台阶；无台阶奖励；动作范围仅 ±0.5 rad | 地形、奖励、动作范围、终止条件都要改 | 见 §3.1/3.3；当前方案采用 0.05–0.20 m 课程和 per-wheel 落脚奖励 |
| 实机迁移 | 训练 kp 400/10，旧策略 kp 80/2；轮 kd 5 vs 0.6 | 可能的“仿真里很硬、实机振” | 先确认真实控制器增益；MuJoCo sim2sim；延迟/armature |

### 4.1 关于 0.2 rad/s 的一个细节

指数跟踪核 `exp(-e²/std²)` 的 std 决定了“多小算好”。M20 用 `std=sqrt(0.5)=0.707`，对 2 rad/s 合理，但对 0.2 rad/s 太松：完全不转时仍有 `exp(-0.08)=0.92` 的奖励。Project1 用 0.15，已经好很多，但 0.2 rad/s 的 0.06 误差仍只损失 15% 奖励，梯度偏弱。

建议：
- 对 `|wz_cmd|<0.5` 的样本用 `std=0.05–0.08`；
- 或者用相对核 `std = max(0.05, 0.25*|wz_cmd|)`；
- 同时保留一个大指令核（`std=0.5`），避免大转向学不会。

### 4.2 关于 2 m/s 上 20 cm 台阶

- 0.20 m 台阶、0.30 m 踏面、2 m/s → 6.7 步/s，属于高难度目标；训练必须依靠 0.05–0.20 m 的台阶课程和落脚进度奖励。
- 轮半径 0.095 m < 台阶高度，轮子不可能滚上去，必须“抬轮—放—滚”，所以**台阶奖励的核心是抬轮高度和落地时机**，不是速度跟踪；
- 台阶上机身会持续俯仰（前后轮在不同级），`flat_orientation` 不能太重；用 `bad_orientation` 终止 + 温和的姿态惩罚；
- 机身长 0.80 m、轮距 0.41 m、台阶宽 0.30 m，**台阶宽度至少 1.0 m**，否则轮子会骑在边缘。

---

## 5. 建议方案（分阶段，不写代码）

### Phase 0：审计（1–2 天）

1. 用固定姿态在 MuJoCo/Isaac 里核对：默认姿态四轮对称（§1.2a）、+轮速动作直行还是自转（§1.2b）、各关节符号；
2. 记录当前策略的动作饱和率（逐关节）、轮速/力矩饱和率；
3. **确认真实 K204 的 Kp/Kd、控制频率、轮速环增益、力矩-转速曲线、速度上限**；
4. 锁定“训练=部署”的一组参数：obs 53 维、动作尺度、clip、kp/kd、控制 20 ms。

### Phase 1：平地 2 m/s + 0.2 rad/s（3–5 天）

- 环境：M20 结构的 flat env；obs 53 维（指令 2/2/0.25、角速度 0.25、重力、腿位置 12、关节速度 16×0.05、上次动作 16）；
- 动作：腿 0.125/0.35/0.5（clip 先保持 1.0，平地上够用）；轮 30 rad/s；
- 指令：20% 零速、20% 纯偏航（0.15–0.5）、15–20% 高速（1.5–2.0）、其余混合；**不要一开始就跑全局课程**；
- 先用普通 PPO（不用 HIM）跑 5k–8k iter，把环境和奖励调通；HIM 后接；
- 验收：32 env、固定指令、20 s、剔除前 1 s：`|vx-2|<0.15`、`|wz-0.2|<0.05`（原地与 2 m/s 两种）、摔倒 <2%、四轮接触 >95%、pitch 均值 <0.08 rad。

奖励起点（以 M20 为骨架、按 0.2 rad/s 调核；第一轮只作为起点，逐项 ablation）：

| 项 | 权重 | 备注 |
| --- | --- | --- |
| `track_lin_vel_xy_exp` | 5.0 | std 0.5 |
| `track_ang_vel_z_exp` | 3.0 | 小指令 std 0.05–0.08，大指令 0.5 |
| `lin_vel_z_l2` | -2.0 | |
| `ang_vel_xy_l2` | -0.02 | |
| `flat_orientation_l2` | -2…-5 | 不要 -50；台阶阶段再降 |
| `base_height_l2` | -0.5 | target 0.55，deadband 0.03–0.05 |
| `joint_torques_l2` | -2.5e-5 | 只腿 |
| `joint_acc_l2` | -2e-7 | 只腿 |
| `action_rate_l2` / `action_smooth_l2` | -0.01 / -0.025 | 或 Project1 的 leg_target_smoothness |
| `stand_still` | -1.0 | 只腿，指令门控 |
| hipx / hipy / knee 姿态 | -3 / -1.5 / -0.75 | 先只开 hipx；转弯/高地形门控 |
| `wheel_contact` | 0.1–0.5 | 只平地；台阶阶段关 |
| `undesired_contacts` | -1.0 | 腿 link |
| `contact_forces` / `stumble` | -1.5e-4 / -0.5 | 轮；台阶阶段加 |

### Phase 2：台阶（5–8 天）

- 地形：IsaacLab 自带 `pyramid_stairs`/`pyramid_stairs_inv`，0.05–0.18、0.30、比例 0.25+0.25；保留 40–50% 平地/缓坡，防止 2 m/s 遗忘；
- 奖励：加 air-time（高度门控）、stumble、接触力；放松 hipy/knee 姿态惩罚（高地形 ×0.1）；关掉/门控 `wheel_contact`；
- 终止：机身接触保留但加力阈值；腿接触不再直接终止；
- 课程：台阶高度 0.05 → 0.10 → 0.20 m，速度目标保持 2.0 m/s；10 cm 只用于诊断，不作为最终验收。
- 验收：直楼梯 10 级、0.20/0.30、2.0 m/s 连续 20 s，成功率 >80%、摔倒 <10%、机身接触 0、无关节饱和 >20%。

### Phase 3：HIM（3–5 天）

- 把 Phase 1/2 的环境接到 HIM actor（53×6 → 318），对比 PPO 基线；
- 只改算法，不同时改环境和奖励；
- 验收：同 Phase 1/2 指标不退化，且扰动/摩擦变化下更稳。

### Phase 4：DR + sim2sim（3–5 天）

- 打开完整 DR：摩擦、恢复、质量/COM/惯量、执行器增益/延迟、外力/推；
- 用 `K204_deploy` 的 MuJoCo（URDF/MJCF 与训练端 md5 一致）跑同一 ONNX：站立、0.2 rad/s、2 m/s、0.20 m 台阶，各 30–60 s；
- 再上实机。

> 资源估算：4096 env、Project1 约 8–10 s/iter；8k iter ≈ 20–24 h/次。每个 Phase 预留 2 次训练 + 评估。

---

## 6. 移植陷阱清单

1. **默认姿态**：不要抄 M20（§1.2a）；用 FK 验证四轮 x/y 对称、轮底 z=0。
2. **轮速符号**：左 + 右 -；镜像奖励、动作镜像、右侧 scale 都要处理。
3. **镜像奖励符号**：redDog 是 fl=-fr、hl=-hr；M20 的 `joint_mirror` 差值不适用，用求和。
4. **动作 clip/scale 与部署绑定**：改 clip 必须改 `policy_action_clip_`；改 scale 必须改 `policy_action_scale_robot_`。
5. **增益**：400/10/5 与 80/2/0.6 只能有一套是实机；先确认。
6. **观测缩放**：指令 2/2/0.25 不能丢；53 维顺序不能变（部署端写死）。
7. **终止条件**：台阶上不能“腿碰地就终止”；但也不能完全放开机身接触。
8. **地形高度扫描**：台阶边缘的扫描点会同时打到上下两级，mean 会被拉偏；用中位数/分位数 + 死区，别用单点。
9. **奖励叠加**：M20 一套 + Project1 一套会双重惩罚姿态；先选一套，逐项 ablation。
10. **遗忘**：台阶训练保留 40–50% 平地/高速样本，分桶评估。
11. **许可**：HIMLoco 是 CC BY-NC-SA，商用只能借鉴设计。
12. **地形比例**：Project1 现有台阶 1–5 cm，不要误以为“已经在练台阶”。

---

## 7. 待确认

1. **实机 K204 的关节控制器**：Kp/Kd、控制频率、轮速环增益、力矩-转速曲线；URDF 的腿速度上限 14.66 rad/s 是否与实机一致（对这个腿长偏慢，可能限制台阶摆动）。
2. **台阶规格**：rise/tread/宽度/材质，是连续楼梯还是带平台；目标 2 m/s、20 cm 是 10 级连续还是短段。
3. **指标定义**：2 m/s / 0.2 rad/s 是连续 20 s、还是短段；是“2 m/s 同时 0.2 rad/s”还是两者分别。
4. **是否允许策略用外感知**（height scan 进 policy）；目前 HIM 是 blind，部署也没有感知。
5. **代码基线**：继续 Project1，还是把 Project1 迁到 RedDogRL 新仓（建议后者只做目录迁移，不重写）。
6. **GPU/时间预算**：4096 env、单卡 20 h/次，能排几轮。
7. **商用许可**：决定 HIMLoco 代码能不能直接抄。

---

## 附录：关键文件索引

| 内容 | 路径 |
| --- | --- |
| redDog URDF/MJCF | `RedDogRL/assets/redDog/{urdf/redDog.urdf, mjcf/redDog.xml}` |
| 现有 HIM 环境/奖励 | `Project1/config/tasks/velocity/{flat_env_cfg.py, rough_env_cfg.py, him_env_cfg.py, mdp.py, commands.py}` |
| 现有 HIM 算法 | `Project1/him.py` |
| 现有机器人配置 | `Project1/config/red_dog_cfg.py` |
| 部署参数（HIM / 旧策略） | `K204_deploy_current_20261027/src/mujoco_deploy/src/state_machine/parameters/{him_control_parameters.cpp, k204_control_parameters.cpp}` |
| M20 环境 | `rl_training/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/` |
| M20 资产/执行器 | `rl_training/source/rl_training/rl_training/assets/deeprobotics.py` |
| 轮足 MDP 扩展 | `rl_training/.../velocity/mdp/{commands.py, rewards.py, observations.py, curriculums.py}` |
| M20 URDF（对照） | `robot_lab/source/robot_lab/data/Robots/deeprobotics/m20_description/urdf/m20.urdf` |
| Go2W URDF（对照） | `robot_lab/source/robot_lab/data/Robots/unitree/go2w_description/urdf/go2w_description.urdf` |
| HIM 算法参考 | `HIMLoco/rsl_rl/rsl_rl/{modules/him_estimator.py, modules/him_actor_critic.py, algorithms/him_ppo.py}` |
| HIM 地形/课程/奖励 | `HIMLoco/legged_gym/legged_gym/{utils/terrain.py, envs/base/legged_robot.py, envs/base/legged_robot_config.py}` |
| IsaacLab 自带台阶地形 | `IsaacLab/source/isaaclab/isaaclab/terrains/config/rough.py`（`pyramid_stairs` / `pyramid_stairs_inv`） |
