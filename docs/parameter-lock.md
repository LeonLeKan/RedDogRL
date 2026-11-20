# 参数速查（最终版）

> 完整设计、推导、奖励/课程/验收见 [design.md](design.md)。
> 本文只是速查表。早期版本的 `0.4268/0.8536`、`130/14.66`、`clip 1/2`、`0.35/0.5/30`、`400/10`、`53 维 + MLP` 均已作废，以本文和 `design.md` 为准。

## 1. 默认姿态（K204 内收）

| 腿 | hipx | hipy | knee | wheel |
| --- | --- | --- | --- | --- |
| fl | 0 | -0.8 | -1.4 | 0 |
| fr | 0 | +0.8 | +1.4 | 0 |
| hl | 0 | +0.8 | +1.4 | 0 |
| hr | 0 | -0.8 | -1.4 | 0 |

- 站高 **0.4755 m**；轮心 x ±0.2818，y ±0.2062；前后/左右对称。
- 静载：hipx 11.72 / hipy 3.85 / knee 14.24 N·m；kp 80 静差 0.146 / 0.048 / 0.178 rad。

## 2. 执行器

| 组 | kp | kd | effort | velocity | armature |
| --- | --- | --- | --- | --- | --- |
| 腿 | 80 | 2 | 76.4 | 12.57 | 0 |
| 轮 | 0 | 0.6 | 21.6 | 79.3 | 0.00243216 |

- 训练侧 `DelayedPDActuatorCfg`：`min_delay=0, max_delay=3`（物理步，0–15 ms）；K204 runner 无显式 delay。策略观测带均匀噪声 `OBS_NOISE`（见 `config/red_dog_cfg.py`）。
- 控制 0.02 s（50 Hz）；仿真 dt 0.005，decimation 4。

## 3. 动作（16 维）

| 段 | 维度 | 目标 | scale |
| --- | --- | --- | --- |
| 腿位置 | 12 | hipx/hipy/knee | 0.125 / 0.25 / 0.25 |
| 轮速 | 4 | wheel | 5.0 rad/s |

- 顺序：每腿 `hipx, hipy, knee, wheel`（fl → fr → hl → hr）。
- 全局 clip **±100**；`last_action` 也是裁剪后的值。
- 目标 = `action × scale + default`；轮目标 = `action × 5.0`。

## 4. 观测（59 × 6 = 354）

| 段 | 维度 | 内容 | 缩放 |
| --- | --- | --- | --- |
| 指令 | 3 | vx, vy, yaw | 2, 2, 1.0 |
| 相位 | 2 | sin, cos（0.5 s） | 1 |
| 角速度 | 3 | base_ang_vel | 0.25 |
| 重力 | 3 | projected_gravity | 1 |
| 位置 | 16 | 12 腿（相对默认）+ 4 轮强制 0 | 1 |
| 速度 | 16 | 全部 16 关节 | 0.05 |
| 上次动作 | 16 | 每腿 4 维 | 1 |

- 历史 6 帧，**newest 在 head**。
- 相位每 episode 重置；`run_cnt × 0.02 mod 0.5 / 0.5`。

## 5. 策略（HIM-59）

| 模块 | 输入 | 隐藏 | 输出 |
| --- | --- | --- | --- |
| encoder | 354 | 128 → 64 | 19（3 速度 + 16 latent） |
| target（训练） | 59 | 128 → 64 | 16 |
| actor | 78 | 512 → 256 → 128 | 16 |
| critic | 243 | 512 → 256 → 128 | 1 |
| prototype | — | — | 32 × 16 |

- latent L2 归一化（eps 1e-12）；速度标签真实 base_lin_vel × 2.0。
- target 输入 = 下一帧 59 去指令 3 + 真实速度 3 = 59；对比 Sinkhorn eps 0.05 / 3 次，temp 3.0。
- PPO：**24 steps/env**、5 epochs、4 minibatches、lr 1e-3、KL 0.01、entropy 0.003、gamma 0.99、lam 0.95、clip 0.2。
- estimator：Adam lr 1e-3、grad clip 10、lr 跟随 PPO。

## 6. 指令

- `heading_command = true`；Q/E yaw-rate 经 0.5 Hz 低通并积分到连续 heading target；heading controller 输出上限 ±0.8 rad/s；训练原地转桶 ±0.1–0.8 rad/s，保持 1–2.5 s。
- 观测缩放 **(2, 2, 1.0)**；yaw command 使用有上限的 heading-controller 输出，活动平滑角速度只用于跟踪奖励。
- `rel_heading_envs = 1.0`；所有 env 走 heading。
- 停车桶 `is_standing_env=True`：每步 `(vx, vy, wz)=0`，不再用 heading 控制器保航向。
- 原地转桶 `vx=vy=0` 但 `is_standing_env=False`，仍保留 `wz`；两者不能按线速度是否为 0 区分。
- 指令桶、地形限速、奖励/课程见 `design.md` §4。
- K204 转向语义：yaw-rate 输入，0.5 Hz 低通，保持 1–2.5 s，积分进 heading target；松键/超时后目标锁存。
- 原地转 20%，yaw rate **±0.1–0.8**；精度转向 15%，yaw rate ±0.1–0.3；高速桶 1/3 直行、1/3 ±0.05–0.1、1/3 ±0.1–0.3；组合桶 5%，±0.1–0.5。
- 后退：直行/组合桶各一半负 vx；台阶另加 20% 负 vx 桶；前进/后退上限均 **2.0 m/s**，再受地形 cap；精度/高速桶只前进。
- `track_ang_vel_z_exp` 权重 3.0，active yaw-rate std 0.15；**零指令 `|wz|<0.05` 且 `|vy|≤0.1` 时 std 0.1**（停车/直行抗漂移）。
- 横移：纯横移 **20%**；上限 flat 0.4 / stairs 0.2 / rough 0.3，纯横移下限 flat 0.2 / stairs 0.12 / rough 0.15；组合桶 5% 同时给 vx+vy，vx≥1.0 时 vy=0。上限不超 K204 键盘 0.2×2.0=0.4。
- 楼梯：40% 前进 **0.5–2.0 m/s**、40% 后退 **0.5–2.0 m/s**、0% 横移（台阶上轮子只能沿 x 滚动、中心平台约 1 m，1 万轮训练位移比仅 0.03）、20% 转向（vx 0.3、yaw ±0.3 rad/s），不采 stop。前进/后退按结构对称取等比例；可用 `train.py --stair_command_mix` 临时覆盖。
- 平地直行站姿：`flat_straight_stance` weight -0.5，`|vx|>0.5 && |vy|<0.1 && |wz|<0.1`、只 flat；四轮轮心相对机身的 xy 与默认位姿（±0.281822 / ±0.206179）比较，deadband 0.03、误差尺度 0.05。
- 楼梯姿态：`terrain_orientation_l2` weight -30；flat 压 pitch/roll；stairs 只压 roll，pitch 在 ±0.40 rad 内不罚、超出 ×0.25；`stair_pitch_posture=+0.5`，按前/后轮台阶高度差跟踪 pitch（相邻台阶约 `atan(step_height/0.5636)`），横移/转向不要求。
- 楼梯落脚：`supported_stair_progress=0.5`（每个轮子首次落到更高台阶，四轮平均后再乘权重）、`stair_rear_lift=0.25`（只上行前进、前轮已在外圈平台、后轮站在最后一级台阶时，奖励后轮向平台升高的势函数变化量；抬起再放下总和为零）、`stair_stall=-0.5`、`wheel_contact_loss=-0.2`（只楼梯，带一步接触滞回）。台阶前进**不使用** `feet_air_time`/`feet_clearance`。
- 平地转向/横移：`feet_air_time_ang_z_M20` 保留 +10（threshold 0.2），只对 `flat` 的 yaw/vy 指令生效；`rotation_gait_*` 同样只对 flat 生效；`wheel_contact=0.3` 只平地处生效。
- 楼梯课程：`required_stair_steps=(3,4,6,7,8,11,11,11,11,11)`，台阶 0.05–0.20 m；按 `best >= required` 升级；非楼梯仍按距离；`terrain_levels` 上限 row 9，`max_init_terrain_level=1`。
- rough 摔倒惩罚：`bad_orientation_penalty=-250`，与姿态和机身接触终止配合。
- `wheel_contact` weight 0.3，只平地生效；楼梯用 `wheel_contact_loss`，不奖励四轮持续接触。
- 台阶 `hipy/knee` 的 0.1 缩放只在行走/转向时生效；停车/低速恢复 1.0。
- 基础 `gait_level` 仍按 env 地形类别：flat 子地形 = 0，stairs/rough = 全局 `exp(mean-3)`；但它只缩放 flat 转向/横移的 air-time/rotation。楼梯前进由落脚进度驱动，不再依赖 `gait_level`。

## 7. 部署

- ONNX 输入 `[batch, 354]`，输出 `[batch, 16]`；图内含 encoder + actor；target/prototype 不导出。
- K204 runner 不改；部署前在 MuJoCo 跑站立、0.2 rad/s 斜坡、2 m/s、20 cm 台阶；10 cm 仅作诊断对照。
- 必须对齐：16 默认姿态、4 组 kp/kd、16 动作 scale、clip 100、观测顺序/缩放、6 帧 newest-first、q16 四个零、phase 0.5 s、动作每腿 4 维。
