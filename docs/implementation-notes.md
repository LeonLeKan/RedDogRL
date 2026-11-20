# 实现说明与设计核对

本文记录两件事：

1. `docs/design.md` 没有写死、但代码必须选一个值的点；
2. 代码逐项对照设计文档的结果，以及明确留到后续的项。

设计本身仍以 [design.md](design.md) 为准，本文不改变任何设计决策。

---

## 1. 文档留白处的实现选择

| 项 | 文档 | 代码选择 | 原因 |
| --- | --- | --- | --- |
| 横向速度 `vy` | §4.3 现在定义：纯横移 20%，组合桶同时给 vx+vy | 上限 flat 0.4 / stairs 0.2 / rough 0.3 m/s，纯横移下限 flat 0.2 / stairs 0.12 / rough 0.15；组合桶 `\|vx\|≥1.0` 时 `vy=0` | 5600 轮没有学会横移，原纯横移只有 10% 且均匀采到接近零；现在提高占比和下限，但不超过 K204 键盘 0.2×2.0=0.4 m/s |
| 动作延迟 | §2.3/§4.6 写 `max_delay=1`，同时写“0–20 ms” | `DelayedPDActuatorCfg(min_delay=0, max_delay=3)`，即 0–15 ms | IsaacLab 的 delay 单位是物理步（0.005 s）。实机链路（200 Hz 观测快照、ONNX 推理、EtherCAT）延迟不止 5 ms，`max_delay=1` 太小。此前不敢加大，是因为延迟组件在缓冲区未填满时回放 reset 后最早的一条指令，而那条是关节零位目标（腿伸直），`max_delay=4` 时每次 reset 机身会抬高约 8 cm。现在 `K204Action.reset` 里立即把默认姿态写进 PD 目标（`apply_actions()`），实测 `max_delay=3/4` 的 reset 后高度曲线与无延迟逐点一致 |
| critic 的 53 维 | §3.2 只给总数 243 = 53 + 3 + 187 | `[ang_vel 3, gravity 3, command 3, 12 腿 q, 16 dq, 16 last_action]` = 53，再接真实 `base_lin_vel 3` 和 `height_scan 187` | 轮子绝对角度恒为 0，M20 的 16 维 q 里 4 个轮位置没有信息；用 12 维腿 q 保持 53 的总数，且速度在 `[53:56]` 供 HIM 目标使用 |
| 楼梯落脚进度 | W1W_2 的 `supported_stair_progress` / `stair_stall` | 新增 `stair_course.py`：按轮子维护 `wheel_best`，只有落到更高一级台阶才给增量；整机 `best` 用于课程升级；`stair_stall` 惩罚顶着台阶不前进 | 不奖励单纯抬腿/悬空；单轮奖励和整机升级分开，避免碰一下高处就升级 |
| 初始根位姿 | §4.1 只给“出生高度 0.4755 + 2–5 mm” | x/y ±0.2 m，z +2–5 mm，roll/pitch ±0.3 rad，yaw ±π，速度 x/y ±0.2、roll/pitch ±0.05 | 台阶中心平台实际 1.0 m 宽（±0.5 m；`platform_width=1.5` 只决定级数），轮心相对 root 最远约 0.30 m；±0.5 m 在 9 级台阶会把轮子放到第一级台阶内部（实测右前轮卡死并导致长期抬轮），±0.2 m 留出轮宽余量；roll/pitch 取 M20 的值 |
| 停车命令 | §4.3 只写停车桶 yaw 输入为 0 | `is_standing_env=True`，每步 `(vx, vy, wz)=0`；原地转桶 `vx=vy=0` 但 `is_standing_env=False`，保留 heading 控制器的 `wz` | 参考 IsaacLab `UniformVelocityCommand`/rl_training M20：停车时机器人 yaw 漂移会让 heading 控制器输出 `wz`，策略无法区分“保航向”和“转向指令”，会触发 rotation/air-time 奖励并抬腿。只有真正停车桶清零；原地转必须保留 `wz`，不能按线速度是否为 0 判断 |
| K204 转向语义 | §4.3 原写固定 Δψ 桶 | yaw-rate 输入 **±0.1–0.8 rad/s**，0.5 Hz 低通，保持 1–2.5 s，积分进连续 `heading_target`；松键/超时后目标锁存；heading 输出上限 **±0.8 rad/s** | K204 `keyboard_interface.hpp` 的 `heading_target_scale_ += filtered_yaw_*dt`、`max_yaw=0.8`、0.5 Hz；训练侧保留未包角的目标，避免持续转向跨过 π 时反向跳变 |
| 后退指令 | §4.3 原直行/组合只有正 vx | 直行/组合各一半负 vx；台阶单独 20% 负 vx（0.5–2.0 m/s）；前进/后退均使用 **2.0 m/s** 上限，再受地形 cap；精度/高速桶只前进 | 该机器人正走和倒走的运动能力接近，不再人为压低后退速度；原楼梯桶全是正 vx，策略完全没有倒着上/下台阶的样本，现在补齐 |
| 四轮接地/离地 | 设计没有 | `wheel_contact=0.3` 只平地；楼梯用 `wheel_contact_loss=-0.2`，有运动指令时惩罚离地轮，恰好一轮离地时按 relief 减免 | 平地转向需要抬对角轮；楼梯需要允许单轮越障，但不能整机悬空 |
| 高地形 joint 惩罚 | §4.4 台阶 `hipy/knee` 惩罚 ×0.1 | 仅行走/转向时 ×0.1；停车/低速恢复 ×1.0 | 0.1 是为了走台阶时腿能适应台阶高度；停车/低速时恢复完整惩罚，避免停在台阶上把一条腿抬起来 |
| `gait_level` 缩放哪些项 | §4.7 写“缩放 air-time/rotation/feet_slide” | 仍只缩放 `feet_air_time_ang_z_M20`、`rotation_gait_status`、`rotation_gait_symmetry`、`feet_slide_ang_z_cmd`；但 air-time/rotation 只对 flat 生效 | 楼梯改用落脚进度；全局 gait 不再决定楼梯奖励 |
| 平地任务的 `gait_level` | §4.7 “平地≈0” | 基础 `gait_level` 恒为 0；纯转向/横移的抬腿项使用 0.5 起步的命令门控 | 平地直行不强制迈步，但原地转向和侧移仍保留抬腿学习信号 |
| rough 内 flat 子地形的 `gait_level` | §4.7 写“平地≈0”，但 M20 rough 没有 flat | 基础 `gait_level_tensor` 按 env 地形类别：flat→0，stairs/rough→全局值；flat 转向/横移额外使用 0.5→1.0 的抬腿奖励；楼梯不使用 air-time/rotation | M20 用 flat/rough 两个任务；红狗 rough 含 18% flat。楼梯改落脚进度后，global gait 只影响 flat 转向/横移，不再卡楼梯学习 |
| 转弯命令范围 | §4.3 原写固定 Δψ ±0.1–0.5 | 原地转 20%，yaw rate **±0.1–0.8** 保持 1–2.5 s；高速桶 1/3 给 **±0.1–0.3** | K204 的 Q/E 是持续 yaw-rate 输入，不是固定目标；原固定 Δψ 只能训练一次小修正，前进+转向会转一下后停住。现在目标持续积分，策略会看到持续 `wz` |
| yaw 跟踪 std | §4.4 原建议小指令 0.05–0.1 / 大指令 0.5 | 转向/横移 `std=0.3`；`\|wz\|<0.05 && \|vy\|≤0.1` 时 `zero_std=0.1` | 0.075 让 0.2 rad/s 指令下“完全不转”和“转对”的奖励差接近零；0.3 对部分转动有梯度；纯横移允许小幅 yaw，否则轮式底盘没有侧滑空间；停车/直行仍用 0.1 抗漂移 |
| 平地直行站姿 | M20 没有轴距/轮距项，只有 `joint_mirror` 对角对 | 新增 `flat_straight_stance`，-0.5；四轮轮心相对机身的 xy 与 K204 默认位姿比较，3 cm deadband，`\|vx\|>0.5 && \|vy\|<0.1 && \|wz\|<0.1`、只 flat | 5600 轮实测发现前/后侧腿会向另一侧靠拢；关节镜像只能间接约束轴距，轮心位置同时覆盖轴距、轮距和轴向偏移。转弯/台阶仍不限制 |
| 楼梯机身姿态 | §4.4 只有 `flat_orientation` | `terrain_orientation_l2`：flat 压 pitch/roll；stairs 只压 roll，pitch 在 ±0.40 rad 内不罚、超出 ×0.25；`stair_pitch_posture=+0.5` 按前/后轮台阶高度差跟踪 pitch | 5600 轮实测机体在台阶上一直水平、前后轮硬顶台阶；20 cm/0.30 m 坡角 0.588 rad，机身按轮距约 0.34 rad；原 -30 水平项会把自然俯仰压掉。目标由实际轮高差给出，倒车也能用；横移/转向不强制 |
| `base_height` 的台阶处理 | §4.4 “台阶上地形相对/关闭” | 始终使用 3×3 小 scanner 的地形相对高度，deadband 0.04 | 地形相对比按任务切换更连续；deadband 保证 3 cm 左右的 PD 静差不受罚 |
| 终止去抖 | §4.5 “加 0.05–0.1 s 去抖” | bad_orientation 0.05 s，low_height 0.1 s，base_contact 直接用 contact sensor 的 `current_contact_time > 0.15 s` | contact sensor 已经维护连续接触时间，不需要再加一层缓冲 |
| terminal target | §3.2 “reset 时不能拿新 episode 的帧” | 打开 `compute_final_obs=True`，训练循环在 `(terminated \| time_outs).any()` 时用 `extras["final_obs"]` 作为 `o_{t+1}` | IsaacLab 3.0 的 same-step autoreset 会在返回前 reset；`final_obs` 是 `_reset_idx` 之前的末状态。非终止 env 的 final_obs 与返回 obs 在 target 用到的维度上相同 |
| 观测噪声 | 文档没有写 | 策略观测里的角速度、重力、关节位置、关节速度加均匀噪声 `OBS_NOISE = ±(0.2 rad/s, 0.05, 0.01 rad, 1.5 rad/s)`（原始单位，缩放之前）；指令、相位、`last_action` 不加；critic 不加 | 训练无噪声时，策略对传感器噪声极敏感：离线对比中 v3 的输出抖动约为参考策略 Oct26 的 8–10 倍，且 MuJoCo 无噪声无延迟，这正是实机颤抖而仿真正常的原因。噪声在 `k204_obs` 内、入历史之前加，因为实机的历史帧里存的就是带噪声的测量；数值取 legged-gym 常用量级，待实测站立数据后再校准 |
| 恢复训练 | 文档没有写 | 只恢复 actor/critic/优化器和 iteration；不恢复地形等级/gait_level | 保持实现简单；续训时地形从 `max_init_terrain_level=0–2` 重新开始，已在 README 说明 |

---

## 2. 逐项对照

| design.md | 要求 | 代码 | 状态 |
| --- | --- | --- | --- |
| §1.1 | 16 DOF、41.12 kg、轮 0.095/0.054、K204 76.4/12.57、21.6/79.3 | `config/red_dog_cfg.py` | 一致；URDF 的 130/14.66 不作为训练限幅 |
| §1.2 | K204 内收姿态，站高 0.4755 | `config/red_dog_cfg.py`、`check_pose.py` | 一致；实测静态 0.4755，关节与目标逐项相等 |
| §1.4 | 轮轴 fl/hl -y、fr/hr +y；左右镜像 `q_left=-q_right` | URDF；`K204Action` 不做符号变换 | 一致；动作顺序 fl→fr→hl→hr，每腿 hipx/hipy/knee/wheel |
| §2.1 | 59 维帧、6 帧 newest-first、轮位置 0 | `mdp.k204_obs` | 一致；实测帧与独立构造的参考逐位相等 |
| §2.2 | 16 动作、scale 0.125/0.25/0.25/5、clip 100、每腿 4 维 | `mdp.K204Action` | 一致；自定义 action term 避免了内置 12+4 分组顺序 |
| §2.3 | kp/kd 80/2/0.6、effort/vel 76.4/12.57、轮 21.6/79.3、delay、friction 0、soft limit 0.9 | `config/red_dog_cfg.py` | 一致；delay 见 §1 说明 |
| §2.4 | heading、stiffness 1.0、clamp ±1、all envs | `commands.py` | 一致；`vy=0` 见 §1 |
| §2.5 | HIM 354→128→64→19，actor 78→512→256→128→16 | `him.py` | 一致；ONNX 图内 7 个 Gemm（3 encoder + 4 actor） |
| §3.1 | target 59→128→64→16；critic 243 | `him.py` | 一致 |
| §3.2 | 速度 MSE、swap、Sinkhorn 32/3.0/0.05×3、PPO 24/5/4/1e-3/0.01/0.003、estimator Adam 1e-3/clip 10 | `him.py`、`ppo_cfg.py` | 一致 |
| §3.3 | ONNX 只含 encoder+actor | `export_onnx.py` | 一致 |
| §4.1 | 4096 env、8×8/10×20/border 20、contact history 3/update 0.005、scanner 187/9、PhysX iter 4/1、patch 10×2^15 | `env_cfg.py` | 一致 |
| §4.2 | flat 0.15–0.2；上下台阶各 0.2–0.25；boxes 0.1；rough 0.1–0.2；slopes 0.1；0.05–0.20/0.30；max_init 0–1；stair course | `env_cfg.py` | 比例 0.18/0.21/0.21/0.10/0.15/0.10；`required_stair_steps=(3,4,6,7,8,11,11,11,11,11)` |
| §4.3 | 七类桶 10/15/20/15/20/15/5；10 s；vx 限速 2.0/2.0/2.0，vy 0.4/0.2/0.3；组合桶同时给 vx+vy，\|vx\|≥1.0 时 vy=0；yaw rate 0.1–0.8 保持 1–2.5 s；0.5 Hz 低通 | `commands.py` | 一致；桶比例在 cfg 里校验和为 1；停车桶每步清零，原地转保留 `wz`；目标积分、松键锁存与 K204 对齐；stairs 40/40/0/20（前进/后退/横移/转向），前进和后退均 0.5–2.0，台阶上不采横移 |
| §4.4 | 奖励表 | `env_cfg.RewardsCfg`、`mdp.py` | `wheel_contact` 只平地；楼梯 `supported_stair_progress=0.5`、`stair_rear_lift=+0.25`、`stair_stall=-0.5`、`wheel_contact_loss=-0.2`、`stair_pitch_posture=+0.5`；`feet_air_time` 只 flat 转向/横移；`feet_clearance` 关闭；`flat_straight_stance`（-0.5，平地直行）；`terrain_orientation_l2` 在 stairs 放开 pitch |
| §4.5 | timeout 20 s；bad orientation 44°+0.05 s；low height scanner 0.18–0.20+0.1 s；base contact >0.15 s；leg link 不终止；出界 time_out | `env_cfg.TerminationsCfg`、`mdp.py` | 一致 |
| §4.6 | DR 表 | `env_cfg.EventCfg` | 除“第二阶段”的 motor strength/kp-kd 外均实现；见 §3 |
| §4.7 | terrain_levels + gait_level + 固定桶 + 地形限速 + 楼梯课程 | `mdp.py`、`commands.py`、`stair_course.py` | 非楼梯按距离；楼梯按 `best >= required_stair_steps`；上限 row 9；楼梯独立指令；gait_level 只缩放 flat 转向/横移 |
| §5 | 验收指标 | 未写进代码 | 属于评估阶段，用 `play.py`/评估脚本完成 |
| §6 | P0–P4 | 代码覆盖 P0 接口、P1/P2 训练；P3 还缺第二阶段 DR | 见 §3 |
| §7.1 | 部署逐项一致 | 见 README 的“和 K204 对齐的关键点” | 一致 |
| §7.2 | ONNX [batch,354]→[batch,16] | `export_onnx.py` | 一致；opset 17，dynamo=False |

---

## 3. 明确留到后续的项

1. **2 m/s warmup**：§4.3 标为可选，未实现。如果 2 m/s 初期不稳，再加 300–500 iter 的 vx 上限。
2. **HIMLoco 的 20% 高速环境保留**：§4.7 标为备选、默认不用，未实现。
3. **第二阶段 DR**：motor strength 0.9–1.1、kp/kd 0.9–1.1。当前 `randomize_actuator_gains` 已覆盖 0.85–1.15 的增益随机化；第二阶段的窄幅 0.9–1.1 和 motor strength 留到 P3。
4. **地形等级/gait_level 的 checkpoint 持久化**：当前恢复训练只恢复网络和优化器；地形重新从 0–1 开始。
5. **2 m/s、20 cm 台阶**：这是当前正式训练/验收目标。10 cm 只用于诊断课程和奖励是否正常，不能替代正式验收。20 cm 超过轮半径，必须抬腿并完成落脚。
6. **评估脚本**：验收表（20 s 均值、p95、失败率）需要单独写评估脚本；`play.py` 只打印粗略均值。

---

## 4. 已做的检查（未提交测试代码）

- `python -m py_compile` 全部文件通过。
- 平地/粗糙地形各跑过 `train.py --num_envs 2 --max_iterations 1`，env 创建、观测 354/243、动作 16、PPO 更新、checkpoint 保存通过。
- `check_pose.py --settle 100`：初始站高 0.4755、16 关节等于 K204 默认值、四轮接触力约 100 N。
- 独立构造 59 维参考帧与 `obs["policy"][:59]` 对比：max diff 0。
- 历史：reset 时 6 帧全部等于当前帧；之后 newest-first 平移；episode 超时后 `final_obs` 与返回 obs 不同。
- 轮向：左侧 fl/hl 负、右侧 fr/hr 正给目标，机器人沿 +x 前进（约 0.5 m/s，对应 5 rad/s × 0.095 m）。
- 指令采样（2000 个样本）：后退约 14.5%，后退范围扩展到 vx ∈ [-2.0, -0.2]；组合桶 vx+vy 同时非零；flat 的 |vy| ≤ 0.4、stairs ≤ 0.2、rough ≤ 0.3；|vx|≥1.0 的样本 vy=0。
- 9 级台阶出生位姿：x/y ±0.5 m 时轮心最远可到平台边缘外（平台半宽 0.5 m），轮子会嵌进第一级台阶；改为 ±0.2 m 后实测四轮 |x|,|y| ≤ 0.38 m，均在中心平台内。
- P0 命令：直接置 `is_standing_env=True` 后 `_update_command` 输出 `[0,0,0]`；置 False、heading 目标 +0.5 rad 时输出 `[0,0,0.5]`，停车与原地转已分开。
- P0 训练冒烟：`train.py --num_envs 2 --max_iterations 2` 正常退出；`Reward Manager` 中已注册统一的 `wheel_contact`。
- per-env gait：`gait_level=1`、地形类别 `[0,1,2,0]` 时 `gait_level_tensor` 输出 `[0,1,1,0]`；训练冒烟正常退出。
- 平地直行站姿改动：`flat_straight_stance` 已加入 `RewardsCfg`；按默认姿态 FK 得到四轮 xy 为 `(±0.281822, ±0.206179)`，3 cm deadband 内不罚；`py_compile` 和 rough/flat env cfg 实例化通过。
- K204 指令语义：固定 `yaw_rate=0.2`、保持 1 s 时，heading target 约 1 s 后累计 0.14 rad，`wz≈0.145`；阈值后滤波衰减、目标锁存，`wz` 继续平滑收敛；`train.py` 和 `play.py --manual` 冒烟正常。
- 旧模型实测：2 m/s 直行 base z 0.439、后腿偏离默认姿态；0.2 rad/s 连续指令转约 0.5 rad 后停住，横向 0.4 m/s 指令下实际侧向速度接近 0。
- ONNX：导出图 IO 为 `[batch,354]→[batch,16]`；ONNXRuntime 与 torch 前向 max diff ≈ 1.5e-7。
- 本轮楼梯落脚改造按用户要求未跑仿真冒烟；只做了 `py_compile`、配置实例化和指令/课程静态检查，训练验证留到下一轮。
- 5600 轮后的站姿/台阶姿态改动按用户要求未跑仿真；只做了默认轮心几何、奖励项实例化、stance/pitch 数值检查，以及 2.0 m/s 楼梯指令范围检查。
- 本轮倒车/横移/20 cm 改动：桶比例和为 1；楼梯桶（此后改为 40% 前进、40% 后退、0% 横移、20% 转向，见 4.3 行）；前进/后退均可采到 2.0 m/s；纯横移下限大于 0；两处台阶 `step_height_range` 均为 0.05–0.20；rough/flat env cfg 实例化通过。
- 楼梯几何复核：`stair_course.py` 按 IsaacLab 的 0.5 m 楼梯边界、1.5 m 中心平台和 0.3 m 踏面重算，8 m 地块得到 10 级台阶、级数 10；平台半宽按 `(地形 − 2×边框 − 2×级数×踏面)/2` 为 0.5 m（`platform_width` 只决定级数）。台阶高度不能按 `row/(rows-1)` 线性插值：IsaacLab 每个地形格的难度是 `(row+η)/rows`，η 随机，所以高度从 env 原点 z 反推为 `|origin_z|/(级数+1)`。此前这两处假设都错（平台半宽按 0.75 m、高度按线性插值），导致部分地形列上 `best` 被严重低估、课程晋级被卡住；误用整块地形尺寸则只会得到 2 级台阶。
