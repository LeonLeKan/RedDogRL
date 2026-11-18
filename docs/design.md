# redDog 训练方案（确认版）

> 版本：2026-11-05
> 目标：平地 2 m/s、转弯 0.2 rad/s（heading 模式）、小横移（≤0.4 m/s）、**2.0 m/s / 20 cm 上台阶**
> 机器人：redDog 16 DOF，URDF `assets/redDog/urdf/redDog.urdf`
> 部署真值：K204（`K204_deploy_current_20261027`）
> 环境/奖励/课程参考：rl_training 的 Deeprobotics M20 + HIMLoco 的台阶/训练经验
> 明确不采用：Project1 作为基线

---

## 0. 决策摘要

| 项 | 结论 | 状态 |
| --- | --- | --- |
| 机器人平台 | redDog 是 M20 平台改型（关节/连杆/网格命名一致，腿 0.25+0.25，轮 0.095） | 锁定 |
| 默认姿态 | K204 的“四腿内收”姿态：hipx 0，hipy ∓0.8，knee ∓1.4，站高 0.4755 | 锁定 |
| 部署接口 | 59 维帧 × 6 帧 = **354**，输出 **16**，K204 runner 不改 | 锁定 |
| 策略架构 | **HIM-59**：354→128→64→19 编码器；actor 78→512→256→128→16 | 锁定 |
| PPO | **24 steps/env**、5 epochs、4 minibatches、lr 1e-3、KL 0.01、entropy 0.003 | 锁定 |
| 执行器 | kp 80 / kd 2 / 轮 0.6；76.4 N·m / 12.57 rad/s；21.6 / 79.3 | 锁定 |
| 动作 | 每腿 4 维；scale 0.125/0.25/0.25/5.0；clip ±100 | 锁定 |
| 指令 | heading 模式；Q/E 角速度经 0.5 Hz 低通后积分到连续 heading target，再由 heading controller 输出 ≤0.8 rad/s；观测缩放 (2, 2, 1.0)；含 20% 纯横移、前进/后退（均 ≤2.0），vy ≤0.4 | 锁定 |
| 控制 | 50 Hz，6 帧历史，phase 0.5 s | 锁定 |
| 奖励 | M20 轮式奖励为底，做 8 处适配；平地保留转向/横移抬腿，台阶改为 per-wheel 落脚进度 + 停滞/离地惩罚 | 建议 |
| 课程 | 非楼梯用地形等级；楼梯用 per-env 落脚进度课程；固定指令桶（含纯横移）+ 地形限速 | 建议 |
| 目标 | 平地 2 m/s + 0.2 rad/s + 小横移；台阶 **2.0 m/s / 20 cm** | 待验证 |

**和早期方案的差异（以本文为准）**：默认姿态从 0.4268/0.8536 改为 0.8/1.4；执行器从 400/10/5 改为 80/2/0.6；限位从 URDF 的 130/14.66 改为 K204 部署的 76.4/12.57；动作 scale 从 0.35/0.5/30 改为 0.25/0.25/5；clip 从 1.0/2.0 改为 ±100；观测从 53 改为 59；策略从 MLP 改为 HIM-59；PPO 从 100 改为 **24 steps/env**；台阶目标为 **20 cm**，训练前进/后退指令均为 **0.5–2.0 m/s**；指令从 vx/yaw 增加 vy（纯横移 20%，上限 flat 0.4 / stairs 0.2 / rough 0.3 m/s，组合桶 vx≥1.0 时 vy=0）。

---

## 1. 机器人本体与默认姿态

### 1.1 本体参数

| 项 | 值 | 来源 |
| --- | --- | --- |
| 自由度 | 16（12 腿 + 4 轮） | URDF |
| 整机质量 | 41.12 kg | URDF 求和 |
| 机身质量 | 18.96 kg | URDF |
| 大腿 / 小腿 | 0.25 / 0.25 m | URDF |
| 轮半径 / 轮宽 | 0.095 / 0.054 m | URDF 碰撞体 |
| 髋 x | ±0.2241 m | URDF |
| hipx / hipy / knee 限位 | ±0.34 / ±1.65 / ±2.7 rad | URDF |
| 腿 effort（URDF） | 130 N·m | URDF |
| 腿 velocity（URDF） | 14.66 rad/s | URDF |
| 轮 effort / velocity | 21.6 N·m / 79.3 rad/s | URDF + K204 |
| 部署腿 effort / velocity | **76.4 N·m / 12.57 rad/s** | K204 |
| 部署轮 effort / velocity | **21.6 N·m / 79.3 rad/s** | K204 |

> 训练以 K204 的 76.4/12.57 为准；URDF 的 130/14.66 只作为机械上限，不进入训练限幅。

### 1.2 默认姿态（K204 内收）

按每腿 `hipx, hipy, knee, wheel` 排列：

| 腿 | hipx | hipy | knee | wheel |
| --- | --- | --- | --- | --- |
| fl | 0 | **-0.8** | **-1.4** | 0 |
| fr | 0 | **+0.8** | **+1.4** | 0 |
| hl | 0 | **+0.8** | **+1.4** | 0 |
| hr | 0 | **-0.8** | **-1.4** | 0 |

- 站高 **0.4755 m**；轮心 x = ±0.2818，y = ±0.2062。
- 前后、左右完全对称：fl 与 hr 同值，fr 与 hl 同值。
- 与 K204 `policy_default_dof_pos_` 逐项一致。
- K204 参数里的 `stand_height_=0.43` 是起身过程量，**不是**最终站高；最终姿态由 `policy_default_dof_pos_` 决定。

### 1.3 FK 与静载

单腿垂直载荷 = 41.12 × 9.81 / 4 = **100.8 N**。默认姿态下：

| 关节 | 静载 | kp=80 时静差 | 把关节拉回 0 所需动作 |
| --- | --- | --- | --- |
| hipx | **11.72 N·m** | 0.146 rad | 1.17（scale 0.125） |
| hipy | **3.85 N·m** | 0.048 rad | 0.19（scale 0.25） |
| knee | **14.24 N·m** | 0.178 rad | 0.71（scale 0.25） |

- 这三个动作都远在 clip ±100 内，80/2 + 内收姿态 + 0.125/0.25/0.25 是自洽的。
- hipx 的静载来自宽轮距；策略学出 action ≈1.17 的静态 offset 后，实际 hipx 回到 0，姿态惩罚不罚“action offset”。
- 零动作站立时实际会外八约 0.146 rad；这是 PD 静差，不是姿态错误。

### 1.4 符号约定（必须保留）

- **轮速**：`fl/hl_wheel_joint` 轴为 `0 -1 0`，`fr/hr` 为 `0 1 0`。同一个正轮速目标，左侧向前、右侧向后。策略可以学出左右反号，但镜像奖励/动作镜像必须处理这个符号。
- **腿**：左腿 hipy/knee 为负，右腿为正；`knee = 1.75 × hipy`（K204 姿态，不等于 2）。
- **镜像**：左右对称姿态是 `q_left = -q_right`；不能用 M20 的 fl↔hr 差值镜像。

---

## 2. K204 部署接口（59 帧 / 354 / 16）

### 2.1 59 维单帧

| 段 | 维度 | 内容 | 缩放 |
| --- | --- | --- | --- |
| 指令 | 3 | vx, vy, yaw | **2, 2, 1.0** |
| 相位 | 2 | sin, cos | 1 |
| 角速度 | 3 | base_ang_vel | 0.25 |
| 重力 | 3 | projected_gravity | 1 |
| 位置 | 16 | 12 腿位置（相对默认）+ **4 轮位置强制 0** | 1 |
| 速度 | 16 | 全部 16 关节速度 | 0.05 |
| 上次动作 | 16 | 每腿 4 维 | 1 |

- 合计 59；6 帧历史 = **354**。
- **历史顺序：newest 在 head、oldest 在 tail**（K204 runner 的 `obs_history.head = current`）。
- 相位：`run_cnt × 0.02 mod 0.5 / 0.5`，每 episode 重置。
- 4 个轮位置槽固定为 0：轮角是连续量，不能直接喂；保留槽位是为了和 dq16/action16 的“每腿 4 维”布局对齐。

### 2.2 16 维动作

| 段 | 维度 | 目标 | scale |
| --- | --- | --- | --- |
| 腿位置 | 12 | hipx / hipy / knee 位置目标 | 0.125 / 0.25 / 0.25 |
| 轮速 | 4 | 轮速目标 | 5.0 rad/s |

- 目标 = `action × scale + default`；轮目标 = `action × 5.0`。
- 全局 clip **±100**；`last_action` 观测也是裁剪后的值。
- 顺序：每腿 `hipx, hipy, knee, wheel`，即 fl → fr → hl → hr。

### 2.3 执行器与控制

| 组 | kp | kd | effort | velocity | armature |
| --- | --- | --- | --- | --- | --- |
| 腿 | 80 | 2 | 76.4 | 12.57 | 0 |
| 轮 | 0 | 0.6 | 21.6 | 79.3 | 0.00243216 |

- 训练侧用 `DelayedPDActuatorCfg`，`min_delay=0, max_delay=3`（物理步 5 ms，即 0–15 ms）；K204 runner 无显式 delay，这是 M20 补的鲁棒性项。策略观测的测量通道（角速度、重力、关节位置、关节速度）加均匀噪声，见 `config/red_dog_cfg.py::OBS_NOISE`。
- `friction=0`；`soft_joint_pos_limit_factor=0.9`。
- 控制周期 **0.02 s（50 Hz）**；仿真 `dt=0.005`，decimation 4；episode 20 s。

### 2.4 heading 指令

- `heading_command = true`；Q/E 角速度经 0.5 Hz 低通后积分到连续 heading target，再由 heading controller 输出有上限的 yaw command。
- 松键后目标锁存到当前航向，避免释放时的过冲。
- 观测里的 yaw 是有上限的 heading-controller 输出，缩放为 1.0；活动 yaw-rate 只作为跟踪奖励的训练目标。

### 2.5 与旧 ONNX 的核对

`.../policy/redDog/stair/Oct26_13-41-53_.onnx`：

| 项 | 值 |
| --- | --- |
| 输入 / 输出 | `[batch, 354]` → `[batch, 16]` |
| estimator | 354 → 128 → 64 → **19** |
| 19 拆分 | `Slice 0:3` 速度；`Slice 3:19` latent 16；L2 归一化（eps 1e-12） |
| 当前帧 | `Slice_3 = obs[0:59]` |
| actor | `Concat(59 + 3 + 16 = 78)` → 512 → 256 → 128 → 16 |

> 旧 K204 策略**内部就是 HIM**；K204 runner 只是把它当 354→16 黑盒。训练必须复现这个结构，而不是 354→16 MLP。

---

## 3. HIM-59 策略与训练

### 3.1 结构

| 模块 | 输入 | 隐藏 | 输出 |
| --- | --- | --- | --- |
| encoder | 354 | 128 → 64 | **19**（3 速度 + 16 latent） |
| target（仅训练） | 59 | 128 → 64 | 16 |
| actor | **78**（59 + 3 + 16） | 512 → 256 → 128 | 16 |
| critic | 243 | 512 → 256 → 128 | 1 |
| prototype | — | — | 32 × 16 |

- latent 做 L2 归一化（eps 1e-12）。
- 速度输出 3，不归一化；训练时标签为真实 base_lin_vel × 2.0。
- actor 的当前帧是 354 的前 59 维（newest）；encoder 吃完整 354。

### 3.2 训练目标

- **速度回归**：MSE(pred_vel, true_vel)，true_vel 为下一时刻 base_lin_vel × 2.0；权重 1.0。
- **对比 swap**：`proto` 32 个、temperature 3.0、Sinkhorn eps 0.05 / 3 次迭代；`swap = -0.5 × (q_s·log p_t + q_t·log p_s).mean`；权重 1.0。
- **target 分支输入**：下一帧 59 维去掉指令 3 维（56）+ 真实速度 3 = **59**；target 59→128→64→16。
- **估计器优化器**：Adam lr 1e-3，grad clip 10；lr 跟随 PPO 的自适应 lr。
- **PPO**：**24 steps/env**（100 试过更差更慢）、5 epochs、4 minibatches、lr 1e-3、adaptive KL 0.01、entropy 0.003（M20 的 24-step 配方）、gamma 0.99、lam 0.95、clip 0.2、value loss 1.0、max grad 1.0。
- **critic**：243 维（M20 的 53 + 真实速度 3 + 高度 187）；actor blind，部署端不需要 critic。
- **timeout**：bootstrap 和 target 都必须用 reset 前的末状态；env 在 `_reset_idx` 前保存 terminal response/critic。
- **next obs**：每一步把 `o_{t+1}` 的 59 帧（去指令）+ 真实速度作为 target；reset 时不能拿新 episode 的帧。

### 3.3 训练侧与部署侧的边界

- 训练：encoder + target + prototype + actor + critic；target/prototype 只训练用。
- 导出：ONNX 只包含 encoder + actor（+ L2 normalize + concat），输入 354、输出 16；和旧 ONNX 的 IO 一致。
- 部署：K204 runner 直接加载 354→16 ONNX；不改 runner。

---

## 4. 训练环境

### 4.1 场景与传感器

| 项 | 值 |
| --- | --- |
| env 数 | 4096 |
| 地形 | 8×8 m、10 行 × 20 列、border 20 |
| 机器人 | redDog URDF，K204 默认姿态，出生高度 0.4755 + 2–5 mm |
| 接触传感器 | 全 body，`history_length=3`，`track_air_time=True`，`update_period=0.005 s`（用 `current_contact_time` 判断 base 连续接触） |
| 高度扫描（critic） | 1.6 × 1.0 m，0.1 分辨率 → 187 点 |
| 高度扫描（奖励门控） | 0.1 × 0.1 m，0.05 分辨率 → 3×3 点，机体系 |
| 物理 | PhysX，position iter 4，velocity iter 1；`gpu_max_rigid_patch_count=10×2^15` |

### 4.2 地形

| 子地形 | 比例 | 参数 |
| --- | --- | --- |
| flat | 0.15–0.20 | `MeshPlaneTerrainCfg` |
| 上台阶 | 0.20–0.25 | `MeshInvertedPyramidStairsTerrainCfg`，0.05–0.20（训练）/ 0.30，platform 1.5，border 0.5 |
| 下台阶 | 0.20–0.25 | `MeshPyramidStairsTerrainCfg`，同上 |
| boxes | 0.10 | `MeshRandomGridTerrainCfg`，0.05–0.20 |
| random rough | 0.10–0.20 | `HfRandomUniformTerrainCfg`，0.02–0.10 |
| slopes | 0.10 | `HfPyramidSlopedTerrainCfg`，0–0.20 |

- 地形类型/比例以 **M20 的 `ROUGH_TERRAINS_CFG`** 为底；HIMLoco 提供台阶比例/尺寸（0.05+0.18d、0.30）；**flat 是红狗新增**（M20 的 rough 没有 flat，但 2 m/s 需要平地）。
- 因为 rough 里混入了 flat，基础 `gait_level` 必须按 env 的地形类别覆盖：**flat 子地形恒为 0，stairs/rough 用全局值**。纯转向和纯横移在 flat 上使用 0.5 起步的抬腿奖励，再随课程升至 1.0。M20 靠 flat/rough 两个任务避免这个问题；红狗用一个 rough 任务，需要这一层覆盖。
- 台阶尺寸参考 HIMLoco + 旧 K204 的 10 cm 经验；本阶段训练/评估扩展到 **0.05–0.20**，20 cm 是正式目标，10 cm 只作诊断。楼梯 env 用 0.05–0.20 的 10 行，`required_stair_steps=(3,4,6,7,8,11,11,11,11,11)`。
- 训练用金字塔台阶；评估另做直楼梯（10 级、0.20/0.30）。
- 地形课程 `curriculum=True`；楼梯 env 从 `max_init_terrain_level=0–1` 开始，按整机落脚进度升级（不是按距离），最多到 row 9；非楼梯 env 继续按距离升级。

### 4.3 指令桶（K204 直接角速度模式）

K204 部署的 Q/E 不是“航向目标跳变”，而是：**yaw-rate 输入 → 0.5 Hz 低通 → 每步积分进 heading target**。目标在按键期间持续前进，松键后锁存，heading 控制器再把剩余误差平滑收掉。训练桶也用这个语义。

| 桶 | 占比 | vx | vy | yaw-rate 输入（rad/s） | 保持时间 | 地形 |
| --- | --- | --- | --- | --- | --- | --- |
| 停车 | 10% | 0 | 0 | 0 | — | 任意 |
| 直行 | 15% | **0.5–2.0 前进 / -0.5–-2.0 后退** | 0 | 0 | — | 任意 |
| 原地转 | **20%** | 0 | 0 | **±0.1–0.8** | 1–2.5 s | 任意 |
| **精度转向** | **15%** | 0 / 0.5 / 1 / 2 | 0 | **±0.1–0.3** | 1–2.5 s | 任意 |
| 纯横移 | **20%** | 0 | **±0.2–0.4 / ±0.12–0.2 / ±0.15–0.3** | 0（保持当前 heading） | — | 任意 |
| 高速 | 15% | 1.5–2.0 | 0 | **1/3 直行，1/3 ±0.05–0.1，1/3 ±0.1–0.3** | 1–2.5 s | **只平地/低地形** |
| 组合 | 5% | **0.2–2.0 前进 / -0.2–-2.0 后退** | **±0.4 / ±0.2 / ±0.3；\|vx\| ≥ 1.0 时 vy=0** | **±0.1–0.5** | 1–2.5 s | 任意 |

- 指令重采样 10 s。yaw-rate 只在保持时间内有效；超时后目标锁存，`wz` 由 heading 控制器自然收敛，和 K204 松键一致。
- **后退**：直行和组合桶各有一半采样负 vx；台阶 env 另有 20% 负 vx 桶（0.5–2.0 m/s）。前进和后退均使用 2.0 m/s 上限（stairs/rough 再受地形 cap）。后退也会和 yaw-rate、组合 vy 同时出现；精度/高速桶只保留前进。
- **heading 控制**：`play.py` 的 Q/E yaw-rate 输入经 **0.5 Hz** 低通并积分到连续 heading target；训练原地转桶使用 `±0.1–0.8 rad/s`、保持 1–2.5 s，runner 根据 heading error 生成不超过 `0.8 rad/s` 的 yaw command。
- vy 上限按地形取 **flat 0.4 / stairs 0.2 / rough 0.3 m/s**；纯横移按下限到上限采样（flat 0.2–0.4），不再把一半样本浪费在接近零的侧向指令上。K204 键盘 `max_side_=0.2`、policy scale 2.0，部署上限就是 0.4；joy 的 0.3 对应 0.6，训练暂不超出键盘范围。
- 停车桶 `is_standing_env=True`，每步把 `vx/vy/wz` 全部清零。原地转桶虽然 `vx=vy=0`，但 `is_standing_env=False`，仍保留 heading controller 的 `wz`；两者不能只靠线速度是否为 0 区分。
- **vx 与 vy 同时存在**：组合桶同时采样 vx、vy、yaw rate；纯横移桶只有 vy。参考项目里 M20 的 normal bucket（剩余 56%）先同时采样 vx/vy/yaw，只有 2% 纯 y、2% 纯 x；HIMLoco 每个 env 都同时采样 vx/vy，并在 `|vx| ≥ 1.0` 时把 vy 置 0。红狗采用同样的“高速不叠横移”规则。
- 桶的比例来自 **M20 的固定比例采样**（零速/纯偏航/纯 x/y）；M20 的 `rel_only_ang_z_envs` 在 heading 模式下是固定目标，红狗按 K204 改成 **yaw-rate 桶**；**纯横移桶、精度桶和高速桶是红狗新增**。
- 原地转不再用固定 ±π 目标，而是 **±0.1–0.8 rad/s 持续 1–2.5 s**：目标持续前进，策略会看到上限为 `±0.8 rad/s` 的连续转向；松键后目标锁存，避免阶跃。
- 转弯的 `track_ang` std 从 0.075 放宽到 0.30，但零指令仍用 0.10：0.075 对 0.1–0.3 rad/s 的指令几乎只奖励“完全转对”，策略在 0.2 rad/s 下转到约 0.5 rad 后停住；放宽后有部分转动的梯度，同时停车/直行仍严格压 yaw 漂移。
- 纯横移时 yaw 也放宽到 0.30：横移对轮式底盘只能靠侧滑/小幅摆姿态完成，0.10 的零 yaw 核会把任何尝试都压掉；停车和直行仍用 0.10。
- 高速桶 1/3 给 **±0.1–0.3 rad/s 的持续转向**，专门覆盖 **2 m/s + 0.2 rad/s**；此前高速桶只有一个瞬时 Δψ，策略没有持续高速转向样本。
- **楼梯 env 单独采样**：40% 前进（0.5–2.0 m/s）、20% 后退（0.5–2.0 m/s）、20% 横移（±0.15–0.2）、20% 转向（vx 0.3、yaw ±0.3 rad/s），不采 stop。之前没有负 vx 样本，策略在台阶上完全没学过倒车；现在倒着上/下台阶都会出现。前进和后退都保留 2 m/s 端样本给轮子足够动量。平地仍用原来的七类桶。
- **地形限速是新增**：M20 的 -2..2 会直接在台阶上命令 2 m/s；红狗按地形给 vx 上限（flat 2.0 / stairs 2.0 / rough 1.0），vy 上限见上表。
- 不掉全局 command range 课程；2 m/s 从第一天就在桶里（M20 也把 `command_levels` 关掉）。
- 如果 2 m/s 初期不稳，可加 300–500 iter 的 warmup（vx 上限 1.0），之后恢复。
- HIMLoco 的“20% env 始终全速域”作为备选，如果高速桶样本仍不够；默认不用。

### 4.4 奖励

以 M20 轮式奖励为底；状态：**锁定** = 直接采用，**建议** = 首轮起点，**待调** = 需要 ablation。

| 项 | M20 | 本方案 | 状态 |
| --- | --- | --- | --- |
| `track_lin_vel_xy_exp` | 5.0，std 0.5 | 5.0，std 0.5 | 锁定 |
| `track_ang_vel_z_exp` | 3.0，std 0.707 | 3.0，**std 0.30**（转向/横移）；**零指令 `\|wz\|<0.05` 且 `\|vy\|≤0.1` 时 std 0.10**（保留停车/直行抗偏航） | 建议 |
| `lin_vel_z_l2` | -2.0 | -2.0 | 锁定 |
| `ang_vel_xy_l2` | -0.02 | -0.02 | 锁定 |
| `terrain_orientation_l2` | -50 | **-30**；flat 仍压 pitch/roll；stairs 只压 roll，pitch 在 ±0.40 rad 内不罚，超出部分 ×0.25 | 调整 |
| `base_height_l2` | 0 | -0.5，target 0.4755，deadband 0.03–0.05；台阶上地形相对/关闭 | 建议 |
| `joint_torques_l2` | -2.5e-5 | -2.5e-5（只腿） | 锁定 |
| `joint_acc_l2` | -2e-7 | -2e-7（只腿） | 锁定 |
| `joint_acc_wheel_l2` | -1e-7 | -1e-7；抖再调 | 建议 |
| `action_rate_l2` | -0.01 | -0.01 | 锁定 |
| `action_smooth_l2` | -0.025 | -0.025 | 锁定 |
| `stand_still` | -1.0 | -1.0（只腿；停车且 yaw 输入为 0） | 锁定 |
| `hipx_joint_pos_penalty` | -3.0 | -3.0（不门控；q≈0，action offset 不罚） | 锁定 |
| `hipy_joint_pos_penalty` | -1.5 | -1.5，`joint_pos_penalty_except_turn_side_cmd` + 高度门控 0.06/0.1 | 锁定 |
| `knee_joint_pos_penalty` | -0.75 | -0.75，同上 | 锁定 |
| 平地站姿 | M20 `joint_mirror` 对角对 | **新增 `flat_straight_stance`，-0.5；按四轮轮心相对机身的 xy 与 K204 默认位姿比较，`\|vx\|>0.5 && \|vy\|<0.1 && \|wz\|<0.1`、只 flat；3 cm deadband** | 调整 |
| `feet_air_time_ang_z_M20` | +50 | **+10**，threshold 0.2，clearance 0.05；只在 **flat 转向/横移** 生效，楼梯关闭；gait_level 缩放 | 建议 |
| `rotation_gait_status` | +2 | +2，gait_level 缩放 | 建议 |
| `rotation_gait_symmetry` | +15 | **+5–10**，gait_level 缩放 | 建议 |
| `feet_slide_ang_z_cmd` | -2.0 | -2.0，只在原地转 | 锁定 |
| `contact_forces` | -1.5e-4 | -1.5e-4，轮 >100 N | 锁定 |
| `undesired_contacts` | -1.0 | -1.0，腿 link | 锁定 |
| `bad_orientation_penalty` | -1e3 | **-250**；rough 已有姿态/机身接触终止，保留有限摔倒惩罚 | 调整 |
| `wheel_contact` | 无 | **0.3，只平地** | 建议 |
| `wheel_contact_loss` | 无 | **-0.2，只楼梯**；有运动指令时惩罚离地轮，恰好一轮离地时按 relief 减免 | 新增 |
| `supported_stair_progress` | 无 | **+0.5**，按轮子首次落到更高台阶给增量；没有落到台阶就没有奖励 | 新增 |
| `stair_stall` | 无 | **-0.5**，楼梯附近、运动指令超过 1 s 后，按沿指令方向的速度缺口惩罚 | 新增 |
| `stair_pitch_posture` | 无 | **+0.5**，楼梯上直行/倒车时，机身 pitch 跟踪前/后轮所在台阶的高度差（相邻台阶约 `atan(step_height / 0.5636)`）；横移/转向不要求 pitch | 新增 |
| 前向 clearance（HIMLoco） | 无 | 不再使用；v3 的负 clearance 和 v4 的正 clearance 都会和落脚奖励冲突 | 关闭 |
| `stumble`（HIMLoco） | 无 | -0.5，水平力 > 5×垂直力；台阶 | 建议 |
| `is_terminated` | 0 | 0 | 锁定 |

- 奖励总量里 `+10`、`+0.5`、`+2`、`+5` 是正向奖励，不是惩罚；不要和 `-30` 的 orientation 混为一谈。
- 台阶上 `hipy/knee` 的高地形缩放仍保留；后续可用 stair relief 把惩罚最多减半，给腿让出空间。
- `wheel_contact` 只在平地提供四轮接地奖励；楼梯用 `wheel_contact_loss`，只惩罚有运动指令时的离地轮，不奖励四轮持续接触。
- 楼梯的抬腿来自落脚奖励：轮子必须先离地、再落到更高一级台阶才得分；单纯抬腿/悬空没有奖励。
- `terrain_orientation` 在平地上仍是“机身水平”先验；楼梯上只保留 roll 约束，pitch 放开 ±0.40 rad（20 cm / 0.30 m 的坡角 33.7°；机身按轮距约 19.5°），并用 `stair_pitch_posture` 把 pitch 往台阶坡度引导，避免一直水平、前后轮硬顶台阶。
- 2 m/s 平地直行的实测问题是前/后轴向另一侧靠拢、轴距缩短和左右轮心不对称。`flat_straight_stance` 直接比较四轮轮心相对机身的 xy 与 K204 默认位姿（前/后 ±0.2818 m，左/右 ±0.2062 m），同时约束轴距、轮距和轴向偏移；只在平地直行（|vx|>0.5、|vy|<0.1、|wz|<0.1）生效，转弯和台阶不限制非对称。

### 4.5 终止条件与台阶误触发

| 条件 | 规则 | 台阶上的风险 | 处理 |
| --- | --- | --- | --- |
| timeout | 20 s | 无 | — |
| bad orientation | projected gravity z > 0 或 xy > 0.7（约 44°） | 20 cm / 0.30 的坡约 33.7°；机身按轮距约 19.5°，正常爬不会到 44° | 保留 0.7；加 0.05 s 去抖；只有真摔才触发 |
| low height | 地形相对高度 < 0.18–0.20 m | **最大风险**：若用 `root_z - env_origin_z`，下台阶（金字塔中心高、向外走低）时 base z 会低于 origin，正常爬也会误触发 | **必须用 height_scanner 的中位数**；加 0.1 s 去抖；阈值 0.18–0.20；**不要用 env origin** |
| base contact | **base_link 连续接触 > 0.15 s**（用 contact sensor 的 `current_contact_time`；**不以力大小为判据**） | 20 cm 台阶腹部离地仍有约 0.39 m，正常不会碰；stumble 时可能轻擦，但 <0.15 s 不终止；持续压地/趴台阶才终止 | 保留；用于防止早期“趴地”策略；1 N 只是接触检测阈值，终止看持续时间；0.15 s 约 7–8 个控制步，可调 0.1–0.2 s |
| 腿 link 接触 | **不终止** | 台阶上腿可能碰台阶 | 只用 `undesired_contacts` 惩罚；不要终止 |
| terrain out of bounds | time_out | 金字塔向外爬会到 tile 边缘；8×8、2.0 m/s、20 s 可能出界 | 出界按 time_out，不算失败；台阶评估用直楼梯 + 大平面 |
| joint / velocity limits | 不终止 | — | 惩罚/限位 |

**结论：台阶上最可能误触发的是 low height，不是 bad orientation。**

- 20 cm / 0.30 的坡角 33.7°；即使机身跟着台阶走，也远低于 44° 的 bad orientation 阈值。机身按轮距俯仰时约 19.5°。bad orientation 只在真摔时触发。
- low height 必须用“扫描中位数 - 机身高度”，不能用 `env origin`。正金字塔（下台阶）的中心平台是最高点，机器人往下走时 `root_z - origin_z` 会变负；如果用这个量，会在完全正常的下降过程中终止。倒金字塔（上台阶）中心低、向外高，用 origin 反而不会误触发，但两个方向都要统一用扫描。
- base contact 用**连续接触时间**，不用力：力阈值受接触刚度、穿透、台阶边缘影响，轻擦也可能出尖峰；duration 更稳。0.15 s 的连续接触基本只会在“趴地/倒在地上/肚子压在台阶上”时出现，正好防早期奇怪倒地策略；20 cm 台阶边缘的轻擦 <0.15 s，不会误杀。
- 腿 link 接触在台阶上很常见，**不能作为终止**；用 `undesired_contacts`（-1）即可。
- terrain out of bounds 是 `time_out=True`，不是失败；金字塔台阶向外爬会到 8×8 tile 的边缘，台阶评估用直楼梯 + 大平面，或单独地形。
- 建议加一个终止去抖：同一条件连续满足 0.05–0.1 s 才终止；避免单帧接触/扫描噪声造成误判。

### 4.6 域随机化

| 项 | 范围 | 来源 |
| --- | --- | --- |
| 摩擦 | 0.35–1.5 | M20 |
| 恢复 | 0–0.3 | M20 的 0–0.7 收窄 |
| 机身质量 | -1 ~ +3 kg | M20 |
| 连杆质量 | 0.85–1.15 | M20 |
| 惯量 | 0.85–1.15 | M20 |
| COM | ±0.03 m | M20 |
| 执行器增益 | 0.85–1.15 | M20 |
| 动作延迟 | 0–1 控制步 | M20 |
| 外力 | ±30 N，8 s | M20/HIMLoco |
| push | 0.5–1.0 m/s，10–16 s | M20/HIMLoco |
| 电机强度 | 0.9–1.1 | HIMLoco，第二阶段 |
| kp/kd | 0.9–1.1 | HIMLoco，第二阶段 |
| 初始关节位置 | 默认 ±0.1 | M20 |
| 动作低通 | 关闭 | K204 |

### 4.7 课程

| 课程 | 参考 | 机制 |
| --- | --- | --- |
| 地形等级 | **M20** `terrain_levels_vel` + **W1W_2 stair course** | 非楼梯按距离升级；楼梯按整机落脚进度升级（`best >= required_stair_steps`），失败/无进度降级；最多 row 9 |
| 步态等级 | **M20** `gait_level` | 只缩放 **flat 转向/横移** 的 air-time/rotation；楼梯仍用全局值但楼梯前进不再触发 air-time，楼梯学习由落脚进度驱动 |
| 指令桶 | **M20 固定比例** + **K204 yaw-rate 语义** | 非楼梯：固定比例 10/15/20/15/20/15/5；原地转 20%、yaw rate 0.1–0.8 保持 1–2.5 s；纯横移 20%（flat 0.2–0.4 / stairs 0.12–0.2 / rough 0.15–0.3）；组合桶 5%，同时给 vx+vy（\|vx\|≥1.0 时 vy=0）；精度桶 0.1–0.3；高速桶 1.5–2.0，1/3 直行、1/3 0.05–0.1、1/3 0.1–0.3；0.5 Hz 低通 + heading target 积分。楼梯：40% 前进 0.5–2.0 / 20% 后退 0.5–2.0 / 20% 横移 0.15–0.2 / 20% 转向，不采 stop |
| 地形限速 | **新增**（M20/HIMLoco 都没有） | vx：flat 2.0 / stairs 2.0 / rough 1.0；vy：0.4 / 0.2 / 0.3 |
| 2 m/s warmup | 新增（可选） | 前 300–500 iter vx 上限 1.0 |
| 台阶推进 | **W1W_2 落脚课程 + 20 cm 正式目标** | 0.05–0.20 m；`required_stair_steps=(3,4,6,7,8,11,11,11,11,11)`；前进/后退均 0.5–2.0 m/s；2.0 m/s、20 cm 为正式目标 |
| 高速环境保留 | **HIMLoco（备选，默认不用）** | 20% env 始终全速域；如果高速桶样本不够再开 |
| 地形初始等级 | 红狗选择（M20/HIMLoco 用 5 做 warm start） | 从头 0–1；续训 0–1，等落脚课程自己升级 |

---

## 5. 目标与验收

### 5.1 平地 2 m/s + 0.2 rad/s

| 指标 | 通过线 |
| --- | --- |
| vx 跟踪（2 m/s） | 20 s 均值误差 < 0.15 m/s，p95 < 0.3 |
| wz 跟踪（0.2 rad/s，原地） | 均值误差 < 0.05 rad/s |
| wz 跟踪（2 m/s + 0.2 rad/s 斜坡） | 均值误差 < 0.05 rad/s |
| vy 跟踪（平地 ±0.4，原地横移） | 均值误差 < 0.15 m/s |
| 摔倒 | < 2% episodes |
| 四轮接触 | > 90–95% 时间 |
| pitch | 均值 < 0.1 rad（2 m/s 平地） |
| 动作饱和 | 逐关节 < 5% |
| heading 阶跃 0.2 rad | 超调 < 30%，3 s 内稳定 |

### 5.2 台阶

| 指标 | 通过线 |
| --- | --- |
| 台阶 | 直楼梯 10 级，**0.20 / 0.30**；0.10 仅作诊断 |
| 速度 | **2.0 m/s** |
| 连续 | 20 s 不掉 |
| 成功率 | > 80% |
| 摔倒 | < 10% |
| 机身持续接触终止（>0.15 s） | 0；轻擦不计 |
| 关节饱和 | < 20% |
| 前向速度误差 | < 0.2 m/s |

### 5.3 评估协议

- 32 env、固定指令、20 s、剔除前 1 s。
- 平地：2.0 / 0、0 / 0.2、2.0 / 0.2（heading 斜坡）、heading 阶跃 0.2、0 / ±0.4（原地横移）。
- 台阶：**2.0 m/s，0.20 m**；0.10 m 仅作诊断基线；倒车指令单列检查。
- 种子 42 / 43；报告均值、p95、失败率。
- 2 m/s + 0.2 rad/s 的转弯半径 10 m，评估用大平面，不要用 8×8 地形块。

### 5.4 sim2sim

- K204 MuJoCo（`mujoco_sim_k204`）加载导出的 354→16 ONNX。
- 站立、0.2 rad/s 斜坡、2 m/s、20 cm 台阶，各 30–60 s；10 cm 仅作诊断基线。
- 与旧 ONNX 基线对比：旧策略 10 cm 约 0.5 m/s，0.2 斜坡 0.18–0.19。

---

## 6. 训练阶段与资源

| 阶段 | 内容 | 验收 | 估时 |
| --- | --- | --- | --- |
| P0 审计 | FK、轮向、动作/观测 parity、执行器、旧 ONNX MuJoCo 基线 | 16 维动作/354 维观测 round-trip；站/转/2 m/s 不摔 | 1–2 天 |
| P1 平地 | HIM-59 + flat/低地形；2 m/s + 0.2 + 横移桶 | 5.1 | 3–5 天 |
| P2 台阶 | 台阶 0.05–0.20；W1W_2 落脚课程；2.0 m/s / 20 cm | 5.2 | 3–5 天 |
| P3 DR | 全 DR + sim2sim | 5.4 | 3–5 天 |
| P4 实机 | K204 部署 | 现场 | — |

- 资源估算：4096 env、HIM-59、**24 steps/env**，约 5–8 s/iter；8k iter ≈ 11–18 h/次。每阶段预留 2 次训练 + 评估。
- 显存不足时先降 `num_envs` 或 `num_mini_batches` 调大。

---

## 7. 部署对齐与导出

### 7.1 必须逐项一致

1. 默认姿态 16 维（§1.2）↔ `policy_default_dof_pos_`。
2. kp/kd 四档（80/2/0/0.6）↔ `policy_kp_` / `policy_kd_`。
3. 动作 scale 16 维（0.125/0.25/0.25/5.0）↔ `policy_action_scale_robot_`。
4. 全局 action clip **100** ↔ runner 的 `±100` 和 `last_action`。
5. 观测缩放：cmd (2,2,1.0)、omega 0.25、dq 0.05。
6. 观测顺序：cmd 3 → phase 2 → omega 3 → gravity 3 → q16 → dq16 → last action 16。
7. 6 帧、newest 在 head；q16 的 4 个轮位置为 0。
8. 相位 0.5 s，每 episode 重置。
9. 动作顺序：每腿 hipx/hipy/knee/wheel；前 3 位置、第 4 轮速。
10. 控制 0.02 s；heading 模式，Q/E 最大 ±0.8 rad/s，0.5 Hz 低通并积分到连续 heading target。

### 7.2 导出

- ONNX 输入 `[batch, 354]`、输出 `[batch, 16]`。
- 图内包含 encoder（354→128→64→19）+ L2 normalize + actor（78→512→256→128→16）。
- target/prototype 不导出。
- 导出后用旧 ONNX 的 IO/节点结构对照：estimator 128/64、actor 512/256/128、`Slice_3 = obs[0:59]`。
- 在 MuJoCo 里先跑 10 s 站立/0.2 转，再上实机。

---

## 8. 风险与开放问题

### 8.1 已确认的风险

| 风险 | 说明 | 对策 |
| --- | --- | --- |
| 20 cm / 2.0 m/s 难度 | 20 cm 已超过轮半径 0.095 m，不能靠滚动硬上，必须抬腿并落脚 | 用 0.05–0.20 的 10 行课程；10 cm 只作诊断；20 cm 按正式目标评估 |
| M20 前向台阶奖励不足 | M20 的 `feet_air_time=0`，直行台阶靠跟踪/接触/水平机身 | 用 W1W_2 的 per-wheel 落脚进度 + stall/contact loss |
| `terrain_orientation` 与腿力矩 | 红狗 41 kg / 76.4 N·m，水平机身余量比 M20 小 | flat 先 -30；stairs pitch 放开 ±0.40 rad、超出 ×0.25；不要一次 -50 |
| `base_height` 与台阶 | 固定 target 会和台阶打架 | 死区 + 地形相对/高地形关闭 |
| hipx 静载 | 11.72 N·m，80/2 静差 0.146 | clip 100 允许 action 1.17；不要用 1.0/2.0 clip |
| 59 帧 parity | newest-first、4 个零、phase 重置 | 单元测试 + 旧 ONNX 对照 |
| 旧策略训练配方缺失 | 只有推理 ONNX，没有训练代码 | 用 HIMLoco 的 HIM-PPO；旧 ONNX 只做基线 |
| HIMLoco 是 Isaac Gym | 不能直接跑 | 只移植 estimator/actor/PPO 逻辑到 IsaacLab 3.0/RSL-RL 5.5 |

### 8.2 待定/待调

1. **prototype 32 还是 16**：旧 ONNX 不暴露 target/proto；HIMLoco 用 32，先 32。
2. **entropy 0.003 vs 0.01**：24 steps 已锁定；entropy 先 0.003（M20 的 24-step 配方），探索不足再调 0.01。
3. **地形初始等级**：0–2 还是 3–5；先 0–2。
4. **奖励权重**：`terrain_orientation`、`stair_pitch_posture`、`hipy/knee`、air-time 10、rotation 5–10 需要首轮 ablation。
5. **台阶比例**：上/下各 0.2–0.25；如果 2 m/s 平地遗忘，增加 flat。
6. **20 cm / 2.0 m/s 是否作为正式验收**：当前正式目标是 2.0 m/s、20 cm；10 cm 仅用于诊断课程是否正常，不能替代正式验收。
7. **旧 ONNX 的训练 yaw 缩放**：MuJoCo 斜坡支持 1.0；正式训练前再确认一次。
8. **warmup 是否需要**：2 m/s 初期不稳再加。

---

## 附录 A：参数速查

| 项 | 值 |
| --- | --- |
| 默认姿态（fl/fr/hl/hr） | hipx 0；hipy -0.8/+0.8/+0.8/-0.8；knee -1.4/+1.4/+1.4/-1.4 |
| 站高 / 轮心 | 0.4755 / x ±0.2818，y ±0.2062 |
| 观测 | 59 × 6 = 354 |
| 策略 | encoder 354→128→64→19；actor 78→512→256→128→16 |
| 动作 | 16；scale 0.125/0.25/0.25/5.0；clip 100 |
| 执行器 | 80/2/0.6；76.4/12.57；21.6/79.3 |
| 控制 | 50 Hz；phase 0.5 s；history 6 |
| 指令 | heading，stiffness 1.0，clamp ±1；cmd scale (2,2,1.0) |
| 地形 | flat 0.15–0.2；stairs 0.4–0.5；0.05–0.20 / 0.30；8×8 / 10×20 |
| PPO | 24 steps/env；5 epochs；4 minibatches；lr 1e-3；entropy 0.003 |
| 课程 | terrain_levels + gait_level + 固定桶 + 地形限速 |

## 附录 B：参考来源

| 内容 | 路径 |
| --- | --- |
| 机器人 URDF/MJCF | `assets/redDog/urdf/redDog.urdf`、`assets/redDog/mjcf/scene.xml` |
| K204 参数 | `K204_deploy_current_20261027/src/mujoco_deploy/src/state_machine/parameters/k204_control_parameters.cpp` |
| K204 runner | `.../src/run_policy/k204_policy_runner.hpp` |
| 旧 ONNX | `.../src/policy/redDog/stair/Oct26_13-41-53_.onnx` |
| M20 环境/奖励 | `rl_training/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/` |
| M20 资产 | `rl_training/source/rl_training/rl_training/assets/deeprobotics.py` |
| HIM 算法 | `HIMLoco/rsl_rl/rsl_rl/modules/him_estimator.py`、`him_actor_critic.py`、`algorithms/him_ppo.py` |
| HIM 地形/课程 | `HIMLoco/legged_gym/legged_gym/utils/terrain.py`、`envs/base/legged_robot.py` |
| IsaacLab 台阶地形 | `IsaacLab/source/isaaclab/isaaclab/terrains/config/rough.py` |
