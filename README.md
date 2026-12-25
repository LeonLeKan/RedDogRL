# redDog RL（IsaacLab 3.0）

训练 redDog 的 HIM-59 策略。设计以 [design.md](docs/design.md) 为准，参数速查见
[parameter-lock.md](docs/parameter-lock.md)。文档里没有写死、但代码必须选一个值的点，
集中在 [implementation-notes.md](docs/implementation-notes.md)。

## 文件

```
train.py                 HIM-59 PPO 训练
play.py                  加载 checkpoint 做确定性推理
export_onnx.py           encoder + actor 导出为 354 -> 16 ONNX
check_pose.py            单机器人初始姿态检查（不写测试代码，只保留这个脚本）
him.py                   HIMEstimator / HimActor / HimCritic / HimPPO
red_dog_utils.py         CLI、配置加载、日志目录、checkpoint 解析
config/
  red_dog_cfg.py         URDF、K204 默认姿态、执行器、动作 scale
  tasks/velocity/
    env_cfg.py           场景、地形、观测、奖励、终止、事件、课程
    mdp.py               动作项、K204 59 帧观测、奖励/终止/课程函数
    stair_course.py      按轮子累计的楼梯落脚进度/停滞/relief
    commands.py          heading 指令 + 七类指令桶 + 地形限速
    ppo_cfg.py           24-step PPO / HIM-59 训练参数
```

## 运行环境

使用 IsaacLab 3.0 的 Python（本机）：

```bash
/home/lekan/RLProjects/IsaacLab/env_isaaclab/bin/python train.py --task RedDog-Velocity-Flat-v0
```

也可以先激活对应环境，再使用 `python`。默认 headless；GUI 检查姿态用 `--viz kit`。

## 训练

```bash
# P1：平地，2 m/s + 0.2 rad/s
python train.py --task RedDog-Velocity-Flat-v0

# P2：rough + 台阶 0.05-0.20 m，正式目标为 2 m/s 通过 20 cm 台阶
# 推荐从零训练；W1W_2 的经验是 plane-only 会收敛到四轮贴地局部最优
python train.py --task RedDog-Velocity-Rough-v0 \
    --run_name stair_course_from_scratch --max_iterations 10000

# 如果一定要从平地迁移，保留 flat 数据/奖励并注意它可能停在滚动局部最优
python train.py --task RedDog-Velocity-Rough-v0 \
    --checkpoint logs/him_ppo/red_dog_him_flat/2026-11-09_21-39-11_revert_to_heading_v2/model_1999.pt \
    --run_name from_flat_stair_course --max_iterations 12000 \
    --learning_rate 3e-4

# 小规模冒烟
python train.py --task RedDog-Velocity-Flat-v0 --num_envs 64 --max_iterations 20

# 续训
python train.py --task RedDog-Velocity-Flat-v0 --checkpoint logs/him_ppo/red_dog_him_flat/<run>/model_500.pt
```

默认 4096 env、20 s episode、24 steps/env、50 Hz。显存不足时先降 `--num_envs`。
日志和 checkpoint 在 `logs/him_ppo/<experiment_name>/<timestamp>/`。
TensorBoard 里 `Episode_Reward/*` 只统计“当前这一步刚好 reset”的 env，样本很稀疏；
`Step_Reward/*` 是全部 env 的每步加权均值，检查某个奖励项是否真的为 0 时看这个。

### AMP 横移和转向

`--amp` 在平地的小纵向速度指令下启用风格奖励。横移优先按机身横向速度计分，
航向修正不能代替横移。转向按和角速度跟踪项相同的目标计分，按住转向时用滤波后的
目标角速度，松开后用航向误差产生的修正量。轮端滑移惩罚共用这套指令筛选。

- **权重单位已变更。** 每步额外奖励为 `step_dt × 当前权重 × 方向进度 × 原始风格分`。
  `--amp_weight` 现在指定每秒权重。默认 2.0 在 50 Hz 下对应每步上限 0.04，
  已包含时间缩放。旧检查点可加载，继续训练时使用新公式，新旧奖励数值不能直接比较。
- 方向进度采用沿指令方向的瞬时速度和指数平滑速度中较小的值，扣掉死区后按目标速度
  同样扣掉死区的值归一化，并限制在 0–1。默认平滑时间常数 0.10 s，横移死区
  0.03 m/s，转向死区 0.05 rad/s。静止、反向、终止和超时均不给风格奖励。
- 判别器仍接收未产生进度的策略样本。默认 25% 的负样本由专家姿态冻结、速度清零生成。
  当 `mirror=True` 时，对一半回放样本同时镜像前后帧。参数见
  [AmpCfg](config/tasks/velocity/ppo_cfg.py)。
- TensorBoard 的 `AMP/style_reward` 仍为指令筛选后的原始风格分，`AMP/bonus_per_step`
  是实际加给 PPO 的全环境每步均值。分别看 `AMP/left`、`AMP/right`、`AMP/yaw_left`、
  `AMP/yaw_right` 下的 `target_speed`、`speed_along`、`progress`、`style`、`bonus`
  与 `samples`，检查是否出现高分但不动的姿态。`AMP/frozen_score` 为静态负样本判别器
  输出，目标为 −1。

在项目 Python 环境里运行 `python -m unittest discover -s tests -v` 可离线检查奖励与负采样。

## 检查默认姿态

```bash
# 静态 K204 姿态（不跑物理）
python check_pose.py --viz kit

# 零动作保持 100 个控制步，观察 PD 静差、站高、四轮接触力
python check_pose.py --viz kit --settle 100
```

脚本会禁用随机化，只保留 `reset_scene_to_default`，因此打印的 default pose 就是
`config/red_dog_cfg.py` 里的 K204 内收姿态。

## 回放与导出

```bash
# 确定性策略回放（默认 1 个环境，相机跟随机器人平移）
python play.py --task RedDog-Velocity-Flat-v0 --viz kit --checkpoint logs/him_ppo/red_dog_him_flat/<run>/model_1000.pt

# 机器人上方：橙色箭头 = 指令 (vx, vy)，蓝色箭头 = 实际 (vx, vy)
# 长度 0.55 m/(m/s)，限制 0.18–1.10 m；--num_envs N 增加环境
# 相机跟随机器人：Alt+左键拖动环绕旋转，滚轮缩放，右键观察，中键平移
# （都是 Isaac Sim Viewport 默认操作）；--no_follow 关闭跟随，使用自由相机

# 手动控制速度指令和地形（先点击 Viewport 获取键盘焦点）
python play.py --task RedDog-Velocity-Rough-v0 --viz kit --manual \
    --checkpoint logs/him_ppo/red_dog_him_rough/<run>/model_13600.pt
#   W/S: vx ±0.2，前进/后退上限 ±2.0 m/s
#   A/D: vy ±0.1   Q/E: 按住转向（K204 yaw rate，0.8 rad/s 上限，0.5 Hz 斜坡）
#   SPACE: 停车并保持当前航向；vx=vy=0、松开 Q/E 且航向到位后按 standing 处理（wz=0）
#   1 flat  2 stairs_up  3 stairs_down  4 boxes  5 rough  6 slopes
#   UP/DOWN: 地形难度等级   R: 原地重置
# 也可直接给初始值，进入后仍可用键盘调：
#   --manual --cmd_vx 1.0 --terrain rough --terrain_level 2
# 地形切换只移动 env 0；Flat 任务没有 terrain generator，地形参数会被忽略。

# ONNX：输入 [batch, 354]，输出 [batch, 16]
python export_onnx.py --task RedDog-Velocity-Flat-v0 \
    --checkpoint logs/him_ppo/red_dog_him_flat/<run>/model_1000.pt \
    --output exported/redDog_him59.onnx
```

导出的图只含 encoder（354→128→64→19）+ L2 normalize + actor（78→512→256→128→16）；
target encoder 和 prototype 只在训练时使用。

## 和 K204 对齐的关键点

- 默认姿态：`0, ∓0.8, ∓1.4, 0`，站高 0.4755 m。
- 16 维动作，按每腿 `hipx, hipy, knee, wheel`；scale `0.125/0.25/0.25/5.0`；clip ±100。
- 59 维帧 × 6，**newest 在 head**；观测顺序 cmd 3 → phase 2 → omega 3 → gravity 3 →
  q16（轮位置置 0）→ dq16 → last action 16。
- 指令缩放 `(2, 2, 1.0)`，omega `0.25`，dq `0.05`；heading 模式，stiffness 1.0，clamp ±0.8。
- 横移：纯横移 20%，下限 flat 0.2 / stairs 0.12 / rough 0.15；组合桶 5% 同时给 vx+vy；
  vy 上限 flat 0.4 / stairs 0.2 / rough 0.3 m/s（K204 键盘上限），组合桶 `vx≥1.0` 时 `vy=0`。
- 楼梯：40% 前进 0.5–2.0 m/s、40% 后退 0.5–2.0 m/s、0% 横移、20% 转向 ±0.3 rad/s，不采 stop；
  楼梯上 pitch 可跟台阶俯仰（±0.40 rad 内不罚），另有 `stair_pitch_posture` 引导。
- 台阶验收：2.0 m/s、20 cm，直楼梯 10 级；10 cm 只作诊断对照。
- 平地直行：`flat_straight_stance` 约束四轮轮心相对机身的 xy，防前后腿内收、轴距缩短。
- 执行器 80/2/0.6，76.4/12.57，21.6/79.3；50 Hz，phase 0.5 s。
