<div align="center">

[English](README.md) | **简体中文**

# FingerPass 转笔 · Sharpa Wave 灵巧手

**Dexterous pen spinning (FingerPass) on the Sharpa Wave hand — iCEM planning + PPO tracking, in Isaac Lab / PhysX**

`Final 版本 · 2026-12-04` &nbsp;|&nbsp; MEAM 517 课程项目 &nbsp;|&nbsp; 仿真结果，未上真机

<img src="docs/media/fingerpass_loop.gif" width="760" alt="FingerPass 连续两个回合，左：侧视，右：俯视">

*强化学习策略闭环连续做 FingerPass：笔依次经过指缝 12 → 23 → 34 → 23 → 12，一个回合 4.2 秒，大拇指不参与。*

[完整技术报告](docs/FINGERPASS_REPORT.zh-CN.md) · [一页结果摘要](saved/fingerpass-v3-20261203/showcase/RESULTS.md) · [合集视频 (mp4)](saved/fingerpass-v3-20261203/showcase/fingerpass_showcase.mp4) · [最终策略与数据](saved/fingerpass-v3-20261203)

</div>

---

## 这个项目做了什么

让 22 自由度的 Sharpa Wave 灵巧手做转笔里的 **FingerPass**：按转笔记号 1 = 食指、2 = 中指、3 = 无名指、4 = 小指，
笔依次待在指缝 12 → 23 → 34 → 23 → 12，算一个回合；每次传递，笔绕两个指缝共用的那根手指转大约半圈。

没有人手示范数据，也没有现成的策略。做法分两段：

| 阶段 | 做什么 | 得到什么 |
|---|---|---|
| **1. iCEM 采样规划（无学习）** | 每 0.1 秒在显卡上并行试 1024 条未来 0.8 秒的手指动作，挑最好的执行；一次只搜一次传递，把做成的传递逐步核对着重放、一段段往后拼 | 一条 4.2 秒、符合动作定义的参考回合 |
| **2. PPO 跟踪参考动作** | 策略只在参考关节目标上输出小修正量，随机相位开局、偏离就提前结束；再加夹持力、穿模惩罚和 ±30% 的质量摩擦随机化 | 能一圈接一圈稳定循环的闭环策略 |

“动作对不对”不靠目测：我们把 FingerPass 写成 **8 条可自动检查的规则**（顺序、半圈、笔不竖起来、不离开支点手指、
不碰拇指、流畅、不掉笔少穿模、回合朝向闭合），每个候选动作和每版策略都过这套检查。

<div align="center">
<img src="docs/media/fingerpass_one_round_keyframes.png" width="100%" alt="一个回合的关键帧">
</div>

## 结果

评测都在带随机质量和摩擦的并行环境里连续运行，中间没有任何重置。

| 指标 | v2（最稳） | **v3 鲁棒版（推荐）** |
|---|---|---|
| 每回合用时 | 5.9 s | **4.2 s** |
| 完全符合 8 条定义的传递 | 74%（打磨后 84%） | **99.7%** |
| 连续 5 分钟 | 32 / 32 个环境，1600 个回合，**0 次掉笔** | 62 / 64 个环境，4452 个回合，2 次掉笔 |
| 笔的质量、摩擦 ±30% | 32 / 32 不掉笔 | 32 / 32 不掉笔 |

<div align="center">
<img src="docs/media/fingerpass_results.png" width="92%" alt="结果总览">
</div>

### 换不同的笔

参考笔长 140 mm、半径 4.5 mm、重 10 g。策略直接用时能适应长度 ±20 mm 和减半的重量，对粗细最敏感；
换成更粗、更细、更长或重 2–4 倍的笔，**在新笔上微调 15 分钟**（参考动作不变）后，160 个环境里 158 个连续 2 分钟不掉笔。

<div align="center">
<img src="docs/media/fingerpass_six_pens.gif" width="92%" alt="六种笔同屏">
</div>

## 如实说明的局限

- 只在仿真里验证过，没有上真机。
- 动作是“夹住再快速摆过去”：峰值转速约 1000°/s，夹持力中位数约 7 N、峰值约 20 N（笔只有 10 g）。
- 穿模中位数 1.2–1.9 mm，略高于我们自己定的 1.5 mm 线，长时间运行里偶有瞬时尖峰。
- v3 大约两千个回合掉一次笔，原因还没查清；v2 更稳但更慢、动作没那么干净。
- 参考动作只有一条，是分段挑最好的随机种子拼出来的；规划器本身不能实时闭环做这个动作。
- 换笔是一种笔一个策略，不是一个策略通吃。

完整的没达标清单见报告[第 10 节](docs/FINGERPASS_REPORT.zh-CN.md#10-没达标的地方与局限)。

## 安装

需要一台带 NVIDIA 显卡的 Linux 机器（开发环境：Ubuntu 24.04，RTX 5080 16 GB），并且已经装好
**Isaac Sim 5.1** 和 **Isaac Lab 2.3.2**（Python 3.11，按 [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/) 安装）。

```bash
git clone https://github.com/Collintan12/Dexterous-hand-pen-spinning-meam517.git
cd Dexterous-hand-pen-spinning-meam517

# 把 ISAAC_PY 指向你的 Isaac Lab 环境里的 python
export ISAAC_PY=/path/to/your/isaaclab/env/bin/python

# 一次性准备：下载 Sharpa Wave 模型（约 300 MB，固定到指定提交）并安装 numpy 1.26.4、rsl-rl-lib 3.1.2
./setup.sh

# 自检：77 项单元测试，几秒钟，不启动仿真
source env.sh && (cd pen && $ISAAC_PY -m pytest -q mpc)
```

录像另外需要系统里有 `ffmpeg`。

## 快速上手

以下命令都在仓库根目录、`source env.sh` 之后运行。

**1. 跑最终策略**：32 个随机环境连续 2 分钟，并按定义逐次检查（约 3 分钟）

```bash
cd pen
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt \
    --out ../runs/check --envs 32 --seconds 120
```

最后一行会打印每个环境完成的回合数和掉笔比例，预期是每个环境 27–28 个回合、掉笔比例 0 或接近 0。

**2. 录视频**（近景 + 俯视，输出在 `runs/video/videos/`）

```bash
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt \
    --out ../runs/video --seconds 25 --randomize 0 --record-video
```

**3. 从参考动作重新训练策略**（4096 个并行环境，约 36 分钟；显存约 6 GB）

```bash
$ISAAC_PY rl/train_track.py --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --out ../runs/my-policy --envs 4096 --iterations 1200
```

**4. 换一支笔**：在命令前加 `PEN_RADIUS=0.0055`、`PEN_LENGTH=0.18` 或 `PEN_MASS=0.02`（米、千克），
对应的策略在 `saved/fingerpass-v3-20261203/pens/`。

**5. 重放规划出的参考回合、或用 iCEM 重新搜**：见报告第 12 节的命令。存档的规划指令链可以原样重放并逐块核对状态。

以上五项都在一份全新克隆上实测通过（安装脚本、单元测试、策略评测、训练、规划与重放）。
用 iCEM 重新搜参考回合、打磨和鲁棒化训练、换笔微调的完整命令见报告[第 12 节](docs/FINGERPASS_REPORT.zh-CN.md#12-复现命令)。

## 仓库结构

```
setup.sh, env.sh, requirements.txt   安装与环境
run.sh, pen/run_mpc.sh               单次 iCEM 规划运行的入口
pen/sim/                             仿真场景：手、笔、接触与穿模查询、录像、起手姿势
pen/mpc/                             iCEM 规划器、FingerPass 指缝判定和定义检查器、分段拼接、单元测试
pen/rl/                              参考提取、跟踪环境、PPO 训练与评测
tools/                               硬件看门狗、安全停止脚本
docs/FINGERPASS_REPORT.zh-CN.md            完整技术报告：定义、算法、打分函数、奖励函数、调试过程、结果
saved/fingerpass-v3-20261203/        最终版本：参考动作、策略（推荐 rl/model_v3c_robust_2497.pt）、
                                     评测数据、pens/（换笔）、showcase/（视频和图）、规划指令链
saved/fingerpass-v2-20261203/        v2：最稳的循环策略（rl/model_1499.pt）
```

> 说明：`saved/` 下各存档目录里的 README 和一页结果摘要只有英文版。

## 方法细节在哪看

| 想了解 | 报告章节 |
|---|---|
| 8 条动作定义和指缝怎么判定 | [第 2 节](docs/FINGERPASS_REPORT.zh-CN.md#2-任务与动作定义) |
| iCEM 的采样、更新和完整打分函数 | [第 5 节](docs/FINGERPASS_REPORT.zh-CN.md#5-参考动作怎么来的icem-采样规划) |
| 怎么把单次传递拼成完整回合 | [第 6 节](docs/FINGERPASS_REPORT.zh-CN.md#6-分段拼接从单次传递到完整回合) |
| PPO 的观测、动作、奖励函数、超参数 | [第 7 节](docs/FINGERPASS_REPORT.zh-CN.md#7-闭环策略怎么来的ppo-跟踪参考动作) |
| 一步步怎么调通的（含走错的路） | [第 8 节](docs/FINGERPASS_REPORT.zh-CN.md#8-调试过程每一步卡在哪怎么解决的) |

## 来源与致谢

本仓库里的 FingerPass 工作，包括动作定义和自动检查器、指缝跟踪、FingerPass 的打分项、分段拼接、
跟踪参考动作的强化学习环境、训练和评测，以及全部策略和结果，都是在本项目里完成的。

项目起步于 Jianglong Ye 的 **Dexterous Astra**
（[github.com/jianglongye/dexterous-astra](https://github.com/jianglongye/dexterous-astra)）中的转笔部分，其中一部分代码仍在使用：
按 `git blame` 统计，本仓库约 4900 行代码里有约 630 行来自它，主要是仿真场景 `pen/sim/pen_env.py`
（手和笔的搭建、接触查询）的大部分、`pen/sim/spec.py` 里的常量，以及 `pen/mpc/mpc_pen.py` 里关键帧采样规划器的骨架。
它最初的两个提交保留在 git 历史里。机械手模型是 Sharpa Robotics 的 Sharpa Wave 原厂模型。

## 参考

- C. Pinneri et al. *Sample-efficient Cross-Entropy Method for Real-time Planning.* CoRL 2020.（iCEM）
- X. Liu et al. *RoboPSer: Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement.* arXiv:2611.41908.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
- X. B. Peng et al. *DeepMimic.* SIGGRAPH 2018.（参考状态初始化、跟踪奖励、提前终止）
- J. Ye. *Dexterous Astra*（代码），github.com/jianglongye/dexterous-astra。（仿真场景和规划器骨架的起点）
- 仿真：NVIDIA Isaac Lab / PhysX；PPO 实现：`rsl_rl`；机械手：Sharpa Wave 原厂模型。

完整列表见报告[第 13 节](docs/FINGERPASS_REPORT.zh-CN.md#13-参考文献与资料)。
