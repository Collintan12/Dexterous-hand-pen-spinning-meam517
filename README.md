<div align="center">

# FingerPass 转笔 · Sharpa Wave 灵巧手

**Dexterous pen spinning (FingerPass) on the Sharpa Wave hand — iCEM planning + PPO tracking, in Isaac Lab / PhysX**

`Final 版本 · 2026-12-04` &nbsp;|&nbsp; MEAM 517 课程项目 &nbsp;|&nbsp; 仿真结果，未上真机

<img src="docs/media/fingerpass_loop.gif" width="760" alt="FingerPass 连续两个回合，左：侧视，右：俯视">

*强化学习策略闭环连续做 FingerPass：笔依次经过指缝 12 → 23 → 34 → 23 → 12，一个回合 4.2 秒，大拇指不参与。*

[完整技术报告](docs/FINGERPASS_REPORT.md) · [一页结果摘要](saved/fingerpass-v3-20261203/showcase/RESULTS.md) · [合集视频 (mp4)](saved/fingerpass-v3-20261203/showcase/fingerpass_showcase.mp4) · [最终策略与数据](saved/fingerpass-v3-20261203)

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

完整的没达标清单见报告[第 10 节](docs/FINGERPASS_REPORT.md#10-没达标的地方与局限)。

## 仓库里有什么

```
docs/FINGERPASS_REPORT.md        完整技术报告：定义、算法、打分函数、奖励函数、调试过程、结果、复现命令
docs/EARLIER_EXPERIMENTS.md      FingerPass 之前的早期实验记录（原 README）
saved/fingerpass-v3-20261203/    最终版本
  ├── rl/                        参考动作 (.npz)、三版策略（推荐 model_v3c_robust_2497.pt）、评测数据、视频
  ├── pens/                      五种笔各自的策略和测试结果
  ├── showcase/                  合集视频、结果图、关键帧图、一页摘要
  ├── mpc_chain_*/               参考回合的原始规划指令链（可原样重放）
  └── code/                      该版本的完整代码快照（mpc/、rl/、sim/、启动脚本、硬件看门狗）
saved/fingerpass-v2-20261203/    v2：第一个朝向闭合的回合，最稳的循环策略
saved/fingerpass-v1-20261203/    v1：纯规划拼出的两个回合，作为起点留档
pen/                             仿真场景、iCEM 规划器等源码
paper/                           参考论文
```

> **关于代码位置**：最终版本用到的完整代码（包括 `rl/` 下的强化学习环境、FingerPass 的指缝判定和定义检查器）
> 目前以快照形式放在 [`saved/fingerpass-v3-20261203/code/`](saved/fingerpass-v3-20261203/code)；
> 仓库根目录 `pen/` 下是较早提交的规划基线。

## 快速上手

需要 Isaac Lab（GPU）。`source env.sh pen` 之后 `$ISAAC_PY` 指向 Isaac Lab 的 Python。
最终版本的代码快照可以直接在原地运行：

```bash
source env.sh pen
cd saved/fingerpass-v3-20261203/code

# 用推荐策略在 32 个随机环境里连续跑 2 分钟，并按定义逐次检查
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../rl/model_v3c_robust_2497.pt \
    --out /tmp/fingerpass-check --envs 32 --seconds 120

# 录一段 25 秒的视频（近景 + 俯视）
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../rl/model_v3c_robust_2497.pt \
    --out /tmp/fingerpass-video --seconds 25 --randomize 0 --record-video
```

搜参考回合、训练、换笔微调的完整命令见报告[第 12 节](docs/FINGERPASS_REPORT.md#12-复现命令)。

## 方法细节在哪看

| 想了解 | 报告章节 |
|---|---|
| 8 条动作定义和指缝怎么判定 | [第 2 节](docs/FINGERPASS_REPORT.md#2-任务与动作定义) |
| iCEM 的采样、更新和完整打分函数 | [第 5 节](docs/FINGERPASS_REPORT.md#5-参考动作怎么来的icem-采样规划) |
| 怎么把单次传递拼成完整回合 | [第 6 节](docs/FINGERPASS_REPORT.md#6-分段拼接从单次传递到完整回合) |
| PPO 的观测、动作、奖励函数、超参数 | [第 7 节](docs/FINGERPASS_REPORT.md#7-闭环策略怎么来的ppo-跟踪参考动作) |
| 一步步怎么调通的（含走错的路） | [第 8 节](docs/FINGERPASS_REPORT.md#8-调试过程每一步卡在哪怎么解决的) |

## 参考

- C. Pinneri et al. *Sample-efficient Cross-Entropy Method for Real-time Planning.* CoRL 2020.（iCEM）
- X. Liu et al. *RoboPSer: Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement.* arXiv:2611.41908.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
- X. B. Peng et al. *DeepMimic.* SIGGRAPH 2018.（参考状态初始化、跟踪奖励、提前终止）
- 仿真：NVIDIA Isaac Lab / PhysX；PPO 实现：`rsl_rl`；机械手：Sharpa Wave 原厂模型。

完整列表见报告[第 13 节](docs/FINGERPASS_REPORT.md#13-参考文献与资料)。
