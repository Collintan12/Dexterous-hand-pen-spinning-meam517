# Dexterous Astra

## 本机运行环境

桌面 `517new` 已配置独立环境，可在项目目录直接运行：

```bash
./run.sh cube policy       # 魔方：已训练策略
./run.sh cube zero_shot    # 魔方：零样本控制器
./run.sh pen policy        # 转笔：已训练策略
./run.sh pen zero_shot     # 转笔：零样本规划器
./run.sh pen continuous    # 转笔：实验性持续规划模式，默认 30 秒（10 秒 iCEM 基线已运行，未通过验收）
```

结果默认保存到 `runs/任务-模式-时间/`。第三个参数可指定输出目录，转笔的第四个参数可指定 GPU 编号（默认 0）。

持续转笔、预测误差记录及质量/摩擦参数校准见 [pen/CONTINUOUS.md](pen/CONTINUOUS.md)。零样本和持续模式在 GPU 参数后可继续传入 `--seconds`、`--seed` 等规划器选项；输出目录必须为空。

CEM / iCEM 采样器对照与 MPPI、DROP 参考见 [pen/MPC_REFERENCES.md](pen/MPC_REFERENCES.md)。`--sampler icem` 已完成 14 项 CPU 测试及 seed 3 的 10 秒 PhysX 基线：未掉落，但持续转速与穿透验收失败。实际配置、报告与视频见 [测试1/RESULTS.md](测试1/RESULTS.md)。

交互式开发时使用 `source ./env.sh cube` 或 `source ./env.sh pen`，随后可用 `$PY` 运行相应的 MuJoCo 工具，转笔仿真则使用 `$ISAAC_PY`。

- `.venv/cube`：Python 3.12，按 `cube/requirements.txt` 安装。
- `.venv/pen`：Python 3.11，按 `pen/requirements.txt` 安装，用于评分和渲染。
- `.venv/isaac`：Python 3.11，复用 `/home/linyue/isaac/env_isaaclab` 的 Isaac Sim 5.1 / Isaac Lab 2.3.2 和 CUDA 12.8 PyTorch；本地覆盖 `rsl-rl-lib==3.0.1`。该环境依赖现有 Isaac 安装目录。
- Sharpa 模型位于 `third_party/sharpa-urdf-usd-xml`，固定为项目指定的 `0d447b6889e6d993758169dfc0aa75ee9f6ad8d7`；魔方和 Wuji 模型自动缓存到项目 `.cache/`。
- `env.sh` 设置 `PY`、`ISAAC_PY`、`SHARPA_ROOT` 和 EGL 无窗口渲染变量；现有 Isaac 安装的依赖保持原样。

环境验证已通过：两套 PyTorch 的 RTX 5080 CUDA 运算、魔方的双手/双臂场景构建与 EGL 渲染、四个魔方策略检查点推理，以及转笔 Isaac Lab 单次 0.2 秒策略推理和录像回放。转笔验证输出在 `runs/env-check-pen/`；这是环境冒烟验证，未据此验证完整任务成功率。已安装包清单保存在 `.venv/cube-installed.txt` 和 `.venv/pen-installed.txt`。

---

![Zero-shot and trained pen spinning and Rubik's cube](assets/cover.jpg)

> [!NOTE]
> This repository contains the final artifacts from my Astra experiments, rather than a task-specific harness or benchmark provided to Astra. This repo also provides the zero-shot prompt used for pen spinning for reproducibility.

| Task         | Robot, simulator            | Zero-shot                               | Trained                                          |
| ------------ | --------------------------- | --------------------------------------- | ------------------------------------------------ |
| Pen spinning | Sharpa Wave hand, Isaac Lab | sampled finger-keyframe planner         | PPO policy: 3 turns and a hold                   |
| Rubik's cube | Wuji hands, MuJoCo          | two-hand scripted controller: two moves | one-hand learned turns and rolls: solves `U F L` |

Each task has `sim/` (environment), `zero_shot/` (script), `policy/` (runs the checkpoints) and `checkpoints/`.

```bash
ISAAC_PY=... PY=... pen/run_zero_shot.sh runs/pen-zero
ISAAC_PY=... PY=... pen/run_policy.sh    runs/pen-policy
PY=... cube/run_zero_shot.sh runs/cube-zero
PY=... cube/run_policy.sh    runs/cube-policy
```

`ISAAC_PY`: Python 3.11 with Isaac Lab 2.3.2 and `rsl-rl-lib==3.0.1`. `PY`: `pen/requirements.txt` or `cube/requirements.txt`.

Zero-shot prompt (pen spinning):

```
There's a pen simulator here. A robot hand lies palm-up with a pen on its fingers.
Spin it one full turn without dropping it, ending steady. No training.
```
