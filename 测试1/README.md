# 测试1：iCEM 持续转笔基线

## 目标与当前状态

在现有 Sharpa Wave + Isaac Lab / PhysX 环境中验证 iCEM 风格 MPC 能否持续转笔。先测 10 秒，成功后再延长到 30 秒和 60 秒。本轮不加入 MPPI、PPO 动作先验、换指规划或动力学参数辨识。

2026-11-11 已重新检查环境，CUDA 可用，14 项 CPU 测试通过，并完成 seed 3 的 10 秒 PhysX 基线。未掉落，但持续旋转和穿透两项验收失败，后续种子及延长阶段未执行。报告、轨迹和视频见 [RESULTS.md](RESULTS.md)。下文保留固定配置和复现步骤。

项目根目录：`/home/linyue/Desktop/517new`。

给 Codex 的完整执行任务见 `CODEX_TASK.md`。便捷入口为 `run_baseline.sh`；该入口已用于上述 GPU 实验，结果应以 RESULTS.md 为准。

## 固定配置

| 参数 | 基线值 |
| --- | --- |
| 任务 | 持续转笔 `pen continuous` |
| 采样器 | `icem`，项目内独立适配实现 |
| 首次时长 | 10 秒仿真时间 |
| 首次随机种子 | 3 |
| GPU | 0，可按实际空闲设备调整 |
| 关键帧数 | 4 |
| 每个关键帧长度 | 12 个控制步，即 0.2 秒 |
| 预测时域 | 0.8 秒 |
| 候选轨迹数 | 128 |
| 每次规划迭代数 | 3 |
| 噪声指数 | 2.0 |
| 精英复用比例 | 0.3 |
| warm start | `shift`，平移剩余动作序列 |
| 目标函数 | `uncapped`，沿用原旋转奖励，取消两圈停止目标 |
| target-rps | 1.0；此目标函数下用于持续旋转验收，不是严格速度追踪目标 |
| 物理步长 | 1/240 秒 |
| 控制频率 | 60 Hz |
| 每轮执行 | 6 个控制步，即 0.1 秒，再规划 |
| 执行端/预测端质量与摩擦缩放 | 全部为 1.0 |

这里的 iCEM 使用时间相关噪声和精英轨迹复用。由于 PhysX 固定推进全部环境，未实现原论文的逐轮递减仿真数量，不应视为原作者仓库的完整复现。

## 执行步骤

### 0. 检查环境与代码

```bash
cd /home/linyue/Desktop/517new
nvidia-smi
source ./env.sh pen
"$ISAAC_PY" -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.ones(1, device="cuda").sum().item())'
"$ISAAC_PY" -m unittest discover -s pen/mpc -p 'test_*.py' -v
bash -n run.sh pen/run_mpc.sh 测试1/run_baseline.sh
```

如果 CUDA 不可用，记录报错并检查当前终端/容器是否能访问 GPU；不要直接认定电脑显卡坏了。没有可用 GPU 时停止物理测试，不自动重装驱动、不改成 MuJoCo，也不把 CPU 单元测试算成转笔成功。

### 1. 单种子 10 秒基线

```bash
bash 测试1/run_baseline.sh --seconds 10 --seed 3 --gpu 0
```

脚本创建唯一输出路径，打印底层命令，保留终端日志。也可以先预览命令，不运行：

```bash
bash 测试1/run_baseline.sh --seconds 10 --seed 3 --gpu 0 --dry-run
```

结果位于 `测试1/results/icem-seed3-10s-时间戳/`；同级 `.console.log` 保存完整终端输出。不要复用非空输出目录。

仿真期间检查 `actor.log` 和 `planner.log` 的进度。主仿真等待规划时会暂停，因此 10 秒是仿真时间，实际计算可能显著更久；不可根据旧实验推定本次耗时。正常推进时继续等待并汇报进度，异常退出时先读日志。

### 2. 检查结果与视频

2026-11-17 起，默认直接录制 actor 的 Isaac Sim 原生相机。查看 `report.json` 及 `videos/trial000_seed3_isaac_close.mp4`、`videos/trial000_seed3_isaac_top.mp4`，录制信息见 `videos/recording.json`。视频按仿真时间播放，不能证明实时控制。相机或编码异常应单独报告，不能误报为控制验收失败。

此前历史实验的视频为 MuJoCo 回放，文件名没有 `_isaac_`。以下命令仅用于重建旧回放，不会生成 Isaac 原生录制；需要原生视频时重新运行上述实验入口：

```bash
source ./env.sh pen
# 将 RUN_DIR 换成实际新实验目录；从项目根目录运行
"$PY" pen/mpc/export_for_render.py RUN_DIR
"$PY" pen/sim/render.py RUN_DIR --views close top --title "iCEM baseline"
```

数值验收条件与当前代码一致：

| 检查 | 条件 |
| --- | --- |
| 完整时长 | `completed_duration == true` |
| 持续旋转 | 每个滑动 2 秒窗口平均正向转速 ≥ 0.5 圈/秒，包括启动阶段 |
| 掉落 | `dropped == false` |
| 最大穿透 | `penetration_m <= 0.002` |
| 关节越界 | `joint_violation_rad <= 0.05` |
| 最大倾斜 | `max_tilt_deg < 45` |
| 综合判定 | `passed == true`；同时核对视频是否存在明显异常 |

`passed=false` 不必然表示掉落。例如，转得慢或后半段停转也可能失败。报告中要分别列出物理安全项和旋转进度项。

### 3. 重复和延长

仅当 seed 3 的 10 秒数值检查通过，且视频没有明显异常时，再依次执行：

```bash
bash 测试1/run_baseline.sh --seconds 10 --seed 4 --gpu 0
bash 测试1/run_baseline.sh --seconds 10 --seed 5 --gpu 0
```

三个种子的 10 秒测试均通过后，继续 seed 3 的 30 秒；30 秒通过后再跑 60 秒：

```bash
bash 测试1/run_baseline.sh --seconds 30 --seed 3 --gpu 0
bash 测试1/run_baseline.sh --seconds 60 --seed 3 --gpu 0
```

顺序执行，避免多组同时占用 GPU。中间失败就停止升级时长并分析。不同 seed 在当前脚本中主要改变采样随机数，起始抓姿仍固定；这不是随机初始姿态的鲁棒性测试，三个种子也不是可靠成功率估计。

## 失败时的分析顺序

1. 区分环境启动失败、代码异常、控制失败、渲染失败。
2. 确定首次掉落/停转/严重倾斜的大致仿真时间，记录对应视频片段时间点。
3. 查看 `prediction_errors.json`：预测误差是否在失败前明显增大？这只能作为线索，不能直接认定为物理参数错误。
4. 查看关节角和手指接触：是否接近关节极限，或某次失去支撑后无法恢复？本轮记录现象，不据此宣称已经解决或正式评测换指。
5. 保留失败结果后给出下一轮单变量实验建议。本轮不擅自调整奖励、时域、样本数、质量、摩擦或验收阈值。

可修复阻碍测试的兼容性、文件路径或运行错误，但必须记录修改；如果改变了控制器行为，修复前后是不同版本，不能混在一个基线结果中。

## 交付结果

由执行 Codex 在本目录生成 `RESULTS.md`，逐项记录：

- 实际执行日期、GPU/驱动/PyTorch 环境、代码版本和本次代码修复。
- 每次完整命令、退出状态和输出路径；未执行的阶段标为未执行。
- seed、请求/实际仿真时长、净圈数、平均转速、两秒窗口最低转速、反向圈数。
- 是否掉落、最大倾斜、最大穿透（mm）、关节越界、数值是否通过。
- `wall_s`、`mean_plan_wait_s`，明确与仿真时间区分；后者含通信/等待开销，不是纯求解器时间。
- 预测误差均值和视频链接；人工审阅结论与数值判定分别写明。
- 首个失败点、可能原因、支持证据及仍不确定的部分。

输出路径记录中还应包含 `actor_config.json`、`planner_config.json`、`trajectory.npz`、`transitions.json`、`report.json`、日志和视频。若环境阻塞，只交付真实阻塞信息，不生成虚构的控制性能结果。
