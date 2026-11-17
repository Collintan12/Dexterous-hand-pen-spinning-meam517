# 测试1执行结果

路径说明（2026-11-15）：规划代码现位于 `pen/mpc/`，统一入口为 `./run.sh mpc`。下列已执行命令保留实验当时的原始路径；历史 `./run.sh pen continuous ...` 入口仍兼容，复现请参照当前 README。

执行日期：2026-11-11，America/New_York（UTC−05:00）。

## 结论

固定配置的 seed 3 / 10 秒 iCEM 基线已经完成真实 Isaac Lab / PhysX 仿真及视频渲染。进程退出码为 **0**，但任务验收 **未通过（passed=false）**。两项失败：持续旋转速度不足，以及 9.300 秒的一帧 PhysX 穿透超过 2 mm。没有掉落，完整运行了 10 秒，倾斜和关节越界检查通过。

按照 README 的阶段门槛，seed 4、seed 5、30 秒和 60 秒测试均未执行。本轮未调整控制器、奖励、物理参数或验收标准。

## 环境、版本与预检查

| 项目 | 实测信息 |
| --- | --- |
| GPU | GPU 0，NVIDIA GeForce RTX 5080，16303 MiB |
| 驱动 | 580.178.04；nvidia-smi 显示驱动支持 CUDA 13.0 |
| Python | 3.11.17；`/home/linyue/Desktop/517new/.venv/isaac/bin/python` |
| PyTorch | 2.7.0+cu128，编译 CUDA 12.8 |
| CUDA 验证 | `torch.cuda.is_available() == True`；GPU 张量求和输出 1.0 |
| Isaac Lab | 包版本 0.54.2；源码提交 37ddf626871758333d6ed89cf64ad702aef127d0 |
| Isaac Sim | 5.1.0.0 |
| 项目 HEAD | 5e60ae21cd29866aefe3e2cffee9b260c2b0a7b1，存在预先未提交修改 |
| Sharpa 资产提交 | 0d447b6889e6d993758169dfc0aa75ee9f6ad8d7 |
| CPU 单元测试 | 14/14 通过；仅作为预检查 |
| Shell 语法 | 4 个启动脚本通过 `bash -n` |

本轮没有修复或修改仿真、采样器及启动代码。保留了全部预先修改；新增 `测试1/analyze_run.py` 仅分析已完成的轨迹、生成 `analysis.json`，不参与控制。运行前后核心代码 SHA-256 核对一致。

预检查命令（从项目根目录执行）：

```bash
nvidia-smi
source ./env.sh pen
"$ISAAC_PY" -c 'import sys, torch; print("python", sys.version); print("executable", sys.executable); print("torch", torch.__version__); print("cuda build", torch.version.cuda); print("available", torch.cuda.is_available()); print(torch.ones(1, device="cuda").sum().item()); print("device", torch.cuda.get_device_name(0))'
"$ISAAC_PY" -m unittest discover -s pen/zero_shot -p 'test_*.py' -v
bash -n run.sh pen/run_continuous.sh pen/run_zero_shot.sh 测试1/run_baseline.sh
```

以上检查通过。证据：[预检查日志](results/preflight.log)、[包版本](results/packages.txt)、[初始工作区状态](results/git-status-start.txt)、[已有跟踪文件差异](results/preexisting-tracked.patch)、[核心代码哈希](results/source-sha256.txt)、[本次运行源文件快照](results/baseline-source.tar.gz)。

## 实际执行命令与阶段状态

入口命令：

```bash
bash 测试1/run_baseline.sh --seconds 10 --seed 3 --gpu 0
```

脚本实际展开命令：

```bash
bash /home/linyue/Desktop/517new/run.sh pen continuous /home/linyue/Desktop/517new/测试1/results/icem-seed3-10s-20261111-202240-898109616 0 --sampler icem --seed 3 --seconds 10 --knots 4 --population 128 --generations 3 --noise-beta 2.0 --elite-reuse 0.3 --warm-start shift --continuous-objective uncapped --target-rps 1.0 --sign 1 --actor-mass-scale 1.0 --actor-friction-scale 1.0 --model-mass-scale 1.0 --model-friction-scale 1.0
```

启动时间：2026-11-11 20:22:40 EST。输出目录唯一且首次运行前为空。

| 阶段 | 请求时长 / seed | 状态 | 退出码 |
| --- | --- | --- | --- |
| 首轮基线 | 10 秒 / 3 | 仿真与近景视频完成，数值失败 | 0 |
| 种子重复 | 10 秒 / 4 | 未执行：seed 3 未通过 | 不适用 |
| 种子重复 | 10 秒 / 5 | 未执行：seed 3 未通过 | 不适用 |
| 延长测试 | 30 秒 / 3 | 未执行：前置阶段未通过 | 不适用 |
| 延长测试 | 60 秒 / 3 | 未执行：前置阶段未通过 | 不适用 |

额外只读诊断及俯视渲染命令，均退出 0：

```bash
source ./env.sh pen
"$PY" 测试1/analyze_run.py 测试1/results/icem-seed3-10s-20261111-202240-898109616
"$PY" pen/sim/render.py 测试1/results/icem-seed3-10s-20261111-202240-898109616 --views top --title 'iCEM baseline'
```

俯视渲染使用同一份 PhysX 轨迹。MuJoCo 仅负责画图，没有替换仿真后端。

## 数值结果

| 指标 | 实测值 | 判定 |
| --- | --- | --- |
| seed | 3 | 固定起始抓姿，采样随机数种子 |
| 请求 / 实际仿真时长 | 10 / 10 秒，601 帧含初始状态 | 通过 |
| 净圈数 | 3.789750648 | 描述指标 |
| 平均转速 | 0.378975065 圈/秒 | 描述指标 |
| 最低两秒窗口转速 | 0.065950049 圈/秒 | **失败**，要求 ≥0.5 |
| 累计反向圈数 | 0.589080214 | 描述指标 |
| 掉落 | false | 通过 |
| 最大倾斜 | 32.599425° | 通过，要求 <45° |
| 最大穿透 | 2.279228 mm | **失败**，要求 ≤2 mm |
| 最大关节越界 | 0.000085510 rad | 通过，要求 ≤0.05 rad |
| completed_duration | true | 通过 |
| sustained_rotation | false | 失败 |
| passed | false | **综合未通过** |

`wall_s = 400.525377` 秒，约 6 分 41 秒。这是代码中环境构建后至写报告的实测墙钟时间，包含初始稳定、规划等待与执行，不包含前面的进程/场景启动和后面的视频渲染。`mean_plan_wait_s = 3.856511` 秒，每轮执行 0.1 秒仿真；该等待含文件通信和轮询开销，并非纯求解器耗时。共保存 100 次完整执行段及预测误差记录。主仿真等待规划时暂停，不能据回放视频宣称实时控制。

## 失败定位、接触及预测误差

1. **最早可以判定的持续旋转失败在 2.250 秒**：窗口 0.250–2.250 秒平均转速 0.497636 圈/秒，首次跌破 0.5。最差窗口为 **2.250–4.250 秒**，平均只有 0.065950 圈/秒。
2. 约 1.5–2.5 秒已出现明显慢转，3–4.25 秒主要摆动、短暂回转。3.0 秒净圈数 1.277202，4.0 秒 1.261372。4.4 秒后恢复部分旋转，约 6.8–7.5 秒又出现低进度片段，随后继续旋转。因此不是永久停住，也不是掉落失败。
3. 2、2.5、3、3.5、4 秒采样点主要是无名指与小指接触。两指测得接触力范数在 3 秒各约 10.05 N，4 秒分别约 16.19 / 16.06 N；同时小指 CMC 关节接近其下限（0 rad）。最大关节越界发生于 4.2 秒的 `right_pinky_CMC`，仅 0.000085510 rad。视频俯视图与“笔受两指夹持、转动受限”的现象相符，但不能据此证明唯一原因或判定换指控制问题已解决。
4. **穿透失败首次且仅在记录中的 9.300 秒出现**，也即峰值 2.279228 mm；此帧中指 / 无名指接触力范数约 16.93 / 15.18 N。此前旋转门槛早已失败，不能用这一晚期穿透解释最早的慢转。这里“一帧”指 60 Hz 记录帧，不代表已经检查所有 240 Hz 物理子步。
5. 无指接触（所有手指力均 ≤0.01 N）共 8 帧，时刻约为 0.067、0.317、0.333、4.433、5.683、8.767、8.783、8.850 秒。最长连续仅 2 帧，未导致掉落。最差速度窗口内不是持续失去所有手指支撑。
6. 最大倾斜发生于 7.633 秒，为 32.599°；没有触发 45°门槛。

预测误差针对每次 0.1 秒执行后的预测与实际状态（100 条）：

| 误差量 | 全程均值 |
| --- | --- |
| 位置 | 0.001069581 m（1.069581 mm） |
| 姿态 | 0.197678710 rad（约 11.326°） |
| 线速度 | 0.068600900 m/s |
| 角速度 | 13.444223427 rad/s |
| 关节角 RMSE | 0.003665962 rad |

按请求起始时刻分组，0–1 / 1–2 / 2–3 / 3–4 秒的平均位置误差分别为 1.095 / 0.686 / 0.603 / 0.383 mm，姿态误差分别为 0.270 / 0.077 / 0.127 / 0.048 rad。首次失败前没有观察到这些分组均值持续放大的模式；5–6 秒位置与姿态误差反而较大（2.938 mm / 0.410 rad），发生在第一次失败之后。角速度误差仍明显，不能据位置误差小就断言模型准确，也不能直接归因于质量或摩擦参数错误。

当前证据支持优先排查低速夹持状态下的候选动作搜索与有限时域规划；接触状态恢复、预测误差及目标函数均可能影响结果，尚未通过对照实验区分。规划分数并不等价于未来实际持续转速。

## 视频人工视觉审阅

已解码近景视频完整 **601 帧**，按帧序拼图审阅 0–10 秒全时段（0–599 帧连续拼图，600 帧单独原尺寸检查），另检查俯视 2.0、3.5、4.2、9.3 秒关键帧。此为逐帧图像审阅，不是声称人工播放器实时观看。

观察到旋转、夹持停顿、轻微反转和再次旋转；没有看到笔掉落或整段瞬移。停顿现象与轨迹数值一致。近景部分时刻笔尖超出画幅、默认长标题右端被裁切，俯视补充了夹持位置；这不改变 PhysX 数值判定。毫米级穿透不能仅靠视觉排除，最终以记录的 2.279 mm 为失败依据。

近景视频为 720×720、60 fps、601 帧。媒体时长为 10.016667 秒，因含 t=0 初始帧；实际仿真推进时间是 10 秒。

- [完整近景视频](results/icem-seed3-10s-20261111-202240-898109616/videos/trial000_seed3_close.mp4)
- [完整俯视视频](results/icem-seed3-10s-20261111-202240-898109616/videos/trial000_seed3_top.mp4)
- [逐帧审阅拼图目录](results/icem-seed3-10s-20261111-202240-898109616/video_review)
- [俯视关键帧](results/icem-seed3-10s-20261111-202240-898109616/video_review/top_keyframes.jpg)

视觉审阅结论：可见持续性不足，与数值失败一致；不将“没有掉落”写作控制成功。

## 下一轮单变量实验建议（本轮未执行）

保持 seed 3、10 秒、时域 0.8 秒、奖励、噪声、精英复用、物理参数及全部验收阈值不变，**只将 population 从 128 增至 256**，作为独立实验比较。重点比较 2.25–4.25 秒的转速、夹持停顿、两指接触力与穿透峰值，检验增加候选覆盖是否改善当前搜索结果。由于候选数会改变随机数消耗，逐帧差异不能单独证明机制；若仍停顿，应保留失败并另行设计下一项对照，不能同时修改多个参数或放宽标准。

## 输出索引

运行目录：[icem-seed3-10s-20261111-202240-898109616](results/icem-seed3-10s-20261111-202240-898109616)。

- [actor_config.json](results/icem-seed3-10s-20261111-202240-898109616/actor_config.json)
- [planner_config.json](results/icem-seed3-10s-20261111-202240-898109616/planner_config.json)
- [trajectory.npz](results/icem-seed3-10s-20261111-202240-898109616/trajectory.npz)
- [transitions.json](results/icem-seed3-10s-20261111-202240-898109616/transitions.json)
- [report.json](results/icem-seed3-10s-20261111-202240-898109616/report.json)
- [prediction_errors.json](results/icem-seed3-10s-20261111-202240-898109616/prediction_errors.json)
- [actor.log](results/icem-seed3-10s-20261111-202240-898109616/actor.log)
- [planner.log](results/icem-seed3-10s-20261111-202240-898109616/planner.log)
- [finished.json](results/icem-seed3-10s-20261111-202240-898109616/finished.json)
- [analysis.json](results/icem-seed3-10s-20261111-202240-898109616/analysis.json)
- [trajectories.npz](results/icem-seed3-10s-20261111-202240-898109616/trajectories.npz)
- [meta.json](results/icem-seed3-10s-20261111-202240-898109616/meta.json)
- [render-top.log](results/icem-seed3-10s-20261111-202240-898109616/render-top.log)
- [完整终端日志](results/icem-seed3-10s-20261111-202240-898109616.console.log)
- [轨迹分析脚本](analyze_run.py)

请求与响应还保留为 `request-0000.npz` 至 `request-0099.npz`、`response-0000.json` 至 `response-0099.json`。本次独立适配的 iCEM 不是原论文作者仓库的完整复现；单个固定起始姿态 / 单种子失败结果也不是成功率估计。
