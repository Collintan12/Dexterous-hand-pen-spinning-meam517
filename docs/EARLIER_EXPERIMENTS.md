# 早期实验记录：iCEM MPC 机械手持续转笔（FingerPass 之前）

> 这是项目早期的 README 原文，记录拇指参与的连续转笔阶段的实验。文中的相对链接是相对仓库根目录写的，`runs/` 下的输出没有进版本库。最终结果见仓库首页和 [完整技术报告](FINGERPASS_REPORT.md)。

当前核心是 **Sharpa Wave 机械手 + Isaac Lab / PhysX + iCEM MPC**：预测候选关节目标、执行最优轨迹的一小段，再根据实际状态重新规划。当前控制器不加载学习策略或检查点；原作者的 PPO 推理、专属评估和权重已移除。

当前以 GitHub `origin/main`（`a851977`）为基线，保留原版采样、起手和物理参数。`pen/mpc/mpc_pen.py` 已修复穿透漏检：预测与执行都读取每个 240 Hz 物理步的最大穿透，沿用原有 2 mm 阈值及评分，并将逐步数据写入 `physics_steps.npz`。在此基础上新增了可配置的近期反转惩罚，见下文实验入口。此前的中心夹持、换指状态机和循环反馈实验仍保存在 [`runs/before-github-restore-20261117-211315`](runs/before-github-restore-20261117-211315)，未回到运行路径。

原版复测（`runs/github-baseline-restored-10s-20261117`）：完整 10 秒净转 **3.78975 圈**、无掉笔，轨迹全部数组与此前原版 `runs/isaac-camera-10s-20261117` 一致。原版 16 项测试通过；录像为 601 帧、60 fps（含初始帧）。最低两秒窗口转速 0.06595 圈/秒、记录穿透峰值 2.279 mm，仍未通过原有稳定持续转笔验收。[双视角视频](runs/github-baseline-restored-10s-20261117/videos/github_baseline_two_views.mp4) / [复核结果](runs/github-baseline-restored-10s-20261117/review.json)。

逐物理步补充复核：同一串关节命令按原 240 Hz 物理配置重放，全部 60 Hz 状态和接触记录与原录像逐数组完全一致。发现原记录漏掉的 **3.910 mm** 穿透尖峰（4.4125 s，小指末节）；此前 2.279 mm 仅为 60 Hz 采样最大值。逐物理步有 39 个采样时刻无有效手指接触（各指载荷均不超过 0.01 N）。当前保留为实验基线，不能视为已验证的稳定指间转笔。[复核曲线](runs/github-baseline-contact-review-20261117/contact_review.png) / [详细数据](runs/github-baseline-contact-review-20261117/assessment.json)。

修复后完整 10 秒复测：净转 **2.05644 圈**，无掉笔；逐物理步穿透峰值 **1.62851 mm**（原版 3.90986 mm），中位数 0.09336 mm、95% 分位 0.43713 mm，超过 2 mm 的物理步由 2 降为 0。代价是旋转减慢，最慢两秒 0.03487 圈/秒；无有效手指接触的物理采样由 39 增为 47，仍未通过持续旋转验收。16 项原有测试通过，独立重放的全部已记录状态及逐物理步穿透与新测试完全一致。[10 秒前后对照视频](runs/penetration-investigation-20261117/comparison_10s.mp4) / [对照数据](runs/penetration-investigation-20261117/closed_comparison.json)。复测命令：`./run.sh mpc runs/new-collision-test 0 --seconds 10 --seed 3 --fast-runtime`。

## 运行

视频分析后的第一轮修改增加 `--exec-reverse-weight` 和 `--exec-reverse-tolerance-deg`：只对即将执行的 6 个控制步额外惩罚反向角增量，每步允许小幅回摆（默认 0.5°）。这是软评分，不能保证不反转。权重默认 0，保留原基线；显式设置非零值开展实验，例如 `./run.sh mpc runs/reverse80 0 --fast-runtime --exec-reverse-weight 80`。结果保存在 [近期反转对照报告](runs/exec-reverse-review-20261117/RESULTS.md)，不能只凭总圈数或未掉笔认定成功。

已完成 seed 3 的权重 20、40、80 闭环对照：20 在 2.30 秒掉笔；40 的累计反转和最慢两秒转速退化；80 将累计反转从 0.562 降到 0.357 圈、最大连续反转从约 55° 降到 19°，但逐物理步倾斜峰值升到 54.04°。因此不将它们设为默认，也未开展长期验证。20 项单元测试通过；关闭新增惩罚的 2 秒回归中，全部轨迹及物理步接触、穿透与原基线逐数组完全一致。[完整对照视频](runs/exec-reverse-review-20261117/weight80-seed3-10s_comparison.mp4) / [回归核对](runs/exec-reverse-review-20261117/regression.json)。

规划响应新增 `execution_rotation`，记录选中轨迹前 0.1 秒的预测转角与反转扣分；执行端 `physics_steps.npz` 新增 240 Hz 的 `finger_force_N` 和 `pen_state`，原有 `time_s`、`penetration_m` 保留。`pen_state` 为 Isaac 根状态 `[xyz, quaternion(wxyz), linear velocity, angular velocity]`，采样不含初始状态，首个时刻为 1/240 秒。

人手示范的后续分析保存在 [示范逐帧、轨迹与实验报告](runs/human-demo-review-20261117/ANALYSIS.md)。新增可选的 `--path-tilt-weight`（预测峰值倾斜）、`--path-drift-weight`（预测峰值平面漂移）、`--exec-progress-weight`（近期净推进）、`--feasibility-first`（先比较连续满足检查的预测时长，排除失稳后旋转收益）及 `--contact-rotation`（只在有有效手指载荷的控制采样记旋转奖励）。这些实验项默认均关闭；27 项单元测试和最新关闭分支的 2 秒逐数组回归通过。接触记分候选在 seed 3 / 10 秒净转 2.6958 圈、未掉笔，最慢两秒 0.12353 圈/秒，仍低于原 0.5 圈/秒标准。相同参数延长到 30 秒后仅净转 2.7011 圈，10–30 秒只增加 0.00535 圈，后段持续承载却停滞；不能称稳定方案或提升为默认。独立换为食中指附近起手的 10 秒对照净转 1.2526 圈，约 6 秒后同样停滞，亦未采用。

按用户补充的“夹持驱动、新指接住后旧指松开”机制，新增默认关闭的 `--handover-weight`、`--handover-min-drive-deg`、`--handover-release-proposals` 和 `--pinch-rotation`。它们记录真实驱动/交接记忆，用对向法向力代理区别单指接触与夹持，只在接收已确认时加入旧指松开的候选，并可将旋转收益绑定到夹持。41 项单元测试、最终关闭分支的 2 秒逐数组回归通过；三组 seed 3 研究配置均未通过持续旋转验收，默认控制未切换。[完整实现、逐帧检查与失败结果](runs/handover-drive-20261118/RESULTS.md)。

启用 `--feasibility-first` 后，若找不到覆盖即将执行六步的合格预测，程序以 `termination_reason=no_valid_execution_prefix` 提前终止；完成文件不代表跑完时长或通过验收。`predicted_safety`、`generations` 保存峰值与每代候选检查结果。`--contact-rotation` 的预测接触采样为 60 Hz，实际接触复核仍为 240 Hz；一指承载不等于对向夹持。完整实验参数、录像、反事实执行诊断及长期测试见上述报告。

```bash
./run.sh mpc
# 指定输出目录、GPU 和实验参数
./run.sh mpc runs/icem-demo 0 --seconds 10 --seed 3
# 查看规划参数
./run.sh mpc --help
```

统一入口默认使用现有 iCEM 基线配置：持续模式、10 秒仿真、seed 3、4 个关键帧（0.8 秒预测窗口）、128 条候选、3 轮迭代、有色噪声指数 2、精英复用比例 0.3、平移 warm start、`uncapped` 目标。命令末尾参数可覆盖默认值；物理模型、目标函数实现和验收阈值未因目录整理而修改。

运行采用无窗口模式。默认结果保存到 `runs/pen-mpc-时间/`，指定的输出目录必须为空。默认在 actor 的实际 Isaac Sim 场景中用两台 RGB 相机录制近景和俯视，使用 RTX 渲染，不经过 MuJoCo 回放。`report.json` 给出验收结果，进程退出成功不等于转笔验收通过。仿真在等待规划时暂停，10 秒仿真可能需要数分钟计算。

视频保存为 `videos/trial000_seed3_isaac_close.mp4` 和 `videos/trial000_seed3_isaac_top.mp4`（文件名随 seed 改变），720×720、60 fps；包含初始状态和每个控制步的画面。规划等待不重复录帧，因此视频按仿真时间播放，不代表实时控制。`videos/recording.json` 保存相机位置、帧数和录制来源，视频封装成功后才写 `finished.json`。

```bash
# 短测原生相机录制
./run.sh mpc runs/isaac-camera-demo 0 --seconds 2
# 只做数值实验，不启用相机
./run.sh mpc runs/no-video-demo 0 --seconds 10 --no-record-video
```

2026-11-17 之前保存的视频仍为 MuJoCo 回放，原文件保持不变。旧回放工具保留供历史轨迹使用，但不再由默认启动流程调用。

固定参数测试入口（使用当前控制器；精确复现历史结果需使用该次冻结源码）：

```bash
bash 测试1/run_baseline.sh --seconds 10 --seed 3 --gpu 0
```

历史 `./run.sh pen continuous ...` 和 `./run.sh continuous ...` 命令仍能运行，使用同一套 iCEM 默认配置；复现其他旧配置时须显式提供参数。`policy` 和 `zero_shot` 启动入口已移除。CEM 作为 MPC 对照采样器保留，可通过 `--sampler cem` 选择。

## 项目结构

以下按 2026-11-17 本地文件核对。阅读顺序建议为：本文件 → `pen/sim/spec.py` → `pen/sim/pen_env.py` → `pen/mpc/mpc_pen.py` → 实验报告。

```text
517new/
├── README.md                    # 目录导航、运行方法和结果入口
├── PROJECT_SUMMARY.md           # 方法、历史结果与问题分析
├── run.sh                      # 用户统一入口
├── env.sh                      # Python、模型路径和无窗口渲染环境
├── ruff.toml                   # 代码检查配置
├── pen/                        # 当前转笔程序
│   ├── run_mpc.sh              # 启动仿真进程，默认开启 actor 原生相机录制
│   ├── requirements.txt        # MuJoCo 回放及视频工具依赖
│   ├── requirements-isaac.txt  # Isaac 5.1 相机所需的本地 NumPy 兼容版本
│   ├── CONTINUOUS.md           # 持续任务和参数校准说明
│   ├── MPC_REFERENCES.md       # 采样式 MPC 方法参考
│   ├── mpc/                   # 控制、采样、评估和诊断
│   └── sim/                   # PhysX 场景、原生相机、共享模型与旧回放工具
├── 测试1/                      # 首轮固定基线实验包，名称沿用历史记录
│   ├── README.md              # 复现步骤和阶段验收要求
│   ├── CODEX_TASK.md          # 当时的执行任务记录
│   ├── RESULTS.md             # 结果、失败分析和视频索引
│   ├── run_baseline.sh        # 固定配置复现入口
│   ├── analyze_run.py         # 从已有轨迹生成 analysis.json
│   └── results/               # 基线原始数据、日志、视频和代码快照
├── runs/                      # 常规运行、性能实验及整理后的复测输出
├── paper/                     # 参考论文 pinneri21a.pdf
├── third_party/               # 外部 Sharpa 模型仓库
├── .venv/                     # 本机 Python 环境
└── .cache/                    # 仿真及图形运行缓存
```

### 核心文件职责

| 文件 | 职责 |
| --- | --- |
| `pen/mpc/mpc_pen.py` | 同一个脚本按 `--role actor/planner` 启动两个进程；负责闭环、候选评分、执行和报告 |
| `pen/mpc/sampling.py` | iCEM 有色噪声采样与精英轨迹复用 |
| `pen/mpc/model_tools.py` | 计划平移、预测误差、持续转笔验收和质量/摩擦参数设置 |
| `pen/mpc/benchmark_planner.py` | 用保存的状态请求测规划耗时；不代表闭环任务成功率 |
| `pen/mpc/identify_pen_model.py` | 用保存的状态转移拟合笔的有效质量/摩擦参数 |
| `pen/mpc/export_for_render.py` | 将原始 `trajectory.npz` 转为回放所需的 `trajectories.npz` 和 `meta.json` |
| `pen/mpc/test_*.py` | 采样、计划平移、评估指标和接触数据归约的单元测试 |
| `pen/sim/spec.py` | 共享常量：模型路径、22 个关节的顺序、笔参数、物理与控制步长 |
| `pen/sim/grasp.json` | 初始抓姿数据，由 PhysX 环境读取 |
| `pen/sim/pen_env.py` | Isaac Lab / PhysX 场景、执行器、状态与接触读取 |
| `pen/sim/contact_reduction.py` | 从接触缓冲区计算穿透深度的工具 |
| `pen/sim/isaac_video.py` | 在 actor 场景创建原生 RGB 相机，读取 RTX 画面并通过 FFmpeg 编码 |
| `pen/sim/mj_scene.py` | 根据 Sharpa MJCF 构建 MuJoCo 回放场景，映射关节与笔的状态 |
| `pen/sim/render.py` | 读取已记录状态，输出近景/俯视视频；不负责当前闭环动力学 |

### 启动与数据流

```text
run.sh → env.sh → pen/run_mpc.sh
                     ├── mpc_pen.py --role actor
                     │     执行端 PhysX：读取状态 → 发出 request-NNNN.npz
                     ├── mpc_pen.py --role planner
                     │     规划端 PhysX：批量预测 → 返回 response-NNNN.json
                     │     actor 等待响应后执行一段动作，再发下一次请求
                     └── actor 每个控制步读取 Isaac 相机画面 → videos/
                           视频封装完成 → report.json / finished.json
```

actor 和 planner 均使用 `pen_env.py`，规划端按候选数量建立多个仿真环境。两者通过输出目录中的文件交换状态和计划。原生相机只在 actor 创建，直接拍摄正在执行的物理场景；规划端不创建录制相机。渲染不额外推进物理、不重新写入物体姿态。旧 `export_for_render.py → sim/render.py` 为独立的历史回放路径。

### 实验目录索引

| 目录 / 报告 | 用途与结果 |
| --- | --- |
| [旧有限目标任务](runs/pen-zero_shot-20261104-224012/report.json) | “两圈后保持”的历史结果，与持续任务分开解读 |
| [首轮持续基线](测试1/results/icem-seed3-10s-20261111-202240-898109616/report.json) | seed 3 / 10 秒；持续转速和穿透验收失败 |
| [性能实验汇总](runs/perf-20261111/performance_summary.json) | 不同候选规模的规划计时、快速路径验证和源文件归档 |
| [优化后闭环](runs/perf-20261111/closed-loop-fast-128/report.json) | 同基线控制结果，运行效率提高，持续任务仍失败 |
| [整理后冒烟测试](runs/icem-cleanup-smoke-20261115/report.json) | 2 秒通过，仅验证短时运行，不代表 10 秒持续任务通过 |
| [整理后完整复测](runs/pen-mpc-20261115-230557-527711845/report.json) | seed 3 / 10 秒；净转 3.78975 圈，转速和穿透仍失败 |
| [Isaac 原生相机完整录制](runs/isaac-camera-10s-20261117/report.json) | 2026-11-17，seed 3 / 10 秒；两路 720×720、60 fps、601 帧原生视频，保存的全部轨迹数组与前次完整复测一致 |

原生录制已通过实际 GPU 运行及视频完整解码验证，启动脚本退出码为 0；16 项 CPU 单元测试通过。两路视频包含 t=0 初始帧，因此媒体时长为 10.016667 秒，对应 10 秒物理仿真。详细核对见 [video_validation.json](runs/isaac-camera-10s-20261117/video_validation.json)，视频见 [近景](runs/isaac-camera-10s-20261117/videos/trial000_seed3_isaac_close.mp4) / [俯视](runs/isaac-camera-10s-20261117/videos/trial000_seed3_isaac_top.mp4)。录制成功不改变原控制结论：持续转速和穿透验收仍未通过。

一个完整运行目录中的文件按以下顺序查看：

| 文件 | 用途 |
| --- | --- |
| `report.json` | 首先查看任务验收、转速、穿透和耗时 |
| `actor_config.json`、`planner_config.json` | 本次运行的实际参数 |
| `actor.log`、`planner.log` | 启动错误、运行过程与诊断日志 |
| `trajectory.npz` | actor 原始状态轨迹，是分析数据源 |
| `transitions.json`、`prediction_errors.json` | 执行段状态转移与预测误差 |
| `request-*.npz`、`response-*.json` | 状态请求和规划响应，保留用于复现与性能测试 |
| `planner_timing.jsonl` | 规划时序记录 |
| `finished.json` | 当前流程中表示报告及已启用的视频均已写完；不代表任务验收通过。旧实验中该文件可能早于回放视频生成 |
| `videos/*_isaac_*.mp4`、`videos/recording.json` | 当前原生相机视频和录制来源、视角、帧数信息 |
| `trajectories.npz`、`meta.json`、`videos/*_close.mp4` 等 | 旧流程的回放数据与视频；用 `recording.json` 和 `_isaac_` 文件名区分当前原生录制 |
| `analysis.json`、`video_review/` | 部分历史实验额外生成的诊断与审阅材料 |

### 文件归档约定

- 当前可执行代码以 `pen/` 为准。`runs/perf-20261111/source/` 和基线压缩包里的旧 `pen/zero_shot/` 是实验时的源文件快照，保留其原貌。
- 常规新实验使用 `runs/`；`测试1/run_baseline.sh` 按既有流程写入 `测试1/results/`。两处通过上表统一导航，原始日志和配置中的路径保持可追溯。
- `.gitignore` 已忽略 `runs/`、`third_party/`、`.venv/`、`.cache/` 和 Python 缓存；`测试1/results/` 有受 Git 跟踪的历史证据。仅有代码提交不等于所有本地实验都已备份。
- `third_party/` 是模型依赖，`.venv/` 是运行环境；它们与缓存用途不同。2026-11-17 本地磁盘占用约为：模型 353 MB、环境 289 MB、两处实验结果合计 35 MB、缓存 2.7 MB。
- 当前代码依赖脚本间的相对目录、模型路径和本机 Isaac 安装。后续移动目录时需要同步检查这些依赖及文档链接。

后续自主训练代码尚未加入。共享场景仍基于 Isaac Lab 的 `DirectRLEnv`，保留其适配接口；当前 MPC 直接设置关节目标并推进 PhysX，不调用旧策略的观测/动作接口。

## 本机环境与检查

```bash
source ./env.sh
"$ISAAC_PY" -m unittest discover -s pen/mpc -p 'test_*.py' -v
```

- `.venv/isaac`：Python 3.11，复用 `/home/linyue/isaac/env_isaaclab` 的 Isaac Sim 5.1 / Isaac Lab 2.3.2 和 CUDA PyTorch；依赖现有 Isaac 安装。本地覆盖安装 `pen/requirements-isaac.txt` 中的 NumPy 1.26.4，兼容 SyntheticData/OmniGraph 相机绑定；不修改共享环境。本项目的旧 `rsl-rl-lib` 本地覆盖已移除。
- 原生视频使用系统 `ffmpeg` 编码；需要命令可用。环境重建时可用 `uv pip install --python .venv/isaac/bin/python --no-deps -r pen/requirements-isaac.txt` 安装相机兼容依赖。
- `.venv/pen`：按 `pen/requirements.txt` 安装的 MuJoCo、NumPy 和视频工具，用于回放渲染。
- `env.sh` 设置 `PY`、`ISAAC_PY`、`SHARPA_ROOT` 和 EGL 无窗口渲染变量。
- Sharpa 模型固定为 `0d447b6889e6d993758169dfc0aa75ee9f6ad8d7`。

## 当前结果与资料

已保存的 seed 3 / 10 秒 iCEM 基线没有掉笔，但持续转速和穿透验收失败，尚未达到稳定持续转笔或实时控制。

- [项目方法与结果总结](PROJECT_SUMMARY.md)
- [持续转笔与参数校准](pen/CONTINUOUS.md)
- [采样式 MPC 参考](pen/MPC_REFERENCES.md)
- [基线复现步骤](测试1/README.md)
- [历史实验结果与视频](测试1/RESULTS.md)
