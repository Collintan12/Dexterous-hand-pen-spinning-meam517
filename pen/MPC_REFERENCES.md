# 持续转笔：采样式 MPC 参考与接入状态

核对日期：2026-11-11。下列迁移建议是针对本项目的工程判断，不是各论文对 Sharpa 转笔的实验结论。

| 工作 | 已核对的实现与任务 | 对本项目的用途 |
| --- | --- | --- |
| [iCEM / CoRL 2020](https://martius-lab.github.io/iCEM/)；[代码](https://github.com/martius-lab/iCEM) | 改进 CEM，使用时间相关噪声、精英样本记忆等；公开源码 | 优先移植采样器，沿用 PhysX 模型 |
| [DROP / ICRA 2025](https://arxiv.org/abs/2409.14562)；[演示](https://caltech-amber.github.io/drop/)；[代码](https://github.com/Caltech-AMBER/drop) | LEAP 手的方块重定向，CEM + MuJoCo；控制器代码位于项目链接的 MJPC fork，主仓库还有硬件与感知依赖 | 参考接触任务目标、控制样条和模型失配实验；不是可直接套用的 Sharpa 转笔程序 |
| [PyTorch MPPI / KMPPI](https://github.com/UM-ARM-Lab/pytorch_mppi) | 通用 PyTorch MPPI 工具，包含平滑控制方法，要求用户提供动力学与代价函数 | 后续 MPPI 对照候选；需适配有状态的 PhysX rollout，尚未接入 |
| [Primitive-Informed Sampling-Based MPC](https://primitive-informed-mpc.github.io/) | 项目页展示 Allegro 持续手内旋转，以低维动作基元和关节残差引导 CEM | 对持续换指很有启发；本次检索未找到公开代码链接，不能视为现成可部署仓库 |

MPPI 和 CEM 都可以作为 MPC 内部的轨迹优化算法。替换它们改变的是动作搜索方式，不是质量、摩擦等动力学模型本身。

## 已接入：iCEM 风格 PhysX 适配

`mpc/sampling.py` 是独立编写的适配实现，依据 iCEM 公开算法说明，未复制作者源码。与原始 CEM 共享状态复制、预测执行、代价函数、动作约束和报告逻辑，新增：

- 沿关键帧时间轴的 1/f^beta 高斯相关噪声。
- 当前优化迭代之间，以及两次重规划之间的精英轨迹复用；每次都重新仿真评分，不复用旧代价。
- 剩余动作序列的时间平移。
- 最后一轮显式评价分布均值；仍执行已仿真过的最佳候选。
- 可配置关键帧数，每帧覆盖 0.2 秒；低层脚本默认两帧；统一 `./run.sh mpc` 入口使用基线的四帧。

与原论文的区别：PhysX 当前固定分配并推进全部环境，因此暂未实现每轮递减实际仿真数量；平移后的末端目标采用保持，不是随机补尾；采样作用于关节位置关键帧，非逐控制步动作。不能直接引用论文的采样节省比例作为本实现性能。低层脚本默认 `--sampler cem` 保持原采样流程，统一 `./run.sh mpc` 入口显式指定 `icem`；`--warm-start auto` 对 CEM 使用旧初值，对 iCEM 使用平移初值。

## 公平对照命令

从项目根目录运行。先比较同一 seed、相同预测时域、样本数、迭代数、控制目标与 warm start，只改变采样器：

```bash
./run.sh pen continuous runs/cem-seed3-h4 0 \
  --sampler cem --seed 3 --seconds 10 --knots 4 \
  --population 128 --generations 3 --warm-start shift --continuous-objective uncapped

./run.sh pen continuous runs/icem-seed3-h4 0 \
  --sampler icem --seed 3 --seconds 10 --knots 4 \
  --population 128 --generations 3 --warm-start shift --continuous-objective uncapped
```

四个关键帧对应 0.8 秒预测窗口，比原默认 0.4 秒更长，也更费计算；不是已调优设置。之后固定采样器，分别测试 `--continuous-objective speed --target-rps 1`、噪声指数和预测时域；最终使用多种子与更长时长。比较掉落、每个两秒窗口最低转速、最大倾斜、穿透和每轮实际计算时间，而不仅是总圈数。

## 验证状态

14 项 CPU 测试通过，包括噪声平滑性/尺度、边界、精英保留、批量时间平移、简单二次目标优化、持续旋转验收与模型误差计算。它们不验证接触仿真中的效果。

早期会话曾遇到 GitHub 解析失败和 CUDA 不可用；未安装原作者仓库或 MPPI 包。2026-11-11 重新检查后，CUDA 可用，已完成独立适配版本的 seed 3 / 10 秒 PhysX 基线。持续转速与穿透两项验收失败，未升级时长；详见 [实际测试结果](../测试1/RESULTS.md)。尚未运行相同配置的 CEM 对照，不能据此比较两者优劣。

后续若关节空间采样持续失败，可借鉴动作基元方法：从后续自主训练的策略或成功轨迹提取协调运动，优化低维系数加关节残差。这是待验证的扩展，当前实现未包含该功能。
