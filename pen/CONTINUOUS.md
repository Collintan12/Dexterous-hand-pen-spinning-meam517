# 持续转笔与动力学参数校准

状态（2026-11-11 更新）：14 项 CPU 测试通过，RTX 5080 上已完成 seed 3 / 10 秒 iCEM PhysX 基线。净旋转 3.78975 圈、未掉落，但最低两秒转速 0.06595 圈/秒、最大穿透 2.27923 mm，验收未通过。详见 [测试结果与视频](../测试1/RESULTS.md)。旧版两圈后保持视频不能代替持续转笔结果。

## 首先区分目标与模型

原始 `zero_shot/mpc_pen.py` 在净转角达到 4π 后截断旋转奖励、增大角速度惩罚，并在停稳一秒后退出。持续转笔首先需要移除该目标限制。模型是否需要校准，要通过短时预测误差判断，不能仅根据转笔停下来判断。

现有 PhysX 刚体与接触模型保持不变。新增的是持续任务、模型误差记录、可配置的笔质量/惯量和摩擦参数、离线参数网格拟合；没有训练神经网络动力学，也没有修改手部驱动。

现已另加可选的 `--sampler icem`（独立 iCEM 风格适配）和 `--knots` 预测时域设置，原始 `cem` 仍为默认。论文参考、实现差异和相同条件的对照命令见 [MPC_REFERENCES.md](MPC_REFERENCES.md)。该采样器已运行上述 GPU 基线，但尚未证明持续转笔成功。

## 实验入口

从项目根目录运行，每次使用新的输出目录：

```bash
# 原始“两圈后保持”的控制目标，附加预测误差记录
./run.sh pen zero_shot runs/pen-hold-diagnostics 0

# 连续模式基线：只取消两圈上限，保留原旋转奖励和旧 warm start
./run.sh pen continuous runs/pen-continuous-baseline 0 --seconds 10 --continuous-objective uncapped

# 实验候选：追踪 1 圈/秒；将上一轮剩余计划平移作为初值
./run.sh pen continuous runs/pen-continuous-speed 0 --seconds 10 --target-rps 1 --warm-start shift
```

`speed` 目标使用整个预测段的角速度平方误差，取代原来只追求转角的奖励，继续保留支撑、平移速度、倾斜、穿透和越界惩罚。权重尚未经过 GPU 调优，不保证优于 `uncapped`。要比较效果，先固定 seed 和时长，每次只改变一个选项；再使用 `--seed 4`、`--seed 5` 等重复。默认连续时长为 30 秒，首次建议 10 秒，稳定后再逐级延长至 30、60 秒。

评估要求：运行至指定时长、无掉落、最大穿透不超过 2 mm、关节越界不超过 0.05 rad、倾斜小于 45°，且每个滑动的 2 秒窗口平均正向转速不少于目标转速的一半。这是初始工程验收门槛，不代表稳定性证明，也不要求每个瞬时速度都为正；反向转角会单独记录。

## 用误差校准预测模型

每次执行 6 个控制步（0.1 秒）后，记录预测与实际状态的差异：笔位置、完整姿态、线速度、角速度和手指关节角。输出文件：

- `prediction_errors.json`：逐次误差。
- `transitions.json`：起始状态、执行目标和实际结束状态，可用于离线辨识。
- `actor_config.json`、`planner_config.json`：运行设置。
- `report.json`：任务检查、持续旋转指标、平均误差和计算等待时间。

GPU 可用时拟合笔质量与摩擦：

```bash
source ./env.sh pen
"$ISAAC_PY" pen/zero_shot/identify_pen_model.py runs/pen-continuous-baseline \
  --output runs/pen-model-calibration.json \
  --mass-grid 0.85 1 1.15 --friction-grid 0.8 1 1.2
```

工具把每个记录状态复制到不同参数的预测环境，重放同一组关节目标，比较 0.1 秒后的状态。默认均匀选择最多 40 段，前 80% 拟合、末 20% 验证；总共至少需要 10 段。损失按明确的物理尺度归一化，详见输出中的 `error_normalizers`。总是包含质量和摩擦均为 1 的标称候选。仅当训练选出的参数在留出数据上优于标称参数时，才填入 `suggested_model_parameters`；不会自动修改代码或执行环境。

在新种子上通过 `--model-mass-scale` 和 `--model-friction-scale` 验证建议参数。不要把拟合结果填入 `--actor-*`，否则相当于改变被控制系统。`--actor-mass-scale`、`--actor-friction-scale` 仅供主动构造模型失配的鲁棒性实验。缩放质量时同时等比例缩放转动惯量，保持几何不变；摩擦缩放仅作用于笔材质，接触组合规则和手材质沿用原模型。

## 限制与下一步

同模型标称仿真可能根本不需要质量/摩擦校准。复制位置与速度不能完全复制求解器的接触历史，因此辨识得到的是有效参数，不应直接解释为真实物理参数。单条轨迹的留出验证也不足以证明泛化，需要其他种子和初始条件的验证。

若误差较小但持续模式仍失败，优先检查短预测时域、接触切换、手指可操作空间和速度目标；若误差明显，先定位质量/摩擦或执行器、接触状态的来源，再增加模型复杂度。当前候选尚未进行这一步的实证选择。

规划时主仿真仍暂停，视频显示的是仿真时间。即使通过 60 秒测试，也不等于实时控制或无限期稳定旋转。

CPU 检查：

```bash
.venv/pen/bin/python -m unittest discover -s pen/zero_shot -p 'test_*.py'
```
