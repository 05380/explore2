# 规则选点 + 四维 PPO 导航（更新至 2026-10-01）

> 2026-10-01 路线更新：当前开发以 [EXPLORATION_V3_PLAN.md](EXPLORATION_V3_PLAN.md) 为准。本文保留速度 PPO 实验与诊断记录，暂不继续 actor 表征对照。

本页是当前训练与验收入口，优先于历史九维混合策略说明。无需 ROS 或 catkin 编译。

最新状态：已复现并修复旋翼接触漏检及冲量/力单位错误，见本页“墙边接触漏检修复”。
open_target 尚未通过；近目标航向奖励仍默认关闭，旧模型与旧碰撞率需按新检测语义重新评估。

迁移到 Ubuntu 开发、整目录替换后的恢复和依赖重建，请先阅读
[Ubuntu 开发交接](../UBUNTU_开发交接.md)。当前用户更正后的 Conda 环境名是 `NavRL_lxc`。

## 本次改动与边界

- `navigation_v2`：CNN + GRU，actor 只读 `depth/ego/target/neighbors`，只输出归一化
  `[vx_forward, vy_left, vz_up, yaw_rate]`；位置与 yaw 的目标均由规则提供。
- `hybrid_v1`：只保留旧 checkpoint 的评估与导出，不允许续训；旧文件无版本字段时须包含
  已知候选头参数才能识别。新旧网络不能混载，新导航网络从头训练。
- 物理始终 `step(render=False)`，每控制动作执行 6 次控制器/推力/物理更新。
  相机负责 render-only 刷新，叠加图只更新绘图数据；物理回调实测审计失败立即报错。
- 默认不改控制器、到达阈值和导航奖励量级。新策略关闭候选增益、本机/团队新体素、重复体素
  和覆盖里程碑奖励；历史 YAML 中保留的相关系数仅供旧版本回放，不在 v2 生效。
- 规则选点器、目标接口已实现；Isaac 仍使用 `FixedGoalProvider` 提供课程点。真实占据融合、
  frontier 候选生成、地图通信和多机任务分配尚未接入，不能称为完整探索。
- 原生 Isaac/GUI 的验收记录见下文；CPU 单测不能替代 GPU 实测，代码或运行时被替换后也不能直接继承旧 PASS。

旧日志中 133 个完整回合全部在名义 0.6 s 内下降越界，上升指令与实际下坠矛盾。
统一步进后用户提供的三模式测试通过，旧模型对照中快速下坠未重现；这不等于 PPO 已学会导航，
也不代表所有 PhysX/关闭告警已经消除。`RUN_RESULT=PASS` 仅指程序运行完成。

### 本地验证记录

2026-09-30 在隔离的 macOS CPU 环境（PyTorch 2.2.2、NumPy 1.26.4）完成：

- 下列五个测试文件合计 **52 passed**，覆盖物理步进 mock、规则选择、目标切换、循环策略、旧模型兼容及可视化数据。
- CLI smoke 实际运行 512 transitions，保存 v2 checkpoint；随后完成加载评估和 TorchScript 导出。
- 导出 actor 在 `[E,A]=(1,1)、(2,4)、(1,16)` 输入下输出四维有限动作及各机独立 hidden 张量。
- `git diff --check` 通过。

这些是软件接口验证，不是原生 Isaac、真实多机仿真或策略成功率验收。

### Ubuntu 验证进度（2026-09-30，用户提供的日志/报告）

- 三模式时序、30 s 悬停与 10 s 固定动作对照通过；比较报告位置差/速度差均为 0，
  每动作 6 次物理/控制/推力更新，render 不额外推进物理。
- lifecycle 确定性控制器 20/20 回合通过，不能当成 PPO 成绩。
- 旧混合模型 GUI 对照不再快速高度越界，但两个完整回合均超时。
- 新 v2 的 short_eval.json：600 步、4 个完整回合均停滞、成功率 0；无碰撞/越界，
  高度稳定约 1.500～1.540 m，最近目标距离约 2.524 m。课程尚未通过。
- 最近一次 1024 步训练因输出目录已有 checkpoint 而退出，没有新的 PPO 更新。
  下一步先读 checkpoint 内的 policy_spec、backend、scenario 和累计 transitions，再决定续训或新训练。

这些记录对应当时的源码/环境。整目录替换后，按交接文档检查版本、依赖和模型是否仍一致。

## 1. 同步与轻量回归

保留 Ubuntu 的 `training/runs/`（模型）和 `training/third_party/`（已编译依赖）。同步本次变动的
`training/training/racer_rmappo/`、`training/training/scripts/`、`training/training/tests/`、文档，以及
`swarm_exploration/exploration_manager/config/rmappo_d455m_16.yaml`。不要再次整体覆盖模型与第三方目录。

在尚未 source Isaac 的新终端中：

```bash
conda activate NavRL_lxc
cd /home/lww4090/racer_ws/src/RACER-main/training
env -u PYTHONPATH -u PYTHONHOME python -m pytest -q \
  training/tests/test_navigation_v2.py \
  training/tests/test_isaac_single_backend.py \
  training/tests/test_isaac_single_probe.py \
  training/tests/test_racer_rmappo.py \
  training/tests/test_eval_visualization.py
```

CPU smoke 可检查更新、保存、评估、导出，但不训练真实避障。现有 NavRL_lxc 已有依赖时无需重装：

```bash
python training/scripts/train_rmappo.py --backend smoke --device cpu \
  --num-envs 2 --total-steps 1024 --output /tmp/racer_navigation_v2_smoke
python training/scripts/eval_rmappo.py /tmp/racer_navigation_v2_smoke/checkpoint_final.pt \
  --device cpu --num-envs 2 --steps 256
python training/scripts/export_rmappo_actor.py /tmp/racer_navigation_v2_smoke/checkpoint_final.pt \
  /tmp/racer_navigation_v2_smoke/actor.ts
```

若输出目录已有 checkpoint，使用新的目录或显式 `--resume`，不要删除旧模型来解决冲突。

## 2. 先验收物理：同一配置三种模式

在上面的已激活环境中，且仅为 Isaac 命令加载运行环境：

```bash
source "$ISAACSIM_PATH/setup_conda_env.sh"
python -u training/scripts/diagnose_isaac_timing.py --headless \
  --output runs/timing_v2/headless.json
python -u training/scripts/diagnose_isaac_timing.py --no-headless \
  --output runs/timing_v2/gui.json
python -u training/scripts/diagnose_isaac_timing.py --no-headless --visualize \
  --output runs/timing_v2/gui_overlay.json
python training/scripts/diagnose_isaac_timing.py \
  --compare runs/timing_v2/headless.json runs/timing_v2/gui.json runs/timing_v2/gui_overlay.json \
  --output runs/timing_v2/comparison.json
```

GUI 命令必须在有可用图形桌面的终端运行，不要手动按 Play/Stop/Space 改变时间线。
每次为 600 步悬停（30 s）+ 200 步固定速度序列（10 s），三个模式都采集深度。

验收要求：

- 各报告 `passed=true`；`physics_timing.valid=true`、`render_physics_steps=0`。
- 每动作 `timing_step.physics_steps=6`、`controller_updates=6`、`force_applications=6`、
  `physics_time_s≈0.05`。累计时间来自 PhysX 回调，reset 同步步数另列。
- 悬停最大位置误差 ≤0.5 m、结束误差 ≤0.2 m，无碰撞/越界。
- 比较报告位置差 ≤0.05 m、速度差 ≤0.1 m/s；不要求 GPU 逐比特一致。
- 如果回调没有触发，也会失败；不要关闭审计来绕过它，应核查安装版本的回调接口。

然后重复已有完整探针及 20 回合生命周期测试：

```bash
python -u training/scripts/diagnose_isaac_backend.py --probe all --headless \
  --output runs/timing_v2/full_regression.json
python -u training/scripts/diagnose_isaac_navigation_lifecycle.py --headless \
  --output runs/timing_v2/lifecycle.json
```

若失败，先发 `comparison.json`、失败模式的 JSON 和第一次异常前后的日志。
如果时序通过但仍下坠，比较 `rotor_action/rotor_thrust_n`、参考高度和竖直速度；不能把问题直接转成奖励调参。
原有 Direct-GPU reset 报错并未通过隐藏日志处理；reset 深度/位姿回归仍必须通过。

## 3. 用旧模型对照，不重训旧模型

```bash
python -u training/scripts/eval_isaac_single_ppo.py \
  runs/isaac_nav_curriculum/open/checkpoint_final.pt \
  --scenario open_target --no-headless --visualize --steps 600 \
  --trace runs/timing_v2/old_actor.trace.jsonl \
  --output runs/timing_v2/old_actor_eval.json
```

自动识别为 `hybrid_v1`。修正后的步进可能改变轨迹，因此是修复前后对照，不承诺与旧错误轨迹完全一致。
当前固定目标课程会屏蔽旧候选动作；通用 smoke 旧策略评估继续保留历史合同。
先确认不再起飞后迅速下坠。旧模型依然可能导航失败：物理修复不等于学会避障。

## 4. 开始新网络短训练与课程

仅在步骤 2 通过后运行，输出到新目录，**不要 resume 旧九维模型**：

```bash
python -u training/scripts/train_isaac_single_ppo.py \
  --scenario open_target --headless --total-steps 1024 \
  --output runs/isaac_navigation_v2/open
python -u training/scripts/eval_isaac_single_ppo.py \
  runs/isaac_navigation_v2/open/checkpoint_final.pt \
  --scenario open_target --headless --steps 600 \
  --trace runs/isaac_navigation_v2/open/short.trace.jsonl \
  --output runs/isaac_navigation_v2/open/short_eval.json
```

1024 步只检查链路，不是学会标准。续训可使用：

```bash
python -u training/scripts/train_isaac_single_ppo.py \
  --scenario open_target --headless --total-steps 20000 \
  --resume runs/isaac_navigation_v2/open/checkpoint_final.pt \
  --output runs/isaac_navigation_v2/open
python -u training/scripts/eval_isaac_single_ppo.py \
  runs/isaac_navigation_v2/open/checkpoint_final.pt \
  --scenario open_target --headless --steps 15000 \
  --output runs/isaac_navigation_v2/open/eval_50.json
```

`--total-steps` 是累计 transition 目标，不是追加步数。恢复 optimizer 会恢复其学习率，单改 YAML 的 lr
不会自动覆盖恢复值。本轮不调 lr 或控制器增益。

升级标准为完整回合 ≥50、`collision_free_success_rate≥0.90`、`out_of_bounds_episode_rate=0`。
报告区分 `run_completed`、`physics_timing.valid` 和 `curriculum_passed`。
open / wall_edge / wall_avoidance 分别可用最多 15000 / 20000 / 30000 控制步获取至少 50 回合。
达到上一关标准后，以同一 v2 checkpoint 续训下一关，并输出到独立目录。固定地图高成功率不证明随机地图泛化。

## 5. 规则目标接口与下一阶段

`rule_goals.py` 的候选输入必须携带由实际观测地图产生的 `known_free/inflated_safe/connected/in_task_region`
证据、地图路径长度与预估增益。筛选半径 8 m、膨胀至少 0.5 m；评分为
`gain / (path_length / 1 m/s + abs(wrapped_yaw_delta) / 1 rad/s + 1 s)`，同分按 ID。
当前目标锁定至显式完成/失效/停滞/超时/重分配事件；失败冷却 10 s；无候选返回 `None` 与 `waiting`，
不宣告探索完成。已完成候选 ID 本回合不重复选择；重新出现的新 frontier 由未来地图层分配新 ID。

当前 Isaac 的固定课程目标使用 `LocalGoal` 接口，但没有真实候选地图。
`queue_local_goal()` 在当前动作奖励结算后、下一次 observation 发布前切换目标，清理停滞历史；
不清空 GRU、不以新目标距离计算旧动作进展。未来地图层应在动作边界触发失效与重选，不可直接修改目标张量。
`None` 的等待/扫描/重分配执行状态尚需在真实探索 backend 中接入，不能把 `None` 当作有效目标交给固定课程 backend。

事件区分：`navigation_reached` 是位置到达，`navigation_pose_reached` 还包括朝向/倾斜；
`new_frame_processed` 仅指成功处理一次深度采集，不是地图积分凭证。
`observation_completed` 必须由新帧融合或有效 frontier 覆盖驱动，当前 Isaac 固定课程恒为 false。
`goal_reached`/成功率在当前课程中表示导航姿态达标，不表示探索完成。

后续接 0.5 m 深度占据地图与 frontier；只用已知连通性搜索估代价，不生成执行轨迹、不构造 ESDF。
保留 16 机、150×150×5 m、D455M 20 m 的最终目标，本轮不扩大仿真规模。

## 规划场景预览与截图

`preview_isaac_planned_site.py` 提供独立的 150×150 m 静态场景预览，默认包含
24 栋低层房屋、140 棵树、8 段矮墙和道路，提供 Overview / Top / Street 三个视角。
数量位于设计合同的范围内；具体道路、房屋尺寸和布局是示例方案。
窗口明确标记 `PLANNED SCENE / 规划场景预览`。它没有接入 PPO、碰撞仿真、占据融合
或多机后端，不能作为已完成探索或当前训练地图的证据。

在已经激活 `NavRL_lxc` 并加载 Isaac 的终端中：

```bash
python -u training/scripts/preview_isaac_planned_site.py
```

窗口持续打开，使用预览面板的三个按钮切换视角，再用桌面截图工具截图。
可移动面板以免挡住场景；无需点击 Play。关闭 Isaac 窗口或在终端按 Ctrl+C 退出。
对外展示时保留“规划场景预览”的标识或图注。

配置位于 `configs/planned_site_preview.yaml`，不改变 `isaac_single.yaml`。
每次自动创建新的 `runs/scene_previews/planned_*/`，保存可在 Isaac 中打开的
`planned_site.usda` 和记录配置、种子、布局与用途的 `layout.json`。
也可离线导出三个 1920×1080 视角：

```bash
python -u training/scripts/preview_isaac_planned_site.py --headless --capture-all
```

导出的 `planned_overview.png`、`planned_top.png`、`planned_street.png` 是场景渲染，
不包含 GUI 面板；使用时请附“规划场景预览，尚未接入训练”的图注。

## 近目标航向奖励的单因素调试

2026-10-01 的短评估显示，`open_epochs2_5shV3n/checkpoint_000100.pt`（25600 步）
曾到达 0.331 m，但航向误差约 55°，超过 0.25 rad 的原阈值。倾斜合格；该次
600 步评估的两个回合均超时。30208 步最终模型最近距离为 0.915 m，也未成功。
这些结果只支持定位问题，不是 50 回合课程验收。

Isaac 的 `navigation_v2` 现在支持可选配置，缺省权重为 0，旧配置继续使用原奖励：

```yaml
reward:
  near_goal_yaw:
    weight: 2.0
    start_distance_m: 1.5
    full_distance_m: 0.5
```

在 1.5 m 外势函数为零，在 1.5～0.5 m 之间线性增加门控权重。
单步跨越门控边界时，奖励仍按前后势函数之差计算。
势函数为 `Phi = -weight * gate(distance) * (1 - cos(yaw_error))`，
新增奖励为 `ppo.gamma * Phi(next) - Phi(current)`。
回合终止和局部目标切换时，先按旧目标结算，再将该段的末端势函数置零；
不会将 reset 后的新位姿作为旧动作的结果。目标切换按独立局部目标段处理，
不对尚未实现的连续多机任务宣称策略不变性。
势函数差分方法参考 [Ng、Harada 与 Russell (1999)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)。

日志新增 `reward/near_goal_yaw`，JSONL 中对应 `reward_components.near_goal_yaw`。
此项包含末端势函数结算，不应将它的简单均值当成功率。到达标准、速度限幅、
学习率及控制器均未由该功能修改。该试验仅接入 Isaac navigation_v2；smoke 和
hybrid_v1 若显式启用会报错，防止静默忽略配置。

配对试验目录为 `runs/isaac_navigation_v2/yaw_shaping_ab_xtl2219w/`：
`control.yaml` 的权重为 0，`yaw.yaml` 的权重为 2，其他配置相同；两组同种子、
同一 checkpoint 和 optimizer 起点，各从 25600 续训至 28160 步，再评估 600 步。
目录保存初始权重哈希、源码快照、命令、退出码、配置、训练日志及评估轨迹。
这是一组短程单种子试验，效果需以实际导航指标比较，不能预先认定航向问题已解决。

### 2026-10-01 配对试验实测结果

两组均从 25600 步训练至 28160 步，每组增加 2560 步；训练/评估四个进程均退出 0，
均有原生关闭返回标记。61 项相关测试通过。checkpoint 内实际 epochs=2、lr=3e-4，
配置仅航向权重不同，原始 checkpoint 的 SHA256 未变化。

| 600 步评估 | 原奖励对照 | 近目标航向权重 2 |
|---|---:|---:|
| 完整回合 | 2 | 3（另有 89 步未完回合） |
| 成功回合 | 0 | 0 |
| 最近目标距离 | 1.002 m | 0.616 m |
| 进入 0.5 m 的控制步 | 0 | 0 |
| 超时 / 停滞 / 碰撞 / 越界回合 | 2 / 0 / 0 / 0 | 0 / 1 / 1 / 1 |
| 在目标 1.5 m 内的控制步 | 55 | 379 |
| 上述范围内平均绝对 yaw 误差 | 91.3° | 54.1° |

航向组在最近点的 yaw 误差仍为 56.5°（原标准约 14.3°）。范围内航向均值来自不同轨迹，
不能作为相同状态下的独立改善证据。两组成功率均为零；航向组新增失败，不能据最近距离
更小而推广该权重或该模型。默认配置仍关闭新增奖励，保留 25600 步模型用于后续诊断。
原 25600 步模型先前最近距离 0.331 m，同样尚未成功。

两组时序审计通过：每个动作均有 6 次物理、控制器和推力更新，render 不推进物理。
航向组三个完整回合的折扣 shaping 总和绝对值均小于 3e-7，与终止势函数结算一致。
这些检查不表示控制器在任意墙边动作下都稳定。既有 Direct GPU setGlobalPose 报错及
原生退出时的插件/Vulkan 警告仍在日志中，未屏蔽。

新增排查线索：航向组 episode 0 在墙边倾斜后降至 z=0.406 m，末端速度 4.730 m/s；
整个该回合未报告 base_link 接触力。另两回合在墙边分别停滞和报碰撞。
物理 backend 当前只读 base_link 的接触力，rotors_view 未开启接触跟踪。
这仅支持怀疑其他部件接触未被覆盖，尚未证明是失稳原因。下一步先做墙边动作回放并
核对全部碰撞刚体的接触记录，再决定是否增加近目标航向课程；不直接延长该分支训练。

可复查文件：试验根目录的 `comparison.json`、`checkpoint_verification.json`、
`native_verification.json`、`failure_audit.json`；两组的 `eval.trace.jsonl` 与 `diagnostics.png`。
本轮结果不满足 ≥50 完整回合和 ≥90% 无碰撞成功率的课程升级标准。

## 2026-10-01 墙边接触漏检修复

近目标航向试验的失败回放确认了两个碰撞反馈缺陷：

- 旧 backend 只读 `base_link.get_net_contact_forces()`，未覆盖有碰撞体的四个旋翼。
  在本机 Isaac 2023.1.0-hotfix.1、Direct GPU 和 Hummingbird 配置下，即使另建旋翼
  `RigidContactView`，实测仍返回零；同一物理步的原始 PhysX 接触回调却有旋翼撞墙冲量。
- 原调用未传 `dt`。安装版本的 API 明确说明默认返回冲量（N·s），旧代码却将其作为 N
  与 `contact_force_threshold_n=0.10` 比较。120 Hz 下等效力阈值高了 120 倍。

新增 `racer_rmappo/contact_monitor.py`，在物理初始化前为全部 5 个刚体准备接触报告，
订阅原始 PhysX 接触事件。每个物理子步按刚体累加各接触点冲量的模，再除以实际
`physics_dt` 得到 N；相反方向的接触不会互相抵消。该值是子步平均接触力的标量和，
不是碰撞瞬时峰值。零冲量/CONTACT_LOST 不判碰撞；回调解析失败会在读数时抛错，
不会静默当作无碰撞。每个物理子步清空累加器，控制步内锁存峰值和碰撞标志，reset 清空旧事件。
控制器、物理频率、到达阈值及原 0.10 N 配置值均未改变。

该回调用法同时核对了本机 `ContactReportDemo.py` 和
[NVIDIA Contact Reports 文档](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physx/docs/dev_guide/contact_reports.html)。

复现实测保存在 `runs/contact_debug_20261001/`：

| 同一个航向试验模型的首回合 | 修复前 | 修复后 |
|---|---|---|
| 结束步与原因 | 第 181 步越界 | 第 124 步旋翼碰撞 |
| 第 124 步前的动作与位置差 | 对照原记录 | 都为 0 |
| 首次有效接触 | 旧读数 0 | rotor_3，16.904 N |

独立回放完整 181 步与原失败记录的位置差为 0；只在诊断场景移除 contact_wall 后，
相同动作序列不再出现超过 30° 的倾斜或高度越界。原始事件从第 124 步开始报告旋翼撞墙。
这支持墙边接触导致了该次失稳，不应再把它当成单纯的目标航向学习失败。

修复后原模型的 600 步评估有 4 个完整回合，均在碰撞时结束，0 成功、0 越界。
这表示漏检已修复，不表示策略学会避障。历史碰撞率可能低估旋翼接触，不能直接与新统计比较。

新评估报告的 `contact_detection` 和后续训练 checkpoint 的
`config.training.contact_detection` 记录报告来源、单位和刚体路径；逐步轨迹新增 `contact_body_force_n` 与 `collision_bodies`。
`max_contact_force_n` 为控制步内所有刚体的子步力峰值，不再是误标单位的机身冲量。
详细证据见 `comparison.json`、`raw_contacts/raw_events.json`、`fixed_eval.json` 及源码快照。

修复后验证：70 项相关测试通过；原生 hover/reset/random/contact/camera 五项全部通过；
确定性导航 lifecycle 为 20/20 成功、0 碰撞/越界/重置故障。30 秒悬停最大位置误差
0.001394 m；接触测试 reset 后读数恢复 0 N。随机指令峰值 2.705 m/s，在该测试既有
3 m/s 验收阈值内，不表示真实速度始终低于 2 m/s 指令上限。这些是物理/接口验收，
不能代替 PPO 成功率验收。当前 fixed_eval/full_regression/lifecycle 均退出 0，原生关闭
正常，三份日志均未出现 Direct GPU setGlobalPose 或 non-root transform 报错；退出时
既有插件/Vulkan 警告仍保留。详见 `native_verification.json`。


修复后对原 25600 步模型的复测（`baseline_25600.json`）：600 步、两个完整回合均超时，
0 成功、0 碰撞、0 越界，最近距离 0.331 m。共 38 个控制步进入 0.5 m 位置阈值，
但全部 yaw 不合格；最近点 yaw 误差 55.08°、倾斜 0.0194 rad。物理时序正常、退出 0。
因此保留 `open_epochs2_5shV3n/checkpoint_000100.pt` 作为续训基线，航向奖励暂保持关闭；
旧航向试验模型不晋级，后续在正确碰撞反馈下再开展目标附近的减速/航向训练。

## 2026-10-01：contactfix 续训结果与训练路线复核

最新用户实验：`runs/isaac_navigation_v2/contactfix_fqUMIX`。训练从 25600 到 28160
transitions，共追加 2560 步、10 次更新。13 个完整训练回合中，0 成功、8 停滞、5 超时，
0 碰撞/越界。原目标 600 步评估：0/2 成功、2 超时、0 碰撞/越界，最近距离 1.478 m，
较修复后原 25600 步基线的 0.331 m 退步。训练/评估均正常关闭、评估物理时序有效。
该 checkpoint 保留作实验记录，不替换基线。此轮没有采到碰撞惩罚，不能据此评价
修复后的碰撞反馈对学习的效果；退出 0 也不代表课程合格。

为了避免只围着单次失败或航向权重调整，另做了六目标原生可达性审计，覆盖原目标、
近目标、不同方向/高度/目标航向、近位置转向。保持原物理、奖励及位置 0.5 m、yaw
0.25 rad、倾斜 0.20 rad 的联合成功条件，诊断比例控制器 6/6 成功、0 碰撞/越界，
原目标用时 65 控制步（3.25 s）。原目标折扣回报为 6.704，本轮 PPO 两次超时回报为
1.259、1.217（gamma=0.99）。这说明这些任务可完成且成功轨迹回报更高，不证明所有
奖励问题均已排除，更不能算作 PPO 训练成果；控制器轨迹没有注入训练。

审计脚本、逐步轨迹、原生日志、退出码、校验摘要和下一轮方案位于
`runs/isaac_navigation_v2/contactfix_fqUMIX/strategy_audit/`，先读 `summary.json`。
`check_task_feasibility.py` 复用本轮解析后的配置；`summarize.py` 可重新核对已有产物。

当前优先假设是训练分布过窄、成功经验不足。2560 个新增步和两个重复固定目标回合
不足以判定 PPO 陷入局部最优，也不足以确认唯一原因。训练动作变化惩罚均值 -0.0333，
进展奖励均值 +0.0102；critic 的 13 维输入缺少航向误差/姿态。这两点分别留作后续
奖励与价值估计的独立假设，本轮不据此同时更改奖励、网络和学习率。

当时确定的下一步方案（入口现已实现，使用方式与本轮执行状态见下一节）：

1. 先接入可复现的回合级目标采样与独立评估目标集。初始目标水平距离 0.6–1.2 m、
   高度 1.5–1.8 m、yaw ±π/4；目标在成功球外，直线路径需通过障碍膨胀检查。
2. 从保留的 25600 步 checkpoint 做同预算对照：固定原目标 vs 较近的随机目标。
   首轮种子 0，每组追加 8192 步（累计目标 33792），只改变目标分布；其它训练设置、
   物理、奖励及到达条件相同。8192 步只是筛选预算，不是收敛承诺。
3. 评估固定原目标和预先确定的独立多目标集，逐目标记录成功、碰撞/越界、耗时与
   位置/yaw/倾斜条件。不能只用变简单后的训练目标证明改善。若没有训练成功且没有
   独立评估改善，到预算上限后复核探索与价值估计，不原样无限续训。
4. 有改善后再用多个种子和更长预算确认，逐渐扩展距离、方向、高度和航向。
   保留原晋级门槛：至少 50 完整回合、无碰撞成功率 ≥90%、越界 0、物理时序有效，
   并增加独立目标泛化检查。总体路线仍为单机导航 → 静态复杂场景 → 真实建图/选点 → 多机。

## 2026-10-01：随机课程和独立目标评估入口

实现已通过 88 项相关测试。原生验证从 25600 到 25856，再恢复到 26112，均正常退出；
恢复后的首个目标 ID 与 checkpoint 保存的下一采样序号相符。恢复仍从新回合开始，
保存的是目标采样序列，不是中途飞行状态，也不承诺整个 PPO 随机过程逐步复现。

- `--goal-curriculum configs/near_goal_curriculum.yaml` 显式启用近目标课程。
  独立随机数生成器按给定 seed 采样距离、方向、高度和 yaw；目标仅在 reset 时切换。
  目标必须在成功球外、控制器参考边界内，直线路径通过静态障碍膨胀检查。
  这是模拟训练目标提供器，不是来自真实地图的 frontier 选点。
- 默认训练和标准评估继续使用固定场景目标。评估不会加载 checkpoint 的训练采样状态。
- `episodes.jsonl` 保存每个完整训练回合的目标、结束步数、终止原因、最终位置/yaw/倾斜误差。
  checkpoint 保存采样器配置、随机数状态和采样序号。同课程恢复会检查配置一致。
- 下一阶段有意改变课程分布时，加 `--reset-goal-curriculum`，保留策略/优化器并重新开始
  新分布的目标序列；必须同时指定 `--resume` 和 `--goal-curriculum`。普通续训不加此开关。
- `--goal-suite configs/navigation_goal_suite_v1.json` 对每个指定目标评估一个完整回合，
  每个目标单独重置环境和 GRU。该模式覆盖 `--steps`，使用配置的回合时限。
  输出逐目标记录、分组成功/碰撞/超时统计和评估清单哈希。多目标小样本筛选不会自动
  宣布固定课程晋级（`curriculum_passed=false`）。

首版独立评估清单为 13 个目标：原目标 1 个、近目标 6 个、距离/高度/yaw 更广的迁移目标
6 个。清单在训练前已固定；它是同一静态地图上的目标泛化检查，尚不代表随机地图泛化。

本轮执行目录：`runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp`。共享输入、源码快照、
哈希、命令和预算保存在 `manifest.json`、`source_snapshot/`、`run_state.json`。
先评估原 25600 步模型，再从该模型分别训练 fixed control 与 near curriculum；每组新增
8192 步，累计 33792，seed=0、epochs=2。奖励、网络、动力学及到达条件相同。
原生短训练验证产物独立放在 native_smoke/native_resume，不作为正式对照起点。

本轮对照已完成，`run_state.json` 为 completed，五个正式原生任务均退出 0；三份评估
物理时序均有效。结果见下一节，以及 `comparison.json`、`comparison.png`、`decision.json`。
两组均在预算上限结束，没有自动延长；不要重复启动已有输出目录中的对照。

下面是复现入口示例（工作目录 training，NavRL_lxc，已加载 Isaac 环境；输出换新目录）：

~~~bash
python -u training/scripts/train_isaac_single_ppo.py --headless --scenario open_target \
  --isaac-config runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp/isaac.json \
  --rmappo-config runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp/rmappo.yaml \
  --goal-curriculum configs/near_goal_curriculum.yaml \
  --resume runs/isaac_navigation_v2/open_epochs2_5shV3n/checkpoint_000100.pt \
  --total-steps 33792 --output runs/isaac_navigation_v2/near_reproduction
python -u training/scripts/eval_isaac_single_ppo.py \
  runs/isaac_navigation_v2/near_reproduction/checkpoint_final.pt \
  --headless --scenario open_target \
  --isaac-config runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp/isaac.json \
  --rmappo-config runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp/rmappo.yaml \
  --goal-suite configs/navigation_goal_suite_v1.json \
  --trace runs/isaac_navigation_v2/near_reproduction/suite.trace.jsonl \
  --output runs/isaac_navigation_v2/near_reproduction/suite.json
~~~

## 2026-10-01：随机近目标同预算对照结果

目录：`runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp`。两组均从原 25600 步模型
出发，新增 8192 步（32 次更新）到 33792；优化器学习率均为 0.0003。配置核验显示，
除输出目录和目标采样分布外，学习配置一致，Isaac 物理配置一致，源码和基线哈希未变。

| 指标 | 原 25600 步基线 | 固定目标续训 | 随机近目标续训 |
|---|---:|---:|---:|
| 本轮训练成功/完整回合 | — | 2/41 | 8/45 |
| 本轮训练碰撞 | — | 3 | 10 |
| 原目标评估成功 | 0/1 | 0/1 | 0/1 |
| 独立近目标评估成功 | 0/6 | 1/6 | 1/6 |
| 独立迁移目标评估成功 | 0/6 | 0/6 | 0/6 |
| 13 目标评估碰撞 | 3 | 1 | 7 |
| 13 目标评估越界 | 0 | 0 | 0 |

两个新模型都只成功到达同一个近目标 `near_4`；固定组用时 5.80 s，随机组 1.85 s。
随机组原目标最近距离 0.323 m，23 个控制步满足位置条件，但这 23 步全部航向不合格，
最后第 183 步碰撞。旧基线原目标最近 0.331 m、19 个近目标步全部航向不合格；固定组
最近 0.931 m、停滞终止。因此不能用随机组更近的距离或更多训练成功宣布路线改善。

结论：这次筛选没有支持把当前随机近目标配置设为默认。两组独立评估成功数相同，
随机组碰撞更多。所有模型保留为对照，不晋级到墙边/绕墙/树木房屋或多机课程。
这只是单种子、单地图、每个评估目标一个完整回合的固定预算筛选；不证明 PPO 陷入
局部最优，也不证明随机课程在更长预算或不同分布下无效。

后续优先做匹配观测下的策略响应诊断：同一姿态只改变目标方向/yaw，检查策略是否
学到了目标条件；同时区分训练动作采样与确定性动作带来的行为差异。critic 缺少姿态/
目标航向的限制作为独立假设核查。先形成证据，再选择课程、探索或价值估计的一项调整，
不原样延长本轮随机课程，也不同时修改奖励、网络、学习率。该诊断现已完成，结果见下一节。

核验材料：`unit_tests.log`（88 项）、`native_verification.json`（原生短训练/恢复）、
`checkpoint_verification.json`（模型步数、权重及学习率）、`comparison_verification.log`
（同预算/配置/完整回合/源码核验）。`summarize_comparison.py` 可以重新汇总封存产物；
加 `--require-current-source` 还会要求当前工作区源码与实验快照相同。

## 2026-10-01：匹配观测下的策略响应诊断已完成

目录：`runs/isaac_navigation_v2/policy_response_20261001`。本轮只新增诊断产物，未修改
训练代码、奖励、阈值或模型权重。对旧基线、固定目标续训、随机近目标续训三个模型，
各执行原目标的 1 个确定性回合、2 个采样回合（独立动作随机种子 17、29），共 9 个完整
回合、1989 个控制步，0 成功、1 碰撞、0 越界。`physics_timing.valid=true`，进程退出 0，
日志确认 `ISAAC_NATIVE_SHUTDOWN_RETURNED`。这不是泛化成功率估计。

保存了 12 份真实深度/机体/目标观测、动作前 GRU 状态和 critic 输入。在共同起飞观测及
零 GRU 状态下，只把目标放到半径 1 m、相对高度 0.1 m 的 12 个方向，目标 yaw 误差固定
为零；其余输入完全不变。三模型前向和侧向指令的峰峰变化分别为：

| 模型 | 前向变化 m/s | 侧向变化 m/s | 原目标确定性前向 m/s | 原目标采样平均前向 m/s |
|---|---:|---:|---:|---:|
| 原基线 | 0.00786 | 0.00358 | -0.0963 | +0.1419 |
| 固定续训 | 0.00904 | 0.00931 | -0.0277 | +0.2686 |
| 随机近目标续训 | 0.00801 | 0.00812 | -0.1993 | -0.0262 |

位置目标已接入网络，但在这些匹配状态下，动作对目标方向的响应很弱。共同起飞状态下，
把 yaw 误差设为 -0.75 或 +0.75 rad，三个模型仍都输出负 yaw rate；不能据此说模型完全
忽略 yaw，它们的指令幅值确实会变。各模型接近目标时的真实 GRU 状态也做了同类分析。
后者保留原目标历史，属于单步反事实，不是完整换目标后的闭环能力证明。

表中采样均值来自同一状态下的 8192 次动作采样，经过现有 tanh、前后不对称速度缩放及
速度模长限制；还未经过加速度限制和飞行动力学。因此它是指令分布，不能当实测飞行速度。
基线和固定组的前向均值甚至与确定性指令异号，后续训练必须同时观察两种执行方式；
不能简单改评估动作后宣称学会导航。上述 6 个采样飞行回合均未成功。

确认了一个价值状态缺口：在基线最近距离 0.33085 m、倾斜 0.01942 rad 的真实状态，
仅把目标 yaw 误差从 0 改为 1 rad，联合到达条件从满足变为不满足，13 维 critic 输入却
逐元素完全相同。随机续训模型最近状态也复现了此现象。critic 缺少姿态/目标航向/前一
动作信息，这是可验证的表达能力限制；尚不能证明它是所有训练失败的主因。

本轮选择的下一项交付是**带显式版本的位姿价值状态及旧检查点兼容性**，随后只改变
critic 信息做一次预先约定预算的对照。actor 输入/动作、奖励、到达条件、训练目标分布
保持组间一致。若迁移旧权重，必须验证 actor 输出保持一致，不能把形状不同的 critic
优化器状态悄悄载入。该实现现已通过验证，对照状态见下一节；不据接口验收晋级。

后续仍使用独立目标成功数、碰撞数和目标响应来决定是否保留修改，而非训练成功次数或
单个 open_target 的最近距离。若固定预算筛选无改善，复核动作参数化/探索与最小任务
学习基准；不无条件续跑同一方案，也不把短预算失败等同于路线无效。

复现：在 NavRL_lxc、已 source Isaac 环境的终端运行 `python -u <上述目录>/capture.py`；
这会重写该诊断目录的产物，重新诊断时应先复制整个目录为新实验。离线重放运行
`env -u PYTHONPATH -u PYTHONHOME python <上述目录>/analyze.py`。原生相机进程内 torch
与普通终端 torch 版本不同，12 个保存状态的 CPU/原生动作最大差为 0.00001732，已验证
小于 0.00002。三个模型在同一 app 中顺序运行，不要求与历史独立进程的逐步轨迹完全相同；
这次固定组停滞为 267 步、最近 0.904 m，历史是 264 步、0.931 m，二者均未成功。

证据：`native_report.json`、9 份轨迹、`snapshots.pt`、`policy_response.json`、
`verification.json`、`decision.json`、`policy_response.png`。分析不触发物理步，旧模型哈希不变。

## 2026-10-01：版本化位姿 critic 与单变量对照已完成

`critic` 与 actor 的 `policy` 使用独立版本。actor 仍为 navigation_v2，部署输入和四维动作
不变；普通配置省略 critic 时仍使用旧布局，新的位姿输入须显式启用：

~~~yaml
critic:
  version: pose_v2
~~~

| 价值输入版本 | 维度 | 内容 |
|---|---:|---|
| legacy_v1 | 13 | 原位置、世界速度、目标相对位置/距离、净空、覆盖率、回合进度 |
| pose_v2 | 23 | 原 13 维前缀 + roll/pitch + sin/cos(yaw) + sin/cos(目标 yaw 误差) + 前一归一化动作 4 维 |

`critic_contract.py` 固定字段顺序，后端和 trainer 校验完整形状与版本；检查点保存
`critic_spec` 及优化器参数名顺序。旧文件只允许推断已知的 13 维布局，不能猜测未标版本
的 23 维输入。评估从检查点恢复价值版本；训练配置必须与检查点相符，禁止静默迁移。
critic 的覆盖率旁路固定读第 11 项（从 0 计），避免追加特征后把“倒数第二项”读错。

显式迁移工具只创建新文件，不覆盖旧文件。保留旧 actor、价值层原权重、Adam 累积状态
与更新计数；只把第一层新输入列及其 Adam 一/二阶矩补零。迁移时不改变初始价值函数。

~~~bash
# NavRL_lxc；在 training/ 中，输出路径必须尚不存在。
env -u PYTHONPATH -u PYTHONHOME python training/scripts/migrate_critic_checkpoint.py \
  runs/isaac_navigation_v2/open_epochs2_5shV3n/checkpoint_000100.pt \
  --output runs/pose_candidate/start_pose.pt
~~~

恢复仍从新物理回合开始，不保存飞行中物理状态。本轮对照还显式设置
`training.rollout_seed: 0`，在模型构造/加载后、训练 reset 前重置训练随机流，避免不同
critic 输入尺寸在随机初始化阶段消耗不同数量的随机数。它是可选的实验种子，不表示
精确恢复中断前的 PPO 随机流；省略时维持原行为。目标采样器有独立的种子和恢复状态。

独立目标评估增加 `--sample-actions-seed 17`（须同时使用 `--goal-suite`）。每个目标使用
独立 generator，种子为 17 + 目标索引；不改变训练全局随机数。默认仍是确定性动作。
两种模式均执行完整回合，回合终止后重置 GRU，报告记录执行方式与每回合种子。

验收目录 `runs/isaac_navigation_v2/critic_pose_ab_20261001`：100 项相关测试通过。
真实 Isaac 中，迁移前后的动作和起始价值差均为 0；新增 256 步训练后额外权重范数为
0.17529，保存并恢复再训 256 步至 26112，目标采样状态恢复正确、时序有效、退出 0。
之前保存的 12 份真实观测上，CPU 迁移价值最大差 4.77e-7。短验收模型不作为正式对照起点。

正式实验计划已在 manifest.json 固定：两组均从 25600 步模型出发（pose 组使用等价迁移
副本），各追加 8192 步至 33792。两组使用相同近目标随机课程、种子、奖励、学习率和
actor；配置仅 critic.version 与输出/配置路径不同。每组同一 13 目标清单各执行一次
确定性、一次固定种子采样评估，总计 52 个完整评估回合。实验源码与输入已封存。

两组均完成固定预算，6 个原生任务退出 0。初次 PPO 更新前的 47 项环境、奖励、回合
统计完全一致；配置核验确认只改变 critic 版本及输出/配置路径。每组学习率均为
0.0003，新增 32 次更新；正式训练分别用时 728.55 s、726.95 s，均约 11.3 transitions/s。

| 指标 | 13 维对照组 | 23 维位姿组 |
|---|---:|---:|
| 训练成功 / 完整回合 | 4/42 | 8/43 |
| 训练碰撞 | 6 | 3 |
| 确定性独立评估成功 | 0/13 | 1/13 |
| 确定性评估碰撞 | 1 | 0 |
| 固定种子采样评估成功 | 0/13 | 1/13 |
| 采样评估碰撞 | 1 | 0 |
| 原目标成功（两种模式分别） | 0/1、0/1 | 0/1、0/1 |
| 迁移目标成功（两种模式分别） | 0/6、0/6 | 0/6、0/6 |

52 个完整评估回合全部无越界，物理时序均有效。位姿组确定性只在 near_4 成功，196 步
（9.8 s）；采样只在 near_5 成功，46 步（2.3 s）。两个执行方式的成功目标不同。
near_4 是历史上已成功过的目标，因此确定性成功目标范围尚未扩大。位姿组原目标还在
第 60 步停滞，最近 2.608 m；对照原目标最近 0.901 m。碰撞更少不能单独证明避障学会。

新增输入确实参与了价值预测：共同起飞状态下，仅将目标 yaw 误差设为 -0.75、0、+0.75
rad，位姿 critic 分别输出 -4.5768、-4.7085、-4.8650；旧布局三个输入不可区分，预测相同。
这说明函数使用了新增信息，不代表这些价值预测准确。位姿 actor 在共同起飞观测的
12 个目标方向扫描中，前向/侧向指令峰峰变化仍仅 0.00690/0.01034 m/s，方向响应依旧弱。

结论：这次同预算筛选有小幅改善，保留 pose_v2 作为显式可选的价值输入及后续新训练
候选；保留所有检查点，不把本次模型标为导航合格，不更换默认模型，不晋级复杂场景
或多机。单训练种子、每目标单回合不能建立可靠成功率；新状态也仍未包含所有动力学/
控制器内部状态，不能称为完整马尔可夫状态。没有原样追加训练。

下一项调整为**从零初始化的最小学习验收**：分别检查定点转向与成对的短距离单轴平移，
辨别基本目标条件学习与旧固定目标策略、联合导航任务之间的影响。保持真实 Isaac 动力学、
PPO 直接四维动作和原联合到达阈值；初始状态不能已经满足完整成功条件，不暗中接入规则
控制器或教师。先约定预算和独立目标，再依据两类任务的结果选择目标表征或探索/动作
参数化中的一项工作。该验收现已完成，结果见下一节。

核验产物：manifest.json、source_snapshot/、100 项 unit_tests.log、native_verification.json、
first_rollout_verification.json、comparison_verification.log、comparison.json、policy_response.json、
decision.json、comparison.png。summarize.py 可重算封存结果，添加 --require-current-source
还会要求实验相关工作区源码不变。implementation.patch 单独保留本轮代码变更，避免与
工作区已有修改混在一起。迁移检查点还通过了 actor TorchScript 导出检查。

## 从零初始化的最小学习验收已完成（2026-10-01）

结果目录：`runs/isaac_navigation_v2/minimal_learning_20261001`。本轮将问题拆成定点转向
和水平单轴移动，两项都从相同的全新 actor/pose_v2 critic 权重和空优化器开始，均训练
8192 个控制步、32 次更新。没有使用旧导航模型或教师动作。保持真实 Isaac 动力学、
四维直接动作、15 秒上限、原奖励（航向势函数关闭）、原速度限制与原联合成功阈值：
位置 0.5 m、航向 0.25 rad、倾斜 0.20 rad。

`balanced_cases` 课程按独立随机排列块访问每个目标一次，保存剩余排列及随机状态，
可恢复下一次 reset 的目标。平衡的是回合开始次数，不是各方向的控制步数。
`allow_yaw_only: true` 仅显式放行位置等于起飞点、航向尚未达标的目标；默认位置课程
仍禁止从成功球内开始。新目标和恢复行为已包含在 104 项相关回归中。

| 任务 | 训练目标 | 独立测试目标 | 训练成功 / 完整回合 | 训练后确定性 | 训练后采样 |
|---|---|---|---:|---:|---:|
| 定点转向 | 原地 yaw ±0.6 rad | 原地 yaw ±0.8 rad | 10/42 | 0/2 | 1/2 |
| 水平单轴 | X±0.9 m、Y±0.9 m，yaw=0 | X±1.1 m、Y±1.1 m，yaw=0 | 1/58 | 0/4 | 0/4 |

训练前，转向两种执行均为 0/2；水平确定性 0/4、采样 1/4，采样仅正 X 成功且另有
2 次碰撞。训练后两个任务、两种执行均无碰撞或越界，但目标控制仍未通过预注册门槛
（各独立目标在两种执行中均成功）。转向采样仅正方向成功，93 步；确定性正方向虽然
航向误差降到 0.169 rad，但位置漂移到 0.572 m 后停滞，因此不能放宽位置阈值凑通过。
转向训练中的两侧累计成功各 5 次也不能代表最终策略同时掌握两侧：前 21 回合负/正
成功 5/1，后 21 回合为 0/4。水平最终确定性四条轨迹高度重合，均因停滞结束。

固定一份此前真实采集的起飞观测，只替换 target，保持深度、自身/邻机状态和零 GRU
记忆完全相同，得到以下诊断（非实际飞行速度）：

- 水平模型：正 X 与负 X 目标对应的前向指令差为 -0.000757 m/s；正 Y 与负 Y 的
  侧向指令差为 +0.000736 m/s，目标方向响应仍弱。
- 转向模型：负/正目标对应 yaw_rate 分别为 +0.240611、+0.119456 rad/s，均偏向正侧。
- 采样动作经过非对称速度映射后的平均前向指令仍可能与确定性指令异号。该问题保留
  为独立候选；上述单状态诊断不能证明唯一失败原因。

两项训练、24 个训练前后完整评估回合均已完成；两个原生进程退出码 0，物理时序有效，
源码/输入快照、初始化一致性、回合终止状态及成功阈值已独立核验。本轮没有延长预算，
没有替换默认模型或晋级导航。单训练种子、每目标单回合及 8192 步预算只构成有限筛选，
不能证明 PPO 无法学习。起飞高度仍为 1.5 m，处于控制器参考下界；垂直移动与组合导航
尚未验收。

下一项优先处理 **actor 的目标表征与融合**：先检查目标特征到输出的响应路径，预注册
一个改动，再以同预算、同物理任务的新策略对照验证。继续观察相反目标、确定性/采样
执行和完整联合成功；若目标响应改善但闭环仍失败，再转向探索与动作映射的一致性。
该后续改动尚未实现，不把本轮诊断当作根因已唯一锁定。

复核入口（在 training 目录，用 NavRL_lxc Python 运行）：

~~~bash
python runs/isaac_navigation_v2/minimal_learning_20261001/summarize.py --require-current-source
~~~

后续修改源码后，去掉 `--require-current-source` 可复核已封存的结果。
主要产物：`manifest.json`、`comparison.json`、`decision.json`、`verification.json`、
`fixed_observation_response.json`、`outcomes.png`、`trajectories.png`，以及两项训练的
初始/最终检查点、逐步轨迹和回合记录。目标配置在 `configs/minimal_*` 中，可复用。

## 如何根据结果调整

| 现象 | 先检查 | 不应立即做的事 |
|---|---|---|
| GUI 下坠、headless 正常 | 实际步数、render 额外步、每步推力、reset 位姿 | 加碰撞奖励、重训 |
| 时序一致且悬停正常，但 PPO 仍下坠 | actor vz、参考 z、实际 vz、控制器跟踪 | 放宽高度边界 |
| 指令 ≤2 而实际速度 >2 | 推力/参考跟踪超调、制动、事件发生的物理子步 | 直接裁剪物理速度 |
| 目标附近徘徊 | 位置、yaw、倾斜、停滞轨迹及 KL 分项 | 放宽到达阈值凑成功 |
| 规则无候选 | 实测地图、膨胀层、任务区域、连通性和冷却 | 强制 candidate 0 有效 |
| 覆盖率为 0 且 unavailable | 当前仍为导航课程，不存在真实融合地图 | 把视锥绘图当已探索区域 |

日志同时保留名义控制时间和实际物理累计时间；当前图中的速度仍是控制步末采样，不能当作物理子步速度峰值。
