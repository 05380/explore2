# Ubuntu 开发交接：Isaac Sim 连续速度 PPO 协同探索

> 换电脑或交给新智能体时，先读 [2026-12-11 当前版本开发交接](智能体开发交接_20261211.md)。该文集中说明 MID360 v4、迁移文件/环境、源码校验、测试命令与后续任务；本页保留历次过程和旧实验记录。

2026-12-11 后续更新：**默认配置已切至 MID360 v4 动态行人训练**：极坐标 U-depth 候选与 3D 验证、跨帧关联/CV Kalman、短时圆柱层、静态端点延迟确认、动态碰撞/TTC 奖励、Actor 第六个模态及 38 维特权 Critic。原 v3 静态配置另存为 `training/configs/exploration_student_mid360_sixteen_agent_50hz_v3_static.yaml`。

输出目录为 `sixteen_agent_mid360_50hz_v4_pedestrians`；需重新训练，不能直接恢复旧静态策略。检测跟踪当前为 CPU 参考实现，尚未跑 Isaac GPU 原生训练，也没有实机感知接口。几何检测无法保证完全区分细柱与静止行人，详见 [当前链路、参数与验证限制](training/MID360_感知模型说明.md)。

2026-12-11 前一轮更新：**MID360 v3 已接入 8 帧时间/相对位姿、帧间及多模态注意力、训练专用特权 Critic、10 Hz 目标检查与 0.5～1 s 保持机制；GRU 保留。**

- 默认配置文件名不变，输出改为 `runs/velocity_exploration_v1/sixteen_agent_mid360_50hz_v3`；旧 v2 配置另存为基线，另有 Critic-only、注意力 4 帧、注意力 8 帧三份对照配置。
- Critic 增加真实固体/连通自由/剩余自由地图、29 维每机状态与几何/目标摘要、停止梯度的动作前 GRU 记忆；这些特征不进入 Actor。未新增噪声/延迟随机化或长窗口时序 Transformer。
- 本轮 174 项 CPU 回归通过、1 项 CUDA 检查跳过，313 个 Python 文件语法检查及 5 份配置加载通过。已覆盖实际 PPO 更新和检查点恢复；未运行 Isaac GPU 或实机，不能宣称频率、覆盖率或绕圈改善。需要重新训练 v3。
- 当前结构、对照配置和原生冒烟步骤见 [MID360 感知模型说明](training/MID360_感知模型说明.md)。下方均为历史记录。

2026-12-10 工作区更新：**新增并默认启用 SU17 + MID360 单雷达训练配置；下方训练结果均为历史相机策略，不是雷达模型的验证结果。**

- 默认配置：`training/configs/exploration_student_mid360_sixteen_agent_50hz.yaml`。顶部安装、向机头下倾 15°；50 Hz 动作、150 Hz 物理、10 Hz 雷达扫描与建图，不创建深度相机。
- Actor 使用雷达球面距离图、有效性掩码及帧年龄；安装平移 `[0,0,0.12] m` 和遮挡盒为明确标注的近似值，需实测校准。扫描方向序列为 MID360 非重复扫描的近似，未复刻厂家内部规律。
- MID360 v2：教师与 visibility 奖励共用 24×8 遮挡射线评分，候选网格加密至 0.5 m；雷达编码器三层卷积仅水平方向循环填充。教师有效率按 1 Hz 目标更新机会逐机统计，区分首帧等待、无可行目标和位姿不可表达。旧 MID360 v1 检查点也不兼容，需新配置重新训练；尚未验证覆盖率或绕圈改善。
- 本轮相关回归 144 项通过、1 项 CUDA 一致性检查因环境跳过；311 个 Python 文件语法检查通过。GPU 吞吐量及训练效果仍待 Ubuntu / Isaac 验证。
- 已做本地几何/时序/建图/Actor 测试和 Warp CPU 网格求交；未运行 Isaac GPU 训练、未改旧权重。相机检查点不能直接恢复成雷达策略。
- 详细配置、限制、Ubuntu 冒烟与评估命令见 [MID360 感知模型说明](training/MID360_感知模型说明.md)。

2026-10-26 最新结果：**u600单机退出后其余机继续探索的三图评估已完成；原训练已完成u700。没有续训或改动权重。**

- 本次独立网页：http://127.0.0.1:8765/survivor_evaluation_u600_20261026/evaluation_web/index.html 。结果位于原600秒训练运行下`survivor_evaluation_u600_20261026`，以`comparison.json`、`verification.json`和三个原始评估JSON/NPZ为证据，不替换旧评估。
- 同一u600、原三种子、每图单世界16机、600秒/6000步，均无教师选点。20261020：原83.9840%/326.5秒中止，新92.4524%/600秒，静态碰撞损失1架、15架继续；20261021：原新均96.1674%/600秒，无损失；20261022：原54.4448%/116.3秒中止，新86.8966%/600秒超时，机间碰撞损失2架、14架继续。此后没有新增故障。
- 三图平均覆盖78.1988%→91.8388%，提高13.64个百分点；允许减员后达到90%的任务为2/3，全程无碰撞且达到90%为1/3。第三图仍未达到90%，不能用均值替代逐图成功。故障机原责任区仍在完整覆盖分母中，所有权已转给存活机。
- 验证：三张碰撞前/无碰撞全程的轨迹分别327/601/117个共同采样点与旧评估位置完全一致（最大差0），三图只有episode 0、无中途整队复位。故障机位置在日志里固定于事故点；原生物理机体移出场景，不模拟残骸障碍。其余机继续同一物理回合，保留地图及记忆。该协议验证的是任务接续，不能宣称PPO已学会消除碰撞。
- 三个原生评估进程均退出0，654份冻结源码与u600检查点SHA256核验不变。86项相关回归通过、1项CUDA测试跳过；最终网页10项浏览器检查通过、无JS错误，含三图完成状态、存活/退出标记、碰撞前后回放、3D和手机布局。证据见`preflight/regression_final.xml`、`visualization/browser_check/browser_check.json`。未提交Git。

以下为本次实现及评估过程的历史记录；下方“正在评估”等状态不再代表当前状态。

2026-10-26 最新：**原600秒16机训练已完成u700（17,203,200条agent transitions），用户要求以u600单独评估“一机碰撞退出、其余机继续”。没有启动新训练。**

- 原训练`progress.json`于北京时间2026-10-26 09:27:34完成，训练PID3293132/3293261均已退出，`active_run.json`同步为completed。u600检查点为`resident_train/checkpoint_000600.pt`（14,745,600条agent transitions），权重只读且前后校验SHA256；原24组三图评估不覆盖。
- 本次评估输出在原运行下`survivor_evaluation_u600_20261026`，当前协调PID1064231。同一u600、原种子20261020/21/22、单世界16机、每图600秒/6000步、确定性无教师。以该目录`progress.json`核实实时阶段，不把启动当成已完成结果。
- 新增显式`--continue-survivors`评估协议`individual_retirement_v1`；发生接触或越界的飞机退出，不再执行动作、融合深度或作为有效队友。故障物理机体移到隔离停放位置，不模拟残骸障碍；日志位置保留事故点。其余机的物理状态、地图、GRU和回合时钟保留，只有全部退出、完成条件或时限才结束世界；原训练默认整队终止行为不改。
- 存活状态应用于队友token、局部地图队友位置通道、机间风险和补漏任务。故障责任区所有权交给最近存活机，该机先完成当前所有任务区再接额外责任区；区域数、完整三维自由体积覆盖分母保持，不替PPO给具体观测点或速度。
- 原生25步故障注入检查通过：人为退出1架后15架继续、健康状态及已共享地图不复位、失效传感器无新增体素、队友掩码生效，无选点教师。仅接口验证，不当作模型效果；证据`preflight/native_retirement_final/result.json`。86项相关CPU检查通过、1项CUDA用例跳过，见`preflight/regression_final.xml`。
- 初次原生检查发现补漏reset误清外部存活掩码，已修正；随后补齐局部地图故障队友残留通道。未完成的第一轮正式评估及其冻结源码、日志均归档`preflight/initial_evaluation_archive`，不算结果。当前重新冻结654份文件后评估，以实际source_manifest计数为准，禁止改冻结源码。
- 严格无碰撞成功与允许减员后的coverage/recovery_success分开记录；有损达标不能称为全程安全。新三图完成后导出单独网页，与原整队终止u600做同图覆盖/时间/损失数对照；未提交Git。

以下为历史训练及可视化记录。

2026-10-25 当前可视化入口：**http://127.0.0.1:8765/evaluation_web/index.html**，对应600秒16机新运行`sixteen_agent_student_fresh700_w6_ep600_20261025`。本机HTTP进程PID3346155，CPU导出PID3346170，每60秒更新一次导出文件，网页点击“刷新数据”读取新版本；它们不是训练进程，身份和命令见该运行`visualization/services.json`。

- 新网页支持首次独立评估之前查看真实训练曲线，可切换奖励、熵、KL、损失、位姿监督、覆盖与速度等指标；奖励分项乘实际总缩放0.25。未完成评估时明确显示等待u30，隐藏尚不存在的轨迹与最终覆盖，不用旧门控报告填充本轮效果。完成评估后沿用原16机轨迹、逐机数据、3D回放及融合地图展示。
- 导出入口`training/training/scripts/refresh_velocity_evaluation_viewer.py`只读取日志，并生成独立`visualization_metrics.jsonl`、图表和网页；不启动Isaac、不修改采样/训练状态。工作区奖励分项绘图补入`student_invalid_goal`，重构总奖励误差小于1e-5；冻结训练源码未改。后台独立导出会更新工作区版网页，驻留协调器仍运行原冻结代码。
- 浏览器13项检查通过、无JS错误，含无评估分支、指标切换、手机布局以及已有16机短接口报告的回放兼容性。证据与截图在该运行`visualization/browser_check`，这些历史短报告仅用于UI兼容检查，不放入本轮评估目录。实时网页导出情况见`visualization/refresh_status.json`，验证见`visualization/verification.json`。


2026-10-25 最新：**用户要求从零开始训练，已启动600秒上限的16机新运行。本节覆盖下方停止记录与1900秒历史配置。**

- 当前运行`training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025`，协调PID3293132、原生训练PID3293261；北京时间2026-10-25 16:59:29启动。跨会话先读取`active_run.json`、该运行`progress.json`并核实PID身份，不重启旧运行。
- 6独立世界×16机，episode上限600秒/6000个10Hz控制步，训练与周期评估同一时限；各世界独立reset，同世界一机碰撞仍整队终止。网络、场景、奖励及任务成功口径保持：完整150×150×5米、12房屋/140树/8墙，无课程，三维自由体积90%安全为主要目标、95%优选。独立时间观测归一化参数`policy_clock_steps=19000`保留。
- 从随机u0及空Adam开始，不加载旧u6、旧双机或门控权重；实际原生`checkpoint_start.pt`与本轮`checkpoint_initial_fresh.pt`的Actor/Critic逐张量一致，见`fresh_initialization_validation.json`。RACER思路仅生成训练位姿监督标签，评估部署无规则观测点；1Hz自主位姿、10Hz运动、15队友token、Transformer128/4头/2层、GRU256均保持。
- 预算700次PPO更新，256×6×16=24576条agent样本/轮，总17203200条；epoch4，24个mini-batch，每批1024条，GRU64。每30轮保存并在20261020/21/22三图顺序做单世界首任务无教师评估，u700另评估；原始JSONL、指标、轨迹、融合地图及网页按既有流程保留。
- 首次更新已实际完成：24576样本、96次mini-batch优化、68.75秒、KL0.00412、无KL提前停止、位姿分支梯度非零，指标有限；证据`first_update_validation.json`。首轮随机策略有6次世界终止，不能据此声称安全或覆盖达标；尚无本轮完整任务评估。核验时GPU约15034MiB、利用率56%，两进程存活。
- 原生运行代码与既有16机门控一致，复用6世界完整更新/驻留评估启动证据，见`preflight/prior_runtime_evidence.json`；唯一配置差异是episode时限与新输出/缓存路径。新运行各冻结649份文件于`launcher_capsule`和`source_snapshot`，不改冻结目录；使用独立`preflight/cache_seed`。旧运行及u6日志保留，未提交Git。

以下为此前600秒配置修改、停止记录及开发历史。

2026-10-25 配置调整：用户要求episode上限改为600秒。已更新`training/configs/exploration_student_viewpoint_sixteen_agent.yaml`为`episode_seconds=600.0`、`episode_steps=6000`（PPO仍10Hz）；独立的时间观测归一化参数`policy_clock_steps=19000`保留。训练保持停止，旧运行的1900秒快照和历史元数据保留；后续新运行应使用更新后的工作区配置。

2026-10-25 最新：**用户明确要求终止训练，当前16机训练已停止；不得自动恢复。下方“16机已启动”等均为历史记录。**

- 已停止 `sixteen_agent_student_fresh700_w6_20261025` 的协调 PID3207932 和训练 PID3208055；停止核验时协调进程不存在，训练进程已退出（僵尸态，不再执行或占用GPU）。北京时间2026-10-25 16:53:54核验完成。
- 停止前日志记录完成 u6，共 147,456 条 agent transitions。尚未到 u30 的保存/评估周期，因此没有已训练权重检查点；仅保留随机初始化 `checkpoint_initial_fresh.pt`、`resident_train/checkpoint_start.pt`。不能把 u6 日志当成已保存模型或完整评估。
- 已保留全部模型文件、训练指标、诊断、冻结源码及门控记录，更新 `active_run.json`、`progress.json` 为 `stopped_by_user`，停止证据见该运行 `stop_requested_20261025.json`。此次未改算法、未重启训练、未提交Git。

以下为本轮16机启动及先前开发历史。

2026-10-25 最新：**用户要求直接16机，已启动16机自主选点新训练。下方“没有正式长训”和双机配置均为历史记录。**

- 当前运行`training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_20261025`；配置`training/configs/exploration_student_viewpoint_sixteen_agent.yaml`。协调PID3207932、原生训练PID3208055，2026-10-25 16:45:13北京时间启动。跨会话先读`active_run.json`与该运行`progress.json`并核实PID。
- 6个独立世界×16机，共96架；完整150×150×5m、12房屋/140树/8墙，无课程。16个径向责任区，可规则支援及成片补漏区域分配。起点仍在中央4×4网格，2米中心距、1.5米高度；仅reset初始yaw朝对应责任区，最小保守外缘净距约1.36米。所有后续观测位姿和运动均由PPO决定，没有规则速度或路径接管。
- 共享学生Actor：1Hz位姿动作＋10Hz速度/yaw，15个队友token，128维/4头/2层Transformer、GRU256，深度与局部/全局实测地图CNN。教师只在训练中生成位置与朝向标签，不提供速度、不输入Actor；评估不构造规则选点教师。此次未引入DiT或修改成去噪策略。
- 严格随机u0、空Adam，没有加载双机u150、旧16机模型或门控u1。正式预算700轮，256×6×16=24576 agent transitions/轮，总17203200；24个mini-batch，每批1024、epoch4、GRU64、1900秒episode。每30轮保存并顺序在20261020/21/22做单世界首任务无教师评估，u700另评估；目标仍三维自由体积≥90%安全、95%优选。各世界独立reset；同世界一机碰撞仍整队终止。
- 训练前证据在`preflight`：`full_update_gate/result.json`实际6世界16机一次完整256步/epoch4更新，24576样本、96次mini-batch优化、两个动作头更新及独立reset通过；采样优化69.09秒，Torch分配峰值约7407MiB，总GPU采样峰值15058MiB（3秒采样可能漏瞬时峰值）。随机策略有6次世界终止，不能称为已学会避碰。
- `resident_evaluation_gate/result.json`实际保留6世界，连续两次16机单世界5步评估均首次启动成功，专家选点调用0，父进程地图/物理/RNG/权重保持不变，驻留空闲17.92GiB；门控原生退出0。它是启动检查，不能当作完整1900秒评估或覆盖达标。
- 142项相关CPU回归通过、1项CUDA用例跳过，媒体4项通过。网页已适配16色、16架逐机数据、动态图例/时间线及CSV责任区列；9项浏览器检查通过且无JS错误，证据在`preflight/viewer_check/evaluation_web/browser_check.json`。门控网页不是正式模型效果网页，正式首评在u30。
- 649份协调器源码冻结于`launcher_capsule`，worker另有`source_snapshot`，禁止修改冻结目录。正式运行自带`preflight/cache_seed`，不依赖旧运行可变缓存；启动隔离/重试机制沿用。旧模型与过程数据保留，未提交Git。
- 实际原生`checkpoint_start.pt`已与本轮随机`checkpoint_initial_fresh.pt`逐张量一致，u0/0条数据/空Adam，见`fresh_initialization_validation.json`。正式首轮已完成：24576样本、96次小批量优化、68.26秒、KL0.00412且未提前停止，指标有限；见`first_update_validation.json`。首轮6次世界终止属于随机初期事件，不能据此声称安全或覆盖达标。核验时总GPU约15018MiB、利用率64%，两个正式进程均存活。

以下为自主选点架构改造及双机接口检查的历史记录。

2026-10-25 最新：**用户要求终止训练，改为训练时规则教师提供观测位姿标签、评估部署完全自主选点。当前没有正式长训；下面旧“48世界已启动”记录已归档。**

- 已停止`two_agent_fresh700_patch1900_w48_evalsafe_20261025`的协调2154056、训练2154174和u150评估2895306；停止时三个PID均已退出。保留`resident_train/checkpoint_000150.pt`（3,686,400条agent transitions）及所有过程数据。`stop_for_student_policy.json`和`active_run.json`记录用户停止；u150正在进行的评估不算完整有效评估。
- 新准备配置`training/configs/exploration_student_viewpoint_two_agent.yaml`，架构`student_viewpoint_velocity_v1`，详细接口见[自主位姿策略说明](training/STUDENT_VIEWPOINT_POLICY.md)。不要自动恢复旧模型或旧优化器；若以后启动新训练，应随机初始化新架构。
- 同一个共享Actor包含1Hz学生位姿动作分支和10Hz速度分支。位姿动作是相对机体系dx/dy、绝对高度带z和相对yaw，运动分支实际读取学生自己的位姿。PPO在选点时对位姿＋运动联合概率更新，在保持目标时只对运动更新；教师只产生位姿标签，不产生专家速度。Actor从训练开始就看不到教师位姿。
- Actor增加实测全局地图`[7,4,24,24]`和自身归一化XY，仍保留深度／局部地图CNN、128/4头/2层队友Transformer和GRU256。规则只保留责任区、支援和成片补漏区域分配。`learned_viewpoint_pose_v1`持有的具体位置和朝向均由策略动作设置。
- `StudentPoseTeacher`仅由训练模式构造，评估／部署不实例化规则选点器。独立的教师参考和补漏记忆不能改写学生运行时的区域任务。位姿监督损失从1到0，在约u420（10321920 agent transitions）衰减完成；真实信息增益和安全奖励保留，关闭到学生自选目标的距离/yaw/高度势奖励及旧规则速度风格项，防止自选近目标刷分。新增选点时未知／障碍目标中心惩罚，不把目标中心已知自由误称为完整路径安全。
- 48世界双机、1900秒、700轮、每30轮保存评估的配置已准备；新架构增加了全局地图及教师标签开销，尚不把旧架构的显存／吞吐量结论视为新架构已经通过48世界长训验证。此次只有接口小检查，没有启动新的长训。
- 验证目录`training/runs/velocity_exploration_v1/student_viewpoint_architecture_check_20261025`，汇总为`verification.json`：143项CPU／媒体测试通过，1项CUDA用例跳过。`train_final/result.json`实际两世界一次小PPO更新，两个动作头更新、位姿标签隔离、独立reset通过；`deployment_final/result.json`禁止构造规则选点器后完成64步，专家调用0；正式评估入口30步报告在`evaluations/update_000001/map_20261021.json`，原生部署和评估均退出0。全局实测地图仅在融合或区域变化时重算，reset融合会使缓存失效。网页7项浏览器检查通过，正确标注“PPO自选目标”，不伪报规则预测增益。先前检查保留在`train_probe`／`deployment_probe`／`initial_evaluation`，不与最终模型的评估拼接。所有这些都是接口检查，不能作为覆盖率或泛化达标证据。
- 未提交Git；历史冻结源码目录和旧模型全部保留。跨会话先读本段，再查看验证报告和`active_run.json`，不要因旧段落有“正在训练”就启动／接续旧参考驱动模型。

以下为旧参考驱动训练的归档记录。

2026-10-25 当前入口：用户明确“不从u60恢复”，要求合适并行度从零训练并处理评估启动。选择48个独立双机世界，新运行已启动；本段优先。

- 当前运行：`training/runs/velocity_exploration_v1/two_agent_fresh700_patch1900_w48_evalsafe_20261025`，配置`training/configs/exploration_velocity_two_agent_fresh700_patch1900_w48_evalsafe.yaml`。协调PID2154056、原生训练PID2154174，2026-10-25 09:26:28北京时间启动。跨会话先读`active_run.json`、新运行`progress.json`，再核实PID；下面64世界failed是历史记录。
- 48世界×2机，共96架仿真无人机。仍为完整150×150×5m/12房屋/140树/8墙，无课程；PPO10Hz、1900秒episode/19000策略时钟、700轮，每30轮保存并顺序评估20261020/21/22三张开发图，u700另评估；seed0、布局20261200。每轮256×48×2=24576 agent transitions，总17203200；epoch4、24个mini-batch、每批1024条agent样本、GRU64。奖励/网络/SU17/成片补漏规则保持。严格随机actor/critic、空Adam、u0，未加载旧u60或其他训练权重；`fresh_initialization_validation.json`已核对实际Isaac起始模型与新CPU随机u0逐张量一致。
- 崩溃复核：旧评估PID1682236与内核2026-10-25 01:07:17的Xid109 `CTX SWITCH TIMEOUT`对应，说明本项目评估上下文超时；评估前空闲15.1426GiB。当前约40%GPU活动主要为ToDesk/桌面图形，未发现其他训练；没有事故时完整进程快照，不能断定当时没有其他项目，也不能把原因确定为OOM。证据写入新目录`preflight/failure_review.json`。
- 新`isaac_process_runtime.py`在原生启动前配置每进程Kit `--portable-root`，data/cache/log、CUDA/GL缓存均独立，确认实际token未逃逸；不改HOME或其他项目设置。GPU0的本项目原生启动阶段用`/tmp/racer_isaac_gpu0_startup.lock`短期互斥，不在仿真期间持有。初次冷启动约116.5秒，关闭健康短测后建立只读使用的`preflight/cache_seed`，每次以普通文件复制到独立目录（不是硬链接），预热启动约9秒。运行期间需保留该模板，环境变量`RACER_ISAAC_CACHE_SEED`由本轮launch_receipt记录。
- 新`evaluation_startup.py`只对应用尚未启动完成的原生-11/-6崩溃做最多2次尝试。第二次追加`--cold-runtime-cache`、忽略预热副本；保留首次日志和半成品，写`evaluation_startup_retries.jsonl`。已开始的任务、Python/配置错误、完整报告不会被重跑来筛选好结果；连续失败仍明确停下并保留检查点，不假报评估成功。
- 验证：`preflight/regression.xml`为120项相关CPU测试通过（CUDA用例单独跳过）；`private_runtime_smoke.json`2世界401步/40.1仿真秒、0更新0碰撞通过。`resident48_gate/result.json`实际保留48世界，连续两次单世界5步短评估均首次启动成功，无device-lost/kvdb修复失败，48世界地图/物理/RNG及网络保持不变；驻留空闲17.12GiB。它是启动共驻留验证，不是1900秒覆盖率验收，也不能保证硬件驱动永不超时。
- 新运行冻结642份worker源码与642份协调器源码，分别在`source_snapshot`/`launcher_capsule`；不要修改冻结目录。正式训练已完成至少2轮、49152条agent数据，数值有限；`first_update_validation.json`记录首轮24576条样本、96次mini-batch优化、私有runtime就绪、无device-lost/kvdb修复失败。不能把零更新门控说成已达覆盖目标；首次完整评估在u30。旧64/49/48运行及全部模型保留，不拼接其曲线。用户要求不提交Git。

以下为旧64世界中断记录，已不代表当前训练状态。

2026-10-25 最新状态：**64世界运行已在u60评估初始化崩溃后停止，当前没有正式训练进程**。本段优先于下面的启动记录。

- 运行`training/runs/velocity_exploration_v1/two_agent_fresh700_patch1900_w64_20261024`，已保存`resident_train/checkpoint_000060.pt`，累计1,966,080 agent transitions。协调1444876和训练1444992均已退出。`progress.json`为failed，最后状态北京时间2026-10-25 01:07:48，阶段`eval_000060_20261020`。不要继续声称正在训练。
- u60第一张评估在`SimulationApp.__init__`期间发生Vulkan `ERROR_DEVICE_LOST`，native段错误退出-11，尚未执行这张地图的探索任务；无有效u60评估报告。评估前空闲15.1426GiB，u30共驻留评估已通过，不能据此直接认定64世界显存不足。启动日志另有kvdb meta数据库修复失败，属于排查线索，不是已确认根因。
- u30三张完整评估：20261020覆盖47.94098%，917.3s静态碰撞终止；20261021覆盖13.29282%，179.7s静态碰撞终止；20261022覆盖70.78949%，1900s超时且无碰撞。平均44.00776%，安全1/3，达标0/3，无机间碰撞。不得将u60训练采样的平均责任区覆盖当成u60独立评估覆盖。
- 已将奖励/熵/损失及奖励分项图刷新至u60，重新导出本地`evaluation_web/index.html`，包含u30三图的轨迹、覆盖、视角与融合地图回放。网页新增训练中断与训练/完整评估更新数提示；15项浏览器检查通过、无JS错误，含三图切换、2D/3D、播放及移动端。仅修改工作区可视化构建器/模板，冻结训练源码未改，也未擅自重启训练。
- 诊断快照见`diagnostics/status_visualization_20261025.json`；UI验证见`evaluation_web/browser_check.json`。下一步先定位/恢复评估初始化稳定性，再从保存的u60检查点恢复，需明确记录物理世界/地图回合重置，不能声称恢复了退出前的驻留仿真状态。

以下为64世界的启动记录，当前状态以本节为准。

2026-10-24 当前入口：用户要求终止49环境，改为64个并行环境从零训练。已启动64环境运行，本段优先。

- 当前运行：`training/runs/velocity_exploration_v1/two_agent_fresh700_patch1900_w64_20261024`，配置`training/configs/exploration_velocity_two_agent_fresh700_patch1900_w64.yaml`。协调PID1444876、原生训练PID1444992，启动于2026-10-24 23:10:19北京时间。读取`active_run.json`、该运行`progress.json`并核实PID身份；勿误读下面49/48世界历史记录。
- 64个独立双机世界，共128架仿真无人机，各世界独立reset；2机协同、完整150×150×5m/12房屋/140树/8墙、无课程、10Hz PPO、1900秒episode。700次更新，每30次保存并在20261020/21/22三图顺序单世界首任务评估，u700另评估。seed0、训练布局20261200。
- 每环境每轮256步，每轮32768 agent transitions，总22937600。epoch4、GRU64、学习率/奖励/网络/成片补漏规则不变；mini-batch从24改为32，以256个世界序列/32=每批8个世界序列×64步×2机=1024 agent样本，控制单次反向传播量。每轮至多128次mini-batch优化（KL可提前停止）。更多环境不等于必然提高吞吐。
- 确认随机actor/critic、u0、空Adam，实际Isaac`checkpoint_start.pt`与随机u0逐张量一致，没有迁移旧u30等权重。证据：`preflight/initial_random_state_validation.json`、`fresh_initialization_validation.json`。638份worker源码与638份协调器源码分别冻结于`source_snapshot`/`launcher_capsule`，禁止修改冻结目录。
- 首轮更新完成，89.51秒、32768条agent数据，128次mini-batch优化、指标有限，无OOM。首轮附近总GPU使用采样最高17162MiB、最小空闲6911MiB，包含CUDA缓存；不能据此认定评估前的不可释放分配。驻留评估前仍会empty_cache并核查≥7GiB门槛；64世界与评估进程共驻留尚未实际验证，u30会执行检查。记录在`preflight/resource_samples.jsonl`、`preflight/resource_summary.json`及`first_update_validation.json`。资源监测仅初期运行，到u2自动退出；不保证捕获所有瞬时峰值。
- 旧49世界已在u30保存后停止，协调1366786、训练1366810已退出并释放GPU；保存`resident_train/checkpoint_000030.pt`（752640 agent transitions）、旧日志与u0模型。原u30三图评估未执行。旧目录`stop_requested_w64.json`与`progress.json`记录用户停止；旧进程中断日志不作为新训练失败。新运行从零，与旧曲线不拼接。
- 首次评估在u30；旧三维覆盖、安全目标和薄层不派任务的统计口径均保持。工程起步成功不能声称补漏效果已验证。用户要求不提交Git。

以下为49世界的启动归档，已经停止；不得作为当前运行状态。

- 上一轮49世界（已停止）：`training/runs/velocity_exploration_v1/two_agent_fresh700_patch1900_w49_20261024`，配置`training/configs/exploration_velocity_two_agent_fresh700_patch1900_w49.yaml`。原协调PID1366786、原生训练PID1366810；启动于2026-10-24 22:37:36北京时间，后在u30停止。`active_run.json`现指向上面的64世界运行。
- 49个独立双机世界，共98架仿真无人机，比上轮48世界多1个；同一世界的两机协同，不同世界互不干扰、独立reset。1900秒episode、完整150×150×5m场景、无课程。随机actor/critic、u0、空Adam，未继承u240/u180等旧策略。`fresh_initialization_validation.json`已逐张量核对实际Isaac起始模型与新随机u0一致。
- 700轮、每30轮保存并在20261020/21/22三图顺序单世界首任务评估，最终u700另评估。每环境每轮256步，合计25088 agent transitions/更新，总17561600。epoch4、24个mini-batch、GRU64保持；49×4=196个世界序列经tensor_split分24份，每epoch4份1152条agent样本、20份1024条，不丢样本。学习率/奖励/网络沿用补漏配置。
- 新成片补漏模块启用，具体规则见下文。49世界配置、637份工作源码及637份协调器源码分别冻结于`source_snapshot`/`launcher_capsule`；不要修改冻结目录。首轮更新完成，60.74秒、25088条agent数据，96次mini-batch优化、数值有限；初始实际显存采样总使用约10956MiB、空闲13117MiB，评估仍保留7GiB空闲门控。首轮通过仅证明训练运行正常，不能代表补漏效果已证实。
- 运行目录`preflight/config_validation.json`记录49世界批量拆分和此前核心检查的来源；`preflight/initial_random_state_validation.json`、`fresh_initialization_validation.json`和`first_update_validation.json`分别记录随机权重、实际加载和首轮验证。奖励/运动/任务日志持续写入，每组评估后自动刷新网页。首次评估在u30，当前起步尚无新模型的完整评估结果。用户要求不提交Git。

以下为本轮启动前的补漏实现记录；48世界新配置仅准备，实际运行使用上面的49世界配置。

2026-10-24 补漏实现阶段：用户先要求“终止训练改代码”，随后已授权从零重启；旧训练停止记录如下。

- 已停止 `training/runs/velocity_exploration_v1/two_agent_fresh700_loop1900_v3_20261024` 的协调器3621547、驻留训练3621677和u240第三图评估1218219，已核对进程退出。保存u240（5,898,240 agent transitions）、此前检查点、已完成评估和网页。停止记录为该目录 `stop_requested_patch_cleanup.json`；第三张图若没有完整有效报告，不能合成u240三图均值。`active_run.json`仍指向这次已停止的运行，读取其`progress.json`判断状态。
- 实现时准备的48世界配置：`training/configs/exploration_velocity_two_agent_fresh700_patch1900.yaml`，未用该48世界配置正式启动。实际启动为上文49世界配置；10Hz PPO、1900秒、700轮、每30轮评估及动作/网络/奖励/0.25缩放保持。不要覆盖旧冻结源码或旧评估配置，也没有提交Git。
- 新增 `training/training/racer_rmappo/large_patch_cleanup.py`。仅从共享融合地图的UNKNOWN提取后期成片任务，不读取场景真值/可探索掩码。触发依据为在线**已知体素占比≥80%**，包含已知障碍，与验收的三维自由体积覆盖率不是同一指标。每10仿真秒在GPU聚合为2m水平格，再对小型二维格作四连通聚类。只保留未知高度累计≥2m的柱，格内此类柱占比≥50%，连片面积≥36m²、未知体积≥60m³，最多16块。单个0.5m高度层及零散小洞不形成补漏任务，最终三维覆盖率分母未改变，不能通过忽略任务把覆盖率抬高。
- 每机保留一块互斥任务，按未知体积/水平转场代价分配，允许跨原责任区支援；刷新时按空间重叠延续任务，不把重排的连通域编号当成永久身份。局部候选及稀疏视锥增益只针对自己的补漏块，跨区时可观察整个任务。目标仍在已知自由空间并通过几何安全检查，远处任务只沿已知自由连通图提供软参考，PPO继续输出速度和yaw、负责运动和避障。
- 任务剩余连通路径距离改善≥1m或任务未知体积减少≥2m³算进展。45秒停滞或300秒任务时限退出；无有效连接也退出；失败冷却180秒，以“无人机＋任务邻域”记忆，不阻止队友尝试和穿行。旧远端参考连续30秒不改善、3次执行失败的守卫保留；有进展的补漏转移允许使用300秒任务预算，避免旧120秒转移上限提前打断。
- 结束仍要求安全且三维自由体积覆盖≥90%。普通收尾仍为30秒增量不足/120秒收尾上限；有效成片任务进行中暂缓触发这两项，首次≥90%之后最多再保留300秒，且总episode始终≤1900秒。碰撞、越界和100%完成优先；不存在任务的回合使用原规则。未把“到达参考”或目标切换增加成额外奖励。
- 新状态逐世界reset、加入驻留评估暂停指纹；日志和评估轨迹新增 `cleanup_task_*`、`cleanup_patch_count`，含任务包围盒、年龄、阶段、剩余连通距离、停滞、退役原因（1任务消失/低于门槛、2停滞/时限/参考失败、3无可用连接）。网页数据导出保留任务字段。启用/修改该模块必须显式处理checkpoint参考兼容性，不会无提示继承旧运行。
- 验证目录：`training/runs/velocity_exploration_v1/large_patch_cleanup_preflight_20261024`。`regression.xml`：107项相关CPU回归通过（CUDA用例单独运行），`gpu_parity.xml`：GPU与CPU聚合/分配一致，且GPU任务候选与视锥增益范围正确；`native_runtime.json`：2世界×2机、401步/40.1仿真秒、0优化更新、0碰撞，观测/安全参考/独立reset通过。短测只实际出现扫描和观测参考，不代表已完成后期补漏任务；长转场及任务预算由专项用例检查。还没有正式训练或完整任务效果对照，不能声称覆盖率已提高。
- 后续重点看成片遗漏面积、任务到达与实际新增自由体积、失败/重复分配、90→95%耗时及碰撞。三维自由体积≥90%安全仍为验收底线，95%以上为优选，不因忽略薄层任务而修改统计。

以下为1900秒v3启动时的归档记录，运行现已停止。

- 上一轮运行（已停止）：`training/runs/velocity_exploration_v1/two_agent_fresh700_loop1900_v3_20261024`。原协调PID3621547、原生训练PID3621677。跨会话入口为`training/runs/velocity_exploration_v1/active_run.json`；其`progress.json`记录停止状态。旧配置`training/configs/exploration_velocity_two_agent_fresh700_loop1900.yaml`。
- 用户明确要求停止1750秒训练、针对固定路线绕圈和反复拉锯改代码、episode改为1900秒。旧`two_agent_fresh700_frontier1750_20261023`的协调2595610、训练2595742、评估3581454均已停止，保存u330及最佳u150等全部文件，见旧目录`stop_requested_1900_20261024.json`。旧u150三图平均79.57%且均安全；u30059.61%且一图静态碰撞。u330第三图因用户要求停止，未形成完整组，不得报告其三图平均。
- 新运行随机actor/critic、空Adam、u0，2机×48独立世界，150×150×5m、12房屋/140树木/8墙，无课程训练。相机0.2–10m，10Hz PPO、120Hz物理、5Hz融合；训练和评估上限1900秒/19000决策、时间观测归一化19000步。700次更新，epoch4、num_steps256、24个mini-batch、GRU序列64，每轮24576 agent transitions，总17203200。每30更新保存并在20261020/21/22三张开发图做确定性单世界首任务评估，最终u700另评估。训练seed0、布局20261200。驻留世界评估时暂停保留完整状态，各世界独立reset。
- 目标仍为可探索三维自由体积≥90%且无碰撞/越界，95%以上更优；碰撞等可提前结束，达到90%后保留有界补漏收尾。奖励权重、0.25总缩放、80/85/90里程碑和后期信息倍率未改。动作仍为机体xyz速度和yaw速率，PPO负责运动和避障，SU17仅负责跟踪；规则只分配责任区和提供软参考。
- 新reference_mode=`observed_viewpoint_pose_v3`。有效局部观测位姿优先于旧远端任务。远端连续30秒未改善已知自由空间连通路径的剩余距离、总时限120秒或3次参考执行失败后退役；终点6m邻域冷却180秒，抵达终点冷却30秒，只限制目标、允许穿行。失败中间路点不再当成沿途观测位姿无收益。局部观测失败仍保留4m/180秒记忆及真实预测体素兑现守卫。转移路点通过半径1.25m、最小承诺1秒；观测点仍0.75m、3秒并要求朝向。
- critic_state_version=`normalized_position_v2`：机间距离除地图三维对角线，添加归一化全局XY以对应全局地图，40维容量不变；actor仍ego21、局部地图6通道、task12，Transformer128/4头/2层、GRU256。新输入语义禁止继承旧权重。actor/critic分别裁剪到0.5，Adam、学习率预热/余弦保持。新增采样批价值解释方差、价值预测均值/标准差、未裁剪MSE及各网裁剪比例。
- 新日志包含远端任务年龄、剩余路径距离、停滞时间、退役次数和原因（1停滞/2超时/3连续失败/4到达）、任务失败次数。转移参考的预测兑现字段按设计仍为0，实际收益需看地图增量。所有新增任务和冷却记忆随该世界reset清除，并计入驻留暂停指纹。每组评估完成后自动刷新本地`evaluation_web/index.html`，刷新网页即可读到新组；原始JSON/NPZ始终保留。
- 75项相关CPU回归通过；一次2世界40.1秒原生接口自检零优化、零碰撞，通过归一化critic、全局XY、安全参考、地图搜索和独立reset检查。该脚本实际观测到扫描/观测两类参考，转移退役状态机由CPU用例核验，不能夸大为任务成功。证据见`preflight`；随机初始化与首轮更新核验分别查看`fresh_initialization_validation.json`、`first_update_validation.json`，存在且passed后才能声称已通过。更长时限和这些工程检查不能证明已解决绕圈，需看新u30之后的实际评估。
- 源码冻结在每次运行的`source_snapshot`，不要修改冻结目录；工作区修改不会影响旧运行。1750秒版本的只读审计保留在旧目录`diagnostics/readonly_reference_critic_audit_20261024`。更早1600秒、1500秒等运行均已停止。用户要求不提交Git。

以下为历史记录。

2026-10-13 最新：已完成首个“四世界不同责任区/不同安全随机布局”的768样本适配更新，
epoch=4、1 Hz、奖励权重均未改变。训练世界依次为东/北/西/南责任区，布局种子17/41/73/97；
原生退出0，独立审计全部通过，最小实测障碍外缘净距1.5438m，0次安全接管。相同条件下的
冻结贪心配对评估中，旧模型严格完成2/4，新模型完成4/4；平均决策由96.25降至75.75，
平均路径由31.68m降至27.41m，平均回报由6.792升至7.932。新`checkpoint_1.pt`仅晋升为
四方向分布分支模型，SHA256为`cead267283d47659a654ee79924d6a0a95b68ce6074942cb94b1d63cd0dcb047`；
由于东向单项路径增加4.36m，旧768步模型仍保留为历史东向基线。当前无训练/评估进程。
下一步先在未参与训练的种子113/137/151/173上做四方向原生门禁，至少3/4严格完成且全部
安全/数据审核通过后，才允许再采一轮PPO；尚不能称为未见布局泛化、150m全场或16机协同成功。
见[计划第92节](training/EXPLORATION_V3_PLAN.md)、[配对评审](training/runs/exploration_v3/epoch4_diverse_cardinal_update1_20261013/paired_cardinal_review.json)和
[当前分支选择](training/runs/exploration_v3/epoch4_diverse_cardinal_update1_20261013/current_diverse_checkpoint_selection.json)。

2026-10-13 最新：当前无训练/评估进程。新接口768适配步`checkpoint_1.pt`继续作为工作基线，
SHA256为`b9173c4bf6043b8d63669c1960da59a9195afe1f132232ff270e00159cf4976b`。继续到3,072步的
0.0003分支和仅降低学习率到0.0001的受控768样本分支，均在三固定布局严格完成且通过全部
安全/数据审计，但平均决策、路径、回报未优于基线，因此都不晋升，也不要从这两个检查点
继续长训。1Hz保持；零进展冷却保留用于打断重复无效位姿。下一步先实现4个并行世界的不同
责任区/安全随机布局和每768样本配对门控，不先改奖励。见[计划第91节](training/EXPLORATION_V3_PLAN.md)、
[当前选择](training/runs/exploration_v3/epoch4_working_baseline_20261013/current_checkpoint_selection.json)和
[低学习率评审](training/runs/exploration_v3/epoch4_interface_lr1e4_update1_20261013/fixed_evaluation_review.json)。

2026-10-13 接续：已完成旧epoch4权重到新地图合同的显式迁移验证。源模型23,040步及SHA256
保持不变；迁移仅复制权重，不恢复旧Adam/RNG，新适配计数从0开始。4个Isaac世界各192步，
共768样本、1次epoch=4更新，原生退出0、正常关闭，43项独立审计全部通过；最小外缘净距
1.6645m，0次安全接管/终止失败。新适配`checkpoint_1.pt`尚未晋升，不能称为策略改善或把
步数直接写成23,808。当前没有训练进程。下一步在布局17/41/73固定比较迁移前后模型，通过后
才分配有限续训预算。见[计划第90节](training/EXPLORATION_V3_PLAN.md)和
[迁移评审](training/runs/exploration_v3/epoch4_interface_transfer_pilot_20261013/migration_review.json)。

2026-10-13 最新：重复零进展冷却和近地分类稳定化都已完成原生闭环验证。选定的epoch4、
23,040步checkpoint保持不变，1 Hz决策、奖励、候选和安全阈值不变；地图启用
`margin_hysteresis_v1`，完成判定升级为`observed_task_completion_v2`。固定布局17/41/73由
旧协议的499/500未完成，变为104/78/100决策严格完成500/500并保持标签不变2.4/2.2/2.4秒；
三例规划失败和安全接管均为0，最小外缘净距1.665/1.665/1.170m。新增训练0步，当前无训练
进程。141项相关回归通过，完整证据见[计划第89节](training/EXPLORATION_V3_PLAN.md)、
[三布局审查](training/runs/exploration_v3/epoch4_working_baseline_20261013/stable_completion_review.json)
和[选择清单](training/runs/exploration_v3/epoch4_working_baseline_20261013/selection.json)。下一步先做
旧checkpoint到新地图合同的显式迁移和有限续训/未见布局评估；不要直接恢复旧合同长训，也不要
将本结果表述为150m全场或16机协同成功。以下为历史记录。

2026-10-13 对照完成：净距验收已改为按球/圆柱实际表面与机体外接球计算，1m要求不变；4世界32碰撞体、112次PhysX射线验证通过，66项相关测试通过。旧epoch6失败记录保留，经完整数据重放及独立34项几何补充检查后复用模型评估，无新增训练步数。三个固定布局中，父19,968模型均完成500/500，epoch4续训均499/500，epoch6续训均470/500；本次小样本不支持切换epoch6或晋升新模型。epoch6约20.7s到岗，但反复选同一零进展位姿；epoch4曾达到500格，却因近地分类反复变化未稳定2s。已保存[两组训练曲线](training/runs/exploration_v3/epoch_geometry_review_20261013/results_review/epoch_updates.png)、[固定评估与实际轨迹](training/runs/exploration_v3/epoch_geometry_review_20261013/results_review/fixed_evaluation_paths.png)、[汇总](training/runs/exploration_v3/epoch_geometry_review_20261013/results_review/review.json)。下一步先用固定模型验证重复零进展任务位姿的短暂冷却，再单独处理收尾观测稳定性，不盲目加epoch或扩大训练。离线冷却原型尚未接入运行策略。详见计划第87节；以下为历史记录。

2026-10-13 状态复核：当前无训练/评估进程。epoch4、epoch6均保存3,072新样本/4次更新，各分支累计23,040步；正式父模型仍为19,968步，两个分支不能合并计数。epoch4已审核，布局17/41/73固定评估均120决策、499/500格，较同一新候选接口下父模型三项完成出现退步。epoch6在结束验收时因env_3障碍净距下界0.914662m未通过，退出码2；尚未独立审核和固定评估。离线定位为球形树冠的外包长方体净距过于保守的可能性：同条轨迹按球面与机体外接球复算下界1.445586m；冻结场景代码创建UsdGeom.Sphere并启用CollisionAPI。没有碰撞/越界记录，但补充几何复算不自动替代原失败验收；下一步验证形状一致的净距检查，再补齐epoch6评估。证据见[净距诊断](training/runs/exploration_v3/residual_epoch_pilot_20261012/results_review/epoch6_gap_diagnostic.json)和[队列状态](training/runs/exploration_v3/residual_epoch_pilot_20261012/status.json)。以下为历史记录。

2026-10-12 接续分析：epoch4已审核3,072新样本；首项固定评估（布局17）运行满120决策但仅499/500格，未严格完成，不能宣称追加训练改善。布局41/73评估及epoch6仍由既定队列接续，当前结果看[实时状态](training/runs/exploration_v3/residual_epoch_pilot_20261012/status.json)。已新增自动汇总：[分支更新曲线](training/runs/exploration_v3/residual_epoch_pilot_20261012/results_review/epoch_updates.png)、[指标与缺失项](training/runs/exploration_v3/residual_epoch_pilot_20261012/results_review/review.json)。epoch4多位姿选择样本504/3072；32份回合中15份为共同复位截断。需等两支完整同预算对照，下一轮重点检查更新幅度与独立复位，暂不修改奖励或扩大预算。见计划第86节。以下为历史记录。

2026-10-12 23:09 恢复：epoch4组已完成并独立审核3,072新样本/4次更新，分支累计23,040步。队列此前在绘图步骤因Isaac库路径污染独立Matplotlib解释器而停止，训练与检查点没有丢失。已隔离绘图子进程环境，51项相关检查通过，累计曲线与回合图表均生成成功；复用该组全部数据，恢复其17/41/73评估，随后自动执行epoch6组3,072新样本，不重复epoch4、不扩大预算。当前处于epoch4评估，以[队列状态](training/runs/exploration_v3/residual_epoch_pilot_20261012/status.json)为准；[恢复证据](training/runs/exploration_v3/residual_epoch_pilot_20261012/plot_recovery.json)保留旧状态及原失败日志。详见计划第85节。以下为历史记录。

2026-10-12 20:40 接续：原epoch队列因布局41旧候选方案触发NO_SAFE_BRAKE停止，新增训练0步。已复核410帧，定位到树冠边缘格从FREE退回UNKNOWN，地图安全证明失效；实际最小外缘净距1.1108m，没有碰撞/越界。补齐对照后，布局41新候选在同一19,968模型下83决策严格完成，原生及独立审核通过。布局73两组仍在运行，见[补充对照](training/runs/exploration_v3/residual_layout_followup_20261012/status.json)。[新训练队列](training/runs/exploration_v3/residual_epoch_pilot_20261012/status.json)正在等待结果：旧方案失败按经审核的失败样本保留，新方案必须全部通过原物理/安全/数据检查才开始两组各3,072步试验。旧“所有案例通过”门槛保持失败，不回写为通过；新工程准入与限制见[计划第84节](training/EXPLORATION_V3_PLAN.md)。94项相关检查通过。以下为历史记录。

2026-10-12 20:23 接续：残余观测候选的原生验证已完成，规则在106决策、同一19,968步PPO在83决策达到500/500格分类并稳定完成，均正常关闭且独立审核通过；这是固定场景结果，新增训练步数为0。用户同意继续后，已启动[新验证与训练队列](training/runs/exploration_v3/residual_epoch_review_20261012/status.json)：先复现原场景并在布局41/73比较原候选与新候选，通过预登记条件后自动执行epoch4/6两组各3,072新样本，均从正式19,968模型/Adam/RNG开始。当前处于原生验证阶段，**尚未开始新增训练**。保留4世界×192样本、120决策回合、mini-batch128及现有奖励/安全/深度参数；实验分支不自动晋升或追加长训练。70项检查与真实父检查点恢复预检通过。详见[计划第83节](training/EXPLORATION_V3_PLAN.md)。以下为历史记录。

2026-10-12 完成及收尾诊断：**19,968 累计步已完成**，新增 9,216 步 / 12 次更新的三个完整段均经独立审核。四/八环境同批量对照中，八环境仅快 11.5% 且增加共同截断损失，因此采用四环境。新增训练有 6 个严格完成回合；固定评估规则/10,752/19,968 模型仍分别为 499/498/499 格分类（共500格），不能宣称稳定成功。已定位近地回波归格与收尾候选缺失：最新模型后半程9次没有可见残余格的候选，几何原型在离线记录中补出其中8次。正式建图、奖励与模型保留；独立副本已准备规则/PPO各120决策的原生候选诊断，不追加训练。详见计划第82节、[本轮结果](training/runs/exploration_v3/vector_continue19968_20261012/results_review/review.json)及[原生诊断状态](training/runs/exploration_v3/residual_native_review_v2_20261012/status.json)。以下为历史记录。

2026-10-12 接续预算更新：用户允许适当增加训练步数，已设为 **19,968累计步**，从正式10,752检查点新增 **9,216步/12次PPO更新**。接续队列已启动，当前等待四/八环境完整对照及审核，尚未开始新增正式训练。按预先登记的速度、后半程样本与共同截断条件选择4或8环境；保留原始模型/Adam/RNG，不采用对照实验权重。训练完成后自动运行规则/10,752/19,968固定策略评估。状态见 [接续队列](training/runs/exploration_v3/vector_continue19968_queue_20261012/status.json)；详见计划第81节。以下为历史记录。

2026-10-12 八环境扩容验证：正式模型保留在 **10,752 步**。三组固定策略评估已结束：规则/9,216/10,752模型最终责任区分类为499/497/498格（共500格），均未严格完成；9,216模型因 NO_SAFE_BRAKE 提前结束，最新模型安全运行满120决策。用户同意继续后，八环境短验证256样本/2次更新已通过64项独立检查；4×192对照正在运行，8×96随后串行执行，每组从同一模型、Adam与RNG开始，不覆盖正式模型。状态见 [扩容状态](training/runs/exploration_v3/vector_scaling_20261012/status.json)。详见计划第80节，以下为历史记录。

2026-10-12 固定策略评估与残余体素诊断：训练保持在 **10,752 累计步**，没有新增训练更新。已启动规则/9,216/10,752 模型的三组同配置原生评估，状态见 [评估状态](training/runs/exploration_v3/completion_review_20261012/status.json)。4个接近完成回合的2,324帧深度精确回放，确认存在未观测格与自由/占据证据交替的已观测格。边界归格与定点数离线对照未一致改善，尚未修改正式建图、奖励或完成阈值。详见计划第79节。以下为历史快照。

2026-10-12 完成核查：**10,752 累计步已训练完成并自动停止**，本轮新增 1,536 样本 / 2 次 PPO 更新独立审核通过，退出码 0；没有后台训练。最终模型为 training/runs/exploration_v3/vector_10752_20261012/segment_000/checkpoint_2.pt，过程 CSV/PNG/SVG 与原始数据已保存。本轮新增完整任务成功记录为 0，固定模型评估仍待进行；不自动恢复旧大预算。见[最终状态](training/runs/exploration_v3/vector_10752_20261012/status.json)及[数据说明](training/runs/exploration_v3/vector_10752_20261012/DATA_README.md)。以下为历史快照。

2026-10-12 最新：按用户新要求，累计目标为 **10,752 步（约 11,000）**；已启动从 9,216 保存点新增 1,536 步的续训。候选/A*/轨迹/制动/悬停采用内缩 0.15 m 的规划边界，物理检测边界不变。历史越界状态四世界原生回放、170 项相关回归和短闭环 168 帧深度独立审核通过；详见[验证](training/runs/exploration_v3/tracking_margin_20261012/review.json)。当前看[新状态](training/runs/exploration_v3/vector_10752_20261012/status.json)，到预算自动停止并审核；不会恢复旧 19,968/35,328/61,440 队列。原始深度、地图、观测/动作/奖励、轨迹及每轮模型/Adam/RNG保留，累计曲线和回合 CSV/PNG/SVG 自动导出。参数及路径见[数据说明](training/runs/exploration_v3/vector_10752_20261012/DATA_README.md)、[参数快照](training/runs/exploration_v3/vector_10752_20261012/training_parameters.json)与[计划第 78 节](training/EXPLORATION_V3_PLAN.md)。以下为历史快照。

2026-10-12 上午核查：训练已于昨晚 **21:49（北京时间）**因实际位置越界停止，保存 **9,216 / 19,968 总步**；宿主机确认无训练进程。目标 x=9.49 m 距飞行边界仅 0.01 m，实际位置越过 x=9.5 m 约 3.2 mm，参考轨迹仍在界内，暴露边界约束未预留跟踪误差裕量。本段已保存 2,304 样本的独立复核通过，另有 192 未更新样本保留；两次小责任区完成记录通过判定复核，但尚无稳定成功率结论。完整中断段仍为失败，未恢复训练或修改规划器。下一步修候选/轨迹的边界跟踪余量并验证，然后从保存模型续至既定预算。见[现场核查](training/runs/exploration_v3/vector_19968_review_20261012/status_review.json)、[批次复核](training/runs/exploration_v3/vector_19968_review_20261012/prefix/review.json)和[子进程状态](training/runs/exploration_v3/vector_19968_20261011/status.json)。预算队列 `active_native_jobs=true` 已过时，不能作为存活依据；勿恢复旧 35,328/61,440 队列。以下为历史快照。

2026-10-11 19:23 用户最新指令：今晚训练至约 20,000 总步，明天查看进展。已设 **19,968 累计步**自动停止；不是额外训练 20,000 步。旧 35,328 调度已设置 `STOP_AFTER_SEGMENT`，经独立审核后由队列接续缩短预算。当前真实状态看[预算队列](training/runs/exploration_v3/vector_budget19968_20261011/status.json)；后续训练输出 `training/runs/exploration_v3/vector_19968_20261011/`。不要恢复历史 35,328/61,440 队列。见[计划第 77 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-11 18:58 接续：并行采样已补齐提前规划失败的回合收尾，四世界原生测试与独立审核通过（284 帧深度；338 项回归 + 9 项反例）。从 **3,840 步**恢复至 **35,328 总步**，剩余 **31,488 步**。保留 −10 失败惩罚及物理安全限制；健康世界在同一控制周期截断后共同重置。不是独立异步相机复位，也不是探索成功证明。详见[计划第 76 节](training/EXPLORATION_V3_PLAN.md)、[验证](training/runs/exploration_v3/vector_control_barrier_20261011/review.json)和[实时状态](training/runs/exploration_v3/vector_barrier35328_20261011/status.json)。以下为历史记录。

2026-10-11 16:50 接续：已修复规划器遗漏飞行边界导致的中断。历史同帧重规划和四世界 Isaac 转弯验证通过，315 项回归及 31 项补充接口检查通过。现从 **3,072 步**恢复，目标 **35,328 总步**，剩余 **32,256 步**；原生模型/Adam/RNG 恢复核验通过，实际采样已开始。查看[最新状态](training/runs/exploration_v3/vector_bounds35328_20261011/status.json)、[修复证据](training/runs/exploration_v3/flight_boundary_20261011/review.json)及[计划第 75 节](training/EXPLORATION_V3_PLAN.md)。以下运行目录与状态为历史记录。

2026-10-11 12:23 接续：按用户“继续”从 2,304 步检查点恢复，目标 **35,328 总步**、剩余 **33,024 新步**，新输出见[实时状态](training/runs/exploration_v3/vector_resume35328_20261011/status.json)。保存批次和学习器复核通过；确认已有一次小任务区严格完成，但尚非稳定成功率。原中断段没有补记全量物理/深度审核通过。详情见[计划第 74 节](training/EXPLORATION_V3_PLAN.md)及[复核证据](training/runs/exploration_v3/vector_resume35328_20261011_preflight/review.json)。以下停止状态为历史记录。

2026-10-11 12:09 用户停止：训练与调度器已退出，原生资源关闭完成；保存 2,304 步/3 次 PPO 更新及末 40 个未更新样本。后续总预算改为 **35,328 步（约 35,000，含已保存 2,304 步）**，剩余 33,024 步，当前不自动恢复。检查点和停止证据见[停止记录](training/runs/exploration_v3/vector_long61440_20261011/user_stop_result.json)，接续约束见[计划第 73 节](training/EXPLORATION_V3_PLAN.md)。以下“运行中”均为历史快照。

2026-10-11 11:05 接续：GPU 已恢复，128 步匹配原生对照约提速 3.02 倍；四环境完整 120 s 回合验证完成 512 样本、1 次更新及 2,568 帧深度独立审核，首回合 2/4 实际到岗、0/4 完成，仍非学习成功。已启动新的 61,440 步四环境训练，此快照保存新步数 0；旧停止任务未恢复。采用明确截断及真实末价值的共同重置，局部异步相机复位仍未验证成功。见[计划第 72 节](training/EXPLORATION_V3_PLAN.md)、[实时状态](training/runs/exploration_v3/vector_long61440_20261011/status.json)和[回合诊断图](training/runs/exploration_v3/vector_episode_pilot_20261011/native/episode_diagnostics.png)。以下驱动阻塞与训练状态均为历史快照。

2026-10-11 最新：候选前端已做数值等价加速，16 份真实地图回放的候选/策略张量完全一致，构建耗时合计 40.293→9.049 s（约 4.45 倍，仅 CPU 前端，非整轮训练吞吐）。已补超时末观测归档与独立校验，286 项回归及 120 个旧原生普通后继样本重算通过；新增超时原生验证仍待运行。当前 NVIDIA 内核驱动 580.173.02 与新版库/磁盘模块 580.178.04 不一致，`nvidia-smi` 和 CUDA 失败，需要保存工作后重启电脑。没有新训练在后台运行，旧训练仍停止。 详见[计划第 71 节](training/EXPLORATION_V3_PLAN.md)及[本轮检查](training/runs/exploration_v3/frontend_exact_20261011/review.json)。以下为历史快照。

2026-10-10 最新：单机小任务已能按真实观测自动判定成功；东侧规则基线第 97 秒结束，500/500 格观测且分类；北侧旧深度回放仍有 20 个未知格，未误报完成。已跑通单 Isaac 进程四个独立世界的真实候选 PPO：128 样本、2 次更新与共同复位，161 项回归及 1,134 帧新原生深度审核通过。整链约 0.325 样本/s，80% 耗时在观测/候选前端；先优化重复计算，再补异步重置、末状态归档和长回合训练。当前不代表 PPO 学会探索或多机协同，旧长训练仍停止。详见 [计划第 70 节](training/EXPLORATION_V3_PLAN.md)及[本轮审核](training/runs/exploration_v3/task_completion_20261010/review.json)。以下为历史快照。

2026-10-10 最新：任务入口候选和可见到岗状态已接入 v4；两次 96 秒 Isaac 规则闭环及独立审核通过。东侧 52.15 s 进入、53.20 s 稳定到岗，北侧 23.50 s 进入、25.80 s 稳定到岗；到岗后分别新增 112/51 个任务体素，最小外缘净距 1.666/1.223 m。东侧最终 500/500 体素有观测且未知为 0；北侧仍有 20 个未知格，未宣称完整探索成功。123 项检查及 962 帧深度逐帧审核通过；新增 Isaac PPO 更新为 0，旧长训练未恢复。完整单进程多环境 PPO 与完成/支援调度仍待接入。 详见[计划第 69 节](training/EXPLORATION_V3_PLAN.md)与[本轮验收](training/runs/exploration_v3/task_navigation_20261010/review.json)。以下为历史记录。

2026-10-10 最新：用户授权的深度语义修复已启用，RTX确认MISS仅更新量程内自由空间，HIT保留真实障碍终点，INVALID不清图；有效范围仍0.2～10m。113项回归、5个原生传感器场景及96秒规则闭环481帧审核通过；实际最大离起点5.44m、连续出区12.35s，但尚未进入东侧责任区。单Kit进程1/2/4/8独立环境的物理/相机/建图与局部重置原型均通过；8环境整机显存快照11.10GiB，尚未接入完整PPO，不将原型吞吐当训练加速。旧训练继续停止，本次PPO更新0。原版RACER默认0.1m，本地旧RL入口及当前Isaac为0.5m。详见[计划第68节](training/EXPLORATION_V3_PLAN.md)及[修复证据](training/runs/exploration_v3/depth_return_fix_20261010/fix_review.json)。以下为历史状态。

2026-10-10 最新：**用户已明确终止训练**，驱动、学习器和4个 Isaac 进程全部退出；保留8,448新步/11次更新检查点及已落盘记录，后续训练/评估取消，不自动恢复。已查明当前 Isaac 建图及本地 ROS 分支丢弃无返回射线，与原版 RACER 最大距离投影及 free-only 射线处理存在差异。先前把所有“无返回”都解释为未知不够准确；下一步应区分 HIT、确认 MISS 与 INVALID，先验证再修正建图，尚未修改生产代码或重启训练。当前场景为固定 seed=17 的20×20 m四棵树开放场地。见[计划第67节](training/EXPLORATION_V3_PLAN.md)、[停止记录](training/runs/exploration_v3/depth10_long61440_20261010/user_stop.json)及[语义核查](training/runs/exploration_v3/depth10_long61440_20261010/sensor_semantics_review.json)。以下为历史状态。

2026-10-10 最新核验：10 m 训练前完整对照已结束并通过数据/安全审核，但 PPO 与规则均无合法出区候选。61,440 新步长训练已自动开始；本次快照 **7,680 步、10 次 PPO 更新、20 个完整回合**，140 项增量一致性检查通过，完整深度/物理审核待段末进行。13/20 回合已有向北出区的 5 Hz 位姿记录，但均未向东越界；已保存样本有 195 次合法北侧出区候选机会、0 次东侧出区候选机会，奖励尚无稳定改善结论；继续完整预算，最终评估仍在 61,440 步后。见[计划第 66 节](training/EXPLORATION_V3_PLAN.md)、[当前训练曲线](training/runs/exploration_v3/depth10_long61440_20261010/progress_review_07680/training_progress.png)及[实时状态](training/runs/exploration_v3/depth10_long61440_20261010/status.json)。以下为历史记录。

2026-10-10 最新：按用户要求，将下一轮普通奖励 PPO 的实际新增训练预算从 30,720 加倍至 **61,440 步**。4 个独立 Isaac 单机环境并行，四段各 15,360 步、共 80 次更新，段间恢复优化器与 RNG；当前 10 m、360 s 训练前对照仍在执行，新训练驱动已后台排队，此记录时新步数为 0。只在全部新步数完成并审核后做固定模型效果评估，途中保存检查点和训练曲线。10 m 相机、现有实测奖励及 1 m 外缘净距保持不变，未启用教师；36 项回归和 4 项调度测试通过。见[计划第 65 节](training/EXPLORATION_V3_PLAN.md)、[冻结协议](training/runs/exploration_v3/depth10_long61440_20261010/protocol.json)和[实时状态](training/runs/exploration_v3/depth10_long61440_20261010/status.json)。以下保留历史记录。

2026-10-10 最新：10 m 的两个 96 s 原生评估及 962 帧深度审核已完成。有效深度升至 PPO 12.85%/规则 8.65%，有效观测均 19 次；新增安全连通格 2/0，均未出区。64 位姿相机诊断另通过 65 帧审核，暴露了视野内仍无有效回波的通路支撑格；这不是自主飞行或训练数据。已启动同场景两次 360 s 完整回合评估，当前没有新训练更新或教师奖励。见[计划第 64 节](training/EXPLORATION_V3_PLAN.md)、[量程对照图](training/runs/exploration_v3/depth10_outdoor_20261010/figures/depth_range_comparison.png)和[新评估状态](training/runs/exploration_v3/depth10_outdoor_full360_20261010/status.json)。以下保留历史状态。

2026-10-10 量程更新：用户将深度范围改为 **0.2～10 m**，水平安装保持不变；主配置及 83 项相关 CPU 检查通过。已获授权在势函数组累计保存 1536 步检查点后结束旧 5 m 任务，再运行同场景 PPO/规则的两个 96 s 原生对照。新试验尚未宣称通过，见[切换状态](training/runs/exploration_v3/depth10_outdoor_20261010/transition_status.json)及[计划第 63 节](training/EXPLORATION_V3_PLAN.md)。相似度引导建议作为逐步撤除的教师辅助；本次先不改奖励，旧单标签教师已有实现但未证明解决探索停滞。以下 5 m 记录均为历史条件。

2026-10-10 17:15 北京时间最新：已补做两次 **96 s 开放室外诊断**（20×20 m、4 棵随机树木、无围墙/顶棚），原生执行及 962 帧深度审核通过。PPO/规则有效深度采样仅 0.02379%/0.00277%，均无新增安全连通格；16 次已结束目标均停稳后无有效深度。优先验证室外可观测性，已询问相机固定安装角度，尚未修改。普通组 15360 步的贪心/采样评估均已审核；种子 29 连续出区 33.025 s、后 120 s 责任区新增 22，但贪心未出区、跨种子不稳定。势函数奖励组已启动四环境训练，原两组预算继续。见[计划第 62 节](training/EXPLORATION_V3_PLAN.md)、[室外诊断图](training/runs/exploration_v3/c1c_midpoint_short_20261010_v3/figures/outdoor_feasibility.png)、[审核后的对照](training/runs/exploration_v3/c1c_midpoint_short_20261010_v3/comparison_reviewed.json)。补充驱动的原汇总失败保留，原因及单独复核见计划；以下为历史快照。

2026-10-10 16:51 北京时间最新：普通奖励组 **15360 新步、20 次 PPO 更新、76844 帧深度的完整审核已通过**，310 项检查无失败；正在执行中期贪心评估。额外种子 17 的训练前后固定模型对照结束，尾段全场新增 46→69、责任区新增 15→0，尚无稳定改善。只读同输入推理显示任务候选偏好下降，且候选预计未知不保证真实新增信息。既定两组各 30720 新步与室外排队保持。见[计划第 61 节](training/EXPLORATION_V3_PLAN.md)、[实测对照图](training/runs/exploration_v3/c1b_midpoint_seed17_20261010/figures/paired_evaluation.png)、[实验取舍](training/runs/exploration_v3/c1b_midpoint_seed17_20261010/assessment.json)。以下为历史快照。

2026-10-10 16:35 北京时间最新：普通奖励组已完成 **15360 新步、20 次 PPO 更新、40 个完整回合**，训练正常退出，完整独立审核仍在进行。32/40 个训练回合实际向东越过起飞区至少 0.5 m，但新增信息没有稳定上升；前 60 s 已取得本回合最终任务新增历史观测量的中位数 87.9%（不是覆盖完成率）。新增种子 17 的训练前后固定模型对照正在运行；两组各 30720 新步与室外排队协议保持。见[计划第 60 节](training/EXPLORATION_V3_PLAN.md)、[本轮奖励曲线](training/runs/exploration_v3/c1b_outward_task_20261010_v3/task_snapshot_15360/training_progress.png)、[驱动状态](training/runs/exploration_v3/c1b_outward_task_20261010_v3/driver_status.json)。以下均为历史快照。

2026-10-10 最新：修复后的两次 360 s 完整闭环与 3602 帧新深度审核通过，**四个独立 Isaac 环境已就绪并开始长训练采样**；两组各 30720 新步的预算保持，室外 v3 队列已正式等待本课程结束。旧训练归档 18287 帧地图融合复核通过。新权重单种子 pilot 连续东侧出区 15.7→20.4 s、尾段新增 20→68，但新增安全格 119→99，尚非稳定提升。责任区前 60 s 已观测过 430/500 格，需区分信息饱和与选点停滞，后续验证任务切换。见[计划第 59 节](training/EXPLORATION_V3_PLAN.md)、[驱动状态](training/runs/exploration_v3/c1b_outward_task_20261010_v3/driver_status.json)、[固定模型评估表](training/runs/exploration_v3/c1b_outward_task_20261010_v3/evaluation_progress/metrics.csv)。以下为历史快照。

2026-10-10 最新：原 v2 课程在保存 **3072 步、4 次更新**后因终点 WAIT 切换失败停止，室外旧队列也已停止。已修复该边界条件，60 项 CPU 回归及 Isaac 专项旧/新对照通过；8 个完整训练回合中 6 个有出区采样，但持续新增信息仍不足，尚非稳定探索。新 v3 协议保留 3072 步权重作为两组共同起点，目前执行两次 360 s 完整闭环验证，通过后自动进入每组 30720 新步的四独立环境训练。见[计划第 58 节](training/EXPLORATION_V3_PLAN.md)、[新驱动状态](training/runs/exploration_v3/c1b_outward_task_20261010_v3/driver_status.json)、[3072 步曲线](training/runs/exploration_v3/endpoint_wait_fix_20261010/progress_03072/training_progress.png)。以下均为历史快照。

2026-10-10 本轮更新（10:37 快照）：粗区域任务普通奖励组已保存 **1536 新步、2 次更新、4 个完整回合**，36 项增量训练审核通过。7204 帧位姿与地图历史核对显示 2/4 回合实际到达 x≥3 m，出区采样时分别新增 29、28 个体素；尚非稳定探索或新模型独立评估。两组各 30,720 新步的四世界长训练继续，室外 8 回合诊断仍排队。见[计划第 57 节](training/EXPLORATION_V3_PLAN.md)、[本轮奖励曲线](training/runs/exploration_v3/c1b_outward_task_20261010_v2/task_progress_01536/training_progress.png)、[实际轨迹](training/runs/exploration_v3/c1b_outward_task_20261010_v2/task_motion_01536/training_flight_paths.png)。以下为历史快照。

2026-10-10 当前推进：两次 360 s 原生验证、64 项 CPU 测试、20 项汇总核验及 3602 帧深度复核通过，现已启动两组各 **30,720 新步**的四独立 Isaac 世界训练。规则给粗任务块，PPO 自主选具体观测位姿；对比原实测奖励与附加任务势函数。旧权重采样验证实际东侧连续出区 15.708 s、完成 2 个外侧新格观测，此为可行性样本，尚非新训练效果或稳定掌握。主盘启动前约 191 GiB 可用。见 [计划第 54 节](training/EXPLORATION_V3_PLAN.md)、[验证证据](training/runs/exploration_v3/c1b_outward_task_20261010_v2/pilot_verification.json) 和 [实时状态](training/runs/exploration_v3/c1b_outward_task_20261010_v2/driver_status.json)。以下为历史快照。

2026-10-10 最新：C1b **15360 步、80 次更新、40 个完整回合**的长训练及最终审核已结束。最终贪心不同新格观测从中期 18 降为 5，采样 19→13。已完成同最终模型的 360 秒失败冷却对照：新体素 1593→1831、新格观测 5→11、同位姿连续失败 75→1，全部独立审核及 16 项匹配检查通过；仍未向外出区，尾段 39 次重复有效但低收益观测、40 次起点暂断导致的强制 WAIT。冷却默认关闭，作为实验部件保留；未晋级、未开新训练。完整[奖励曲线](training/runs/exploration_v3/c1b_arrival_long_20261009/postprocess/final_training_curves/training_progress.png)、[实验结论](training/runs/exploration_v3/c1b_view_retry_20261010/assessment.json)和[计划第 53 节](training/EXPLORATION_V3_PLAN.md)。所有新进程已结束；下一轮优先增加有效选点经验并验证持续推进，长训前需新增约 25 GiB 存储空间（主盘现余约 21.6 GiB，未清理旧记录）。

2026-10-09 最新运行快照：已保存 **13440 / 15360 步**，最后一段仍在正常训练。新增自动收尾进程等待现有驱动及最终审核结束，将自动生成全程曲线、三检查点评估对照和尾段停滞诊断；最终结果尚未产生。其状态见 `training/runs/exploration_v3/c1b_arrival_long_20261009/postprocess/status.json`。训练配置保持不变，详见 [开发计划第 52 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 最新：已完成累计 **10752 / 15360 步、56 次 PPO 更新、28 个完整回合**及第二段完整审核，正运行 `train_to_15360`。中期固定评估确认不同新格观测改善：贪心 6→18、采样 14→19，安全通过；仍有末段贪心连续等待与采样重复无效选点。已离线确认“当前连通格 0”是实际位置起点连接暂时失败，地图仍有 150 个安全格。预算/奖励保持，等待最终固定评估；不能宣称全图或泛化完成。详见 [开发计划第 51 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 最新：长训练已到累计 **6144 / 15360 步、32 次 PPO 更新**；新增 4608 步原生训练、356 项完整审核与 10 项恢复检查通过。最近两组各四个完整训练回合均有三个完成远处新格观测，但总新格观测量仍无稳定提升。贪心和采样两种中期评估正在运行，结果尚未出齐；审核后自动继续到 10752，再到 15360。配置与奖励保持不变。详见 [开发计划第 50 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 当前：按用户要求，C1b/v2 课程预算由 1536 扩大到累计 15,360 步（新增 13,824），4 个独立 Isaac 环境继续训练。准确恢复模型、Adam、随机数和计数，保持任务/奖励不变；每段 4608 步自动衔接，只在累计 6144 与 15360 步做贪心/采样评估，普通波动不取消预算。上一轮 1536 步及四次评估已完成：采样新格观测 12→14，贪心 12→6，安全均通过，尚无稳定改善结论。状态见 `training/runs/exploration_v3/c1b_arrival_long_20261009/driver_status.json`（相对仓库根目录）。详见 [开发计划第 49 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 当前：低速制动修复的同种子 360 s 原生回归与独立审核通过，安全接管 1→0，最小外缘净距 1.366 m，保留实际出区及两次远处观测，通过单场景冻结门槛。新奖励 v2 为安全到达新位置 +0.1，每地图格每回合一次、最多 32 次。2/3/4 独立 Isaac 世界实测吞吐量为 0.633/0.834/0.973 高层决策样本/s，共同 worker 的输入、轨迹和深度文件精确一致，全部审核通过；已选 4 环境启动首段 1536 步 PPO 适配训练，首批 192 步及第一次更新的独立前缀审核通过，其余训练仍在运行。训练结束并审核后自动运行相同 v2 配置的训练前后贪心/采样评估，尚不能声称学习改善。状态见仓库根目录下 `training/runs/exploration_v3/c1b_arrival_parallel_20261009/driver_status.json` 与 `evaluation_driver_status.json`。详见 [开发计划第 48 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 当前：三组 360 s 对照已全部完成。冻结 PPO 采样种子 29 实际出区到 x=4.014 m，连续东侧区外 25.508 s，在 x≈3.95/3.99 m 两次完成新格观测；规则/贪心仍未出区。三组新安全格为 68/68/84，不同新格到达观测为 10/12/12，最小外缘净距 1.3653 m。采样组有 1 次主动 WAIT 的已认证后备停车，因此预定零接管完整门槛仍未通过。已精确复现至少 1 s 的低速直接制动被净距拒绝，0.25/0.4 s 方案离线认证通过，尚未原生验证。5 项测试、49 项汇总检查、5403 帧新增深度审核通过，三组前 96 s 实飞均精确复现旧轨迹；没有新训练或遗留原生进程。下一步修复验证低速停车，再冻结双世界多高度候选续训，暂不加入复杂障碍或多机。详见 [开发计划第 47 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-09 前一阶段：完成 10×8 m 无内障碍场景的不同高度/斜向候选对照，三组各 96 s。规则/PPO 贪心/PPO 采样的新安全格由 0 增至 2/29/40，均在 2 个不同新格完成实测观测，但仍无东侧区外候选或实际出区，冻结的向外探索门槛未通过。本轮未训练。原 8 个缺测格分别补齐 7/4/5 个，完整探针安全模板仍缺 2/25/4 格，不能把局部补盲当作路线已通。4 项 CPU 测试、61 项汇总检查和 1443 帧深度复核通过，最小外缘净距 1.3653 m，原生进程已结束。下一步固定 360 s 预算做有限时长对照，再决定候选课程训练；相机 0.2～5 m、净距 1 m、最终 12 栋房屋保持。详见 [开发计划第 46 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：已生成 C1a 3840 步训练的奖励/分项/评估/PPO 更新曲线与中文闭环说明。另完成 12×8 m、10×8 m 短直通道共 6 次冻结模型小试；数据与安全审核通过，均未出区，本轮未新增训练。缩短后真实东墙返回增加，但固定东向探针仍缺 8 个较低高度的未知安全支持格，下一步先检验互补高度/斜向观测能否补盲，再决定训练。5 项反例测试、73 项汇总检查和 2886 帧新增深度审核通过；所有原生进程已结束，最终房屋仍 12 栋。详见 [开发计划第 45 节](training/EXPLORATION_V3_PLAN.md) 与 [奖励曲线及流程说明](training/EXPLORATION_PIPELINE_AND_REWARDS.md)。

2026-10-08 前一阶段：C1a 五组新起点/小幅布局、25 次冻结模型评估已完成。3840 步模型贪心和采样均有同样 4/5 组通过局部探索门槛，768 步模型均 0/5；规则仅 1/5，因此本轮预先声明的联合晋级门槛仍未通过。西北起点与后期重复无信息选点仍需改善。12 项 CPU、284 项匹配检查和 12025 帧新增深度审核通过，无净距违规，最小外缘净距 1.4553 m；全部运行已退出，本轮未训练。下一轮冻结新协议，做短直通道工程可行性小试并保留 C1 回归，不把规则失败视为场景不可探索。最终房屋仍 12 栋。详见 [开发计划第 44 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：C1a 同课程双独立 Isaac 世界续训已完成，累计 768→3840 步。标准贪心评估新增安全格 0→36，实际进入并观测的不同新格 0→8；三个采样种子分别 0→2/4/1，原有预留起点 0→1。本轮已有可核实的单房间推进改善，仍非完整探索或多机成功，暂未晋级。14 项 CPU、512 项训练检查、40 项恢复检查、88 项匹配检查及 20202 帧新深度审核通过；所有运行已退出。下一步冻结至少 5 个独立起点/布局验证，再决定进入短通道课程。最终场景房屋仍为 12 栋。详见 [开发计划第 43 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：最终规划场景房屋已由 24 减为 12 栋，160 个实际 USD 对象、20 个随机布局与三视角截图审核通过。课程复杂度合同已明确各阶段面积、障碍数量和机数。C1a 的 768 步双独立 Isaac 环境试训及评估已全部结束；8 个训练回合中 4 个进入新格完成观测，但评估未见稳定提升（贪心观测 862→873、采样 890→814，训练后均无新增安全格），暂不晋级。66 项 CPU、134 项训练检查及 7696 帧深度审核通过。下一轮先同难度增加有效样本、做多种子复核，再逐步加难度。相机 0.2～5 m、净距 1 m 保持。详见 [开发计划第 42 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：已完成同权重贪心/采样评估与 512 步 C0 主动观测课程。走廊采样将 WAIT 327→2 次，新增观测 449→1923/1934，但仍未出起飞区。C0 在约 8×8 m 房间提供 8 个朝向，修复原地转向的体素中心绕行后，同条件 32 s 新增观测 223→766；这是转向获取信息的初步效果，尚非平移探索或多机成功。55 项 CPU 回归、训练 118 项审核与 7305 帧新增深度审核通过。本轮运行已结束；下一步加入附近安全位置的移动选择，再逐步扩大环境。相机 0.2～5 m、障碍及机间外缘净距 1 m 不变。详见 [开发计划第 41 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：已将 150×150 m 规划预览改为随机房屋位置/朝向与成簇加零散的树木，24 栋房屋、140 棵树、8 段院墙，中央保留 10×10 m 空地。20 种子几何检查、172 个实际 USD 对象检查、三视角截图及 16 机中央静态布局审核通过。该大地图尚未接入 PPO。训练诊断明确：短走廊课程仍缺少成功推进样本，下一步先核对贪心/采样评估，再做几个动作即可获得真实信息的单机短程课程，逐步加入连续拓展、随机障碍和多机；本轮未启动新的长训练。详见 [开发计划第 40 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：同场双机地图块交换已接通，按来源/版本替换证据，重复和迟到包不重复计数。82 帧真实深度复核通过；两机 154/174 个非先验观测体素去重为团队 224 个（重叠 104），80 个重复包、22 个迟到包检查通过。35 项 CPU、13 项原生、36 项深度、53 项地图交换与 2 项反例审核通过。此为静态地图交换诊断，尚未接共享图在线规划或多机 PPO。单机指导 PPO 4096 新课程步已结束，最终标准/扰动布局均未出区；贪心评估分别 WAIT 327/296 次，但 WAIT 概率仅约 2.6%/2.8%，下一步先对照随机采样评估，不盲目加训。当前无新增后台训练。详见 [开发计划第 39 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：同场双机真实深度与独立建图已接通。8 s、960 个公共物理步，两机各 41 帧深度（共 82 帧）精确重放通过；先验之外分别新增观测 154/174 个体素，采样未推进物理时间，相机来源/位姿没有串用。27 项 CPU、12 项原生、36 项独立审核及 2 项错源反例检查通过。相机仍 0.2～5 m，障碍/机间外缘净距要求均为 1 m。此为双机固定短路径感知验证，尚无地图交换或 PPO 协同；下一步接地图块来源/版本去重与共享。单机指导 PPO 最后核实已保存新课程 1792/4096 步，最终探索效果待评估。详见 [开发计划第 38 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：已完成同一 Isaac 世界下的双机基础控制验收：18 s、2160 个公共物理步，两机各完成 2 m 平移，最小保守机间外缘净距 1.8126 m，最大跟踪误差 2.04 cm，无碰撞/越界；37 项 CPU、13 项原生、24 项独立审核及 2 项审核反例检查通过。仅验证已知空域中的固定轨迹和静止心跳丢失，尚无双机深度建图、地图共享、运动中失联恢复或 PPO 协同。单机指导训练的 768 步评估仍未出区，新增安全格与初始模型同为 18，反复无效观测仍存在；正在继续既定 4096 步对照，最后核实已保存新课程 1280 步。相机 0.2～5 m、障碍与机间外缘净距 1 m 保持。详见 [开发计划第 37 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：受限规则指导 PPO 已完成 768 步、6 次更新，完整原生/执行/奖励/训练审核与 **3844 帧**深度审核通过；两个完整训练回合最远约 2.3 m，均未出起飞区，不能宣布学习改善。初始/768 步网络同条件评估正在运行，后续按既定总预算 4096 步推进。多机侧新增带序号、源时间和有效期的轨迹接收接口，缺失/过期邻机不会被默默删除；**57 项 CPU 回归通过（16 项新接口测试）**，尚未接入同场双机、通信故障制动或地图交换。相机仍 0.2～5 m，障碍和机间外缘净距均 1 m。状态工具现会在审核/评估期间保留最近已保存的训练进度。详见 [开发计划第 36 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-08 前一阶段：短通道新课程 4096 步、五次评估和 29499 帧深度审核全部完成。原/保留布局新增安全格均 18→24，但不同新格观测仍 2→2、持续区外均 0；10 个完整训练回合没有出区经验，评估后期反复选择无新信息视点。已启动 `training/runs/exploration_v3/short_corridor_guided_capped_20261008_jb_0hm_f`：同初始权重/种子/预算下增加规则建议的辅助学习损失，实际动作仍由 PPO 采样；指导在 3072 步降为零，最后 1024 步纯 PPO，评估全程仅网络选点。首个无上限试跑因策略变化过大已停止；受限版本的 45 项 CPU 回归及真实样本更新回放通过；新试验已保存 128 步，29 项同初态对照和 30 项局部更新审核通过，完整原生评估仍待完成。相机仍 0.2～5 m，障碍与机间外缘净距均 1 m。详见 [开发计划第 35 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：短通道 360 秒实飞已通过预定出区门槛：最远 5.56 m、持续区外 37.7 s、完成 x=5.25 m 观测；安全格 32→105、17 个不同新格严格到达观测，最小净距 1.24 m。1801 帧新相机审核及执行/奖励/动作检查通过。这是缩短通道的规则可执行性，不是 PPO 或原场景成功。已启动 `training/runs/exploration_v3/short_corridor_ppo_20261007_y534h1a_`，双独立 Isaac 环境、360 秒回合，先迁移旧模型权重而重置优化器，审核 768 步后继续至新课程 4096 步，并安排同条件前后/保留门洞布局评估。35 项 CPU 与 16 项实际模型启动检查通过；新课程已保存首批 128 步、完成 1 次更新，23 项局部 PPO 审核通过，完整训练与原生验收仍待完成。相机 0.2～5 m，障碍及机间外缘净距均为 1 m。详见 [开发计划第 34 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：8192 步续训和六次房间评估已结束；另完成 2560 / 4096 / 8192 三模型通道迁移，新增安全格分别 28 / 27 / 18，均无区外候选，尚未体现稳定学习优势。这些属于旧投影条件基线。随后发现并修复半像素主点偏差，新审核覆盖 fx/fy/cx/cy；38 项 CPU 检查、65 帧定位取景及 60 秒实际飞行的 301 帧审核通过。相机仍为 0.2～5 m，净距均为 1 m。当前正运行独立短通道课程 `training/runs/exploration_v3/short_corridor_gate_20261007_84tkhdyw`（相对于项目根目录），只把末端墙 x=8 改为 7.2 m，先验证持续可观测探索，尚无最终结果。详见 [开发计划第 33 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：PPO 已累计完成并保存 **8192 步**，正在完整独立审核，之后自动比较 2560 / 4096 / 8192 步模型。360 秒通道实飞及 1801 帧审核通过，安全可达格 32→78、不同新格严格到达 10 个，最远位移 2.87 m，但有效区外候选仍为 0。另一次 176 视点定位诊断也未建立区外通路；8 个阻塞支持格在多帧中落入视野/量程却始终没有对应有效深度返回。下一步先核对传感器有效观测条件，暂不追加同课程训练预算。机间和障碍外缘净距均保持 1 m，相机主线仍为 0.2～5 m。详见 [开发计划第 32 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：用户将机间外缘净距改为 **1 m**，障碍净距仍为 1 m。含两架跟踪留量的规划中心间距为 1.987386 m；18 项轨迹测试通过，尚非原生双机验收。单机双环境 PPO 已累计保存 7552 / 8192 步；另已启动 360 秒通道测试，验证能否在原相机条件下持续出起飞区，最终结果待运行完成。证据目录 `training/runs/exploration_v3/corridor_long_20261007_fs2htie3/`（相对于项目根目录），详见 [开发计划第 31 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：新增通道同条件实飞对照。实测反馈规则将新增安全格 0→12、不同新格严格到达 0→4、最远位移 1.50→2.53 m，仍未出起飞区；这是规则诊断，不是 PPO 学习提升。长训练保存到累计 2560 步后因运动中 WAIT 制动认证失败停止，已验证最长两秒的原认证轨迹后备停车，约 1.70 秒实际停稳。现从 2560 步精确恢复双环境采样，先新增 256 步完整验收，再继续到累计 8192；尚未完成。最新目录为 `training/runs/exploration_v3/parallel_wait_resume_20261007_lesdemeg`（相对于项目根目录）。 详见 [开发计划第 29–30 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 上一阶段：修复实际位置跨越栅格边界后“仍安全但路由无起点，只能 WAIT”的问题。保留整格安全与 1 m 净距，增加经连续检查的短连接。两组各 60 秒 Isaac 实飞复现：旧组 23 秒仅 WAIT 可选，恢复组从同一故障位置在 9.4 秒内完成目标；119 项回归、602 帧传感器审核、31 项成对验收通过。实测进展奖励已接通并通过单独门控；原计划 1024 步奖励对照因上述故障中止于 431/417 个 transition，不能据此判断 PPO 提升。下一步双方开启修复后重做对照。详见 [开发计划第 25 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 上一阶段：完成保持地图与行为一致的批量深度融合优化。3832 帧历史真实深度回放和 110 项回归通过；两次 48 秒原生闭环的策略输入、动作、地图及任务指标与旧版完全一致。默认相机和安全限制未改，本轮没有重新训练或宣称探索能力提高。详见 [开发计划第 24 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-07 前一阶段：建立保留默认相机的近距房间补盲课程，完成 256 步真实 PPO 训练和训练前后/保留布局对照。4/6 个训练回合出现新通行格，严格目标格内到达 0 次，按既有位姿容差完成 1 个新格位姿目标。训练房间评估新增通行格 0 → 0，平移房间 0 → 0；尚不作为树林、出区或多机成功证据。详见 [开发计划第 23 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-06 上一阶段：执行反馈 v3 已接入并完成两组 128 步 PPO 训练及各自训练前/后 48 秒 Isaac 评估。四组都未新增通行格；两组训练均只有 21 次新目标选择且没有通道推进样本，因此下一步转向短程课程，而非直接扩规模。84 项回归、五次原生运行和 2466 帧传感器审核通过。默认相机未改，90° 宽视场仅为独立实验条件。详见 [开发计划第 22 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-06 上一阶段：发现原候选池排除了已实飞有效的五个互补视点；独立空间均衡候选方案保住 5/5，并在与 PPO 相同的候选接口中完成 43 秒、6 个目标的真实补盲与新格进入。两组 ±0.2 m 布局扰动也复现，62 项回归与四次原生验收通过。但 40 秒普通规则对照仍未打开通道，新增体素 1630 → 1039，故新方案仅保留实验配置；本轮没有 PPO 更新，默认相机仍未更改。详见 [开发计划第 21 节](training/EXPLORATION_V3_PLAN.md)。

2026-10-06 此前定位：原相机视场约 58°×34.6°，5 m 量程下多数方向缺测。仅在独立实验中改为 90°×58.7° 后，配合五个互补视点，已通过真实飞行验证“补盲 → 新通行格开放 → 实际进入”，可达格 32 → 34 → 36，最小净距 1.667 m；仍未出起飞区，也未训练 PPO。默认相机保持原视场，最终型号/视场/安装角待用户确认。详见 [开发计划第 20 节](training/EXPLORATION_V3_PLAN.md)，证据目录 `training/runs/exploration_v3/viewpoint_audit_20261006_j3n9ZZ/`。

交接日期：2026-09-30；训练调试更新：2026-10-02；方案/相机配置更新：2026-10-06。项目是 **RACER-main**，不是旁边的 FUEL-main 或原始 NavRL 项目。
此文档用于把开发、训练、评估统一迁移到 Ubuntu；不要求重新安装一个训练环境。

## 1. 接手后先知道这五件事

2026-10-06：用户再次确认方案一——PPO 决定具体观测位姿，规则负责分区/支援、候选可行性和路径/轨迹执行，全部训练与仿真使用 Isaac Sim，不直接搬用 RACER 的 ROS 实现。当前 exploration_v3 的相机量程已在 `training/configs/isaac_single.yaml` 改为 **0.2～5 m**，渲染、建图和候选预测共用该配置。历史 ROS/navigation_v2 合同、模型和实验快照保留原条件；后续比较需使用新量程重新采集。

此前深度采样修复的证据在 `training/runs/exploration_v3/depth_evidence_20261006_h2UfLB/`：最终 121 帧的位姿/投影/融合审核通过，但 102 帧无有效深度，责任区新增信息为 0。规则选点通过 PPO 共用接口完成复测，没有新的学习成果。以下历史单帧渲染运行的地图/信息奖励统计需在修正后的采样配置下重新验证，不能继续作为当前几何投影正确的证据。

1. **当前路线已更新为 exploration_v3**：规则分区/支援调度，PPO 选择任务内候选观测位姿，保守 A* 提供路径，
   借鉴 RACER 的局部轨迹和机间约束，在 Python/Isaac 原生实现；当前不用 ROS。
   每架机独立决策、通信共享地图和意图；用户参数已记录在
   `training/configs/exploration_v3_vehicle.yaml`；机间外缘净距于 2026-10-07 从 2 m 改为 1 m，
   保守中心间距基准 1.687386 m；每架加 0.15 m 跟踪留量后为 1.987386 m。
   用户最新确认训练和实际运行均保留规则分区与完成后支援，取代此前不预分区的设想。
   单机任务区输入、区域计分和诊断任务切换已实现；多机通信、完成判定与自动支援尚未实现。
   详见 [EXPLORATION_V3_PLAN.md](training/EXPLORATION_V3_PLAN.md) 第 15～17 节。
   以下 navigation_v2 的速度 PPO 配置和实验作为历史诊断保留，不再是当前主线。
2. 当前单机已接通真实深度 → 候选位姿 → A* → 原生 B-spline → 120 Hz 跟踪 → 建图。
   整格几何阶段 **115 项相关 CPU 测试通过**。整格欧氏安全模式已实现，保持 1 m 障碍外缘净距及 0.15 m 跟踪留量；
   对同一真实末地图，新增 30 个可达端点全部通过独立连续轨迹认证，旧立方模式保持可用。
   120 s 树木/房屋原生对照：约 38.05 s 完成外部目标、区外连续 7.958 s，最远 3.017 m；
   15 个完成目标、10017 个新增体素，0 规划拒绝。安全/动力学/时序通过，保守最小净距 1.468 m，
   最大加速度 1.227 m/s²；**持续探索仍未通过** 10 s / 5 m 门槛，退出码 2，原生关闭正常。
   执行器现会在地图版本更新后、下一物理步前复查轨迹。隔离的原生地图失效测试退出 0：
   以 0.155 m/s 飞行时注入规划地图变化，及时撤销旧参考并认证制动，约 1 s 后降到 0.056 m/s。
   这是低速合成地图故障验收，不是真实动态障碍感知或全速度范围制动验收。
   上轮观测记忆仍为可选实验、不设默认；上下缺口占比已拆分，不能等同为水平探索的必要补盲条件。
   **现已接通责任区条件 Transformer PPO v2**：固定任务块、区域/候选输入、实际信息归属与同回合去重。
   最新实际 32 个训练决策、2 轮更新、checkpoint 回载后 16 个评估决策完成，原生退出 0；
   84 项相关 CPU 检查、24 项原生检查与 30 项独立审核通过，旧 v1 模型回载输出仍完全一致。
   评估第 8 秒按诊断配置将东侧任务切到西侧，地图/时钟/计分记录保留；**这不是完成后自动支援**。
   共完成 2 个观测位姿目标，最小保守净距 1.665 m、最大加速度 1.291 m/s²，三次 WAIT 均安全停止。
   **三个短回合仍未离开起飞先验区，最远约 1.49 m，只从区外观察到了部分责任区信息。**
   **后续 90 秒规则／未训练网络／PPO 同条件对照已完成**：三组均退出 0、起始输入一致，
   29 项 CPU 测试、每组 22 项独立审核通过，但均未出起飞区（最远 1.857／1.922／1.484 m）。
   三组全程都未获得区外候选。规则末地图仍缺 32 个水平扩展支持格；另一次固定四视点扫视实际补到参考格中的 8 个，
   但未打开安全通道。可见性预测与真实观测仍需逐射线核查，不能归因为 PPO 不行或整个场景不可探索。
   2026-10-06 已完成新量程逐帧证据采集，修正无信息观测等待、单帧渲染导致的采样位姿延迟及 fy 投影差异。当前每次采集至少两次纯渲染，fx=fy=577.296；83 项相关测试与 24 秒候选接口复测通过，但仍未出起飞区。下一步用同一相机与安全约束建立可持续获取真实信息的 Isaac 课程，再做 PPO 对照与扩展；详见计划第 19 节。
   本轮新证据在 `training/runs/exploration_v3/region_comparison_20261002/`，详见计划第 17 节。
   最新观测构建墙钟 p95 约 3.55 s；完整持续探索、原生多机与通信仍未完成。
   后续双机必须共用物理时钟，不能复制单机 step 各自推进物理。详见计划第 16 节；
   前次短训接口证据在 `training/runs/exploration_v3/region_ppo_smoke_20261002/`。
   此前按旧 2 m 机间外缘净距估算的 3 m 中心间距、约 12×12 m 起飞空间可作为宽松布局保留；
   新净距下按 4×4、2 m 中心间距和障碍留量估算，约 9×9 m 只是静态几何下限，尚未验证同时起飞或扩大单机先验。
   详见计划第 13 节及[最新验证清单](training/runs/exploration_v3/s2_clearance_verification_20261002.json)。
3. GUI 快速下坠问题修改后，用户已反馈三模式物理一致性、悬停和连续 reset 验收通过。
   不能把这些通过记录理解为 PPO 已学会导航。
4. 已修复旋翼碰撞漏检和接触冲量/力单位错误，相关 70 项测试、5 项原生物理回归及
   20/20 生命周期验证通过。旧碰撞率可能低估真实接触，训练仍未学会 open_target。
   此前 contactfix_fqUMIX 续训评估仍 0/2 成功，最近距离退步到 1.478 m；
   保留 25600 步模型作为基线，航向奖励仍默认关闭。六目标诊断控制器审计 6/6 成功，
   近目标随机课程与独立评估已实现并完成对照：两组各新增 8192 步，评估均 1/13 成功，
   随机组碰撞 7 次、固定组 1 次；暂不采用该随机配置，不晋级。目标响应诊断也已完成：
   9 个飞行回合无成功；改变目标方向时动作响应很弱，critic 无法区分不同目标 yaw。
   23 维位姿价值状态及同预算对照已完成：两种评估均从 0/13 到 1/13，但原目标和迁移目标仍失败。
   从零最小学习验收也已完成：各 8192 步，转向确定性/采样 0/2、1/2；水平两种均 0/4。
   仍不晋级；旧速度 PPO 调试暂停，当前优先接通 exploration_v3 单机建图与位姿执行。详见 training/NAVIGATION_V2.md
   最新路线复核及本文件 6.0。第 3 节旧评估数据保留为历史。
5. **整目录替换不等于必须编译整个项目。** Python/YAML 不需要编译；可能需要修复的是
   TensorDict/TorchRL 的 Linux 扩展、editable 安装路径，以及被覆盖的实验文件。

建议先阅读 exploration_v3 计划；第 4/5 节用于保护现场和处理环境，第 6 节旧训练命令仅供复现。
以后以 Ubuntu 上这一份源码为主，不再用 Mac 整文件夹覆盖训练目录。

## 2. navigation_v2 历史结构与实现边界

目标数据流：

~~~text
深度占据建图 → frontier / 区域任务 → 规则选择局部目标位置和 yaw
                                           ↓
深度图 + 自身状态 + 当前目标 + 邻机信息 → 共享 CNN + GRU actor
                                           ↓
                                vx、vy、vz、yaw_rate
                                           ↓
                                Lee 飞控跟踪 + 无人机动力学
~~~

上图的真实建图/frontier/多机部分属于后续工作。当前 Isaac 使用固定或课程采样的局部目标，通过同一个
LocalGoal 接口提供目标。规则选点器已可独立测试，但尚未由真实在线地图供给候选。

### 已实现

- navigation_v2：actor 输入 depth、ego、target、neighbors；输出 [环境数, 机数, 4]。
  已删除候选选择、目标位置残差、yaw 残差分支；保留 GRU 和共享参数设计。
- hybrid_v1：旧九维策略只保留评估/导出兼容路径，不允许当作 v2 恢复训练。
  checkpoint 写入 policy_spec；不能静默混载不同结构。
- 每动作固定 6 次“控制器更新 → 推力施加 → step(render=False)”。
  相机渲染独立、GUI 叠加图不推进物理；实际回调审计计数，reset 同步另计。
- 规则筛选：任务区内、已知自由空间、通过膨胀安全检查、已知连通、局部半径不超过 8 m；
  以“预计增益 / 到达与转向时间”排序，同分按稳定 ID；飞行期间锁定目标，失败冷却 10 s。
  无有效候选明确返回等待，不伪造候选，也不宣布探索完成。
- 目标切换在动作边界完成，清理距离进展与停滞基准，不清空 GRU；回合 reset 才清记忆。
- 位置到达、导航姿态达标、地图观测完成分别统计。当前新深度帧被处理不等于地图融合；
  没有真实地图时 observation_completed 恒为 false，coverage_available=false。
- 深度、轨迹、目标、状态、时序、推力、奖励分项可记录到 JSON/JSONL；
  GUI 可画场景与轨迹，离线可画诊断图。场景真值或视锥绘图不是“已探索地图”。
- 几何坐标变换已从重型 utils 拆到轻量模块；wall teacher 不应因导入坐标变换而强制加载
  wandb/录像依赖。

### 代码入口（路径相对于 RACER-main）

| 路径 | 用途 |
|---|---|
| training/NAVIGATION_V2.md | 当前训练、物理验收与课程入口，优先于旧方案 |
| training/training/racer_rmappo/model.py、policy_contract.py | 四维策略与版本合同 |
| training/training/racer_rmappo/trainer.py、storage.py | PPO、rollout、保存/恢复与指标 |
| training/training/racer_rmappo/isaac_single_env.py、physics_timing.py | 动力学、控制、真实时序审计 |
| training/training/racer_rmappo/d455m_sensor.py | 固定机载深度相机 |
| training/training/racer_rmappo/isaac_single_backend.py、rule_goals.py | 目标、奖励、终止与规则选点接口 |
| training/training/racer_rmappo/eval_visualization.py、isaac_runtime.py | 轨迹/绘图与 Isaac 关闭流程 |
| training/training/scripts/train_isaac_single_ppo.py、eval_isaac_single_ppo.py | 当前原生训练/评估入口 |
| training/training/scripts/diagnose_isaac_timing.py | headless / GUI / GUI 叠加对照 |
| training/training/scripts/diagnose_isaac_navigation_lifecycle.py | 确定性导航与连续 reset 验收 |
| training/training/scripts/plot_isaac_eval_trace.py | JSONL 离线画图 |
| training/configs/isaac_single.yaml | 当前物理、相机、固定课程场景 |
| swarm_exploration/exploration_manager/config/rmappo_d455m_16.yaml | 策略/奖励/课程配置，Python 直接读取 |

最后一个配置虽然位于历史 ROS 目录，仍是 Python 训练的依赖，迁移时不要漏掉。
旧 train.py / env.py 是另一套 LiDAR 任务，不能拿来替代上述入口。
通用 train_rmappo.py 用于 smoke；原生 Isaac 要用专用入口管理 SimulationApp 生命周期。

### 关键参数

| 项目 | 当前值/含义 |
|---|---|
| 最终任务 | 16 机、150×150×5 m；尚未实现最终多机 backend |
| 当前物理课程 | 1 机、30×30×5 m；出生点 [0,0,1.5]，飞行高度范围 0.5～4.5 m |
| 无人机 | Hummingbird，真实六自由度动力学；PPO 是四维命令接口，不是四自由度刚体 |
| 频率 | 物理 120 Hz、控制 20 Hz，每动作 6 子步/0.05 s |
| 命令限幅 | 前向 2、后向 0.5、侧向 0.8、竖直 0.5 m/s；速度范数 ≤2 m/s；yaw rate ≤1 rad/s |
| 实际速度 | 单独测量并统计超限，不直接裁剪物理状态冒充限速 |
| 深度相机 | 固定在机身上、随无人机姿态转动，无云台；输入 640×360，actor 用 3 帧 64×40 inverse-depth |
| 深度范围 | navigation_v2 历史实验为 0.9～20 m；当前 Isaac 配置已于 2026-10-06 改为 0.2～5 m |
| 相机标定 | 当前模拟内参不是已完成的真实相机标定，后续需核对 |
| 地图/膨胀 | 目标占据体素 0.5 m，障碍膨胀 0.5 m；当前真实建图未接入 |
| 到达 | 位置 ≤0.5 m；姿态还要求 yaw 误差 ≤0.25 rad、倾斜 ≤0.20 rad |
| 停滞 | 当前约 3 s 窗口位移小于 0.25 m，可触发课程结束 |
| PPO | 学习率 3e-4，gamma 0.99，GAE lambda 0.95，clip 0.2，rollout 256 步，GRU 256 |
| 奖励 | 距离进展、到达、碰撞/越界、近障、平滑、时间、停滞等；v2 探索/候选增益奖励关闭 |

当前地图是固定测试几何体，不是随机城市/树林：
contact_wall 中心 [4,0,1.5]、尺寸 [1,3,3]；
box_west 中心 [-4,-2.5,1.25]、尺寸 [2,2,2.5]；
wall_north 中心 [0,6,1.5]、尺寸 [6,0.8,3]。
open_target=[2,-2,1.8]；wall_edge=[5,-3.5,1.8]；wall_avoidance=[6,0,1.5]。
这些固定点用于训练局部能力，不表示当前已经运行 frontier 探索。

## 3. 已有验收证据与尚未解决的问题

以下 Ubuntu 结果来自用户提供的终端/报告，不是 Mac 本地执行的 GPU 测试；
替换过代码或二进制后，需确认版本一致，不能直接继承旧 PASS。

| 验证/实验 | 已知结果 | 能证明什么 |
|---|---|---|
| 本地五组 CPU 单测 | 52 passed；另完成 smoke 保存/加载/导出 | 软件合同可运行，不证明物理/避障能力 |
| 三模式物理一致性 | 用户反馈全部通过；比较报告位置/速度差为 0、timing_equal=true | 此测试配置下 GUI/渲染未额外推进物理 |
| 悬停/固定动作 | 30 s 悬停、10 s 固定序列；每动作物理/控制/推力均 6 次，时间约 0.05 s | 已测试动作链稳定 |
| 20 回合 lifecycle | 确定性控制器 20/20 成功，无碰撞/越界/reset 失败 | reset 与控制链工作，不是 PPO 成功率 |
| 旧九维模型复测 | 600 步，2 回合超时，不再快速高度越界；最近目标约 0.617 m | 原先“约 0.6 s 下坠”在此复测中未重现，旧策略仍未达标 |
| 新 v2 短评估 | 600 步，4 个完整回合均停滞；另有未完成回合；成功率 0 | 程序/物理可运行，但导航未学会 |
| 最近一次 1024 步训练命令 | FileExistsError：输出目录已有 checkpoint | 此次没有产生新的 PPO 更新 |
| 2026-10-13 epoch4 工程基线 | 三布局均 499/500；进入责任区，零规划拒绝/安全接管 | 当前使用 epoch=4，但尚未达到严格 500/500 稳定完成 |
| 重复零进展位姿冷却 | 正常 epoch4 的120动作完全不变；故障 epoch6 路径14.762→47.660 m、新体素4676→7882、470→477/500 | 冷却能打断已测重复选点，不能替代末端稳定观测或证明泛化 |
| 稳定地图分类＋完成v2 | 同一epoch4权重在布局17/41/73分别104/78/100决策完成500/500，标签稳定2.4/2.2/2.4s，零规划失败/安全接管 | 证明三套20m小任务布局严格收尾；新增训练0步，不证明150m/16机或学习提升 |

新 v2 短评估来源：用户提供的 short_eval.json、short.trace.jsonl。主要数值：

- 平均速度约 0.140 m/s、峰值约 0.272 m/s；最近目标距离约 2.524 m。
- 高度约 1.500～1.540 m，没有此前的快速下坠；参考与实际高度最大误差约 0.0083 m。
- 无碰撞/越界，但 4 个完整回合均在约 6.95 s 停滞终止，不能用零碰撞宣称避障有效。
- 600 动作对应 3600 动作物理步；36 个 reset 同步步另计，总实际物理时间约 30.3 s；
  render 额外物理步为 0。该轨迹近障奖励项均为 0，尚无“近障惩罚太强导致不动”的证据。
- 被评估文件确认为 navigation_v2，但仍需读取 checkpoint 的 backend、scenario、
  agent_transitions，不能仅凭文件夹名假定它完成了本次 Isaac 训练。

仍需保留和排查：

- Direct GPU 的 setGlobalPose 报错：reset 实测通过不等于这条报错已经彻底消除。
- TorchRL C++ 扩展加载警告：当前 PPO 使用自己的 rollout storage，部分测试可能不受影响；
  这不代表所有 TorchRL 功能兼容。TensorDict 扩展缺失会阻断相应依赖导入。
- 原生关闭阶段的 Vulkan/插件资源告警仍存在。检查正常关闭标记与退出码；不要隐藏错误。
  当前 hard_exit_after_shutdown 是原生 close 返回之后跳过 Python 析构，不是绕过 native close。
- 普通终端与 Isaac 启动后的 PyTorch 可能不是同一套，见下一节。
- smoke 部分速度/距离等指标为未提供字段的默认 0，覆盖率也不能当真实探索成绩。
- 当前高层决策保持 1 Hz；`repeated_zero_progress_cooldown_v2` 只暂时屏蔽两次实际零进展的
  相同任务位姿，剩余动作仍由 PPO 选择。不要把它描述成规则替代 PPO。
- 当前 epoch4 选择与冷却证据在 `training/runs/exploration_v3/epoch4_working_baseline_20261013/`；
  先读 `selection.json`、`closed_loop_review.json` 和 `stable_completion_review.json`。近地分类与
  稳定观测已完成三布局验证；下一项是显式训练合同迁移与有限续训，不同时改奖励、决策频率
  和训练预算。
- 失败训练入口可能已写入 resolved_*.json，再遇到已有 checkpoint 才退出；
  因而这类 JSON 不能单独证明旧模型的训练来源，以 checkpoint 内嵌信息及对应日志为准。

优先保留：旧/新 checkpoint、metrics.jsonl、resolved_*.json、timing_v2 的三模式/比较/
lifecycle 报告、旧模型对照轨迹、新模型 short_eval.json 和 short.trace.jsonl。
Mac 上的 Downloads/short_eval.json 与 short.trace.jsonl 是报告副本，不是模型权重。

## 4. 迁移与现场保护

### 4.1 固定 Ubuntu 路径和环境

用户在 Ubuntu 接手后更正：当前 Conda 环境名称为 **NavRL_lxc**，本页先前的 NavRL 记录有误。
普通 NavRL_lxc Python 实测为 torch 2.2.2+cu118，TensorDict/TorchRL 来自本仓库且扩展可导入；
Isaac 启动后的探针报告为 torch 2.0.1+cu118，仍有 TorchRL 扩展警告，两种运行时应分别核对。

~~~bash
conda activate NavRL_lxc
export RACER_REPO=/home/lww4090/racer_ws/src/RACER-main
export ISAACSIM_PATH=/home/lww4090/isaac_sim-2023.1.0-hotfix.1
cd "$RACER_REPO/training"
~~~

在新终端激活一次即可。不要把 source setup_conda_env.sh 放进全局 .bashrc；
若已有 Conda activate hook 自动加载 Isaac，也不要在同一终端反复叠加 source。
包管理/纯 CPU 检查使用下面的 env -u 隔离 Python 路径；原生运行才加载 Isaac 环境。
此前机器信息是 Ubuntu 24.04.4 / x86_64 / RTX 4090 24 GB / driver 580.173.02，
这是使用记录，不是 Isaac 2023.1 的官方兼容认证。

### 4.2 先备份，再替换或重建

以下备份命令在 Ubuntu 执行。先确认磁盘空间，尤其 runs 和第三方目录可能很大。

~~~bash
du -sh "$RACER_REPO"
df -h /home/lww4090
HANDOFF_BACKUP=$(mktemp -d /home/lww4090/racer_handoff_XXXXXX)
printf '备份目录：%s\n' "$HANDOFF_BACKUP"
tar -czf "$HANDOFF_BACKUP/RACER-main.before_rebuild.tar.gz" \
  -C /home/lww4090/racer_ws/src RACER-main
env -u PYTHONPATH -u PYTHONHOME \
  /home/lww4090/anaconda3/bin/python -I -m conda list --explicit -n NavRL_lxc \
  > "$HANDOFF_BACKUP/conda_explicit.txt"
env -u PYTHONPATH -u PYTHONHOME python -m pip freeze \
  > "$HANDOFF_BACKUP/pip_freeze.txt"
git -C "$RACER_REPO" status --short
git -C "$RACER_REPO" rev-parse HEAD
~~~

每条确认成功再继续。conda explicit 与 pip freeze 是环境清单，不是完整、可移植的环境镜像；
editable 源码、编译器、Isaac 本体也要保留。若依赖实际位于 /home/lww4090/NavRL/isaac-training，
该目录不在上面的 RACER 压缩包中，也应单独备份，不要当冗余旧工程删除。

如果已经整目录覆盖过，上述操作只能备份“覆盖后的现场”：
丢失的 checkpoint 要从原备份、旧目录或回收站恢复，编译不能恢复权重。
不要从 Mac 搬运整个 Conda 环境、venv 或编好的 .so/.dylib 作为 Linux 环境。

### 4.3 确认没有把新源码换回旧版

本次交接前本地基线 commit 为 7a5fb21；Ubuntu 不必机械匹配这个短 hash，
但要确认实际包含以下功能，而不是只看目录名。

~~~bash
cd "$RACER_REPO/training"
ls training/racer_rmappo/policy_contract.py \
   training/racer_rmappo/rule_goals.py \
   training/racer_rmappo/physics_timing.py \
   training/scripts/diagnose_isaac_timing.py
rg -n 'navigation_v2|hybrid_v1' training/racer_rmappo/policy_contract.py
rg -n 'step\(render=False\)' training/racer_rmappo/isaac_single_env.py
~~~

若文件/新版本缺失，先同步正确源码；重新编译旧代码不会产生新功能。
如果 Ubuntu 没有 rg，可用 grep 查看对应文件；不要因此重装训练环境。

后续建议用 Git 管理源码和配置，在 Ubuntu 本机或远程 IDE 中开发；
实验输出使用独立目录，并在替换源码前备份。不要自动删除 runs、已编译 third_party、
已验证的环境或外部依赖目录。历史文档与本页冲突时，以本页和 NAVIGATION_V2.md 为准。

## 5. 整个文件夹替换后，究竟如何“编译”

### 5.1 先判断类型

| 变化/报错 | 应做什么 |
|---|---|
| 只改 .py/.yaml/.md | 不编译 ROS；重启 Python，执行对应测试 |
| No module named pytest/wandb 等 | 属于 Python 依赖/导入问题，不是 C++ 源码未编译 |
| No module named tensordict._tensordict | 查扩展是否丢失、是否导入错目录；可能需要重建 |
| torchrl._torchrl 缺失或 undefined symbol | 查 PyTorch/ABI/编译版本及导入路径，不能只重复 pip install |
| 导入路径仍指向旧项目 | editable 安装可能仍绑定旧目录；先确认是否有意复用 |
| FileExistsError: output already has a checkpoint | 模型输出保护；指定 --resume 路径或新输出目录，不是编译错误 |

**不要直接重跑 training/setup.sh。** 该脚本面向初始安装，会创建 NavRL_lxc、安装大量依赖、
操作 Orbit 链接/激活 hook 并重新安装 TensorDict；不适合修复已验证的 NavRL_lxc。

### 5.2 记录普通 Python 的依赖来源

在第 4.1 节的环境中执行，只读检查：

~~~bash
env -u PYTHONPATH -u PYTHONHOME python - <<'PY'
import importlib
import sys
import sysconfig
print("PYTHON", sys.executable, sys.version)
print("SOABI", sysconfig.get_config_var("SOABI"))
for name in ("numpy", "torch", "tensordict", "tensordict._tensordict",
             "torchrl", "torchrl._torchrl"):
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "-"), getattr(module, "__file__", "-"))
    except Exception as error:
        print(name, "IMPORT_FAILED", repr(error))
PY
~~~

过去的普通终端曾加载 torch 2.11.0+cu130；Isaac 日志则曾加载 Kit 的 torch 2.0.1+cu118。
这些不是当前 NavRL_lxc 的最终锁定版本，必须现场核对。清除 PYTHONPATH 不会自动清除 editable
安装的 .pth 映射，所以还要看 __file__；出现旧目录不一定损坏，但不能假定正在使用新源码。

### 5.3 再检查真正的 Isaac 运行时

只 source 并 import torch 还不够；下列命令先创建 SimulationApp，再导入训练依赖。
这是短环境检查，不执行 PPO。日志较多，可保存终端输出，重点找 ISAAC_IMPORTS 行。

~~~bash
source "$ISAACSIM_PATH/setup_conda_env.sh"
python -u - <<'PY'
import importlib
import json
import sys
import sysconfig
from pathlib import Path
from omni.isaac.kit import SimulationApp

app = SimulationApp({"headless": True, "fast_shutdown": False})
exit_code = 0
report = {"python": sys.executable, "python_version": sys.version,
          "soabi": sysconfig.get_config_var("SOABI"), "modules": {}}
try:
    for name in ("numpy", "torch", "tensordict", "tensordict._tensordict",
                 "torchrl", "torchrl._torchrl"):
        try:
            module = importlib.import_module(name)
            report["modules"][name] = {
                "version": getattr(module, "__version__", None),
                "path": getattr(module, "__file__", None)}
        except Exception as error:
            report["modules"][name] = {"error": repr(error)}
            if name != "torchrl._torchrl":
                exit_code = 1
    print("ISAAC_IMPORTS=" + json.dumps(report, ensure_ascii=False), flush=True)
finally:
    sys.path.insert(0, str(Path.cwd() / "training" / "racer_rmappo"))
    from isaac_runtime import close_simulation_app_safely
    close_simulation_app_safely(app, hard_exit_after_shutdown=True,
                               process_exit_code=exit_code)
PY
echo $?
~~~

这里只把 _torchrl 作为单列可选检查，因此退出码 0 不代表它也加载成功，仍需读 modules 的 error。
先启动 SimulationApp 再导入 torch 的顺序不可颠倒。

**当前实际决策：**

- 关键导入与现有 Isaac 探针均通过：无需重编译，不因“替换过文件夹”强制重装。
- 普通 Python 与 Isaac 的 torch/Python ABI 不同：先停止重建，保存两份导入结果，
  确认究竟哪一套运行时提供依赖。不要把同一源码目录中的 .so 在两个 torch 版本之间反复覆盖。
  如后续确需两套环境，应使用分离的构建产物/安装环境。
- 本仓库 TensorDict/TorchRL 0.4.0 的 setup.py 声明 torch>=2.1.0，
  而过去 Kit 实际使用 2.0.1；这是明确的兼容性待确认项。不能承诺“重编一下即可”，
  更不能为满足声明直接升级 Isaac 内置 torch、NumPy 或驱动。

### 5.4 仅在构建与目标运行时匹配后重建

以下是**有条件的恢复命令，不是当前必须全部执行的步骤**：
已备份；确认使用正确源码；普通构建 Python 与目标运行时兼容；缺失/不匹配的确是本地扩展。
如果上节仍是 torch 2.11 与 Kit 2.0.1 两套运行时，先解决兼容方案，不执行这段。

使用 NavRL_lxc 的构建 Python，先 TensorDict，再 TorchRL。已有 setuptools、wheel、编译器等；
若缺构建依赖，按实际错误补齐，不批量升级环境。每一步退出码为 0 才继续。

~~~bash
cd "$RACER_REPO/training/third_party/tensordict"
env -u PYTHONPATH -u PYTHONHOME MAX_JOBS=4 \
  python setup.py build_ext --inplace --force
env -u PYTHONPATH -u PYTHONHOME MAX_JOBS=4 \
  python -m pip install --no-deps --no-build-isolation --no-cache-dir -e .

cd "$RACER_REPO/training/third_party/rl"
env -u PYTHONPATH -u PYTHONHOME MAX_JOBS=4 \
  python setup.py build_ext --inplace --force
env -u PYTHONPATH -u PYTHONHOME MAX_JOBS=4 \
  python -m pip install --no-deps --no-build-isolation --no-cache-dir -e .

cd "$RACER_REPO/training"
~~~

这里沿用仓库的 C++ 扩展构建入口，--force 避免直接复用迁移来的旧编译目标。
--no-deps 避免 pip 自动拉取/升级 torch；--no-build-isolation 要求当前环境已具备构建依赖；
它们**不保证** ABI 或旧版 API 兼容。[pip 参数说明](https://pip.pypa.io/en/stable/cli/pip_install/)、
[PyTorch C++ 扩展说明](https://docs.pytorch.org/docs/stable/cpp_extension.html)。

若出现 undefined symbol、C++ API 编译错误、NumPy ABI 错误，停在第一处失败，
保留完整日志及两份运行时清单，勿反复卸载重装。整个 RACER 工程不需要 catkin_make；
当前专用脚本也不要求无条件重建整个 Orbit、OmniDrones 或 ROS 工程。

### 5.5 替换/重建后最小验证

先重复 5.2/5.3 确认扩展与路径，再运行轻量单测：

~~~bash
cd "$RACER_REPO/training"
env -u PYTHONPATH -u PYTHONHOME python -m pytest -q \
  training/tests/test_navigation_v2.py \
  training/tests/test_isaac_single_backend.py \
  training/tests/test_isaac_single_probe.py \
  training/tests/test_racer_rmappo.py \
  training/tests/test_eval_visualization.py
~~~

本次整目录替换或更改了运行时依赖，按 NAVIGATION_V2.md 再跑三模式时序、完整探针、
20 次 lifecycle；输出到新的 recovery 目录，不覆盖旧验收 JSON。
纯文档更新不需要再跑 GPU 测试。任何一次 PASS 都需同时保存命令、配置、版本、退出码。

## 6. Ubuntu 接手后的第一项开发/训练任务

### 6.0 navigation_v2 结论与历史命令示例

当前主线已改为 [exploration_v3](training/EXPLORATION_V3_PLAN.md)，不再执行下面建议的 actor 表征对照。

`training/runs/isaac_navigation_v2/contactfix_fqUMIX` 已正常完成：追加 2560 步，训练
13 个完整回合无成功（8 停滞、5 超时）；原目标评估 0/2 成功、最近 1.478 m，基线为
0.331 m。本轮没有碰撞回合；新模型不晋级。6.2 的固定目标续训示例不要原样反复执行。

同环境、同奖励、同到达条件下，独立诊断比例控制器完成六种目标（6/6、零碰撞/越界），
原目标 3.25 s 完成。这只验证任务可达，不是 PPO 成功。完整证据与有预算上限的下一轮
对照方案见该输出目录的 `strategy_audit/summary.json`。可复现的近距离随机目标课程及
独立评估入口现已实现，88 项相关测试及原生短训练/恢复验证通过。对照已完成，目录为
`training/runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp`：固定组训练 2/41 成功，随机组
8/45 成功；相同 13 目标评估均只在 near_4 成功，随机组碰撞 7 次、固定组 1 次。结果不支持
采用当前随机课程配置；不晋级、不自动延长。先读 comparison.json 和 decision.json。
匹配观测诊断已完成，目录 `training/runs/isaac_navigation_v2/policy_response_20261001`：
9 个完整回合（3 确定性 + 6 采样）均失败，进程退出 0、物理时序有效。对共同起飞观测
只改变目标方向，三模型前向/侧向指令峰峰变化均小于 0.01 m/s；确认动作目标响应弱。
在真实近目标状态改变目标 yaw，可改变联合到达条件，但 13 维 critic 输入完全相同。
随机动作平均物理指令还可能与确定性指令异号；这不是实际速度，也不是失败根因的证明。
位姿价值输入 pose_v2（23 维）及旧检查点显式迁移已实现，100 项测试、真实 Isaac 迁移
等价与短训练/恢复已通过。critic_pose_ab_20261001 对照已完成：每组追加 8192 步，
仅 critic 信息不同，actor、奖励、阈值、目标分布组间一致。初次更新前 47 项采样统计相同。
训练成功为旧组 4/42、新组 8/43，碰撞 6/3；确定性和采样评估分别都是旧组 0/13、新组
1/13，评估碰撞分别都是旧组 1 次、新组 0 次。6 个原生任务退出 0，52 个评估回合时序有效。
新组确定性仅 near_4 成功，采样仅 near_5 成功；原目标及全部迁移目标仍失败。修复保留
为显式可选能力，默认模型不换、不晋级、不原样延长。这是小幅筛选改善，不是学会导航。
从零初始化的最小学习验收现已完成，目录 `minimal_learning_20261001`：两项各 8192 步，
训练前权重完全相同，使用 pose_v2，保留四维动作与原联合阈值。转向训练 10/42 成功，
最终确定性 0/2、采样 1/2（仅正方向）；水平训练 1/58 成功，最终两种执行均 0/4。
水平训练前采样原本已 1/4 成功，因此本次没有扩大成功范围。104 项相关测试通过，
2 个原生进程正常退出，24 个评估回合完整、时序有效。固定实测观测仅替换目标，水平
对应轴指令变化仍小于 0.001 m/s，转向两个目标的指令仍同为正方向。两项均未通过
学习筛选，预算没有延长、默认模型不换。下一项优先做 actor 目标表征/融合的受控对照，
尚未实现；保留探索与动作映射差异为后续候选，不能把有限预算失败当作唯一根因证明。
先读该目录的 decision.json、verification.json 和 NAVIGATION_V2.md 最新诊断节。
不要为了通过而放宽联合到达阈值。

### 6.1 先查现有模型，不要直接开始 16 机训练

只加载自己可信的 checkpoint。下面命令在 training 工作目录运行：

~~~bash
env -u PYTHONPATH -u PYTHONHOME python - <<'PY'
import torch
path = "runs/isaac_navigation_v2/open/checkpoint_final.pt"
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
training = checkpoint.get("config", {}).get("training", {})
print("checkpoint:", path)
print("policy_spec:", checkpoint.get("policy_spec"))
print("agent_transitions:", checkpoint.get("agent_transitions"))
print("update_index:", checkpoint.get("update_index"))
print("backend:", training.get("backend"))
print("isaac_scenario:", training.get("isaac_scenario"))
PY
tail -n 5 runs/isaac_navigation_v2/open/metrics.jsonl
~~~

- navigation_v2 + backend=isaac + open_target：可在验证恢复成功后续训。
- hybrid_v1：只留作对照，不作为新训练起点。
- backend=smoke 或来源无法核实：不要当作已有 Isaac 训练成果；保留原文件并开新实验。
- 文件不存在：先找备份；不得把另一个同名 checkpoint 当作同一模型。
- 如 torch.load 本身报错，先检查软件/文件完整性，不因为目录冲突而删除权重。

### 6.2 续训或重新短训，二选一

只有确认现有四维模型来自 Isaac open_target 时，才采用下面的续训分支。
示例目标 20000 必须大于模型已保存的 agent_transitions；若已有更多步，应相应增大。

~~~bash
python -u training/scripts/train_isaac_single_ppo.py \
  --scenario open_target --headless --total-steps 20000 \
  --resume runs/isaac_navigation_v2/open/checkpoint_final.pt \
  --output runs/isaac_navigation_v2/open_continue
~~~

若模型丢失、来源不明或只是 smoke 模型，从新目录做 1024 步链路检查：

~~~bash
python -u training/scripts/train_isaac_single_ppo.py \
  --scenario open_target --headless --total-steps 1024 \
  --output runs/isaac_navigation_v2/open_fresh_ubuntu
~~~

以上两个输出目录若已存在实验，不覆盖它们，换一个新名字。
--resume 后必须给 checkpoint 路径；--total-steps 是累计 transitions，不是新增步数。
目标步数仍会按整 rollout 向上补齐；原生训练入口现已拒绝目标步数不大于
checkpoint 已保存步数的续训命令。不要用重复的 1024 作为恢复目标。
恢复 optimizer 会带回其学习率；改 YAML lr 不等于恢复后自动改了 optimizer。

确认终端出现新的 update/transitions/reward/kl、步数确实增加、保存了 checkpoint，
再执行评估。TRAIN_RESULT=PASS 只表示脚本完成，不是课程合格。

### 6.3 评估刚训练出来的那个文件

以下路径对应 open_continue；若走 fresh 分支，所有路径同步替换，避免评估旧权重。

~~~bash
python -u training/scripts/eval_isaac_single_ppo.py \
  runs/isaac_navigation_v2/open_continue/checkpoint_final.pt \
  --scenario open_target --headless --steps 15000 \
  --trace runs/isaac_navigation_v2/open_continue/eval.trace.jsonl \
  --output runs/isaac_navigation_v2/open_continue/eval_50.json
python training/scripts/plot_isaac_eval_trace.py \
  runs/isaac_navigation_v2/open_continue/eval.trace.jsonl \
  --output runs/isaac_navigation_v2/open_continue/diagnostics.png
~~~

先确认评估成功退出，再画图。GUI 观察时用 --no-headless --visualize，可先只跑 600 步；
这不是 50 完整回合的正式验收。运行过程中不要手动切换 Play/Stop。
15000 是当前 15 s/300 步 open_target 回合上限对应的预算，最终仍以 episode_count 为准。

课程顺序为 open_target → wall_edge → wall_avoidance。每级至少 50 个完整回合，
无碰撞成功率 ≥90%、越界率为 0，且 physics_timing.valid=true，才进入下一级。
每一级使用不同的输出目录。固定课程通过后，还需要随机地图/起终点泛化测试。

### 6.4 根据什么反馈调整

| 现象 | 应收集和核对 | 后续动作 |
|---|---|---|
| 没有 update 输出 | 首个异常、checkpoint 是否存在、恢复路径 | 先修复运行/恢复，不调奖励 |
| 再次下坠 | 每动作子步数、render 额外步、参考/实际 z 和 vz、旋翼推力 | 先定位物理/控制链，不放宽高度边界 |
| 高度稳定但慢、停滞 | 目标距离曲线、动作均值、yaw、stall 窗口、KL/entropy、训练总步数 | 先确认正确模型和训练量；再一次只改一个因素 |
| 接近目标但不成功 | 位置/yaw/倾斜三个条件分别是否达标 | 不用扩大阈值掩盖问题 |
| 碰撞率 0、成功率也 0 | 回合数、停滞/越界/超时比例 | 不能宣称避障训练成功 |
| 训练奖励上升、评估变差 | checkpoint/配置是否对应，固定评估种子与完整回合结果 | 排查过拟合或策略更新不稳定 |
| 覆盖率 unavailable | 真实建图是否接入 | 目前不据此调探索奖励 |

一份有效反馈应包含：实际命令、源码版本、运行时模块路径/版本、checkpoint 元数据、
最后 5～10 次更新行、完整评估 JSON、轨迹 JSONL，必要时最早异常前后日志。
不要只发最后的 shutdown 告警或 PASS 字样。

## 7. 后续路线与明确不做的事

用户在 2026-10-01 澄清：“不要陷入局部最优”指我们协作推进项目的方式，不是声称
PPO 已收敛到数学上的局部最优。每轮工作要说明它解决哪项阶段障碍、投入上限是什么、
什么结果会使我们保留或改变路线。不要长期围绕单个固定点、单个奖励项或训练成功数
反复打补丁。树木房屋预览、真实导航、实测建图、多机协作分别记录成熟度；展示画面
不能代替实测能力，导航排查也不应无限吞掉整个系统的开发计划。

1. 以 [EXPLORATION_V3_PLAN.md](training/EXPLORATION_V3_PLAN.md) 为当前路线，旧速度 PPO 实验保持可复现，不再作为协同探索的前置训练任务。
2. 已按用户参数接通无 ROS 原生五次 B-spline 优化、连续区间检查、120 Hz p/v/a/yaw 跟踪和新帧融合；初轮短程及 WAIT 恢复通过。下一步补真实深度下较长路径、绕障和失败处理。
3. 新 1 m 障碍外缘净距下，两次短飞行最小保守净距约 1.91 m；0.40×0.50×0.25 m 物理碰撞盒已单独检查。发现零冲量接触并补充 PhysX 接触几何检测，复位可清除。新 S2 配置的起飞先验为 5×5×4 m、出生高度 2.5 m，仍需更多场景验收，不能把初轮通过当作整体安全保证。
4. 接入 2/4 机地图块与轨迹意图通信，验证同时间轴机间约束、过期消息与交叉飞行，再开始候选位姿 PPO。
5. 扩展到 8/16 机和最终树木/房屋场景，进行未见地图、通信受限和任务效率对照；不预先给 16 架机划固定区域。

当前不用 ROS。PPO 负责选择观测位姿，A* 和原生轨迹优化器负责可执行路径与局部避障。
`--num-envs=16` 不代表已实现 16 机协同；并行环境仍需独立验证 reset 隔离、传感器和显存/采样性能。

## 8. 可复制给 Ubuntu 上下一位开发助手的交接说明

> 请先阅读项目根目录 UBUNTU_开发交接.md 和 training/NAVIGATION_V2.md。
> 当前项目为 RACER-main，Ubuntu 路径 /home/lww4090/racer_ws/src/RACER-main；
> 命令工作目录是其 training 子目录，Conda 名 NavRL_lxc，Isaac Sim 2023.1.0-hotfix.1。
> 路线是 Isaac-only：规则负责区域/目标选择，navigation_v2 PPO 仅四维避障导航。
> 三模式时序和 20 次 lifecycle 已通过；2026-10-01 新增航向奖励单因素试验已跑完。
> 两组从 25600 步各追加 2560 步，短评估均未成功，航向组新增碰撞/越界；默认奖励不启用新项。
> 实验位于 training/runs/isaac_navigation_v2/yaw_shaping_ab_xtl2219w，先读 comparison.json 与 failure_audit.json。
> 普通 Python 与 Isaac 启动后可能加载不同 torch；TorchRL 曾来自外部 NavRL/isaac-training，
> 请先只读检查运行时路径，不重装环境、不删 third_party/runs、不运行整个 setup.sh。
> 当前没有真实占据融合/frontier/16 机后端。环境已能训练，勿重复重装。
> 已复现 rotor_3 第 124 步撞墙但旧读数为零，已用全刚体 PhysX 接触回调修复，并按 physics_dt 换算 N。
> 验证目录 training/runs/contact_debug_20261001：70 项测试、5 项原生物理回归和 20/20 生命周期通过。
> 历史碰撞率可能漏报；后续训练应使用新检测语义，以修复后的模型复测作为比较基线。
> 修复后原 25600 步模型复测：2 回合超时、0 碰撞/越界，最近 0.331 m；38 步位置到达但 yaw 全部失败。
> 保留 open_epochs2_5shV3n/checkpoint_000100.pt 作为比较起点；contactfix_fqUMIX 仍 0/2 成功，最近 1.478 m。
> 已完成六目标诊断控制器可达性审计 6/6，但 PPO 尚未学会。近目标随机课程和 13 目标独立评估入口已实现，
> 88 项测试及原生训练/恢复验证通过。同预算对照已完成：训练成功固定 2/41、随机 8/45；
> 13 目标评估均为 1/13，均只成功 near_4，碰撞固定 1 次、随机 7 次，所有模型原目标均失败。
> training/runs/isaac_navigation_v2/goal_curriculum_ab_k7_q4uzp 保存完整证据和源码；先读 decision.json。
> 当前不采用随机近目标配置，不晋级。policy_response_20261001 诊断已完成：9 回合 0 成功；
> 匹配起飞观测下目标方向响应很弱，critic 缺少目标航向信息已由实测状态反事实确认。
> 价值状态版本化及检查点显式迁移已完成，100 项测试和原生等价/恢复通过。
> critic_pose_ab_20261001 单变量对照已完成：每组 +8192 步，两种评估均旧组 0/13、新组 1/13；
> 新组确定性 near_4 成功、采样 near_5 成功，原目标与迁移目标全部失败。保留可选改进，不晋级。
> minimal_learning_20261001 从零学习验收已完成：各 8192 步，转向最终确定性/采样 0/2、1/2，
> 水平两种均 0/4；104 项相关测试通过，24 个完整评估回合时序有效，两项均未过关。
> 固定同一份真实观测替换目标，水平响应仍小于 0.001 m/s，转向指令仍偏同一侧。
> 当前主线已切换为 exploration_v3：真实深度建图、64+2 候选动作、保守 A*、借鉴 RACER 的 Isaac 原生轨迹执行。
> 下一步以 training/EXPLORATION_V3_PLAN.md 及其验收记录为准；不继续旧速度 PPO 表征调参。
> 用户要求避免局部最优指项目推进方式：围绕泛化导航→复杂场景→建图→多机做阶段取舍，
> 不重复原样短训，不因一个指标变好就晋级。
> 修改代码前检查 Git 状态，保留用户改动；任何编译/训练失败先报告最早原因，不靠调奖励绕过物理问题。

> 2026-10-01 S2 首轮更新：原生 B-spline 单机闭环和 WAIT 恢复已通过；机间距离为外缘 2 m。最终证据入口为 `training/runs/exploration_v3/s2_verification.json`，详见计划第 8 节。下一步补单机绕障和地图失效处理，再推进双机；尚未接候选 PPO。
