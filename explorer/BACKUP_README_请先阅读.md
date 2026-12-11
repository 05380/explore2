# 当前版本精简备份

生成时间：2026-10-28T21:16:51.589578+08:00
原项目：/home/lww4090/racer_ws/src/RACER-main

本压缩包保存当前工作区的实际文件，包括尚未提交的代码修改，不是只导出 Git 已提交版本。本次没有训练、没有提交 Git，也没有删除原项目文件。

## 版本与模型

- 当前16机自主选点架构：student_viewpoint_velocity_v1。
- PPO自主观测位姿约1 Hz，速度与yaw控制10 Hz；训练时使用规则教师位姿监督，评估/部署不调用规则观测位姿教师。
- 正式训练：6个独立世界×16机，回合上限600秒，完成700次更新。
- u600：training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/resident_train/checkpoint_000600.pt
- 最终u700（该次自动评估选出的最佳模型）：training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/resident_train/checkpoint_final.pt
- 原训练使用的准确代码保留在 training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/source_snapshot；当前工作区版本位于正常源码路径。两者不是同一个时间点，当前工作区含后续单机故障退出评估等修改。

## 保留的证据

训练完整更新指标与事件、奖励/熵/损失图、全部周期评估汇总、u600与u700三图原始评估和融合地图、u600单机退出后继续探索的三图评估及交互网页。

u700原严格评估：三图平均三维自由体积覆盖90.2488%，三图无碰撞，其中两图覆盖达到90%。
u600减员继续评估：三图覆盖92.4524%、96.1674%、86.8966%；平均91.8388%，仅第二图全程无碰撞。故障机移出物理场景，未模拟残骸障碍。

## 打开可视化

解压后直接打开下列HTML，或在RACER-main目录运行 `python -m http.server 8768 --bind 127.0.0.1`，再从浏览器访问对应路径：

training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/survivor_evaluation_u600_20261026/evaluation_web/index.html

训练曲线位于 training/runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/figures/。u600/u700原始轨迹在 evaluations/update_000600 与 update_000700 中，已保留网页生成脚本，必要时可重新生成网页。

## 环境与恢复

- 本包不是包含操作系统和运行环境的镜像。外部 Isaac Sim 2023.1.0-hotfix.1、Conda环境 NavRL_lxc、GPU驱动与 CUDA 运行库没有复制。
- 第三方 OmniDrones 代码、运行所需USD/网格等项目内资源已保留；第三方文档与演示视频没有保留。
- BACKUP_ENVIRONMENT.json 记录当前 NavRL_lxc 的 Python 和已安装包版本。
- 原生入口：training/training/scripts/run_navrl_isaac_python.sh。若换电脑或更换安装位置，需要检查其中的 ISAAC_ROOT、CONDA_ROOT。项目路径由脚本位置计算。
- 历史JSON/YAML中的绝对路径与PID作为原始证据保留；复制到新位置时应使用解压目录中的真实配置/模型路径，不要据历史PID启动或终止进程。
- 默认训练/评估仍是一机碰撞终止该世界；单机退出、其他机继续是评估参数 --continue-survivors 配合 --single-mission 与 --num-worlds 1 才启用。两种评估口径不要混用。

在本机环境已就绪时，可从解压目录的 training 子目录显式运行如下评估（会启动Isaac，请自行执行）：

```bash
bash training/scripts/run_navrl_isaac_python.sh training/scripts/evaluate_velocity_exploration.py \
  --config configs/exploration_student_viewpoint_sixteen_agent.yaml \
  --checkpoint runs/velocity_exploration_v1/sixteen_agent_student_fresh700_w6_ep600_20261025/resident_train/checkpoint_000600.pt \
  --num-worlds 1 --single-mission --continue-survivors --steps 6000 \
  --layout-seed 20261020 --seed 0 --output /tmp/racer_u600_recheck.json
```

## 排除内容

Git对象与历史、其他实验输出、其他中间模型、重复冻结源码副本、缓存与字节码、详细仿真日志、逐帧训练运动日志、大体积演示视频、旧实验网页和渲染视频。未从原项目删除这些文件。

## 完整性

BACKUP_MANIFEST.json 列出每个打包文件的相对路径、大小和SHA-256。BACKUP_GIT_STATUS.txt 记录备份时的工作区状态，仅用于追溯。压缩包旁边的 .sha256 文件可用于校验整个ZIP。此处“可恢复”指代码、模型与关键记录齐全，仍需上述外部环境；本次不重新进行训练或完整仿真验收。
