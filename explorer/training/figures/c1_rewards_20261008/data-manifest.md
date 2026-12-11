# 曲线数据清单

全部来自已保存、已审核的 Isaac Sim 实验记录；无模拟曲线或补点。

| Figure | Data file | Real/mock | Source | Script | Outputs |
|---|---|---|---|---|---|
| c1_reward_learning | data/training_episodes.csv; matched_evaluations.csv | Real | curve_verification.json 中列出的报告与指纹 | plot_c1_reward_curves.py | c1_reward_learning.png; c1_reward_learning.svg |
| c1_reward_evaluation | data/matched_evaluations.csv | Real | curve_verification.json 中列出的报告与指纹 | plot_c1_reward_curves.py | c1_reward_evaluation.png; c1_reward_evaluation.svg |
| c1_reward_time_trace | data/reward_time_traces.csv | Real | curve_verification.json 中列出的报告与指纹 | plot_c1_reward_curves.py | c1_reward_time_trace.png; c1_reward_time_trace.svg |
| c1_ppo_update_diagnostics | data/ppo_updates.csv | Real | curve_verification.json 中列出的报告与指纹 | plot_c1_reward_curves.py | c1_ppo_update_diagnostics.png; c1_ppo_update_diagnostics.svg |

C1 步数不含迁移前的 C0 512 步。两个同期回合的均值用于显示趋势，不是不同训练种子的统计置信区间。

所有 PNG 为 450 DPI；SVG 为矢量版本。奖励按每条 transition 的实际时间、实际路程和去重新观测重算，且与原记录逐项相等。

动作熵包含受目标承诺约束的决策；此阶段没有完成目标固定奖励、没有直接的新格到达奖励或全区域完成奖励。
