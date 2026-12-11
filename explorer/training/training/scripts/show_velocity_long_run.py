#!/usr/bin/env python3
"""Print long-training progress and the latest actual evaluation without Isaac."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    progress = args.run/'progress.json'
    queue = args.run/'queue_state.json'
    if not progress.exists():
        if not queue.exists():
            parser.error('no progress.json or queue_state.json in the requested run')
        state = json.loads(queue.read_text())
        print(f"状态：{state['status']}；尚无原生双机评估/训练结果。")
        print(f"本轮PPO更新：{state.get('additional_updates_completed', 0)}/{state.get('maximum_additional_updates', '?')}")
        print(f"阶段：{state.get('phase', state.get('dependency_status', 'waiting'))}")
        stamp = state.get('updated_at')
        if stamp:
            age = (datetime.now().astimezone() - datetime.fromisoformat(stamp)).total_seconds()
            print(f'队列心跳距今：{age:.0f}秒')
        plan = args.run/'queue_plan.json'
        if plan.exists():
            dependency = json.loads(plan.read_text()).get('wait_for_state')
            if dependency:
                print(f'等待的对照状态：{dependency}')
        if state.get('error'):
            print(state['error'])
        return
    state = json.loads(progress.read_text())
    print(f"状态：{state['status']}；阶段：{state['phase']}")
    transfer = args.run/'transfer_validation.json'
    if transfer.exists():
        source = json.loads(transfer.read_text())
        print(f"初始化：继承三机u{source['source_update']}权重；以下计数为本轮新增，不是从零随机训练。")
    elif (args.run/'fresh_lineage.json').exists():
        source = json.loads((args.run/'fresh_lineage.json').read_text())
        print(f"初始化：本轮由随机u0开始，在u{source['boundary_update']}保存边界启用80%/85%奖励；保留网络、Adam和累计计数。")
    else:
        plan_path = args.run/'long_run_plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()).get('initialization') == 'fresh':
            print('初始化：从零随机初始化actor/critic，Adam和计数清零，未继承旧模型权重。')
    added = state.get('completed_additional_updates', 0)
    print(f"本轮PPO更新：{added}/{state['target_additional_updates']}；累计u{state['latest_global_update']}")
    print(f"累计单机样本：{state['latest_agent_transitions']:,}")
    if state.get('heartbeat_at'):
        age = (datetime.now().astimezone() - datetime.fromisoformat(state['heartbeat_at'])).total_seconds()
        print(f'进度文件距今：{age:.0f}秒')
    saved = state.get('saved_additional_updates', 0)
    print(f"已保存进度：本轮{saved}次；checkpoint：{state['latest_checkpoint']}")
    evaluation = state.get('latest_evaluation')
    if evaluation:
        print(f"最近评估：本轮{evaluation['long_run_update']}次更新后，{evaluation['evaluation_maps']}张独立地图")
        print(f"最终覆盖率：均值{evaluation['final_coverage_mean']:.2%}，最低{evaluation['final_coverage_min']:.2%}")
        target = evaluation.get('target_coverage', .9)
        print(f"{target:.0%}且无碰撞成功率：{evaluation['success_rate']:.2%}；无碰撞/越界率：{evaluation['collision_free_rate']:.2%}")
        print(f"碰撞失败任务：{evaluation['collision_missions']}；静态接触{evaluation['static_collision_missions']}；机间接触{evaluation['peer_collision_missions']}")
    else:
        print('尚无完整基线/周期评估结果。')
    active = re.match(r'eval_(\d{6})_', state.get('phase', ''))
    if active:
        folder = args.run/'evaluations'/f'update_{active.group(1)}'
        completed = []
        for path in sorted(folder.glob('map_*.json')):
            try:
                report = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if report.get('passed') and report.get('mission'):
                completed.append(report)
        print(f"当前这组已完成{len(completed)}张地图；未完成的地图不计入均值。")
        for report in completed:
            mission = report['mission']
            print(f"  地图{report['layout_seed']}：{mission['final_whole_map_coverage']:.2%}，"
                  f"{mission['reason']}，{mission['duration_s']:g}秒")
    print(f"详细评估表：{args.run/'evaluation_metrics.csv'}")
    if state.get('error'):
        print(state['error'])


if __name__ == '__main__':
    main()
