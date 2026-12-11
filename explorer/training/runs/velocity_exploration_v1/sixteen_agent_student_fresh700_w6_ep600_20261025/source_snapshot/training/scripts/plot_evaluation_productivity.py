#!/usr/bin/env python3
"""Plot an existing audited evaluation diagnosis; this is not a training curve."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnosis',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=args.diagnosis.read_bytes();diagnosis=json.loads(raw)
    cases=diagnosis['evaluations']
    if len(cases)!=2:raise ValueError('one PPO and one rule reference required')
    reports=[]
    for case in cases:
        path=Path(case['directory'])/'report.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=case['report_sha256']:
            raise ValueError('report changed after diagnosis')
        reports.append(json.loads(path.read_text()))
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    labels=['PPO 固定旧权重（采样种子 29）','规则选点参考']
    colors=['#0072B2','#D55E00']
    for case,r,label,color in zip(cases,reports,labels,colors):
        ts=r['transitions'];x=np.arange(1,len(ts)+1)
        axes[0,0].plot(x,np.cumsum([t['new_sensor_voxels'] for t in ts]),label=label,color=color)
        axes[0,1].plot(x,np.cumsum([t['assigned_new_sensor_voxels'] for t in ts]),label=label,color=color)
    ppo=cases[0];windows=ppo['windows'];x=np.arange(len(windows));span=[f'{w["first_step"]}–{w["last_step_exclusive"]}' for w in windows]
    count=np.array([w['completed_goals'] for w in windows]);empty=np.array([w['completed_goals_zero_progress'] for w in windows])
    axes[1,0].bar(x,count-empty,label='执行期间有实测增益',color='#009E73')
    axes[1,0].bar(x,empty,bottom=count-empty,label='无新增信息 / 连通格 / 已补齐支持格',color='#999999')
    axes[1,0].set_xticks(x,span)
    for i,(a,b) in enumerate(zip(empty,count)):
        axes[1,0].text(i,b+.15,f'{a}/{b} 无增益',ha='center',fontsize=9)
    reward_fields=[(['assigned_information','shared_information'],'新信息奖励','#009E73'),
        (['connected_progress'],'新增连通空间奖励','#56B4E9'),
        (['candidate_arrival'],'到达奖励','#E69F00'),
        (['task_potential'],'任务势函数','#CC79A7')]
    for keys,label,color in reward_fields:
        values=[sum(w['reward_components'].get(k,0) for k in keys) for w in windows]
        axes[1,1].plot(x,values,'o-',label=label,color=color)
    axes[1,1].set_xticks(x,span);axes[1,1].axhline(0,color='#555555',lw=.6)
    axes[0,0].set(title='真实新增观测随时间变化',xlabel='回合决策步（约 1 s / 步）',ylabel='累计去重体素数')
    axes[0,1].set(title='责任区内新增观测随时间变化',xlabel='回合决策步（约 1 s / 步）',ylabel='累计去重体素数')
    axes[1,0].set(title='PPO：完成观测不等于产生新信息',xlabel='回合决策步分段',ylabel='完成目标数')
    axes[1,1].set(title='PPO：主要奖励分项（时间 / 路程惩罚未画入）',xlabel='回合决策步分段',ylabel='分段奖励总和')
    for ax in axes.flat:ax.legend(fontsize=8,loc='best')
    axes[1,0].set_ylim(0,max(count)+2)
    fig.suptitle('室内 360 s 固定策略诊断：后期观测收益下降\n同一初始 PPO 权重，非正在进行的长训练效果；完整数字见配套 JSON',fontsize=13)
    args.output.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output/'evaluation_productivity.png',dpi=160)
    fig.savefig(args.output/'evaluation_productivity.svg')
    plt.close(fig)
    (args.output/'plot_sources.json').write_text(json.dumps(dict(diagnosis=str(args.diagnosis.resolve()),
        diagnosis_sha256=hashlib.sha256(raw).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        report_sha256=[c['report_sha256'] for c in cases],scope='Fixed-policy diagnostic, not a learning curve.'),indent=2)+'\n')
    print(args.output/'evaluation_productivity.png')


if __name__=='__main__':main()
