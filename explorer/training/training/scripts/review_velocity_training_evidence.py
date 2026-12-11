#!/usr/bin/env python3
"""Export real evaluation/trajectory data, figures and an offline gallery.

Read-only toward the experiment's frozen source, checkpoints and raw reports.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/tmp/racer_review_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

COLORS=['#0077BB','#009988','#EE7733','#CC3311','#EE3377']


def export_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--selected-update',type=int,default=560)
    args=p.parse_args();run=args.run.resolve();out=args.output_dir.resolve()
    figures=out/'figures';data=out/'data'
    figures.mkdir(parents=True,exist_ok=True);data.mkdir(exist_ok=True)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Noto Sans CJK JP'
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,
        'axes.spines.right':False,'axes.prop_cycle':matplotlib.cycler(color=COLORS)})
    rows=[json.loads(l) for l in (run/'evaluation_metrics.jsonl').read_text().splitlines()]
    train=[json.loads(l) for l in (run/'training_metrics.jsonl').read_text().splitlines()]
    sources=[run/'evaluation_metrics.jsonl',run/'training_metrics.jsonl']
    records={}
    layers=[]
    for row in rows:
        for filename in row['reports']:
            path=Path(filename);r=json.loads(path.read_text());sources.append(path)
            records[row['long_run_update'],r['layout_seed']]=r
            coverage=r['coverage_diagnostics']['final_measurement']['coverage_by_height'][0]
            for z,value in enumerate(coverage):
                layers.append(dict(update=row['long_run_update'],map_seed=r['layout_seed'],
                    z_min_m=z*.5,z_max_m=(z+1)*.5,coverage=value))
    selected=sorted((r for (u,_),r in records.items() if u==args.selected_update),key=lambda r:r['layout_seed'])
    if len(selected)!=3:raise ValueError('selected checkpoint requires all three finished maps')
    export_csv(data/'evaluation_summary.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows])
    export_csv(data/'height_coverage.csv',layers)
    fields=['update','agent_transitions','rollout/reward_mean','reward/information_gain','loss/value',
        'loss/policy','policy/gradient_norm','policy/approx_kl','policy/entropy','policy/mean_body_vx_mps',
        'policy/measured_reverse_fraction']
    export_csv(data/'training_diagnostics.csv',[{k:r.get(k) for k in fields} for r in train])
    timeline=[];poses=[];layer_reference=[]
    for r in selected:
        seed=r['layout_seed']
        for sample in r['coverage_diagnostics']['samples']:
            timeline.append(dict(map_seed=seed,time_s=sample['time_s'],
                volume_coverage=sample['whole_map_coverage'][0],
                horizontal_coverage=sample['horizontal_whole_map_coverage'][0]))
        for sample in r['trajectory_samples']:
            for agent,position in enumerate(sample['positions'][0]):
                velocity=sample['body_velocity_local_mps'][0][agent]
                poses.append(dict(map_seed=seed,agent=agent,time_s=sample['time_s'],
                    x_m=position[0],y_m=position[1],z_m=position[2],body_vx_mps=velocity[0]))
        snapshot=Path(r['coverage_diagnostics']['map_snapshots'])
        if not snapshot.is_absolute():snapshot=Path(r['checkpoint']).parent/snapshot
        if not snapshot.exists():
            snapshot=run/'evaluations'/f'update_{args.selected_update:06d}'/f'map_{seed}.maps.npz'
        sources.append(snapshot)
        with np.load(snapshot) as archive:
            mask=archive['world000_explorable_free_3d']
            counts=mask.sum((1,2));coverage=np.array(r['coverage_diagnostics']['final_measurement']['coverage_by_height'][0])
            total=counts.sum();bottom_fraction=counts[0]/total
            ceiling=1-bottom_fraction*(1-coverage[0])
            layer_reference.append(dict(map_seed=seed,bottom_volume_fraction=float(bottom_fraction),
                bottom_coverage=float(coverage[0]),ceiling_if_bottom_unchanged=float(ceiling)))
    export_csv(data/'coverage_time_selected.csv',timeline)
    export_csv(data/'trajectory_selected.csv',poses)
    export_csv(data/'bottom_layer_volume.csv',layer_reference)
    outputs=[]
    def save(fig,name):
        for suffix in ('png','svg'):
            dest=figures/f'{name}.{suffix}'
            fig.savefig(dest,dpi=450,bbox_inches='tight');outputs.append(str(dest.relative_to(out)))
        plt.close(fig)
        print('FIGURE',name,flush=True)

    x=[r['long_run_update'] for r in rows]
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
    for key,label,color in [('final_coverage_mean','三维体积覆盖均值',COLORS[0]),
                            ('horizontal_final_coverage_mean','二维覆盖均值',COLORS[1]),
                            ('final_coverage_min','三维覆盖最低地图',COLORS[2])]:
        axes[0].plot(x,[100*r[key] for r in rows],'.-',label=label,color=color)
    axes[0].axhline(95,color=COLORS[3],ls='--',label='95%合格线')
    axes[0].set(ylabel='覆盖率 / %',ylim=(0,102),title='各检查点评估：包含碰撞失败任务，三张固定诊断地图')
    axes[0].legend(fontsize=9,ncol=2)
    for key,label,color in [('static_collision_missions','静态碰撞任务',COLORS[3]),
                            ('peer_collision_missions','机间碰撞任务',COLORS[2])]:
        axes[1].plot(x,[r[key] for r in rows],'.-',label=label,color=color)
    axes[1].set(xlabel='累计PPO更新',ylabel='任务数 / 每组三图',yticks=[0,1,2,3])
    axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'coverage_and_safety')

    height=np.array([r['coverage_diagnostics']['final_measurement']['coverage_by_height'][0] for r in selected])*100
    fig,ax=plt.subplots(figsize=(9,6),constrained_layout=True)
    for i,r in enumerate(selected):
        ax.barh(np.arange(10)+(i-1)*.24,height[i],height=.23,color=COLORS[i],label=f"地图 {r['layout_seed']}")
    ax.set(yticks=np.arange(10),yticklabels=[f'{z*.5:g}–{(z+1)*.5:g}' for z in range(10)],
        xlabel='本高度层可探索自由体积覆盖率 / %',ylabel='高度区间 / m',xlim=(0,101),
        title=f'u{args.selected_update}：底层覆盖缺口；原三维验收分母未改变')
    ax.axvline(95,color=COLORS[3],ls='--',lw=1);ax.legend(fontsize=9);ax.grid(axis='x',alpha=.2)
    save(fig,'coverage_by_height')

    matrix=np.array([[np.mean([v['coverage'] for v in layers if v['update']==u and v['z_min_m']==z*.5])*100
                      for u in x] for z in range(10)])
    fig,ax=plt.subplots(figsize=(10,4.5),constrained_layout=True)
    im=ax.imshow(matrix,origin='lower',aspect='auto',vmin=0,vmax=100,cmap='cividis')
    ax.set(xticks=np.arange(len(x))[::2],xticklabels=x[::2],yticks=np.arange(10),
        yticklabels=[f'{z*.5:g}–{(z+1)*.5:g}' for z in range(10)],
        xlabel='累计PPO更新',ylabel='高度区间 / m',title='分层覆盖率随训练变化（三地图均值，包含失败任务）')
    fig.colorbar(im,ax=ax,label='覆盖率 / %');save(fig,'height_learning_progress')

    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for i,r in enumerate(selected):
        entries=[v for v in timeline if v['map_seed']==r['layout_seed']]
        t=[v['time_s'] for v in entries]
        axes[0].plot(t,[v['volume_coverage']*100 for v in entries],color=COLORS[i],label=str(r['layout_seed']))
        trace=[v for v in poses if v['map_seed']==r['layout_seed']]
        axes[1].hist([v['z_m'] for v in trace],bins=np.linspace(0,5,26),density=True,histtype='step',
                     color=COLORS[i],label=str(r['layout_seed']),lw=1.5)
    axes[0].axhline(95,c=COLORS[3],ls='--',lw=1)
    axes[0].set(xlabel='仿真时间 / s',ylabel='三维体积覆盖 / %',ylim=(0,101))
    axes[1].set(xlabel='无人机中心高度 / m',ylabel='采样密度')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle(f'u{args.selected_update}：真实评估覆盖过程与飞行高度分布')
    save(fig,'coverage_time_and_altitude')

    tx=[r['update'] for r in train]
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    axes[0,0].plot(tx,[r['rollout/reward_mean'] for r in train],label='实际总奖励',color=COLORS[0])
    axes[0,0].plot(tx,[.25*r['reward/information_gain'] for r in train],label='实际信息增益分项',color=COLORS[1])
    axes[0,0].set(ylabel='每机每控制步平均奖励')
    axes[0,1].plot(tx,[r['loss/value'] for r in train],color=COLORS[0],label='value loss');axes[0,1].set_yscale('log')
    axes[1,0].plot(tx,[r['policy/gradient_norm'] for r in train],color=COLORS[2],label='裁剪前联合梯度范数均值')
    axes[1,0].axhline(.5,c=COLORS[3],ls='--',label='全局裁剪上限 0.5');axes[1,0].set_yscale('log')
    axes[1,1].plot(tx,[r['policy/approx_kl'] for r in train],color=COLORS[0],label='approx KL')
    axes[1,1].axhline(.015,c=COLORS[3],ls='--',label='target KL 0.015')
    for ax in axes.flat:ax.set_xlabel('累计PPO更新');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('奖励尺度与优化诊断：不能由loss大小单独推断actor/critic梯度贡献')
    save(fig,'reward_and_optimization')

    native=out/'native_ground_diagnostic/native_ground_boundary.json'
    native_result=None
    if native.exists():
        native_result=json.loads(native.read_text());sources.append(native)
        if not native_result.get('passed'):raise ValueError('native ground component diagnostic failed')
        before,after=native_result['results']
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        xx=np.arange(2)
        ax.bar(xx-.16,[before['bottom_free_voxels'],before['bottom_occupied_voxels']],.32,color=COLORS[2],label='原落点归属')
        ax.bar(xx+.16,[after['bottom_free_voxels'],after['bottom_occupied_voxels']],.32,color=COLORS[0],label='表面内侧0.1 mm')
        ax.set(xticks=xx,xticklabels=['底层FREE格','底层OCCUPIED格'],ylabel='体素数',
            title='Isaac同一地面深度帧：组件验证，非策略覆盖性能对照')
        ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'ground_boundary_native')

    grad=np.array([r['policy/gradient_norm'] for r in train])
    stats=dict(selected_update=args.selected_update,completed_eval_nodes=len(rows),latest_complete_update=x[-1],
        gradient_norm_update_means=dict(min=float(grad.min()),median=float(np.median(grad)),max=float(grad.max()),
            updates_with_mean_above_clip=int((grad>.5).sum()),note='Means over minibatches; not an exact count of clipped minibatches or separated actor/critic gradients.'),
        selected_bottom_reference=layer_reference,native_ground_diagnostic_passed=(native_result or {}).get('passed'),
        data_csv_sha256={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in data.glob('*.csv')},
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (out/'review_summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    (out/'figures/data-manifest.md').write_text('# 图表数据来源\n\n全部训练/评估图来自本轮真实Isaac日志；静态地面图来自同一Isaac深度帧的组件对照，不代表修正后策略覆盖效果。analytic synthetic算例另存且不混入性能曲线。\n\n| 图 | CSV / 数据 | 类型 | 源 |\n|---|---|---|---|\n| coverage_and_safety | ../data/evaluation_summary.csv | Real | evaluation_metrics.jsonl |\n| coverage_by_height / height_learning_progress | ../data/height_coverage.csv | Real | 单地图JSON final_measurement |\n| coverage_time_and_altitude | ../data/coverage_time_selected.csv、trajectory_selected.csv | Real | u560 samples、trajectory_samples |\n| reward_and_optimization | ../data/training_diagnostics.csv | Real | training_metrics.jsonl |\n| ground_boundary_native（若已生成） | ../native_ground_diagnostic/native_ground_boundary.json | Real component diagnostic | Isaac平面深度 |\n\n脚本：training/scripts/review_velocity_training_evidence.py。输出PNG（450 DPI）和SVG；完整原始源文件SHA256见../review_summary.json。\n')

    media=run/'media';manifests=[]
    for path in media.rglob('media_manifest.json'):
        try:r=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):continue
        manifests.append((r,path.parent))
    manifests.sort(key=lambda pair:(-pair[0]['checkpoint_update'],pair[0]['layout_seed']))
    updates=sorted({r['checkpoint_update'] for r,_ in manifests},reverse=True)
    seeds=sorted({r['layout_seed'] for r,_ in manifests})
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    page=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>协同探索：训练评估与近地层诊断</title>
<style>body{font:16px sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;background:#eef2f4;color:#24343b}header,section{background:white;padding:20px;margin:18px 0;border-radius:10px}p{line-height:1.65}img{width:49%;vertical-align:top}a{color:#165b8e}.filters{position:sticky;top:0;background:#eef2f4;padding:12px}select{font:inherit;padding:7px;margin-right:20px}section[hidden]{display:none}video{width:95%;max-width:1280px}@media(max-width:900px){img{width:100%}}</style>''']
    page.append(f'<header><h1>协同探索：过程模型评估与近地层诊断</h1><p>整理于{now}（北京时间）；{len(manifests)}张已完成地图记录。页面为当前快照，原始结果仍持续保存在实验目录。目标为三维自由体积≥95%且无碰撞。二维与三维分别绘制；碰撞失败地图计入平均。</p>')
    for name,label in [('training','训练奖励、信息增益、熵和损失'),('reward_breakdown','全部奖励分项'),('evaluation','周期评估汇总')]:
        page.append(f'<a href="../figures/{name}.png">{label}</a>　')
    if (run/'fused_maps_u600/index.html').exists():
        page.append('<a href="../fused_maps_u600/index.html">u600真实深度融合地图（时间/高度切片）</a>')
    page.append('</header><details open><summary>新增诊断图与可导出数据</summary>')
    for name in ('coverage_and_safety','coverage_by_height','height_learning_progress','coverage_time_and_altitude','reward_and_optimization','ground_boundary_native'):
        if not (figures/f'{name}.png').exists():continue
        relative=os.path.relpath(figures/f'{name}.png',media)
        page.append(f'<a href="{relative}"><img loading="lazy" src="{relative}" alt="{name}"></a>')
    page.append(f'<p><a href="{os.path.relpath(out/"data",media)}">CSV数据目录</a> · <a href="{os.path.relpath(out/"review_summary.json",media)}">数据核验摘要</a></p></details>')
    movie=out/f'replay_u{args.selected_update}_map20261020/exploration_replay.mp4'
    movie_manifest=movie.parent/'media_manifest.json'
    if movie.exists() and movie_manifest.exists():
        meta=json.loads(movie_manifest.read_text())
        if meta.get('video_decoded_verified'):
            relative=os.path.relpath(movie,media)
            page.append(f'<section><h2>u{args.selected_update} 真实记录轨迹回放</h2><p>依据约每秒位置记录插值，非Isaac窗口录像；三维显示高度放大6倍。</p><video controls preload="metadata" src="{relative}"></video></section>')
    page.append('<div class="filters">模型轮次 <select id="update">'+''.join(f'<option value="{u}" '+('selected' if u==args.selected_update else '')+f'>u{u}</option>' for u in updates)+'<option value="all">全部</option></select>地图 <select id="seed"><option value="all">全部</option>'+''.join(f'<option value="{s}">{s}</option>' for s in seeds)+'</select></div>')
    for r,folder in manifests:
        mission=r.get('mission',{})
        page.append(f'<section class="map" data-update="{r["checkpoint_update"]}" data-seed="{r["layout_seed"]}"><h2>u{r["checkpoint_update"]} · 地图{r["layout_seed"]}</h2><p>三维覆盖 {mission.get("final_whole_map_coverage",0):.2%} · {mission.get("duration_s",0):.1f}秒 · {html.escape(mission.get("reason",""))}</p>')
        for name in r['figures']:
            relative=html.escape(os.path.relpath(folder/name,media),quote=True)
            page.append(f'<a href="{relative}"><img loading="lazy" src="{relative}"></a>')
        page.append('</section>')
    page.append('''<script>function filter(){let u=document.getElementById('update').value,s=document.getElementById('seed').value;document.querySelectorAll('section.map').forEach(e=>e.hidden=(u!=='all'&&e.dataset.update!==u)||(s!=='all'&&e.dataset.seed!==s));}document.querySelectorAll('select').forEach(e=>e.addEventListener('change',filter));filter();</script></html>''')
    (media/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(passed=True,figures=outputs,gallery=str(media/'index.html'),
                          latest_complete_update=x[-1],gradient_statistics=stats['gradient_norm_update_means']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
