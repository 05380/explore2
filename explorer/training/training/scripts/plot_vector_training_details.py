#!/usr/bin/env python3
"""Export real vector-training episodes and reward terms; not fixed-policy evaluation.

Preserves partial and peer-truncated episodes explicitly. Training steps include
all worlds, while simulation time and each path belong to an independent world.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np


def write_csv(path,rows):
    keys=sorted({k for row in rows for k in row})
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def export(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    out=directory/'figures';out.mkdir(exist_ok=True);data=out/'data';data.mkdir(exist_ok=True)
    episodes=[];transitions=[];paths=[];sources=[];latest={};terms_by_update={};parent=None
    for segment in sorted(directory.glob('segment_*')):
        if not segment.is_dir() or not (segment/'report.json').exists():continue
        parent=json.loads((segment/'report.json').read_text());n=parent['num_envs'];length=parent['steps_per_update_per_world']
        initial=parent.get('initial_train_steps',0);used=len(parent['updates'])*length
        for name in ['report.json']+[f'env_{i}/report.json' for i in range(n)]:
            fp=segment/name;sources.append(dict(path=str(fp.resolve()),sha256=hashlib.sha256(fp.read_bytes()).hexdigest()))
        for i in range(n):
            r=json.loads((segment/f'env_{i}/report.json').read_text());by_episode={}
            for j,t in enumerate(r['transitions']):
                row=dict(segment=segment.name,world=i,episode_id=t['episode_id'],collection_total_steps=initial+(j+1)*n,
                    used_for_ppo=j<used,action=t['action'],reward=t['reward'],elapsed_s=t['elapsed_s'],
                    terminated=t['terminated'],truncated=t['truncated'],successful=t['successful'],failure=t.get('failure'),
                    assigned_new_sensor_voxels=t['assigned_new_sensor_voxels'],task_fraction=t['task_completion']['observed_classified_fraction'])
                row.update({'reward_'+k:v for k,v in t['reward_components'].items()});transitions.append(row)
                by_episode.setdefault(t['episode_id'],[]).append(row)
                if j<used:
                    key=initial+(j//length+1)*length*n;terms_by_update.setdefault(key,[]).append(t['reward_components'])
            for ep in r['episodes']:
                eid=ep['episode_id'];ts=by_episode.get(eid,[])
                if not ts:continue
                trace=[t for t in r['trace'] if t['episode_id']==eid]
                status=[t for t in r['task_completion_checks'] if t['episode_id']==eid]
                arrivals=[t['time_s']-ep['start_time_s'] for t in r['task_arrivals'] if t['episode_id']==eid]
                row=dict(segment=segment.name,world=i,episode_id=eid,collection_total_steps=ts[-1]['collection_total_steps'],
                    ended=bool(ep.get('terminated') or ep.get('truncated')),successful=bool(ep.get('successful')),terminated=bool(ep.get('terminated')),
                    truncated=bool(ep.get('truncated')),truncation_reason=ep.get('truncation_reason',''),
                    duration_s=sum(t['elapsed_s'] for t in ts),decisions=len(ts),used_for_ppo_decisions=sum(t['used_for_ppo'] for t in ts),
                    return_sum=sum(t['reward'] for t in ts),assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),
                    final_task_fraction=status[-1]['observed_classified_fraction'] if status else None,
                    first_task_arrival_s=min(arrivals) if arrivals else None)
                episodes.append(row)
                # Keep one control sample per high-level decision in the CSV;
                # every 120 Hz substep remains available in the source report.
                last_by_step={t['high_step']:t for t in trace}
                for t in last_by_step.values():
                    paths.append(dict(segment=segment.name,world=i,episode_id=eid,time_s=t['time_s']-ep['start_time_s'],
                        x_m=t['position_m'][0],y_m=t['position_m'][1],z_m=t['position_m'][2],collision=t['collision'],out_of_bounds=t['out_of_bounds']))
                if trace:latest[i]=(row,np.array([t['position_m'] for t in trace]))
    if not episodes:raise ValueError('no recorded training episodes')
    write_csv(data/'episodes.csv',episodes);write_csv(data/'decisions.csv',transitions);write_csv(data/'paths_1hz.csv',paths)
    reward_rows=[]
    for step,rows in sorted(terms_by_update.items()):
        for term in sorted({k for r in rows for k in r}):
            reward_rows.append(dict(saved_total_steps=step,term=term,mean_reward=sum(r.get(term,0.) for r in rows)/len(rows),samples=len(rows)))
    write_csv(data/'reward_components.csv',reward_rows)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');returns,coverage,rewards,xy=axes.flat
    colors=['#0077BB','#EE7733','#009988','#CC3311','#AA4499','#66CCEE','#777777','#332288']
    for i in sorted({ep['world'] for ep in episodes}):
        color=colors[i%len(colors)]
        rows=[e for e in episodes if e['world']==i]
        for complete,marker in [(True,'o'),(False,'x')]:
            chosen=[e for e in rows if e['ended']==complete]
            if not chosen:continue
            label=f'world {i}'+(' ended' if complete else ' partial')
            returns.scatter([r['collection_total_steps'] for r in chosen],[r['return_sum'] for r in chosen],c=color,marker=marker,s=30,label=label)
            coverage.scatter([r['collection_total_steps'] for r in chosen],[r['final_task_fraction'] for r in chosen],c=color,marker=marker,s=30)
    returns.set(xlabel='Collected environment steps (all worlds)',ylabel='Episode return',title='Episode returns (peer truncation retained)');returns.legend(fontsize=7)
    coverage.set(xlabel='Collected environment steps (all worlds)',ylabel='Observed + classified task fraction',title='Final recorded coverage per episode',ylim=(0,1.03))
    terms=sorted({r['term'] for r in reward_rows});steps=sorted(terms_by_update)
    # Group bars by update; every term, including penalties, remains in the CSV.
    if steps:
        width=.8/len(steps);x=np.arange(len(terms))
        for j,step in enumerate(steps):
            values={r['term']:r['mean_reward'] for r in reward_rows if r['saved_total_steps']==step}
            rewards.bar(x+(j-(len(steps)-1)/2)*width,[values.get(t,0.) for t in terms],width,color=colors[j%len(colors)],label=f'{step} steps')
        rewards.set_xticks(x,terms,rotation=50,ha='right',fontsize=7);rewards.legend(fontsize=7)
    rewards.set(ylabel='Mean reward component / sampled step',title='Saved updates only');rewards.axhline(0,color='gray',lw=.6)
    region=parent['task_config']['region_tasks']['regions']['east_patch'];lo=np.array(region['lower']);hi=np.array(region['upper'])
    xy.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],color='#009988',alpha=.12))
    for obs in parent['config']['scene']['obstacles']:
        xy.add_patch(Circle(obs['position_m'][:2],max(obs['size_m'][:2])/2,color='#009988',alpha=.15))
    for i,(ep,points) in latest.items():
        xy.plot(points[:,0],points[:,1],color=colors[i%len(colors)],label=f"world {i}: {'success' if ep['successful'] else 'ended' if ep['ended'] else 'partial'}")
        xy.scatter(*points[-1,:2],color=colors[i%len(colors)],s=20)
    bounds=parent['config']['scene'];xy.set(xlabel='X (m)',ylabel='Y (m)',title='Latest episode in each independent world',xlim=(bounds['flight_bounds_min_m'][0],bounds['flight_bounds_max_m'][0]),ylim=(bounds['flight_bounds_min_m'][1],bounds['flight_bounds_max_m'][1]));xy.set_aspect('equal');xy.legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Recorded PPO training | partial/truncated episodes are not a fixed-policy success rate')
    fig.savefig(out/'training_details.png',dpi=450);fig.savefig(out/'training_details.svg');plt.close(fig)
    manifest=dict(scope=__doc__,real_data=True,sources=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files=['data/episodes.csv','data/decisions.csv','data/paths_1hz.csv','data/reward_components.csv','training_details.png','training_details.svg'],
        episode_records=len(episodes),recorded_successes=sum(e['successful'] for e in episodes),
        caveat='Returns have different episode lengths and peer truncations. No causal improvement or fixed-policy success claim.')
    (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'data-manifest.md').write_text('# Training data manifest\n\nAll data are real Isaac training records. Sources and SHA256 hashes are in `data_manifest.json`.\n\n| Figure | Data | Script | Outputs |\n|---|---|---|---|\n| Training details | data/episodes.csv, data/decisions.csv, data/paths_1hz.csv, data/reward_components.csv | plot_vector_training_details.py | training_details.png, training_details.svg |\n\nPartial and peer-truncated episodes are retained; these figures do not measure fixed-policy success rate.\n')
    print(json.dumps({k:manifest[k] for k in ('episode_records','recorded_successes')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();export(a.directory.resolve())
