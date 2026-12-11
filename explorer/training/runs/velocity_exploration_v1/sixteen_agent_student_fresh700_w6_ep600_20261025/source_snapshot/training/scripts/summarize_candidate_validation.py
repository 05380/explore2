#!/usr/bin/env python3
"""Audit-linked, paired analysis of the predeclared five-case C1a validation."""
import argparse,hashlib,json,math,xml.etree.ElementTree as ET
from pathlib import Path
import yaml
from candidate_validation_suite import competence,promotion


def selection_diagnostics(report):
    initial={tuple(e['initial_feedback_connected_indices'][i]) for e in report['episodes'] for i in range(len(e['initial_feedback_connected_indices']))}
    if len(report['episodes'])!=1:raise ValueError('one full evaluation episode required')
    mc=report['task_config']['map'];origin=mc['origin'];resolution=mc['resolution']
    choices=selected_new=ignored_new=0
    for row in report['decisions']:
        novel=[]
        for index,pose in enumerate(row['batch']['slots']):
            if pose is None or not row['action_mask'][index]:continue
            cell=tuple(math.floor((pose['position_m'][i]-origin[i])/resolution) for i in range(3))
            if cell not in initial:novel.append(index)
        choices+=bool(novel);selected_new+=row['selected_index'] in novel
        ignored_new+=bool(novel) and row['selected_index'] not in novel
    return dict(decisions_with_valid_new_cell_pose=choices,selected_new_cell_poses=selected_new,
        decisions_choosing_other_action_with_new_cell_pose_available=ignored_new,
        feedback_results=len(report['execution_feedback']),
        feedback_results_with_zero_novelty=sum(x['new_sensor_voxels']==0 for x in report['execution_feedback']))


def summarize(root):
    read=lambda p:json.loads(p.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=read(root/'protocol.json');suite=protocol['suite'];frozen=root/'frozen/training'
    checks={};cases={c['id']:{} for c in suite['cases']};evidence=[];frames=0;reports={};gates={}
    checks['suite_frozen']=sha(root/'suite.yaml')==protocol['suite_sha256'] and yaml.safe_load((root/'suite.yaml').read_text())==suite
    checks['source_manifest_frozen']=sha(root/'source_manifest.json')==protocol['source_manifest_sha256']
    manifest=read(root/'source_manifest.json')
    checks['runtime_bundle_exact']=all(sha(frozen/p)==digest for p,digest in manifest.items())
    checks['models_unchanged']=all(sha(root/c['file'])==c['sha256']==sha(Path(c['source'])) for c in protocol['checkpoints'].values())
    checks['exact_declared_count']=len(protocol['planned'])==25 and len(cases)==5
    assert len({r['name'] for r in protocol['planned']})==len(protocol['planned'])
    for item in protocol['planned']:
        name=item['name'];directory=root/name;report=read(directory/'report.json');gate=read(directory/'evaluation_gate.json')
        depth=read(directory/'depth_evidence_audit.json');summary=gate['summary'];reports[name]=report;gates[name]=gate
        checks[name+':native_and_independent_audit']=report['passed'] and all(report['checks'].values()) and gate['passed'] and all(gate['checks'].values())
        checks[name+':report_hash']=sha(directory/'report.json')==gate['report_sha256']
        checks[name+':source_hashes']=all(sha(frozen/p)==digest for p,digest in report['source_sha256'].items())
        checks[name+':task_exact']=report['task_config']==yaml.safe_load((frozen/'configs'/item['config']).read_text())
        checks[name+':policy_contract_unchanged']=all(report['task_config'][k]==protocol['base_task'][k] for k in set(protocol['base_task'])-{'scene_override','comparison'})
        checks[name+':complete_budget']=summary['eval_steps']==suite['steps'] and abs(sum(t['elapsed_s'] for t in report['transitions'])-suite['steps'])<1e-4
        actual_frames=len(list((directory/'depth_frames').glob('*.npz')));frames+=actual_frames
        checks[name+':all_depth']=depth['passed'] and depth['calibration_contract']=='fx_fy_cx_cy_pixel_centers_v2' and depth['frames']==actual_frames==1+5*suite['steps']
        checks[name+':no_parameter_updates']=not report.get('training_updates') and report['checks']['no_parameter_changes']
        if item['checkpoint'] is not None:
            checks[name+':checkpoint_exact']=report['comparison_checkpoint']['sha256']==protocol['checkpoints'][item['checkpoint']]['sha256']
        else:checks[name+':rule_only']=not report['ppo_connected'] and report['policy']=='region_comparison_rule'
        cases[item['case']][item['variant']]=dict(summary=summary,competence=competence(summary,suite['case_gate']),
            selection_diagnostics=selection_diagnostics(report),
            final_24_steps_new_voxels=sum(t['new_sensor_voxels'] for t in report['transitions'][-24:]))
        evidence.extend([directory/'evaluation_gate.json',directory/'report.json',directory/'depth_evidence_audit.json',directory/'curriculum_progress_audit.json'])
    for case in cases:
        for mode in ['greedy','sampled']:
            before=case+'__before_'+mode;after=case+'__after_'+mode;a,b=reports[before],reports[after]
            checks[case+':'+mode+':same_task']=a['task_config']==b['task_config']
            checks[case+':'+mode+':same_physics_sensor_vehicle']=a['config']==b['config'] and a['vehicle']==b['vehicle']
            checks[case+':'+mode+':same_initial_observation']=gates[before]['initial_observation_sha256']==gates[after]['initial_observation_sha256']
            checks[case+':'+mode+':same_runtime']=a['source_sha256']==b['source_sha256']
        members=[case+'__'+v for v in cases[case]]
        checks[case+':all_selectors_same_initial_input']=len({gates[name]['initial_observation_sha256'] for name in members})==1
        checks[case+':all_selectors_same_physics']=all(reports[name]['config']==reports[members[0]]['config'] for name in members)
    checks['five_distinct_scenes_or_starts']=len({json.dumps(reports[c+'__rule']['task_config']['scene_override'],sort_keys=True) for c in cases})==5
    checks['all_new_depth_frames']=frames==25*481
    status=read(root/'driver_status.json')
    checks['all_processes_exited_zero']=status['status']=='complete' and status['completed_cases']==25 and len(status['stages'])==50 and all(s.get('exit_code')==0 for s in status['stages'])
    test_suites=list(ET.parse(root/'cpu_tests.xml').getroot().iter('testsuite'))
    checks['contract_tests_passed']=sum(int(s.attrib['tests']) for s in test_suites)==12 and all(int(s.attrib.get(k,0))==0 for s in test_suites for k in ['failures','errors','skipped'])
    integrity=all(checks.values());gate=promotion(cases,suite['promotion_gate'],integrity)
    counts={v:sum(c[v]['competence']['passed'] for c in cases.values()) for v in ['rule','before_greedy','after_greedy','before_sampled','after_sampled']}
    deltas={c:{m:{key:cases[c]['after_'+m]['summary'][key]-cases[c]['before_'+m]['summary'][key] for key in ['new_sensor_voxels','first_certified_connected_cells','distinct_new_cells_with_completed_observation','return_sum']} for m in ['greedy','sampled']} for c in cases}
    evidence.extend([root/'protocol.json',root/'source_manifest.json',root/'suite.yaml',root/'driver_status.json',root/'cpu_tests.xml'])
    result=dict(passed=integrity,checks=checks,failures=[k for k,v in checks.items() if not v],cases=cases,competence_pass_counts=counts,
        paired_changes=deltas,promotion_gate=gate,depth_frames=frames,training_steps=0,
        evidence=[dict(path=str(p),sha256=sha(p)) for p in evidence],
        scope='Five predeclared start/room variants, one training seed and one paired action seed. Zero-yaw initialization only. A local C1a gate, not full-area exploration or swarm competence.',
        full_area_exploration_proven=False,swarm_proven=False)
    (root/'validation_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(result['cases']);labels=[n.replace('_','\n') for n in names];fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True,constrained_layout=True)
    for ax,mode in zip(axes,['greedy','sampled']):
        before=[result['cases'][c]['before_'+mode]['summary']['distinct_new_cells_with_completed_observation'] for c in names]
        after=[result['cases'][c]['after_'+mode]['summary']['distinct_new_cells_with_completed_observation'] for c in names]
        rule=[result['cases'][c]['rule']['summary']['distinct_new_cells_with_completed_observation'] for c in names]
        ax.bar([i-.18 for i in range(5)],before,width=.34,color='#939da7',label='768-step model')
        ax.bar([i+.18 for i in range(5)],after,width=.34,color='#287c82',label='3840-step model')
        ax.scatter(range(5),rule,color='#b36c38',marker='D',s=30,label='Rule baseline',zorder=4)
        ax.axhline(2,color='#8a8a8a',linestyle='--',linewidth=.8,label='Minimum new-cell count')
        ax.set(xticks=range(5),xticklabels=labels,ylabel='Distinct new safe cells reached and observed',title='Greedy actions' if mode=='greedy' else 'Categorical actions, paired seed 23')
        ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    fig.suptitle('C1a: 5 cases x 5 selectors, 96 s each | frozen models, sensor, reward and execution\nCount threshold is one condition; full stage gate also checks safety and information',fontsize=10)
    fig.savefig(root/'validation_progress.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--plot',action='store_true');args=p.parse_args();result=summarize(args.root.resolve())
    if args.plot and result['passed']:plot(args.root,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['cases','checks','evidence','paired_changes']},indent=2));raise SystemExit(0 if result['passed'] else 2)
