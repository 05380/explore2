#!/usr/bin/env python3
"""Read-only export of legacy 16-agent logs; never starts training or Isaac."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'runs/velocity_exploration_v1'
OUT = ROOT / 'legacy_reference_16agent_viewer_20261028'

def main():
    reports = []
    for path in sorted(ROOT.glob('*.json')) + sorted(ROOT.glob('*/eval*.json')):
        try:
            d = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if d.get('schema') != 'velocity_exploration_v1_evaluation' or d.get('agents_per_world') != 16:
            continue
        if not d.get('passed') or not d.get('trajectory_samples'):
            continue
        reports.append((path, d))
    runs = []
    for p in sorted(ROOT.iterdir()):
        mf, log = p / 'run_manifest.json', p / 'metrics.jsonl'
        if not mf.is_file() or not log.is_file() or 'student' in p.name:
            continue
        m = json.loads(mf.read_text())
        if m.get('agents_per_world') != 16:
            continue
        matched = [(f, d) for f, d in reports if Path(d.get('checkpoint', '')).parent.name == p.name]
        if not matched:
            continue
        rows = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
        assert rows and all(isinstance(r['update'], int) for r in rows)
        cfg = m['config']
        evals = []
        for f, d in matched:
            assert all(len(w) == 16 for s in d['trajectory_samples'] for w in s['positions'])
            evals.append(dict(name=f.name, source=str(f), update=d.get('checkpoint_update'),
                steps=d['steps'], worlds=d['worlds'], metrics=d['metrics'],
                events=d.get('collision_events', []), samples=d['trajectory_samples']))
        runs.append(dict(name=p.name, worlds=m['worlds'], config=cfg, source=str(p),
                         resume=m.get('resume'), rows=rows, evaluations=evals))
    assert runs
    OUT.mkdir(exist_ok=True)
    data = dict(runs=runs, default='yaw_forward_style_full_12w_u30')
    template = Path(__file__).parent / 'assets/legacy_sixteen_agent_viewer.html'
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    (OUT/'index.html').write_text(template.read_text().replace('__DATA__', encoded))
    audit = dict(runs=len(runs), reports=sum(len(r['evaluations']) for r in runs),
                 training_rows=sum(len(r['rows']) for r in runs), agents_per_world=16,
                 sources=[dict(run=r['name'], training=[r['rows'][0]['update'],r['rows'][-1]['update']],
                               evaluations=[e['source'] for e in r['evaluations']]) for r in runs])
    (OUT/'data_manifest.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps({'output':str(OUT/'index.html'),**{k:v for k,v in audit.items() if k!='sources'}},ensure_ascii=False))

if __name__ == '__main__': main()
