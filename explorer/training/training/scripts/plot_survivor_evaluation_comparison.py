#!/usr/bin/env python3
"""Compare the same u600/maps under whole-team-stop and individual retirement."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args();run=args.run.resolve()
    summary=json.loads((run/'comparison.json').read_text())
    plan=json.loads((run/'evaluation_plan.json').read_text())
    rows=summary['maps'];fig,axes=plt.subplots(1,len(rows),figsize=(6*len(rows),4.8),squeeze=False,constrained_layout=True)
    for ax,row in zip(axes[0],rows):
        seed=row['layout_seed']
        old=json.loads((Path(plan['baseline_run'])/'evaluations/update_000600'/f'map_{seed}.json').read_text())
        new=json.loads(Path(row['report']).read_text())
        for report,label,color in ((old,'Original: whole team stops','#a85b51'),(new,'Retire failed agents; others continue','#247bd0')):
            samples=report['coverage_diagnostics']['samples']
            ax.plot([s['time_s'] for s in samples],[100*s['whole_map_coverage'][0] for s in samples],label=label,color=color,lw=2)
        for event in new['collision_events']:
            ax.axvline(event.get('time_s',(event['step']+1)*.1),color='#777777',alpha=.35,ls=':')
        ax.axhline(90,color='#19846b',ls='--',lw=1,label='90% target')
        ax.set(xlim=(0,600),ylim=(0,100),xlabel='Mission simulation time (s)',ylabel='Explorable free volume (%)',
            title=f"Map {seed}\n{row['baseline_coverage']*100:.2f}% -> {row['coverage']*100:.2f}%; {row['surviving_agents']}/16 remaining")
        ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False,loc='lower right')
    fig.suptitle('Unchanged u600 policy / same scene seeds and 600 s deadline / different failure protocols',fontsize=12)
    out=run/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'survivor_comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'output':str(out/'survivor_comparison.png'),'completed_maps':len(rows),'all_maps_complete':summary['complete']}))


if __name__=='__main__':main()
