#!/usr/bin/env python3
"""Plot all logged velocity PPO reward components in applied reward units."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.metrics.parent/"run_manifest.json").read_text())
    scale=float(manifest["config"]["reward"].get("total_scale",1.))
    phase_boundary=manifest['config'].get('training',{}).get('reward_phase_start_update')
    rows=[]
    for line in args.metrics.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A reader may encounter the tail of a currently written metric row.
            if line.strip():
                continue
    if not rows:
        parser.error("no completed PPO metric rows")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x=np.array([r["update"] for r in rows])
    actual=np.array([r["rollout/reward_mean"] for r in rows])
    parts=sorted({k for r in rows for k in r if k.startswith("reward/")})
    values={k:np.array([r.get(k,0.) for r in rows])*scale for k in parts}
    reconstructed=sum(values.values())
    error=float(np.abs(actual-reconstructed).max())
    if not np.all(np.isfinite(actual)) or error>1e-5:
        raise ValueError(f"reward components do not reconstruct the applied reward: {error}")
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    axes[0,0].plot(x,actual,label="applied total",color="#0072B2",lw=2)
    axes[0,0].plot(x,reconstructed,"--",label="sum of every component",color="#D55E00")
    groups=[(axes[0,1],"Safety rewards",("near_obstacle","predictive_obstacle","action_conditioned_obstacle",
                                        "near_peer","predictive_peer","rvo_peer","boundary_outward")),
            (axes[1,0],"Information and rule guidance",("information_gain","late_information_gain","rule_potential","reference_yaw_style",
                                                       "reference_forward_style","completion","target_milestone",
                                                       "completion_quality","teacher_potential","teacher_arrival")+
             tuple(k.removeprefix('reward/') for k in values if k.startswith('reward/coverage_milestone_'))),
            (axes[1,1],"Terminal and motion costs",("terminal","action_smoothness","blind_motion","vertical_action","step",
                                                  "student_invalid_goal"))]
    plotted=set()
    for ax,title,names in groups:
        for name in names:
            key="reward/"+name
            if key in values:
                ax.plot(x,values[key],label=name)
                plotted.add(key)
        ax.set_title(title)
    missing=set(parts)-plotted
    if missing:
        raise ValueError(f"unplotted reward components: {missing}")
    axes[0,0].set_title("Reward reconstruction")
    for ax in axes.flat:
        if phase_boundary is not None:
            ax.axvline(phase_boundary,color='gray',linestyle=':',lw=1,
                       label=f'80/85 bonuses after u{phase_boundary}')
        ax.axhline(0,color="black",lw=.5,alpha=.3)
        ax.set(xlabel="PPO update",ylabel="applied reward / agent step")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7,frameon=False)
    fig.suptitle(f"Full reward breakdown, scale={scale:g}; stochastic training rollouts")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160)
    plt.close(fig)
    record=dict(passed=True,updates=int(x[-1]),reward_scale=scale,component_keys=parts,
                maximum_reconstruction_error=error,metrics_source=str(args.metrics.resolve()))
    args.output.with_suffix(".json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
