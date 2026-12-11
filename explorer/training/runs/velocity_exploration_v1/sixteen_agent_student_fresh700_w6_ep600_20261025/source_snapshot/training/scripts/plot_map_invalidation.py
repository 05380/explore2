#!/usr/bin/env python3
"""Plot measured braking against an explicitly synthetic planning-map change."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.native_trajectory import BSplineTrajectory,VehicleLimits


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();r=json.loads(args.report.read_text())
    assert r['case']=='map_invalidation'
    fault=next(e for e in r['events'] if e['event']=='DIAGNOSTIC_MAP_CHANGE')
    limits=VehicleLimits.from_config(r['vehicle']);resolution=r['task_config']['map']['resolution']
    center=np.array(r['task_config']['map']['origin'])+(np.array(fault['cell'])+.5)*resolution
    physical=[s for row in r['trace'] for s in row['substeps']]
    times=np.array([s['time_s'] for s in physical]);positions=np.array([s['position_m'] for s in physical])
    speed=np.linalg.norm([s['velocity_mps'] for s in physical],axis=1)
    def gap(p):return np.linalg.norm(np.maximum(np.abs(p-center)-resolution/2,0),axis=1)-limits.radius
    old=next(p['trajectory'] for p in r['plans'] if p['kind']=='GOAL')
    trajectory=BSplineTrajectory(old['knots'],old['position_controls'],old['yaw_controls'],old['start_time_s'])
    ref_times=np.linspace(fault['time_s'],trajectory.end_time,200)
    ref=[trajectory.sample(t) for t in ref_times]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].plot(times,speed,color='#007f8b',label='Measured speed')
    axes[0].plot(ref_times,[np.linalg.norm(x.velocity) for x in ref],color='#888888',linestyle='--',label='Invalidated reference (not executed)')
    axes[0].axhline(.1,color='#ad7400',linestyle=':',label='Safe-stop speed threshold')
    axes[0].set(ylabel='Speed (m/s)',title='Real physics: reference replaced before next control')
    axes[1].plot(times,gap(positions),color='#007f8b',label='Measured conservative gap')
    axes[1].plot(ref_times,gap(np.array([x.position for x in ref])),color='#888888',linestyle='--',label='Invalidated reference (not executed)')
    axes[1].axhline(limits.obstacle_gap,color='#c34435',linestyle=':',label='Required exterior gap')
    axes[1].set(ylabel='Gap to synthetic voxel (m)',title='Synthetic occupancy used only by planner')
    for ax in axes:
        ax.axvline(fault['time_s'],color='#b15241',linestyle=':',label='Map update + certified brake')
        ax.set_xlabel('Simulation time (s)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Native map-invalidation diagnostic; real depth and scene unchanged\nNot a moving-obstacle perception test',fontsize=11)
    output=args.report.parent/'map_invalidation_summary.png';fig.savefig(output,dpi=160);plt.close(fig);print(output)


if __name__=='__main__':main()
