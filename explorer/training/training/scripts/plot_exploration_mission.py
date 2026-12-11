#!/usr/bin/env python3
"""Plot recorded continuous exploration evidence; never invent hidden geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    report=json.loads(args.report.read_text())
    first=np.load(args.report.parent/'initial_map.npz')
    last=np.load(args.report.parent/'final_map.npz')
    rows=report['trace'];goals=report['goals']
    positions=np.array([report['frames'][0]['position_m'],*[r['position_m'] for r in rows]])
    origin=first['origin'];resolution=float(first['resolution'])
    layer=int((np.median(positions[:,2])-origin[2])/resolution)
    z=origin[2]+(layer+.5)*resolution
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    cmap=ListedColormap(['#d4d9e0','#ffffff','#38414c'])
    norm=BoundaryNorm([-1.5,-.5,.5,1.5],3)
    extent=[origin[0],origin[0]+first['state'].shape[0]*resolution,
            origin[1],origin[1]+first['state'].shape[1]*resolution]
    box=report['task_config']['map'];lo=box['surveyed_launch_min_m'];hi=box['surveyed_launch_max_m']
    for ax,data,title in zip(axes[0],(first,last),('Initial observed map','Final observed map + actual flight')):
        im=ax.imshow(data['state'][:,:,layer].T,origin='lower',extent=extent,cmap=cmap,norm=norm,interpolation='nearest')
        ax.add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],fill=False,linestyle='--',edgecolor='#ae7b00',label='Surveyed launch prior'))
        ax.scatter(*positions[0,:2],s=40,color='#007f8b',label='Start')
        if data is last:
            ax.plot(positions[:,0],positions[:,1],color='#007f8b',lw=1.8,label='Actual flight')
            scan_label_used=False
            clearance_label_used=False
            for i,g in enumerate(goals):
                p=g['pose'];x,y=p['position_m'][:2]
                if p.get('source')=='active_sweep':
                    ax.scatter(x,y,s=18,color='#ae7b00',marker='o',
                               label=None if scan_label_used else 'Active scan targets')
                    scan_label_used=True
                    continue
                if p.get('source')=='clearance_view':
                    ax.scatter(x,y,s=24,color='#77549c',marker='D' if g['completed'] else 'x',
                               label=None if clearance_label_used else 'Map-triggered observation')
                    clearance_label_used=True
                    continue
                ax.scatter(x,y,s=60,color='#d35239',marker='*' if g['completed'] else 'x')
                ax.annotate(str(i+1),(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
                ax.arrow(x,y,.5*np.cos(p['yaw_rad']),.5*np.sin(p['yaw_rad']),width=.01,head_width=.1,color='#d35239')
        ax.set(xlabel='World x (m)',ylabel='World y (m)',title=f'{title}; z = {z:.2f} m slice',
               xlim=(min(-3.,positions[:,0].min()-2),max(6.,positions[:,0].max()+2)),
               ylim=(min(-3.,positions[:,1].min()-2),max(7.,positions[:,1].max()+2)))
        ax.set_aspect('equal');ax.legend(fontsize=8,loc='upper right')
    cb=fig.colorbar(im,ax=axes[0,:],shrink=.6,ticks=[-1,0,1],pad=.01)
    cb.ax.set_yticklabels(['Unknown','Free','Occupied'])
    frames=report['frames'];times=[f['stamp']['time_s'] for f in frames]
    axes[1,0].step(times,np.cumsum([f['fusion']['new_sensor_voxels'] for f in frames]),where='post',color='#007f8b')
    for i,g in enumerate(goals):
        if g['completed'] and g['pose'].get('source')!='active_sweep':
            t=g['end_time_s'];axes[1,0].axvline(t,color='#9051a1',alpha=.4,lw=.8)
            axes[1,0].text(t,.04,f'Goal {i+1}',transform=axes[1,0].get_xaxis_transform(),rotation=90,fontsize=8)
    scans=[g for g in goals if g['completed'] and g['pose'].get('source')=='active_sweep']
    if scans:
        axes[1,0].axvspan(scans[0]['start_time_s'],scans[-1]['end_time_s'],color='#ae7b00',alpha=.12,label='Active scan phase')
        axes[1,0].legend(fontsize=8)
    axes[1,0].set(xlabel='Simulation time (s)',ylabel='Unique measured voxels',
                  title='Sensor evidence (launch prior excluded; not coverage %)')
    profile=report['profile'];names=list(profile);totals=[profile[k]['total_s'] for k in names]
    order=np.argsort(totals)
    labels=dict(candidate_generation='Candidates',candidate_ranking='Candidate ranking',
        trajectory_planning='Trajectory optimization',trajectory_revalidation='Trajectory checks',
        depth_render_and_fusion='Depth render + fusion',physics_control_step='Physics + control',
        route_clearance_mask='Route clearance',astar='A*',brake_planning='Braking',
        clearance_observation_candidates='Gap observation candidates')
    axes[1,1].barh([labels.get(names[i],names[i]) for i in order],[totals[i] for i in order],color='#007f8b')
    axes[1,1].set(xlabel='Measured wall-clock seconds',title='Serial module cost in this single-drone run')
    for ax in axes[1]:ax.grid(axis='x',alpha=.2)
    m=report['metrics']
    fig.suptitle(f'Continuous diagnostic — {m.get("completed_scan_goals",0)} scan / {m.get("completed_exploration_goals",m["completed_goals"])} exploration goals; stop: {report["stop_reason"]}\n'
                 f'Heuristic policy, real depth, no PPO; left launch prior: {m["exited_surveyed_launch"]}',fontsize=12)
    output=args.report.parent/'mission_summary.png';fig.savefig(output,dpi=170);plt.close(fig)
    print(output)


if __name__=='__main__':main()
