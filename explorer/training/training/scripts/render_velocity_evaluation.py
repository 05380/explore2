#!/usr/bin/env python3
"""CPU diagrams and H.264 replay from recorded Isaac evaluation evidence.

This is not a viewport recording: logged positions are interpolated for display.
No policy inference, physics, virtual depth or new mapping is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/racer_evaluation_media_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import yaml

COLORS = ['#247bd0','#df892e','#8d67bd','#278b76','#d75b6d','#6d8e31','#a2643a','#4ba1ad','#bc64a1','#a39c27','#4e5ca8','#d16e42','#47835b','#a45e7e','#607d8b','#7e7438']
GEOMETRY_COLORS = {'house': '#bc8c65', 'tree': '#4b9362', 'wall': '#646c7d'}
REPLAY_LABEL = '评估记录回放（约 1 s 位置采样并插值）；不是 Isaac 窗口逐帧录像'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_geometry(report, report_path, world=0):
    checkpoint = Path(report['checkpoint'])
    manifest = checkpoint.parent/'run_manifest.json'
    if not manifest.is_file():
        for parent in [checkpoint.parent, *report_path.parents]:
            plan_path = parent/'gate_plan.json'
            if plan_path.is_file():
                plan = json.loads(plan_path.read_text())
                manifest = Path(plan['original_checkpoint']).parent/'run_manifest.json'
                break
    if not manifest.is_file():
        raise ValueError('cannot locate the actual checkpoint scene manifest; do not substitute a presentation layout')
    meta = json.loads(manifest.read_text())
    config_value = meta.get('layout_config')
    if config_value is None:
        # Fresh u0 belongs to the periodic coordinator rather than a native
        # training segment. Its actual scene source is the frozen run snapshot.
        for parent in [checkpoint.parent, *report_path.parents]:
            candidate = parent/'source_snapshot/configs/planned_site_preview.yaml'
            if candidate.is_file():
                config_value = str(candidate)
                break
    if config_value is None:
        raise ValueError('frozen training scene config missing')
    config_path = Path(config_value)
    cfg = yaml.safe_load(config_path.read_text())
    # Import the frozen pure generator, without Torch/Isaac/GPU allocation.
    module_path = config_path.parent.parent/'training/racer_rmappo/planned_scene_layout.py'
    spec = importlib.util.spec_from_file_location('recorded_scene_layout', module_path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg['seed'] = int(report['layout_seed']) + 1009*world
    layout = module.make_irregular_layout(cfg)
    objects = []
    for kind, items in [('house',layout['buildings']), ('tree',layout['trees']), ('wall',layout['walls'])]:
        for item in items:
            if kind == 'tree':
                height = item['height']
                size = [2*item['radius'], 2*item['radius'], height]
                yaw = 0.
            else:
                height = item['eaves'] if kind == 'house' else item['height']
                size = [item['width'], item['depth'], height]
                yaw = math.radians(item['yaw_deg'])
            objects.append(dict(kind=kind, shape='cylinder' if kind=='tree' else 'box',
                                position_m=[item['x'],item['y'],height/2],size_m=size,yaw_rad=yaw))
    return objects, dict(layout_config=str(config_path), generator=str(module_path),
                         layout_seed=cfg['seed'], checks=layout['geometry_checks'])


def footprint(item):
    x,y,_ = item['position_m'];w,d,_ = item['size_m'];a=item['yaw_rad']
    if item['shape']=='cylinder':
        angle=np.arange(16)*2*np.pi/16
        return np.column_stack((x+w/2*np.cos(angle),y+d/2*np.sin(angle)))
    rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return np.array([[-w/2,-d/2],[w/2,-d/2],[w/2,d/2],[-w/2,d/2]])@rotation.T+[x,y]


def scene2d(ax, objects, regions=3):
    ax.set_facecolor('#f1f5ef')
    for item in objects:
        ax.add_patch(Polygon(footprint(item),closed=True,facecolor=GEOMETRY_COLORS[item['kind']],
                             edgecolor='white',linewidth=.3,alpha=.7))
    for angle in (np.arange(regions)+.5)*2*np.pi/regions:
        vector=np.array([np.cos(angle),np.sin(angle)])
        end=vector*75/np.max(np.abs(vector))
        ax.plot([0,end[0]],[0,end[1]],'--',color='#7e8590',lw=.7,alpha=.6)
    ax.set(xlim=(-75,75),ylim=(-75,75),xlabel='X / m',ylabel='Y / m')
    ax.set_aspect('equal');ax.grid(alpha=.15)


def scene3d(ax, objects):
    faces=[];colors=[]
    for item in objects:
        xy=footprint(item);h=item['size_m'][2]
        lo=np.column_stack((xy,np.zeros(len(xy))))
        hi=np.column_stack((xy,np.full(len(xy),h)))
        mesh=[hi]+[np.array([lo[i],lo[(i+1)%len(xy)],hi[(i+1)%len(xy)],hi[i]]) for i in range(len(xy))]
        faces.extend(mesh);colors.extend([GEOMETRY_COLORS[item['kind']]]*len(mesh))
    ax.add_collection3d(Poly3DCollection(faces,facecolors=colors,edgecolors='#50634e',linewidths=.12,alpha=.85))
    ax.zaxis.pane.set_facecolor('#e5ecdf');ax.zaxis.pane.set_alpha(1)
    ax.set(xlim=(-75,75),ylim=(-75,75),zlim=(0,5),xlabel='X / m',ylabel='Y / m',zlabel='Z / m')
    ax.set_box_aspect((150,150,30));ax.view_init(elev=32,azim=-59)
    ax.set_xticks([-75,-25,25,75]);ax.set_yticks([-75,-25,25,75]);ax.set_zticks([0,2.5,5])


def recorded_episode(report, world, episode=None):
    rows=report['trajectory_samples']
    if world<0 or world>=report['worlds'] or not rows:
        raise ValueError('no recorded trajectory for requested world')
    if episode is None:episode=rows[0]['episode_ids'][world]
    rows=[r for r in rows if r['episode_ids'][world]==episode]
    samples=[s for s in report['coverage_diagnostics']['samples'] if s['episode_ids'][world]==episode]
    if not rows or not samples:raise ValueError('no matching episode evidence')
    times=np.array([r['time_s'] for r in rows]);positions=np.array([r['positions'][world] for r in rows])
    if np.any(np.diff(times)<=0):raise ValueError('trajectory times must increase within a single episode')
    return rows,samples,times,positions,episode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--world',type=int,default=0)
    parser.add_argument('--episode',type=int)
    parser.add_argument('--movie',action='store_true')
    parser.add_argument('--speed',type=float,default=20.)
    parser.add_argument('--fps',type=int,default=12)
    args=parser.parse_args()
    if args.speed<=0 or not 1<=args.fps<=30:parser.error('positive speed and fps in 1..30 required')
    try:os.nice(10)
    except OSError:pass
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(font).exists():
        font_manager.fontManager.addfont(font);plt.rcParams['font.family']='Noto Sans CJK JP'
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':9})
    report=json.loads(args.report.read_text())
    if not report.get('passed') or report.get('schema')!='velocity_exploration_v1_evaluation':
        raise ValueError('completed real velocity evaluation report required')
    objects,geometry=load_geometry(report,args.report.resolve(),args.world)
    rows,samples,times,positions,episode=recorded_episode(report,args.world,args.episode)
    st=np.array([s['time_s'] for s in samples])
    volume=np.array([s['whole_map_coverage'][args.world] for s in samples])*100
    regions=np.array([s['region_coverage'][args.world] for s in samples])*100
    end=times[-1];count=positions.shape[1]
    mission=report.get('mission',{})
    target_percent=100*float(mission.get('target_coverage',report.get('target_coverage',.9)))
    label={'completed':'达到目标','collision':'碰撞终止','timeout':'到时终止','evaluation_deadline':'短时检查结束'}.get(mission.get('reason'),'评估结束')
    title=f"u{report['checkpoint_update']} · 地图 {report['layout_seed']} · {label} · 三维覆盖 {volume[-1]:.2f}%"
    args.output_dir.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(13,8.5));grid=fig.add_gridspec(3,2,width_ratios=[1.35,1],hspace=.38,wspace=.25)
    ax=fig.add_subplot(grid[:,0]);scene2d(ax,objects,count)
    for agent in range(count):
        path=positions[:,agent]
        ax.plot(path[:,0],path[:,1],color=COLORS[agent%len(COLORS)],lw=.85,label=f'无人机 {agent+1}')
        ax.scatter(*path[0,:2],color=COLORS[agent%len(COLORS)],marker='s',s=28,zorder=6)
        ax.scatter(*path[-1,:2],color=COLORS[agent%len(COLORS)],marker='^',s=48,zorder=6)
    ax.set_title('实际评估轨迹；方块为起点，三角为终点');ax.legend(loc='upper left',fontsize=7 if count>4 else 8,ncol=4 if count>4 else 1)
    for event in report.get('collision_events',[]):
        if event['world']==args.world:
            points=np.array(event['positions_m']);ax.scatter(points[:,0],points[:,1],marker='x',s=90,c='red',linewidths=2,zorder=8)
    cov=fig.add_subplot(grid[0,1]);cov.plot(st,volume,color='#203741',lw=2,label='全场三维体积')
    for agent in range(count):cov.plot(st,regions[:,agent],c=COLORS[agent%len(COLORS)],lw=.9,alpha=.85,label=f'责任区 {agent+1}')
    cov.axhline(target_percent,c='#cc4d3c',ls='--',lw=1,label=f'合格线 {target_percent:g}%')
    first_target=mission.get('time_to_target_s')
    if first_target is not None and first_target <= end:
        cov.axvline(first_target,c='#6b7e54',ls=':',lw=1,label='首次达到合格线')
    cov.set(xlim=(0,max(end,1)),ylim=(0,101),ylabel='三维体积覆盖 / %');cov.legend(fontsize=6 if count>4 else 7,ncol=4 if count>4 else 2);cov.grid(alpha=.2)
    height=fig.add_subplot(grid[1,1])
    speed=fig.add_subplot(grid[2,1])
    for agent in range(count):
        height.plot(times,positions[:,agent,2],color=COLORS[agent%len(COLORS)],lw=.9)
        vx=[r['body_velocity_local_mps'][args.world][agent][0] for r in rows]
        speed.plot(times,vx,color=COLORS[agent%len(COLORS)],lw=.8,alpha=.8)
    height.set(xlim=(0,max(end,1)),ylim=(0,5),ylabel='飞行高度 / m');height.grid(alpha=.2)
    speed.axhline(0,c='gray',lw=.6);speed.set(xlim=(0,max(end,1)),ylabel='机体前向速度 / m/s',xlabel='仿真时间 / s');speed.grid(alpha=.2)
    fig.suptitle(title,fontsize=15,y=.975)
    fig.text(.5,.025,'障碍真值仅作场景参照；轨迹与覆盖来自同一评估回合。',ha='center',fontsize=9,color='#59655d')
    fig.subplots_adjust(left=.06,right=.97,top=.91,bottom=.1)
    target=args.output_dir/'trajectory.png';fig.savefig(target,dpi=150);plt.close(fig)

    fig=plt.figure(figsize=(12.8,8),dpi=100)
    grid=fig.add_gridspec(2,2,width_ratios=[1.65,1],height_ratios=[1.3,1],left=.025,right=.96,top=.88,bottom=.10,hspace=.3,wspace=.15)
    view=fig.add_subplot(grid[:,0],projection='3d');scene3d(view,objects)
    top=fig.add_subplot(grid[0,1]);scene2d(top,objects,count);top.set_title('俯视位置与已飞轨迹',fontsize=10)
    graph=fig.add_subplot(grid[1,1]);graph.plot(st,volume,c='#203741',lw=1.6)
    graph.axhline(target_percent,c='#cc4d3c',ls='--',lw=1);graph.set(xlim=(0,max(end,1)),ylim=(0,101),xlabel='仿真时间 / s',ylabel='三维体积覆盖 / %');graph.grid(alpha=.2)
    cursor=graph.axvline(0,color='#3a75a7',lw=1)
    lines3=[];markers3=[];lines2=[];markers2=[]
    for agent in range(count):
        color=COLORS[agent%len(COLORS)]
        lines3.append(view.plot([],[],[],c=color,lw=1.5)[0]);markers3.append(view.plot([],[],[],marker='o',c=color,ms=6)[0])
        lines2.append(top.plot([],[],c=color,lw=.8)[0]);markers2.append(top.plot([],[],marker='o',c=color,ms=5,label=f'机 {agent+1}')[0])
    top.legend(fontsize=8,loc='upper left',ncol=3)
    fig.suptitle(title,fontsize=14,y=.975)
    stamp=fig.text(.5,.925,'',ha='center',fontsize=11)
    fig.text(.5,.055,REPLAY_LABEL,ha='center',fontsize=9,color='#536258')
    fig.text(.5,.025,'场景依据实际训练几何重建；高度视觉放大 6 倍；完整障碍真值只用于展示。',ha='center',fontsize=9,color='#536258')

    def update(t):
        idx=min(np.searchsorted(times,t,side='right'),len(times))
        idx=max(1,idx)
        current=np.array([[np.interp(t,times,positions[:,a,d]) for d in range(3)] for a in range(count)])
        for agent in range(count):
            path=np.vstack((positions[:idx,agent],current[agent]))
            lines3[agent].set_data(path[:,0],path[:,1]);lines3[agent].set_3d_properties(path[:,2])
            markers3[agent].set_data([current[agent,0]],[current[agent,1]]);markers3[agent].set_3d_properties([current[agent,2]])
            lines2[agent].set_data(path[:,0],path[:,1]);markers2[agent].set_data([current[agent,0]],[current[agent,1]])
        sample_idx=max(0,np.searchsorted(st,t,side='right')-1)
        cursor.set_xdata([t,t])
        status=label if t>=end else '探索中'
        stamp.set_text(f'仿真 {t:.1f} / {end:.1f} s    |    三维覆盖 {volume[sample_idx]:.2f}%    |    {status}')

    update(end);fig.canvas.draw();fig.savefig(args.output_dir/'trajectory_3d.png',dpi=150)
    media=dict(report=str(args.report.resolve()),report_sha256=sha(args.report),world=args.world,episode=episode,
               checkpoint_update=report['checkpoint_update'],layout_seed=report['layout_seed'],geometry=geometry,
               position_samples=len(times),sample_interval_median_s=float(np.median(np.diff(times))) if len(times)>1 else None,
               playback='CPU reconstruction with interpolated recorded positions, not a native viewport recording',
               vertical_visual_exaggeration=6,mission=mission,figures=['trajectory.png','trajectory_3d.png'],
               displayed_radial_regions=count,renderer_sha256=sha(Path(__file__)))
    if args.movie:
        import av
        actual_speed=min(args.speed,max(1.,end/20.))
        frame_times=np.r_[np.arange(times[0],end,actual_speed/args.fps),end]
        frame_times=np.r_[frame_times,np.full(args.fps*2,end)]
        movie=args.output_dir/'exploration_replay.mp4'
        with av.open(str(movie),'w',options={'movflags':'+faststart'}) as container:
            stream=container.add_stream('libx264',rate=args.fps)
            stream.width,stream.height=1280,800;stream.pix_fmt='yuv420p'
            stream.options={'crf':'23','preset':'fast'};stream.codec_context.thread_count=2
            for frame_index,t in enumerate(frame_times):
                update(float(t));fig.canvas.draw()
                rgb=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy()
                frame=av.VideoFrame.from_ndarray(rgb,format='rgb24')
                for packet in stream.encode(frame):container.mux(packet)
                if frame_index%120==0:print(f'RENDER_FRAME={frame_index}/{len(frame_times)}',flush=True)
            for packet in stream.encode():container.mux(packet)
        with av.open(str(movie)) as container:
            video=container.streams.video[0]
            decoded=sum(1 for _ in container.decode(video=0))
            if decoded!=len(frame_times) or video.width!=1280 or video.height!=800:
                raise RuntimeError('encoded video failed decode verification')
        media.update(movie=str(movie.resolve()),movie_frames=decoded,fps=args.fps,playback_speed=actual_speed,
                     movie_duration_s=decoded/args.fps,video_decoded_verified=True)
    plt.close(fig)
    (args.output_dir/'media_manifest.json').write_text(json.dumps(media,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':True,'output':str(args.output_dir.resolve()),'movie':media.get('movie')},ensure_ascii=False))


if __name__=='__main__':main()
