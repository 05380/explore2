#!/usr/bin/env python3
"""Visualize actual saved depth-fusion voxels; never substitute scene truth.

Legacy NPZs contain mapped FREE voxels and 2D known/frontier masks, but do not
contain the complete 3D occupied/unknown state. The viewer labels that limit.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/tmp/racer_fused_maps_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def packed(mask):
    return base64.b64encode(np.packbits(mask.reshape(-1),bitorder='little').tobytes()).decode()


def free_points(free,origin,resolution,budget=16000):
    indices=np.argwhere(free)
    indices=indices[::max(1,int(np.ceil(len(indices)/budget)))]
    return origin+(indices[:,::-1]+.5)*resolution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--update',type=int,default=600)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();run=args.run.resolve();out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Noto Sans CJK JP'
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False})
    packets=[];sources={};files=[]
    for report_path in sorted((run/'evaluations'/f'update_{args.update:06d}').glob('map_*.json')):
        report=json.loads(report_path.read_text())
        if not report.get('passed'):continue
        source=Path(report['coverage_diagnostics']['map_snapshots'])
        if not source.exists():continue
        sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
        sources[str(report_path)]=hashlib.sha256(report_path.read_bytes()).hexdigest()
        with np.load(source) as archive:
            origin=archive['origin_xyz_m'];resolution=float(archive['resolution_m'])
            available=[]
            for meta in report['coverage_diagnostics']['snapshot_metadata']:
                if meta['world']!=0:continue
                key=meta['key'];free_key=key+'_mapped_free_3d'
                if free_key not in archive:continue
                free=archive[free_key];known=archive[key+'_known'];frontier=archive[key+'_frontier']
                full_key=key+'_observed_state_3d'
                state=archive[full_key] if full_key in archive else None
                traces=[[] for _ in range(report['agents_per_world'])]
                for sample in report['trajectory_samples']:
                    if sample['time_s']>meta['time_s']:break
                    for agent,position in enumerate(sample['positions'][0]):traces[agent].append(position)
                packet=dict(seed=report['layout_seed'],step=meta['step'],time_s=meta['time_s'],
                    shape=list(free.shape),origin=origin.tolist(),resolution=resolution,
                    free_bits=packed(free),known_bits=packed(known),frontier_bits=packed(frontier),
                    free_voxels=int(free.sum()),known_columns=int(known.sum()),
                    occupied_bits=None if state is None else packed(state==1),traces=traces,
                    raw_npz=os.path.relpath(source,out),source_key=free_key)
                packets.append(packet);available.append((meta,free.copy(),known.copy(),frontier.copy(),traces))
            if not available:continue
            meta,free,known,frontier,traces=available[-1]
            extent=[origin[0],origin[0]+free.shape[2]*resolution,origin[1],origin[1]+free.shape[1]*resolution]
            points=free_points(free,origin,resolution)
            fig=plt.figure(figsize=(11,8),constrained_layout=True)
            axes=[fig.add_subplot(2,2,i) for i in (1,2,3)]
            for ax,image,title in [(axes[0],known,'相机建图：已知空间的水平投影'),
                                   (axes[1],free[0],'实际FREE切片：0–0.5 m'),
                                   (axes[2],free[3],'实际FREE切片：1.5–2 m')]:
                ax.imshow(image,origin='lower',extent=extent,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                for agent,trace in enumerate(traces):
                    t=np.asarray(trace)
                    if len(t):ax.plot(t[:,0],t[:,1],lw=.6,color=['#0077BB','#EE7733','#009988'][agent%3])
                ax.set(title=title,xlabel='X / m',ylabel='Y / m')
            view=fig.add_subplot(2,2,4,projection='3d')
            if len(points):view.scatter(points[:,0],points[:,1],points[:,2],c=points[:,2],cmap='cividis',s=.3,rasterized=True,vmin=0,vmax=5)
            view.set(xlabel='X / m',ylabel='Y / m',zlabel='Z / m',title='实际融合FREE体素（抽样显示）',zlim=(0,5))
            view.set_box_aspect((150,150,30))
            fig.suptitle(f"u{args.update} · 地图{report['layout_seed']} · {meta['time_s']:g}s真实融合结果\n白色为已知/该层FREE；FREE切片黑色包含未知或障碍；未叠加真值障碍",fontsize=12)
            stem=f"map_{report['layout_seed']}_t{meta['time_s']:g}s"
            for suffix in ('png','svg'):
                target=out/f'{stem}.{suffix}';fig.savefig(target,dpi=450,bbox_inches='tight');files.append(target.name)
            plt.close(fig)
            print('MAP',report['layout_seed'],meta['time_s'],flush=True)
    if not packets:raise ValueError('no saved actual fused map snapshots found')
    header='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>u600深度融合地图</title>
<style>body{font:16px sans-serif;max-width:1480px;margin:20px auto;background:#eef2f4;color:#23343c;padding:0 12px}header,article{background:white;padding:18px;border-radius:10px;margin:12px 0}p{line-height:1.65}canvas{width:49%;background:#20272c;border:1px solid #9ca7ae;touch-action:none}select,input,button{font:inherit;margin:8px}a{color:#176490}img{max-width:98%}@media(max-width:900px){canvas{width:98%}}</style>
<header><h1>u600：深度相机实际融合地图</h1><p>左图可查看时间快照、水平已知投影和各高度FREE切片；右图是实际融合FREE体素点图，可拖动旋转、滚轮缩放，高度显示放大6倍。未叠加场景真值障碍。旧快照只有三维FREE掩码和二维known/frontier，无法把非FREE位置进一步区分为未知或障碍。</p><label>地图与时刻 <select id="snapshot"></select></label><label>二维显示 <select id="mode"><option value="free">当前高度层FREE</option><option value="known">任一高度已知投影</option><option value="frontier">已知投影与frontier</option></select></label><label>高度层 <input id="layer" type="range" min="0" max="9" value="3"><span id="zlabel"></span></label><button id="reset">重置视角</button><p id="info"></p></header><article><canvas id="map" width="720" height="720"></canvas><canvas id="cloud" width="720" height="720"></canvas><p>切片浅色＝FREE；深色＝未记录为FREE（可能未知或障碍）。水平投影浅色＝至少一个高度已知，橙色＝frontier。彩色线为截至该快照时刻的实际三机轨迹。</p></article>'''
    header=header.replace('u600', f'u{args.update}')
    header=header.replace('<option value="free">当前高度层FREE</option>',
        '<option value="free">当前高度层FREE</option><option value="state">三态占据切片（有完整状态时）</option>')
    html=header+'<script>const snapshots='+json.dumps(packets,separators=(',',':'))+';</script>'
    html+='''<script>
const choice=document.getElementById('snapshot'),mode=document.getElementById('mode'),layer=document.getElementById('layer');
const canvas=document.getElementById('map'),ctx=canvas.getContext('2d'),cloud=document.getElementById('cloud'),cx=cloud.getContext('2d');
const colors=['#33BBEE','#EE7733','#009988'];let current,free,known,frontier,occupied,points=[],yaw=-.7,pitch=.6,zoom=1,drag=null;
function bytes(x){return Uint8Array.from(atob(x),c=>c.charCodeAt(0));}function bit(a,i){return (a[i>>3]>>(i&7))&1;}
snapshots.forEach((s,i)=>{let o=document.createElement('option');o.value=i;o.text=`地图${s.seed} · ${s.time_s}s`;choice.appendChild(o);});
function select(){current=snapshots[+choice.value];free=bytes(current.free_bits);known=bytes(current.known_bits);frontier=bytes(current.frontier_bits);occupied=current.occupied_bits?bytes(current.occupied_bits):null;mode.querySelector('option[value="state"]').disabled=!occupied;if(!occupied&&mode.value==='state')mode.value='free';points=[];let step=Math.max(1,Math.ceil(current.free_voxels/14000)),seen=0;
let [nz,ny,nx]=current.shape;for(let i=0;i<nz*ny*nx;i++){if(!bit(free,i))continue;if(seen++%step)continue;let z=Math.floor(i/(ny*nx)),j=i%(ny*nx),y=Math.floor(j/nx),x=j%nx;points.push([current.origin[0]+(x+.5)*current.resolution,current.origin[1]+(y+.5)*current.resolution,current.origin[2]+(z+.5)*current.resolution,z]);}
document.getElementById('info').innerHTML=`FREE体素：${current.free_voxels.toLocaleString()}；二维已知格：${current.known_columns.toLocaleString()}；${occupied?'完整三态已保存：浅色自由、红色占据、深色未知':'旧快照没有完整三态'}；<a href="${current.raw_npz}">原始NPZ</a>。真实快照键：${current.source_key}`;drawMap();drawCloud();}
function drawMap(){let [nz,ny,nx]=current.shape,z=+layer.value,off=document.createElement('canvas');off.width=nx;off.height=ny;let oc=off.getContext('2d'),im=oc.createImageData(nx,ny);for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){let i=y*nx+x,j=((ny-1-y)*nx+x)*4,value=(mode.value==='free'||mode.value==='state')?bit(free,z*ny*nx+i):bit(known,i);let c=value?232:34;im.data[j]=c;im.data[j+1]=value?239:42;im.data[j+2]=value?242:48;im.data[j+3]=255;if(mode.value==='state'&&occupied&&bit(occupied,z*ny*nx+i)){im.data[j]=204;im.data[j+1]=80;im.data[j+2]=64;}if(mode.value==='frontier'&&bit(frontier,i)){im.data[j]=238;im.data[j+1]=119;im.data[j+2]=51;}}
oc.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(off,0,0,720,720);current.traces.forEach((trace,a)=>{ctx.strokeStyle=colors[a%3];ctx.lineWidth=1.4;ctx.beginPath();trace.forEach((p,i)=>{let x=(p[0]-current.origin[0])/(nx*current.resolution)*720,y=720-(p[1]-current.origin[1])/(ny*current.resolution)*720;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();});document.getElementById('zlabel').textContent=`${z*current.resolution}–${(z+1)*current.resolution}m`;}
function project(p){let x=p[0],y=p[1],z=(p[2]-2.5)*6,u=Math.cos(yaw)*x-Math.sin(yaw)*y,v=Math.sin(yaw)*x+Math.cos(yaw)*y;return [360+u*3.3*zoom,360-(v*Math.sin(pitch)+z*Math.cos(pitch))*3.3*zoom];}
function drawCloud(){cx.fillStyle='#20272c';cx.fillRect(0,0,720,720);for(let p of points){let q=project(p),t=p[3]/9;cx.fillStyle=`rgb(${Math.round(45+190*t)},${Math.round(100+105*t)},${Math.round(180-95*t)})`;cx.fillRect(q[0],q[1],1.6,1.6);}current.traces.forEach((trace,a)=>{cx.strokeStyle=colors[a%3];cx.lineWidth=1.6;cx.beginPath();trace.forEach((p,i)=>{let q=project(p);i?cx.lineTo(...q):cx.moveTo(...q);});cx.stroke();});cx.fillStyle='#eff3f5';cx.font='16px sans-serif';cx.fillText(`实际FREE体素抽样 ${points.length} 点（非真值模型）`,15,25);}
cloud.onpointerdown=e=>{drag=[e.clientX,e.clientY];cloud.setPointerCapture(e.pointerId);};cloud.onpointerup=()=>drag=null;cloud.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(.08,Math.min(1.5,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];drawCloud();};cloud.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));drawCloud();};
choice.onchange=select;mode.onchange=drawMap;layer.oninput=drawMap;document.getElementById('reset').onclick=()=>{yaw=-.7;pitch=.6;zoom=1;drawCloud();};
choice.value=snapshots.length-1;select();</script>'''
    for name in files:
        if name.endswith('.png'):html+=f'<article><a href="{name}"><img loading="lazy" src="{name}"></a></article>'
    html+='</html>'
    (out/'index.html').write_text(html)
    manifest=dict(update=args.update,created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        actual_fused_map=True,ground_truth_included_in_viewer=False,snapshots=len(packets),
        maps=sorted({s['seed'] for s in packets}),full_3d_occupancy_available=all(s['occupied_bits'] is not None for s in packets),
        data_limit=('' if all(s['occupied_bits'] is not None for s in packets) else
                    'Legacy false FREE mask entries cannot distinguish UNKNOWN from OCCUPIED.'),
        source_sha256=sources,figures=files,
        snapshot_statistics=[{k:v for k,v in s.items() if k in ('seed','time_s','shape','free_voxels','known_columns','source_key')} for s in packets])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'data-manifest.md').write_text(f'# 实际融合地图来源\n\n数据来自本轮u{args.update}单任务评估NPZ的mapped_free_3d、known与frontier；如已保存observed_state_3d则启用三态切片，不使用explorable_free_3d真值数组作展示。每张静态PNG为450 DPI，同时保存SVG；交互切片使用原始位图，三维点图仅为已保存FREE体素的确定性抽样。来源SHA256与快照键见manifest.json。旧数据没有完整三维三态占据状态，因此非FREE不能直接标成未知。\n')
    print(json.dumps(dict(passed=True,index=str(out/'index.html'),maps=manifest['maps'],snapshots=len(packets)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
