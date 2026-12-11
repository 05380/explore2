#!/usr/bin/env python3
"""Create CPU replay media for finished evaluations without touching Isaac jobs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def gallery(output):
    cards=[];records=[]
    for path in sorted(output.rglob('media_manifest.json')):
        try:meta=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):continue
        folder=path.parent.relative_to(output)
        m=meta.get('mission',{});coverage=m.get('final_whole_map_coverage')
        title=f"{folder} · u{meta['checkpoint_update']} · 地图 {meta['layout_seed']}"
        detail=(f"三维覆盖 {coverage:.2%} · 仿真 {m.get('duration_s',0):.1f} 秒 · {m.get('reason','')}"
                if coverage is not None else '记录轨迹')
        images=''.join(f'<a href="{html.escape(str(folder/name),quote=True)}"><img loading="lazy" src="{html.escape(str(folder/name),quote=True)}"></a>' for name in meta['figures'])
        video=''
        if meta.get('movie'):
            video=f'<video controls preload="metadata" src="{html.escape(str(folder/"exploration_replay.mp4"),quote=True)}"></video>'
        cards.append(f'<section><h2>{html.escape(title)}</h2><p>{html.escape(detail)}</p>{video}<div>{images}</div></section>')
        records.append(dict(directory=str(path.parent),checkpoint_update=meta['checkpoint_update'],
                            layout_seed=meta['layout_seed'],mission=m,movie=meta.get('movie')))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>RACER 评估轨迹与回放</title><style>body{font:16px sans-serif;max-width:1320px;margin:24px auto;background:#eef2f4;color:#24343b}section{background:white;padding:20px;margin:20px 0;border-radius:12px}h2{font-size:20px}video{width:100%;max-width:1000px}img{width:48%;vertical-align:top}p{line-height:1.6}</style>
<h1>评估轨迹与回放</h1><p>三机实际评估记录；动画按约每秒保存的位置插值，场景按训练几何重建，非 Isaac 窗口录像。三维图高度视觉放大 6 倍。新评估完成后自动加入；页面每 30 秒刷新。</p>'''
    page+=''.join(cards) if cards else '<p>等待完成的评估记录。</p>'
    (output/'index.html').write_text(page+'</html>')
    write_json(output/'media_index.json',records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',action='append',required=True,help='LABEL=EVALUATION_DIRECTORY')
    parser.add_argument('--state',type=Path,required=True,help='finite native coordinator status to watch')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--renderer',type=Path,default=Path(__file__).with_name('render_velocity_evaluation.py'))
    parser.add_argument('--python',default='/home/lww4090/anaconda3/envs/NavRL/bin/python')
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    roots={label:Path(path) for label,path in (value.split('=',1) for value in args.input)}
    if any(not label or Path(label).name!=label for label in roots):parser.error('input labels must be simple names')
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    state_path=output/'media_watch_state.json'
    if state_path.exists():parser.error('watcher already has state; do not duplicate it')
    state=dict(status='watching',pid=os.getpid(),renderer=str(args.renderer.resolve()),
               renderer_sha256=sha(args.renderer),jobs=[],failures=[],native_jobs_started=False)

    def write():
        state['heartbeat_at']=datetime.now(timezone.utc).isoformat();write_json(state_path,state)

    completed={};failed={}
    try:
        while True:
            if sha(args.renderer)!=state['renderer_sha256']:raise RuntimeError('frozen renderer changed')
            found=False
            for label,root in roots.items():
                for report in sorted(root.rglob('*.json')) if root.exists() else []:
                    try:r=json.loads(report.read_text())
                    except (OSError,json.JSONDecodeError):continue
                    if not isinstance(r,dict) or not r.get('passed') or r.get('schema')!='velocity_exploration_v1_evaluation':continue
                    digest=sha(report);key=str(report.resolve())
                    destination=output/label/report.relative_to(root).with_suffix('')
                    manifest=destination/'media_manifest.json'
                    if manifest.is_file():
                        existing=json.loads(manifest.read_text())
                        if existing['report_sha256']==digest and existing.get('video_decoded_verified'):
                            completed[key]=digest;continue
                    if completed.get(key)==digest or failed.get(key)==digest:continue
                    found=True
                    destination.mkdir(parents=True,exist_ok=True)
                    command=[args.python,str(args.renderer),str(report),'--output-dir',str(destination),'--movie']
                    environment=dict(os.environ,MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/racer_auto_media_mpl',
                                     OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    job=dict(report=key,output=str(destination),command=command)
                    with (destination/'render.log').open('w') as log:
                        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=environment)
                        job['pid']=child.pid;state['jobs'].append(job)
                        state.update(status='rendering',current_report=key);write()
                        while child.poll() is None:time.sleep(5);write()
                        job['exit_code']=child.returncode
                    if child.returncode or not manifest.is_file():
                        failed[key]=digest;state['failures'].append(dict(report=key,output=str(destination),exit_code=child.returncode))
                    else:completed[key]=digest
                    state.update(status='watching',completed_reports=len(completed));write();gallery(output)
            gallery(output)
            status=json.loads(args.state.read_text()).get('status')
            state['native_coordinator_status']=status;write()
            if args.once or status in {'completed','failed','cancelled'}:
                state['status']='completed_with_errors' if failed else 'completed';break
            if not found:time.sleep(10)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());traceback.print_exc()
    finally:write();gallery(output)
    return 1 if state['status'] in {'failed','completed_with_errors'} else 0


if __name__=='__main__':raise SystemExit(main())
