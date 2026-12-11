#!/usr/bin/env python3
"""Plot audited scaling results, optionally after the owned experiment finishes."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();root=args.directory.resolve();start=time.monotonic()
    while args.wait:
        status=json.loads((root/'status.json').read_text())
        if status['stage']=='comparison_complete':break
        if status['stage'] in ('review_required','stopped_at_case_boundary'):
            raise RuntimeError('experiment did not complete; no comparison figure generated')
        if time.monotonic()-start>7200:raise TimeoutError('comparison figure wait exceeded two hours')
        time.sleep(10)
    source=root/'comparison.json';review=json.loads(source.read_text())
    if not review['passed']:raise ValueError('audited complete results required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=review['cases'];labels=['4 worlds × 192','8 worlds × 96'];colors=['#4477AA','#EE7733']
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    panels=[('samples_per_s','Sample throughput (samples/s)',1.),
        ('late_samples_after_60s','Samples after episode age 60 s',1.),
        ('sampled_gpu_peak_mib','Sampled GPU peak (GiB)',1/1024.),
        ('peer_truncated_episodes','Episodes truncated by a peer',1.)]
    for ax,(key,title,scale) in zip(axes.flat,panels):
        values=[c.get(key,0)*scale for c in cases]
        bars=ax.bar(labels,values,color=colors,width=.55)
        ax.bar_label(bars,labels=[f'{v:.2f}' if key in ('samples_per_s','sampled_gpu_peak_mib') else str(int(v)) for v in values],padding=4)
        ax.set_title(title);ax.set_ylim(0,max(max(values)*1.2,1));ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Isaac full-pipeline scaling: 1,536 samples and 2 PPO updates per case\nSame initial learner; one trial; episode-age distributions differ',fontsize=12)
    fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.svg');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
    resource_hashes={}
    for case,label,color in zip(cases,labels,colors):
        path=root/(case['case']+'_resources.jsonl')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        resource_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        valid=[r for r in rows if r.get('gpu_used_mib') is not None]
        times=[(r['time_unix']-rows[0]['time_unix'])/60. for r in valid]
        axes[0].plot(times,[r['gpu_used_mib']/1024. for r in valid],label=label,color=color)
        axes[1].plot(times,[r['gpu_utilization_percent'] for r in valid],label=label,color=color)
    for ax in axes:ax.legend();ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Whole-GPU memory (GiB)');axes[1].set_ylabel('Whole-GPU utilization (%)')
    axes[1].set_xlabel('Native process wall time (minutes)')
    axes[0].set_title('Periodic GPU monitoring (includes startup; not an exact allocation peak)')
    fig.savefig(root/'resources.png',dpi=180);fig.savefig(root/'resources.svg');plt.close(fig)
    (root/'figure_manifest.json').write_text(json.dumps(dict(
        comparison_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),resource_sha256=resource_hashes,
        plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files=['comparison.png','comparison.svg','resources.png','resources.svg']),indent=2)+'\n')
    print('Wrote comparison and resource PNG/SVG figures from audited results.')


if __name__=='__main__':main()
