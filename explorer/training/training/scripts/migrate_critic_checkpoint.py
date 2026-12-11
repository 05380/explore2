#!/usr/bin/env python3
"""Create a separate pose_v2 critic checkpoint; never overwrite the source."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from racer_rmappo.critic_contract import migrate_pose_critic

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.checkpoint.expanduser().resolve()
    output=args.output.expanduser().resolve()
    if output==source or output.exists():
        raise FileExistsError('migration output must be a new file distinct from the source')
    torch.set_num_threads(2)
    result=migrate_pose_critic(torch.load(source,map_location='cpu'))
    result['critic_migration'].update(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:
        torch.save(result,stream)
    print(json.dumps(dict(output=str(output),**result['critic_migration']),indent=2))

if __name__=='__main__':
    main()
