"""Process-private Kit data/cache and serialized native application startup.

No Omniverse import occurs until cache directories and Kit arguments are ready.
The installed 2023.1 SimulationApp forwards --portable-root to Kit verbatim.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time


def create_isolated_simulation_app(runtime_root, *, role, settings=None,
                                   app_factory=None, token_resolver=None,
                                   use_cache_seed=True,
                                   lock_path='/tmp/racer_isaac_gpu0_startup.lock',
                                   lock_timeout_seconds=180.):
    root=Path(runtime_root).expanduser().resolve()/f'{role}_pid_{os.getpid()}'
    root.mkdir(parents=True,exist_ok=False)
    seed_value=os.environ.get('RACER_ISAAC_CACHE_SEED') if use_cache_seed else None
    if seed_value:
        seed=Path(seed_value).resolve()
        metadata=json.loads((seed/'seed_manifest.json').read_text())
        if not metadata.get('healthy_closed_runtime'):
            raise ValueError('Isaac cache seed must come from a verified closed runtime')
        # Independent copies, never hardlinks or concurrent mutable cache files.
        for folder in ('cache','cuda_cache','gl_cache','xdg_cache'):
            if (seed/folder).is_dir():shutil.copytree(seed/folder,root/folder)
    for env,folder in [('XDG_CACHE_HOME','xdg_cache'),('CUDA_CACHE_PATH','cuda_cache'),
                       ('__GL_SHADER_DISK_CACHE_PATH','gl_cache')]:
        directory=root/folder;directory.mkdir(exist_ok=True)
        os.environ[env]=str(directory)
    receipt=dict(pid=os.getpid(),role=role,runtime_root=str(root),status='starting',cache_seed=seed_value)
    (root/'startup.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('ISAAC_PROCESS_STARTING '+json.dumps(receipt),flush=True)
    started=time.monotonic()
    with open(lock_path,'a') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if time.monotonic()-started>=lock_timeout_seconds:
                    raise TimeoutError('another RACER Isaac process still holds the startup lock')
                time.sleep(.2)
        original=list(sys.argv)
        try:
            # Add native arguments only after the script's argparse has run.
            # Do not redirect HOME or alter another project's user/cache files.
            sys.argv.extend(['--portable-root',str(root)])
            if app_factory is None:
                from omni.isaac.kit import SimulationApp
                app_factory=SimulationApp
            options=dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False)
            options.update(settings or {})
            app=app_factory(options)
            if token_resolver is None:
                import carb.tokens
                token_resolver=carb.tokens.get_tokens_interface().resolve
            paths={name:str(Path(token_resolver('${'+name+'}')).resolve()) for name in ('data','cache','logs')}
            for name in ('data','cache'):
                if not Path(paths[name]).is_relative_to(root):
                    raise RuntimeError(f'Kit {name} token escaped the private runtime: {paths[name]}')
            receipt.update(status='ready',tokens=paths,startup_seconds=time.monotonic()-started)
            (root/'startup.json').write_text(json.dumps(receipt,indent=2)+'\n')
            print('ISAAC_PROCESS_READY '+json.dumps(receipt),flush=True)
            return app
        except BaseException as error:
            receipt.update(status='failed',error=f'{type(error).__name__}: {error}')
            (root/'startup.json').write_text(json.dumps(receipt,indent=2)+'\n')
            raise
        finally:
            sys.argv[:]=original
            fcntl.flock(lock,fcntl.LOCK_UN)
