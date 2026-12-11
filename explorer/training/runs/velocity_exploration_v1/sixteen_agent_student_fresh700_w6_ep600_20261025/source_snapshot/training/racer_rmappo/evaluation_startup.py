"""Bounded retry for a native crash before Isaac application startup completes.

Task failures, Python/configuration errors, and crashes after startup are never
silently retried as if the policy had not been evaluated.
"""
import json
import math
from pathlib import Path
import shutil
import time


def startup_retry_settings(training):
    attempts=training.get('evaluation_startup_attempts',2)
    delay=float(training.get('evaluation_startup_retry_seconds',10.))
    if type(attempts) is not int or not 1<=attempts<=3 or not math.isfinite(delay) or not 0<=delay<=60:
        raise ValueError('evaluation startup retry requires 1..3 integer attempts and a finite 0..60 second delay')
    return attempts,delay


class NativeChildFailure(RuntimeError):
    def __init__(self,name,returncode,log_path):
        self.name=name;self.returncode=int(returncode);self.log_path=Path(log_path)
        super().__init__(f'{name} failed with exit code {returncode}; see {log_path}')


def retryable_startup_failure(error):
    if not isinstance(error,NativeChildFailure) or error.returncode not in (-11,-6):return False
    try:log=error.log_path.read_text(errors='replace')
    except FileNotFoundError:return False
    if 'ISAAC_PROCESS_READY' in log or 'Simulation App Startup Complete' in log:return False
    return any(marker in log for marker in ('ERROR_DEVICE_LOST','Segmentation fault','GPU crash is detected'))


def run_evaluation_with_startup_retry(run_child,name,command,destination,*,attempts=2,
                                    retry_seconds=10.,on_retry=None):
    startup_retry_settings(dict(evaluation_startup_attempts=attempts,evaluation_startup_retry_seconds=retry_seconds))
    destination=Path(destination)
    for attempt in range(1,attempts+1):
        label=name if attempt==1 else f'{name}_retry{attempt:02d}'
        try:
            run_child(label,command if attempt==1 else [*command,'--cold-runtime-cache'])
            return attempt
        except NativeChildFailure as error:
            if attempt==attempts or not retryable_startup_failure(error):raise
            if destination.exists():
                try:valid=json.loads(destination.read_text()).get('passed',False)
                except (ValueError,AttributeError):valid=False
                if valid:raise  # Never discard a completed mission and reroll it.
            archived=[]
            for artifact in (destination,destination.with_suffix('.maps.npz')):
                if artifact.exists():
                    target=destination.parent/'failed_startups'/label/artifact.name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(artifact),str(target));archived.append(str(target))
            event=dict(evaluation=name,failed_attempt=attempt,next_attempt=attempt+1,
                exit_code=error.returncode,log=str(error.log_path),archived=archived,
                reason='native_crash_before_application_ready',retry_seconds=float(retry_seconds))
            if on_retry is not None:on_retry(event)
            time.sleep(float(retry_seconds))
