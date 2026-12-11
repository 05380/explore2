#!/usr/bin/env bash
set -euo pipefail

ISAAC_ROOT=/home/lww4090/isaac_sim-2023.1.0-hotfix.1
CONDA_ROOT=/home/lww4090/anaconda3/envs/NavRL_lxc
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export PYTHONPATH=${PYTHONPATH:-}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
source "$ISAAC_ROOT/setup_conda_env.sh"
ISAAC_TORCH_PATH="$ISAAC_ROOT/extscache/omni.pip.torch-2_0_1-2.0.2+105.1.lx64/torch-2-0-1"
PYTHONPATH=${PYTHONPATH//$ISAAC_TORCH_PATH:/}
PYTHONPATH=${PYTHONPATH//:$ISAAC_TORCH_PATH/}
export PYTHONPATH="$PROJECT_ROOT/training:$PROJECT_ROOT/third_party/OmniDrones:$PYTHONPATH"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:$CONDA_ROOT/lib:$LD_LIBRARY_PATH"

if (($# < 1)); then
    echo "usage: $0 SCRIPT [ARGS...]" >&2
    exit 2
fi

exec "$CONDA_ROOT/bin/python" -u -c '
import runpy, sys
import torch, torch._dynamo, functorch
from functorch import dim as _functorch_dim
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
' "$@"
