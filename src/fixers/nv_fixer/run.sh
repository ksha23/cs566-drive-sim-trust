#!/bin/bash
# Run a python script in the NVIDIA Fixer env (repo, env and weights under $NV_FIXER_ROOT; see docs/nv_fixer.md).
source "$(dirname "${BASH_SOURCE[0]}")/../../../scripts/lib/env.sh"
FIX=${NV_FIXER_ROOT:-$DATA/nv_fixer}
export HF_HOME=$FIX/cache/hf TORCH_HOME=$SMOKE/cache/torch XDG_CACHE_HOME=$FIX/cache
exec $FIX/env/.pixi/envs/default/bin/python "$@"
