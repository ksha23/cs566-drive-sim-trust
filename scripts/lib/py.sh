#!/bin/bash
# Run python in the project env with src/ on PYTHONPATH.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PATH=$SMOKE/envs/difix/bin:$PATH
export HF_HOME=$SMOKE/hf TORCH_HOME=$SMOKE/cache/torch XDG_CACHE_HOME=$SMOKE/cache
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
exec python "$@"
