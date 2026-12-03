# Source from the repository root in the terminal used for installation and tests.
SO101_ROOT="$(pwd -P)"
if [ ! -f "$SO101_ROOT/hardware/sim_deploy.py" ]; then
    echo 'Run source scripts/local_env.sh from the repository root.' >&2
    return 1
fi
export TMPDIR="$SO101_ROOT/.runtime/tmp"
export XDG_CACHE_HOME="$SO101_ROOT/.runtime/cache"
export XDG_CONFIG_HOME="$SO101_ROOT/.runtime/config"
export XDG_DATA_HOME="$SO101_ROOT/.runtime/data"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONPYCACHEPREFIX="$SO101_ROOT/.runtime/pycache"
export PYTHONNOUSERSITE=1
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export CONDA_PKGS_DIRS="$SO101_ROOT/.conda/pkgs"
export CONDA_ENVS_PATH="$SO101_ROOT/.conda/envs"
export CONDA_REGISTER_ENVS=false
export CONDA_NUMBER_CHANNEL_NOTICES=0
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
