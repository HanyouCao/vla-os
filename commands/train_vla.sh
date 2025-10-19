export PYTHONPATH=.:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1  # 只使用第一个GPU

unset WORLD_SIZE RANK LOCAL_RANK NODE_RANK

# 方法1：使用torchrun（推荐）
torchrun --nnodes=1 --nproc_per_node=2 scripts/train_vla.py "$@"

# 或者方法2：直接使用python（更简单）
# python scripts/train_vla.py "$@"