#!/bin/bash
#SBATCH -J faiss_build
#SBATCH -A eecs            # 改成你的账户/课题组账号
#SBATCH -p dgx2                  # 改成你的分区
#SBATCH -o faiss_build.out
#SBATCH -e faiss_build.err
#SBATCH -p dgx2
#SBATCH --gres=gpu:2
#SBATCH --mem=16G                 # 按需调整
#SBATCH -c 4                      # 按需调整

# 如需模块，按实际环境修改
# module load python/3.10

# Ensure conda works in non-interactive batch shells
source /nfs/stak/users/lic24/hpc-share/conda/etc/profile.d/conda.sh
conda activate maestro
# 建议切到项目目录再运行
cd /nfs/stak/users/lic24/hpc-share/cerebras/MAESTRO-CS

# 先用少量数据跑一遍快速验证
# export FAISS_TRAIN_SAMPLES=20000
# export FAISS_MAX_DOCS=100
# export FAISS_MAX_CHUNKS=10000  # 如需按 chunk 数限制，取消注释并调整
python test/faiss_build.py

# 再用完整数据跑
# unset FAISS_TRAIN_SAMPLES
# unset FAISS_MAX_DOCS
# unset FAISS_MAX_CHUNKS
# python test/faiss_build.py
