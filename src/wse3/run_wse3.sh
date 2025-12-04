#!/usr/bin/env bash
set -e

# ==== 可选环境 (模拟器)====
export SINGULARITYENV_HF_HOME=/tmp/hf_cache
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE=/tmp/hf_cache/hub
export HUGGINGFACE_HUB_CACHE=/cra-1118/changqing/hf_cache/hub
export SDK_LOG_LEVEL=DEBUG
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# 激活 cerebras SDK 环境
source "$(dirname "$0")/../../scripts/env.sh"
cd "$REPO_ROOT"

CONFIG=${1:-"$REPO_ROOT/config/config.json"}
SIMULATOR=${2:-false}     # 用 "true" 开启仿真路径
FAISS_CONFIG="$REPO_ROOT/config/faiss_config.json"

if [ -f "$CONFIG" ]; then
  echo "Use config values from $CONFIG."
  # 1) 硬件/存储布局
  WIDTH=$(jq -r '.hardware_layout.width' "$CONFIG")
  HEIGHT=$(jq -r '.hardware_layout.height' "$CONFIG")
  ROWS_EMBED=$(jq -r '.hardware_layout.rows_embedding' "$CONFIG")
  ROWS_SELECT=$(jq -r '.hardware_layout.rows_selection' "$CONFIG")
  ROW_LUT=$(jq -r '.hardware_layout.rows_lut' "$CONFIG")
  ROWS_RETRIEVAL=$(jq -r '.hardware_layout.rows_retrieval' "$CONFIG")
  # 2) embedding
  EMBED_DIM=$(jq -r '.embedding_config.embedding_dimension' "$CONFIG")
  DIM=$(jq -r '.embedding_config.feature_dimension' "$CONFIG")
  # 3) faiss 检索
  NPROBE=$(jq -r '.faiss_retrieval.nprobe' "$CONFIG")
  TOPK=$(jq -r '.faiss_retrieval.topk' "$CONFIG")
  P=$(jq -r '.faiss_retrieval.pq_code_size' "$CONFIG")
  # 4) 全局
  QUERY_PRECISION=$(jq -r '.global_config.query_precision' "$CONFIG")
  BSZ=$(jq -r '.global_config.batch_size' "$CONFIG")
  SEQ_LEN=$(jq -r '.global_config.sequence_length' "$CONFIG")
  # 5) 分组
  GROUP_NUM=$(jq -r '.group_config.group_number' "$CONFIG")
  # 6) Transformer 结构
  N_HEADS=$(jq -r '.transformer_config.num_heads' "$CONFIG")
  N_KV_HEADS=$(jq -r '.transformer_config.num_kv_heads' "$CONFIG")
  HEAD_DIM=$(jq -r '.transformer_config.head_dimension' "$CONFIG")
  FFN_DIM=$(jq -r '.transformer_config.ffn_dimension' "$CONFIG")
  # 7) 选择器参数
  NUM_CENTROIDS=$(jq -r '.selection_config.num_centroids' "$CONFIG")
  COLUMN_REDUCE=$(jq -r '.selection_config.column_reduce' "$CONFIG")
else
  echo "Use default test values."
  WIDTH=128; HEIGHT=24
  ROWS_EMBED=4; ROWS_SELECT=4; ROW_LUT=4; ROWS_RETRIEVAL=4
  EMBED_DIM=128; DIM=64
  NPROBE=5; TOPK=32; QUERY_PRECISION=32
  P=8; GROUP_NUM=2; BSZ=1
  N_HEADS=1; N_KV_HEADS=1; HEAD_DIM=64; SEQ_LEN=64; FFN_DIM=64
  NUM_CENTROIDS=100; COLUMN_REDUCE=0
fi

# ==== FAISS 相关参数 ====
if [ -f "$FAISS_CONFIG" ]; then
  echo "Use faiss config values from $FAISS_CONFIG."
  SUB_DIM=$(jq -r '.pq_params.sub_dim' "$FAISS_CONFIG")
  NLIST=$(jq -r '.ivf_params.nlist' "$FAISS_CONFIG")
  CHUNKS=$(jq -r '.pq_params.chunks' "$FAISS_CONFIG")
  SUB_SPACE=$(jq -r '.pq_params.m' "$FAISS_CONFIG")
  NQ=$(jq -r '.vector_params.nq' "$FAISS_CONFIG")
else
  echo "Use default FAISS values."
  SUB_DIM=48
  NLIST=100
  CHUNKS=256
  SUB_SPACE=8
  NQ=1000
fi

# ==== 派生参数（整数算术，无需 bc） ====
dim_p_pe=$(( DIM / P ))
pes_p_head=$(( P / N_HEADS ))
pes_p_kv_head=$(( P / N_KV_HEADS ))
head_dim_p_pe=$(( HEAD_DIM / P ))
seq_len_p_pe=$(( SEQ_LEN / P ))
ffn_dim_p_pe=$(( FFN_DIM / P ))
pe_num_p_group=$(( P / GROUP_NUM ))

root_1st_phase=$(( pe_num_p_group / 2 ))
root_2nd_phase=$(( (GROUP_NUM / 2) * pe_num_p_group + root_1st_phase ))

# ceil_div(NUM_CENTROIDS, ROWS_SELECT * (WIDTH - COLUMN_REDUCE))
denom=$(( ROWS_SELECT * (WIDTH - COLUMN_REDUCE) ))
if [ "$denom" -le 0 ]; then
  echo "ERROR: denom <= 0 when computing num_centroids_per_pe"
  exit 1
fi
num_centroids_per_pe=$(( (NUM_CENTROIDS + denom - 1) / denom ))

# ==== LUT / PQ 相关派生参数 ====
num_pe_group=$(( (WIDTH * ROW_LUT) / SUB_SPACE ))
if [ "$num_pe_group" -le 0 ]; then
  echo "ERROR: num_pe_group <= 0 (WIDTH=$WIDTH ROW_LUT=$ROW_LUT SUB_SPACE=$SUB_SPACE)"
  exit 1
fi
num_chunk_per_pe=$(( (CHUNKS + num_pe_group - 1) / num_pe_group ))

# 每个 PE 的可用内存上限（字节）
MEM_LIMIT=$((40 * 1024 - CHUNKS * SUB_SPACE * 4))
TOTAL_MEM=$((WIDTH * ROWS_RETRIEVAL * MEM_LIMIT))
prefetch_list=$(( TOTAL_MEM / ( NPROBE * NQ * ( SUB_SPACE + 1) * 4) ))
# 每组持有的 chunk 数（整除取下界）
chunk_list=$(( NPROBE * NQ / (WIDTH * ROWS_RETRIEVAL ) ))

# ==== 打印检查 ====
cat <<EOF
P: $P
BSZ: $BSZ
DIM: $DIM
N_HEADS: $N_HEADS
N_KV_HEADS: $N_KV_HEADS
HEAD_DIM: $HEAD_DIM
SEQ_LEN: $SEQ_LEN
FFN_DIM: $FFN_DIM

GROUP_NUM: $GROUP_NUM
PE_NUM_PER_GROUP: $pe_num_p_group
ROOT_1ST_PHASE: $root_1st_phase
ROOT_2ND_PHASE: $root_2nd_phase

WIDTH: $WIDTH
HEIGHT: $HEIGHT
ROWS_EMBED: $ROWS_EMBED
ROWS_SELECT: $ROWS_SELECT
ROWS_LUT: $ROW_LUT
ROWS_RETRIEVAL: $ROWS_RETRIEVAL

EMBED_DIM: $EMBED_DIM
NPROBE: $NPROBE
TOPK: $TOPK
QUERY_PRECISION: $QUERY_PRECISION
COLUMN_REDUCE: $COLUMN_REDUCE
centroids_per_pe: $num_centroids_per_pe

SUB_DIM: $SUB_DIM
NLIST: $NLIST
CHUNKS: $CHUNKS
CHUNK_LEN: $num_chunk_per_pe
NUM_PE_GROUP: $num_pe_group
SUB_SPACE: $SUB_SPACE
PREFETCH LIST: $prefetch_list
CHUNK LIST: $chunk_list

Simulator: $SIMULATOR
EOF

# ==== 调用编译（SdkCompiler） ====
python "$SCRIPT_DIR/compile.py" \
  "$WIDTH" "$HEIGHT" \
  "$ROWS_EMBED" "$ROWS_SELECT" "$ROW_LUT" "$ROWS_RETRIEVAL" \
  "$EMBED_DIM" "$NPROBE" "$TOPK" "$QUERY_PRECISION" \
  "$P" "$BSZ" "$DIM" "$N_HEADS" "$N_KV_HEADS" "$HEAD_DIM" "$SEQ_LEN" "$FFN_DIM" \
  "$dim_p_pe" "$pes_p_head" "$pes_p_kv_head" "$head_dim_p_pe" "$seq_len_p_pe" "$ffn_dim_p_pe" \
  "$pe_num_p_group" "$root_1st_phase" "$root_2nd_phase" \
  "$COLUMN_REDUCE" "$num_centroids_per_pe" \
  "$SUB_DIM" "$num_chunk_per_pe" "$prefetch_list" "$chunk_list" "$SUB_SPACE" "$CHUNKS" \
  "$SIMULATOR"

# # ==== 启动运行 ====
# if [ "$SIMULATOR" == "true" ]; then
#   # 仿真路径：沿用cs_python+launch_sim.py
#   cs_python "$SCRIPT_DIR/launch_sim.py" --config "$CONFIG" --faiss_config "$FAISS_CONFIG"
# else
#   # 硬件路径：如果你有硬件 launcher，可替换为 launch_wse3.py
#   # python3 "$SCRIPT_DIR/launch_wse3.py" --config "$CONFIG" || true
#   cs_python "$SCRIPT_DIR/launch_wse3.py" --config "$CONFIG" --faiss_config "$FAISS_CONFIG" --artifact /home/caesar/workspace/MAESTRO-CS/wse3/compile_out --simulator

# fi

# ==== 清理 ====
rm -rf simfab_traces
rm -rf wio_flows_tmpdir.*
rm -f wsjob-*.json
rm -f run_meta.json
