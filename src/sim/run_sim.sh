set -e

######          Attention: the width should be the 

# export SINGULARITYENV_SIMFABRIC_DEBUG=router
# export SINGULARITYENV_PYTHONPATH="/python_deps"
# export SINGULARITYENV_PYTHONPATH="/cbcore/py_root/cerebras/sdk"
export SINGULARITYENV_HF_HOME=/tmp/hf_cache
# export SINGULARITYENV_TRANSFORMERS_CACHE=/tmp/hf_cache
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE=/tmp/hf_cache/hub
# export TRANSFORMERS_CACHE=/cra-1118/changqing/hf_cache
export HUGGINGFACE_HUB_CACHE=/cra-1118/changqing/hf_cache/hub
# cs_python -c "import os; print('HF_HOME=', os.environ.get('HF_HOME')); import transformers; print('Transformers cache:', transformers.file_utils.default_cache_path)"

# cs_python -c "import cerebras.sdk as sdk, pkgutil, inspect, sys; print('SDK Path:', sdk.__path__); import pkgutil; print([m.name for m in pkgutil.iter_modules(sdk.__path__)])"
export SDK_LOG_LEVEL=DEBUG
CONFIG=$1

FAISS_CONFIG=$"config/faiss_config.json"
if [ -z "$CONFIG" ]; then
    CONFIG="config/config.json"
fi

# if config.json exists
if [ -f $CONFIG ]; then
    echo "Use config values from $CONFIG."
    # 1. hardware_layout 模块（硬件/存储布局参数）
    WIDTH=$(jq -r '.hardware_layout.width' $CONFIG)
    HEIGHT=$(jq -r '.hardware_layout.height' $CONFIG)
    ROWS_EMBED=$(jq -r '.hardware_layout.rows_embedding' $CONFIG)
    ROWS_SELECT=$(jq -r '.hardware_layout.rows_selection' $CONFIG)
    ROWS_LUT=$(jq -r '.hardware_layout.rows_lut' $CONFIG)
    ROWS_RETRIEVAL=$(jq -r '.hardware_layout.rows_retrieval' $CONFIG)
    
    # 2. embedding_config 模块（向量嵌入参数）
    EMBED_DIM=$(jq -r '.embedding_config.embedding_dimension' $CONFIG)  # 修正原.EMBED错误
    DIM=$(jq -r '.embedding_config.feature_dimension' $CONFIG)
    
    # 3. faiss_retrieval 模块（检索参数）
    NPROBE=$(jq -r '.faiss_retrieval.nprobe' $CONFIG)
    TOPK=$(jq -r '.faiss_retrieval.topk' $CONFIG)
    P=$(jq -r '.faiss_retrieval.pq_code_size' $CONFIG)
    
    
    # 4. global_config 模块（全局参数）
    QUERY_PRECISION=$(jq -r '.global_config.query_precision' $CONFIG)  # 修正原.TOPK错误
    BSZ=$(jq -r '.global_config.batch_size' $CONFIG)
    SEQ_LEN=$(jq -r '.global_config.sequence_length' $CONFIG)
    
    # 5. group_config 模块（分组参数）
    GROUP_NUM=$(jq -r '.group_config.group_number' $CONFIG)
    
    # 6. transformer_config 模块（Transformer结构参数）
    N_HEADS=$(jq -r '.transformer_config.num_heads' $CONFIG)
    N_KV_HEADS=$(jq -r '.transformer_config.num_kv_heads' $CONFIG)
    HEAD_DIM=$(jq -r '.transformer_config.head_dimension' $CONFIG)
    FFN_DIM=$(jq -r '.transformer_config.ffn_dimension' $CONFIG)

    NUM_CENTROIDS=$(jq -r '.selection_config.num_centroids' $CONFIG)
    COLUMN_REDUCE=$(jq -r '.selection_config.column_reduce' $CONFIG)

else
    echo "Use default test values."
    WIDTH=128
    HEIGHT=24
    ROWS_EMBED=4
    ROWS_SELECT=4
    ROWS_LUT=4
    ROWS_RETRIEVAL=4
    EMBED_DIM=128
    NPROBE=5
    TOPK=32
    QUERY_PRECISION=32
    P=8
    GROUP_NUM=2
    BSZ=1
    DIM=64
    N_HEADS=1
    N_KV_HEADS=1
    HEAD_DIM=64
    SEQ_LEN=64
    FFN_DIM=64
    NUM_CENTROIDS=100
fi

if [ -f $FAISS_CONFIG ]; then
    echo "Use faiss config values from $FAISS_CONFIG."
    SUB_DIM=$(jq -r '.pq_params.sub_dim' $FAISS_CONFIG)
    NLIST=$(jq -r '.ivf_params.nlist' $FAISS_CONFIG)
    CHUNKS=$(jq -r '.pq_params.chunks' $FAISS_CONFIG)
    SUB_SPACE=$(jq -r '.pq_params.m' $FAISS_CONFIG)
    NQ=$(jq -r '.vector_params.nq' $FAISS_CONFIG)
fi

FABRIC_W=$(($WIDTH + 7))
FABRIC_H=$(($HEIGHT + 2))

dim_p_pe=$(($DIM / $P))
pes_p_head=$(($P / $N_HEADS))
pes_p_kv_head=$(($P / $N_KV_HEADS))
head_dim_p_pe=$(($HEAD_DIM / $P))
seq_len_p_pe=$(($SEQ_LEN / $P))
ffn_dim_p_pe=$(($FFN_DIM / $P))
pe_num_p_group=$(($P / $GROUP_NUM))

root_1st_phase=$((pe_num_p_group / 2))
root_2nd_phase=$(((($GROUP_NUM / 2) * pe_num_p_group) + root_1st_phase))

# num_centroids_per_pe=$(echo "($NUM_CENTROIDS + ($ROWS_SELECT * ($WIDTH -$COLUMN_REDUCE )) - 1)/($ROWS_SELECT * ($WIDTH-$COLUMN_REDUCE))" | bc)
num_centroids_per_pe=$(( (NUM_CENTROIDS + (ROWS_SELECT * WIDTH) - 1) / (ROWS_SELECT * WIDTH) ))
num_pe_group=$(( ($WIDTH * $ROWS_LUT) / $SUB_SPACE ))
num_chunk_per_pe=$(( ($CHUNKS + $num_pe_group - 1) / $num_pe_group ))

# parameters for pq_scan
# 每个 PE 的可用内存上限（字节）
MEM_LIMIT=$((40 * 1024- $CHUNKS * $SUB_SPACE * 4))
echo "MEM_LIMIT: $MEM_LIMIT"
TOTAL_MEM=$(($WIDTH * $ROWS_RETRIEVAL * $MEM_LIMIT))
prefetch_list=$(( ($TOTAL_MEM ) / ( $NPROBE * $NQ * ( $SUB_SPACE + 1) * 4) ))
# the num of chunk each group holds of one list
chunk_list=$(($NPROBE * $NQ / ($WIDTH * $ROWS_RETRIEVAL )))
# echo "PREFETCH LIST: $prefetch_list"
# echo "WIDTH=$WIDTH, ROWS_RETRIEVAL=$ROWS_RETRIEVAL"
# echo "MEM_LIMIT=$MEM_LIMIT (计算后的值)"
# echo "TOTAL_MEM=$TOTAL_MEM (分子)"
# echo "分母: $NPROBE * $NQ * ($SUB_SPACE + 1) * 4 = $(( NPROBE * NQ * (SUB_SPACE + 1) * 4 ))"
echo "P: $P"
echo "BSZ: $BSZ"
echo "DIM: $DIM"
echo "N_HEADS: $N_HEADS"
echo "N_KV_HEADS: $N_KV_HEADS"
echo "HEAD_DIM: $HEAD_DIM"
echo "SEQ_LEN: $SEQ_LEN"
echo "FFN_DIM: $FFN_DIM"

echo "GROUP_NUM: $GROUP_NUM"
echo "PE_NUM_PER_GROUP: $pe_num_p_group"
echo "ROOT_1ST_PHASE: $root_1st_phase"
echo "ROOT_2ND_PHASE: $root_2nd_phase"
echo "WIDTH: $WIDTH"
echo "HEIGHT: $HEIGHT"
echo "ROWS_EMBED: $ROWS_EMBED"
echo "ROWS_SELECT: $ROWS_SELECT"
echo "ROWS_LUT: $ROWS_LUT"
echo "ROWS_RETRIEVAL: $ROWS_RETRIEVAL"
echo "centroids_per_pe: $num_centroids_per_pe"
echo "EMBED_DIM: $EMBED_DIM"

echo "SubDim: $SUB_DIM"
echo "NLIST: $NLIST"
echo "CHUNKS: $CHUNKS"
echo "CHUNK_LEN: $num_chunk_per_pe"
echo "NUM_PE_GROUP: $num_pe_group"
echo "SUB_SPACE: $SUB_SPACE"
echo "PREFETCH LIST: $prefetch_list" 
echo "CHUNK LIST: $chunk_list"


PARAMS="chunk_list:$chunk_list,\
prefetch_list:$prefetch_list,\
m:$SUB_SPACE,\
ks:$CHUNKS,\
chunk_len:$num_chunk_per_pe,\
sub_dim:$SUB_DIM,\
column_reduce:$COLUMN_REDUCE,\
num_centroids_per_pe:$num_centroids_per_pe,\
WIDTH:$WIDTH,\
HEIGHT:$HEIGHT,\
rows_embed:$ROWS_EMBED,\
rows_selector:$ROWS_SELECT,\
rows_lut:$ROWS_LUT,\
rows_retrieval:$ROWS_RETRIEVAL,\
embedding_dims:$EMBED_DIM,\
nprobe:$NPROBE,\
topk:$TOPK,\
query_precision:$QUERY_PRECISION,\
P:$P,\
bsz:$BSZ,\
dim_p_pe:$dim_p_pe,\
pes_p_head:$pes_p_head,\
pes_p_kv_head:$pes_p_kv_head,\
head_dim_p_pe:$head_dim_p_pe,\
seq_len_p_pe:$seq_len_p_pe,\
ffn_dim_p_pe:$ffn_dim_p_pe,\
pe_num_p_group:$pe_num_p_group,\
root_1st_phase:$root_1st_phase,\
root_2nd_phase:$root_2nd_phase"

# cslc --arch=wse3 ./src/sim/layout.csl \
#   --fabric-dims="$FABRIC_W","$FABRIC_H" \
#   --fabric-offsets=4,1 \
#   --params="$PARAMS" \
#   -o out --memcpy --channels 4 --max-inlined-iterations 1024

# cs_python src/sim/launch_sim_v2.py --config $CONFIG --faiss_config $FAISS_CONFIG 
# cs_python src/launch_sim_v1.py --config $CONFIG --faiss_config $FAISS_CONFIG
cs_python src/sim/launch_sim.py --config $CONFIG --faiss_config $FAISS_CONFIG || true

# Cleanup (ignore errors to avoid failing the whole script)
rm -rf simfab_traces || true
rm -rf wio_flows_tmpdir.* || true
rm -f wsjob-*.json || true
rm -f run_meta.json || true