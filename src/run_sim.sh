set -e

# export SINGULARITYENV_SIMFABRIC_DEBUG=router
CONFIG=$1
FAISS_CONFIG=$"config/faiss_config.json"
if [ -z "$CONFIG" ]; then
    CONFIG="config.json"
fi

# if config.json exists
if [ -f $CONFIG ]; then
    echo "Use config values from $CONFIG."
    WIDTH=$(jq -r '.WIDTH' $CONFIG)
    HEIGHT=$(jq -r '.HEIGHT' $CONFIG)
    ROWS_EMBED=$(jq -r '.ROWS_EMBED' $CONFIG)
    ROWS_SELECT=$(jq -r '.ROWS_SELECT' $CONFIG)
    ROW_LUT=$(jq -r '.ROWS_LUT' $CONFIG)
    ROWS_RETRIEVAL=$(jq -r '.ROWS_RETRIEVAL' $CONFIG)
    EMBED_DIM=$(jq -r '.EMBED' $CONFIG)
    NPROBE=$(jq -r '.NPROBE' $CONFIG)
    TOPK=$(jq -r '.TOPK' $CONFIG)
    QUERY_PRECISION=$(jq -r '.TOPK' $CONFIG)

    P=$(jq -r '.P' $CONFIG)
    GROUP_NUM=$(jq -r '.group_num' $CONFIG)
    BSZ=$(jq -r '.bsz' $CONFIG)
    DIM=$(jq -r '.dim' $CONFIG)
    N_HEADS=$(jq -r '.n_heads' $CONFIG)
    N_KV_HEADS=$(jq -r '.n_kv_heads' $CONFIG)
    HEAD_DIM=$(jq -r '.head_dim' $CONFIG)
    SEQ_LEN=$(jq -r '.seq_len' $CONFIG)
    FFN_DIM=$(jq -r '.ffn_dim' $CONFIG)
else
    echo "Use default test values."
    WIDTH=16
    HEIGHT=16
    ROWS_EMBED=2
    ROWS_SELECT=1
    ROW_LUT=1
    ROWS_RETRIEVAL=4
    EMBED_DIM=128
    NPROBE=32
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

# cslc --arch=wse3 ./src/layout.csl --fabric-dims="$FABRIC_W","$FABRIC_H" --fabric-offsets=4,1 \
#     --params=WIDTH:"$WIDTH",HEIGHT:"$HEIGHT",rows_embed:"$ROWS_EMBED",rows_selector:"$ROWS_SELECT",rows_lut:"$ROW_LUT",rows_retrieval:"$ROWS_RETRIEVAL",embedding_dims:"$EMBED_DIM",nprobe:"$NPROBE",topk:"$TOPK",query_precision:"$QUERY_PRECISION",P:"$P",bsz:"$BSZ",dim_p_pe:"$dim_p_pe",pes_p_head:"$pes_p_head",pes_p_kv_head:"$pes_p_kv_head",head_dim_p_pe:"$head_dim_p_pe",seq_len_p_pe:"$seq_len_p_pe",ffn_dim_p_pe:"$ffn_dim_p_pe",pe_num_p_group:"$pe_num_p_group",root_1st_phase:"$root_1st_phase",root_2nd_phase:"$root_2nd_phase" \
#     -o out --memcpy --channels 1


cs_python src/launch_sim.py --config $CONFIG --faiss_config $FAISS_CONFIG

# rm -rf simfab_traces
# rm -rf wio_flows_tmpdir.*
# rm wsjob-*.json
# rm run_meta.json