# compile.py
import os
import sys
import json
import time
from cerebras.sdk.client import SdkCompiler

# -------------------------
# Positional args (由 run_wse3.sh 传入)
# -------------------------
#  1  WIDTH
#  2  HEIGHT
#  3  ROWS_EMBED
#  4  ROWS_SELECT
#  5  ROW_LUT
#  6  ROWS_RETRIEVAL
#  7  EMBED_DIM
#  8  NPROBE
#  9  TOPK
# 10  QUERY_PRECISION
# 11  P
# 12  BSZ
# 13  DIM
# 14  N_HEADS
# 15  N_KV_HEADS
# 16  HEAD_DIM
# 17  SEQ_LEN
# 18  FFN_DIM
# 19  dim_p_pe
# 20  pes_p_head
# 21  pes_p_kv_head
# 22  head_dim_p_pe
# 23  seq_len_p_pe
# 24  ffn_dim_p_pe
# 25  pe_num_p_group
# 26  root_1st_phase
# 27  root_2nd_phase
# 28  COLUMN_REDUCE
# 29  num_centroids_per_pe
# 30  SUB_DIM
# 31  CHUNK_LEN
# 32  PREFETCH_LIST
# 33  CHUNK_LIST
# 34  M (sub_space)
# 35  KS (chunks)
# 36  simulator (true/false)

# 如果直接运行而未传参，给出用法提示
if len(sys.argv) < 37:
    print("Usage: python compile.py <WIDTH> <HEIGHT> <ROWS_EMBED> <ROWS_SELECT> <ROW_LUT> <ROWS_RETRIEVAL> "
          "<EMBED_DIM> <NPROBE> <TOPK> <QUERY_PRECISION> <P> <BSZ> <DIM> <N_HEADS> <N_KV_HEADS> <HEAD_DIM> "
          "<SEQ_LEN> <FFN_DIM> <dim_p_pe> <pes_p_head> <pes_p_kv_head> <head_dim_p_pe> <seq_len_p_pe> "
          "<ffn_dim_p_pe> <pe_num_p_group> <root_1st_phase> <root_2nd_phase> <COLUMN_REDUCE> "
          "<num_centroids_per_pe> <SUB_DIM> <CHUNK_LEN> <PREFETCH_LIST> <CHUNK_LIST> <M> <KS> <simulator>",
          file=sys.stderr)
    sys.exit(1)

(WIDTH, HEIGHT, ROWS_EMBED, ROWS_SELECT, ROW_LUT, ROWS_RETRIEVAL,
 EMBED_DIM, NPROBE, TOPK, QUERY_PRECISION,
 P, BSZ, DIM, N_HEADS, N_KV_HEADS, HEAD_DIM, SEQ_LEN, FFN_DIM,
 dim_p_pe, pes_p_head, pes_p_kv_head, head_dim_p_pe, seq_len_p_pe, ffn_dim_p_pe,
 pe_num_p_group, root_1st_phase, root_2nd_phase, COLUMN_REDUCE, num_centroids_per_pe,
 SUB_DIM, CHUNK_LEN, PREFETCH_LIST, CHUNK_LIST, M_SUBSPACE, KS,
 simulator_str) = sys.argv[1:37]

# 转型
def I(x): return int(x)

WIDTH              = I(WIDTH)
HEIGHT             = I(HEIGHT)
ROWS_EMBED         = I(ROWS_EMBED)
ROWS_SELECT        = I(ROWS_SELECT)
ROW_LUT            = I(ROW_LUT)
ROWS_RETRIEVAL     = I(ROWS_RETRIEVAL)

EMBED_DIM          = I(EMBED_DIM)
NPROBE             = I(NPROBE)
TOPK               = I(TOPK)
QUERY_PRECISION    = I(QUERY_PRECISION)

P                  = I(P)
BSZ                = I(BSZ)
DIM                = I(DIM)
N_HEADS            = I(N_HEADS)
N_KV_HEADS         = I(N_KV_HEADS)
HEAD_DIM           = I(HEAD_DIM)
SEQ_LEN            = I(SEQ_LEN)
FFN_DIM            = I(FFN_DIM)

dim_p_pe           = I(dim_p_pe)
pes_p_head         = I(pes_p_head)
pes_p_kv_head      = I(pes_p_kv_head)
head_dim_p_pe      = I(head_dim_p_pe)
seq_len_p_pe       = I(seq_len_p_pe)
ffn_dim_p_pe       = I(ffn_dim_p_pe)

pe_num_p_group     = I(pe_num_p_group)
root_1st_phase     = I(root_1st_phase)
root_2nd_phase     = I(root_2nd_phase)
COLUMN_REDUCE      = I(COLUMN_REDUCE)
num_centroids_per_pe = I(num_centroids_per_pe)
SUB_DIM             = I(SUB_DIM)
CHUNK_LEN           = I(CHUNK_LEN)
PREFETCH_LIST       = I(PREFETCH_LIST)
CHUNK_LIST          = I(CHUNK_LIST)
M_SUBSPACE          = I(M_SUBSPACE)
KS                  = I(KS)

simulator = (simulator_str.lower() == "true")

out_path = os.path.abspath("compile_out_546721")
os.makedirs(out_path, exist_ok=True)

print("Start compiling:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), flush=True)

# 计算 fabric 尺寸（仿真：由布局决定；硬件：固定）
if simulator:
    fabric_w = WIDTH + 7
    fabric_h = HEIGHT + 2
    channels = 1
else:
    fabric_w = 762
    fabric_h = 1172
    channels = 4

# 将 params 串起来
params = ",".join([
    f"column_reduce:{COLUMN_REDUCE}",
    f"num_centroids_per_pe:{num_centroids_per_pe}",
    f"WIDTH:{WIDTH}",
    f"HEIGHT:{HEIGHT}",
    f"rows_embed:{ROWS_EMBED}",
    f"rows_selector:{ROWS_SELECT}",
    f"rows_lut:{ROW_LUT}",
    f"rows_retrieval:{ROWS_RETRIEVAL}",
    f"embedding_dims:{EMBED_DIM}",
    f"nprobe:{NPROBE}",
    f"topk:{TOPK}",
    f"query_precision:{QUERY_PRECISION}",
    f"P:{P}",
    f"bsz:{BSZ}",
    f"dim_p_pe:{dim_p_pe}",
    f"pes_p_head:{pes_p_head}",
    f"pes_p_kv_head:{pes_p_kv_head}",
    f"head_dim_p_pe:{head_dim_p_pe}",
    f"seq_len_p_pe:{seq_len_p_pe}",
    f"ffn_dim_p_pe:{ffn_dim_p_pe}",
    f"pe_num_p_group:{pe_num_p_group}",
    f"root_1st_phase:{root_1st_phase}",
    f"root_2nd_phase:{root_2nd_phase}",
    f"sub_dim:{SUB_DIM}",
    f"chunk_len:{CHUNK_LEN}",
    f"prefetch_list:{PREFETCH_LIST}",
    f"chunk_list:{CHUNK_LIST}",
    f"m:{M_SUBSPACE}",
    f"ks:{KS}",
])

ARGS = (
    f"--arch=wse3 "
    f"--fabric-dims={fabric_w},{fabric_h} "
    f"--fabric-offsets=4,1 "
    f"-o out "
    f"--memcpy "
    f"--channels={channels} "
    f"--max-inlined-iterations=1024 "
    f"--params={params}"
)

# 编译
with SdkCompiler(resource_cpu=48000, resource_mem=64<<30, disable_version_check=True) as compiler:
    artifact_id = compiler.compile(
        app_path="src",
        csl_main="layout.csl",
        options=ARGS,
        out_path=out_path,
    )

# 记录 artifact
with open(os.path.join(out_path, "artifact.json"), "w", encoding="utf-8") as f:
    json.dump({
        "artifact_id": artifact_id,
        "fabric": {"w": fabric_w, "h": fabric_h},
        "channels": channels,
        "simulator": simulator
    }, f, indent=2)

print("End compiling:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), flush=True)
