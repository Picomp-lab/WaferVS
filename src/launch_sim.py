import json
import os
import struct
import argparse
import numpy as np

from cerebras.sdk.sdk_utils import input_array_to_u32, memcpy_view, calculate_cycles
from cerebras.sdk.debug.debug_util import debug_util
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime
from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder

# libs for retrieval
from transformers import AutoTokenizer
import faiss


def float_to_hex(f):
    return hex(struct.unpack("<I", struct.pack("<f", f))[0])

def make_u48(words):
    return words[0] + (words[1] << 16) + (words[2] << 32)

def fetch_data(id_list):
    ### TODO
    return ["vector 1", "vector 2"]

class Config:
    def __init__(self):
        self.P = 8
        self.bsz = 1
        self.group_num = 2
        self.dim = 64
        self.n_heads = 1
        self.n_kv_heads = 1
        self.head_dim = 64
        self.seq_len = 64
        self.ffn_dim = 64

        # paremeters for retrieval
        self.WIDTH = 16
        self.HEIGHT = 16
        self.rows_embed = 2
        self.rows_selector =1
        self.rows_lut =1
        self.rows_retrieval =4
        self.Embedding_dims = 128
        self.nprobe = 32
        self.top_k = 32
        self.num_centroids = 4096      # number of IVF cluster 
        self.M = 8                     # PQ subvector
        self.K = 256                   # codebook
        self.code_size = self.M       
        self.db_size = 10**6 

def parse_args():
    parser = argparse.ArgumentParser(description="Move to right unit test")
    parser.add_argument("--config", default="config.json", type=str, help="Config file")
    parser.add_argument("--faiss_config", default="config/faiss_config.json",type=str,help = "Faiss config to construct dataset")
    args = parser.parse_args()
    return args

def load_faiss_config(config_path):
    with open(config_path, 'r') as f:
        faiss_config = json.load(f)
    return faiss_config

def init_faiss(config_path):
    config = load_faiss_config(config_path)
    d = config['vector_params']['d']
    nb = config['vector_params']['nb']
    nq = config['vector_params']['nq']
    k = config['vector_params']['k']
    
    nlist = config['ivf_params']['nlist']
    m = config['pq_params']['m']
    bits = config['pq_params']['bits']

    if d % m != 0:
        raise ValueError(f"向量维度d({d})必须能被子空间数量m({m})整除")

    # 生成随机数据
    np.random.seed(1234)
    xb = np.random.random((nb, d)).astype('float32')
    xb[:, 0] += np.arange(nb) / 1000.
    xq = np.random.random((nq, d)).astype('float32')
    xq[:, 0] += np.arange(nq) / 1000.
    
    # 创建并训练索引
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)
    
    assert not index.is_trained
    index.train(xb)
    assert index.is_trained
    
    # 添加向量并查询
    index.add(xb)
    index.nprobe = 10  # 可以也将这个参数加入配置文件
    D, I = index.search(xq, k)
    
    # 输出结果示例
    print("查询结果示例 (前5个查询的前3个近邻):")
    for i in range(5):
        print(f"查询 {i}:")
        print(f"  近邻ID: {I[i, :3]}")
        print(f"  距离: {D[i, :3]}")
        print()

def main():
    args = parse_args()
    config = Config()
    
    if not os.path.exists(args.config):
        print("Host: Use default test values.")
    else:
        with open(args.config) as f:
            config.__dict__.update(json.load(f))

    faiss_config = args.faiss_config

    WIDTH = config.WIDTH
    HEIGHT = config.HEIGHT

    # initialize the parameters for retrieval
    Embedding_dims = config.Embedding_dims
    nprobe = config.nprobe
    top_k = config.top_k
    rows_embed = config.rows_embed
    rows_selector = config.rows_selector
    rows_lut = config.rows_lut
    rows_retrieval = config.rows_retrieval


    # initialize the parameter for decoding
    P = config.P
    bsz = config.bsz
    group_num = config.group_num
    dim = config.dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    seq_len = config.seq_len
    ffn_dim = config.ffn_dim
    
    dim_p_pe = dim // P
    pes_p_head = P // n_heads
    pes_p_kv_head = P // n_kv_heads
    head_dim_p_pe = head_dim // P  
    seq_len_p_pe = seq_len // P
    ffn_dim_p_pe = ffn_dim // P
    
    print(f"Host: P: {P}, Batch size: {bsz}, dim_p_pe: {dim_p_pe}, pes_p_head: {pes_p_head}, pes_p_kv_head: {pes_p_kv_head}, head_dim_p_pe: {head_dim_p_pe}, seq_len_p_pe: {seq_len_p_pe}, ffn_dim_p_pe: {ffn_dim_p_pe}")
    print(f"Embedding_dims: {Embedding_dims}, nprobe: {nprobe}, top_k: {top_k}")
    io_dtype = MemcpyDataType.MEMCPY_16BIT
    memcpy_order = MemcpyOrder.ROW_MAJOR

    # TODO: read the input query
    query = "How do you think of cerebras and rag"


    X = np.random.rand(1, bsz*dim).astype(np.float16)
    tensor_X = np.tile(X.reshape(P, bsz*dim_p_pe), reps=(1, P))
    
    # load the weight for inference model
    W = np.random.rand(1, dim).astype(np.float16)
    tensor_W = np.tile(W.reshape(P, dim_p_pe), reps=(1, P))
    
    tensor_q_weight = np.random.rand(dim, dim).astype(np.float16)
    tensor_k_weight = np.random.rand(dim, dim).astype(np.float16)
    tensor_v_weight = np.random.rand(dim, dim).astype(np.float16)
    
    _dim_p_pe = dim_p_pe
    if (dim_p_pe % 2) == 1:
        _dim_p_pe = dim_p_pe - 1
    
    freqs_sin = np.random.rand(1, P*_dim_p_pe//2).astype(np.float16)
    tensor_freqs_sin = np.tile(freqs_sin.reshape(P, _dim_p_pe//2), reps=(1, P))
    freqs_cos = np.random.rand(1, P*_dim_p_pe//2).astype(np.float16)
    tensor_freqs_cos = np.tile(freqs_cos.reshape(P, _dim_p_pe//2), reps=(1, P))
    # TODO: initialize the kvcache
    tensor_XKCache = np.random.rand(dim, seq_len).astype(np.float16)
    tensor_XVCache = np.random.rand(seq_len, dim).astype(np.float16)
    # initialize the weight
    tensor_o_weight = np.random.rand(dim, dim).astype(np.float16)
    tensor_up_weight = np.random.rand(dim, ffn_dim).astype(np.float16)
    tensor_gate_weight = np.random.rand(dim, ffn_dim).astype(np.float16)
    tensor_down_weight = np.random.rand(ffn_dim, dim).astype(np.float16)

    # runner = SdkRuntime("out", suppress_simfab_trace=True, simfab_numthreads=64, msg_level='INFO')
    runner = SdkRuntime("out", simfab_numthreads=64, msg_level='INFO')

    runner.load()
    runner.run()
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ Get symbols ------------------------------ #
    # -------------------------------------------------------------------------- #
    
    # retrieval symbols
    # global_retrieval_results = runner.get_id("global_retrieval_results")
    # embedding_time = runner.get_id("embedding_time")
    # retrieval_time = runner.get_id("retrieval_time")
    sym_query = runner.get_id("sym_query")


    # inference symbols
    sym_X = runner.get_id("X")
    sym_W = runner.get_id("W")
    sym_Q_weight = runner.get_id("Q_weight")
    sym_K_weight = runner.get_id("K_weight")
    sym_V_weight = runner.get_id("V_weight")
    sym_freqs_sin = runner.get_id("freqs_sin")
    sym_freqs_cos = runner.get_id("freqs_cos")
    sym_XKCache = runner.get_id("XKCache")
    sym_XVCache = runner.get_id("XVCache")
    sym_O_weight = runner.get_id("O_weight")
    sym_UP_weight = runner.get_id("UP_weight")
    sym_GATE_weight = runner.get_id("GATE_weight")
    sym_DOWN_weight = runner.get_id("DOWN_weight")
    
    # timer symbol list:
    symbol_timer_buf = runner.get_id("timer_buf")
    symbol_timer_ref = runner.get_id("time_ref")
    sym_debug = runner.get_id("debug")
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ init_faiss---------------------------- #
    # -------------------------------------------------------------------------- #
  
    

    init_faiss(faiss_config)

    # -------------------------------------------------------------------------- #
    # ------------------------------ Embedding query---------------------------- #
    # -------------------------------------------------------------------------- #
  
    # START TO EMBED
    # for embed in PE
    # Send the query to Embedding core
    # Query_u32 = input_array_to_u32(token_ids, 1, 1) 
    # runner.memcpy_h2d(
    #     sym_query, Query_u32, 0, 0, WIDTH, rows_embed, 1, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # print(f"Host: Sent {seq_len} tokens to PE embedding module.")
    # runner.launch(embedding_query)
    # prototype
    tokenizer = AutoTokenizer.from_pretrained("microsoft/MiniLM-L12-H384-uncased")
    encoded = tokenizer(
        query,
        padding=False,
        truncation=True,
        return_tensors="np"  
    )
    # get token ID vector
    token_ids = encoded["input_ids"][0]
    seq_len = token_ids.shape[0]

    print("token_ids:", token_ids)
    print("sequence length:", seq_len)

    # -------------------------------------------------------------------------- #
    # ------------------------------ Select IVF List---------------------------- #
    # -------------------------------------------------------------------------- #
    #TODO
    # runner.launch("select_list", nonblock=False)


    # Send the query to inference core
    
    X_u32 = input_array_to_u32(tensor_X.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_X, X_u32, 0, 0, P, P, bsz*dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
    W_u32 = input_array_to_u32(tensor_W.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_W, W_u32, 0, 0, P, P, dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
    # Copy Q_weight
    Q_reshape = tensor_q_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    Q_transpose = Q_reshape.transpose(0, 2, 1, 3)
    Q_reshape = Q_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    Q_u32 = input_array_to_u32(Q_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_Q_weight, Q_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
    # Copy K_weight
    K_reshape = tensor_k_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    K_transpose = K_reshape.transpose(0, 2, 1, 3)
    K_reshape = K_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    K_u32 = input_array_to_u32(K_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_K_weight, K_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
    # Copy V_weight
    V_reshape = tensor_v_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    V_transpose = V_reshape.transpose(0, 2, 1, 3)
    V_reshape = V_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    V_u32 = input_array_to_u32(V_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_V_weight, V_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
    freqs_sin_u32 = input_array_to_u32(tensor_freqs_sin.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_freqs_sin, freqs_sin_u32, 0, 0, P, P, _dim_p_pe//2, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy freqs_cos
    freqs_cos_u32 = input_array_to_u32(tensor_freqs_cos.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_freqs_cos, freqs_cos_u32, 0, 0, P, P, _dim_p_pe//2, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy XKCache
    XKCache_reshape = tensor_XKCache.reshape(P, dim_p_pe, P, seq_len_p_pe)
    XKCache_transpose = XKCache_reshape.transpose(0, 2, 1, 3)
    XKCache_reshape = XKCache_transpose.reshape(P, P, dim_p_pe * seq_len_p_pe)
    XKCache_u32 = input_array_to_u32(XKCache_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_XKCache, XKCache_u32, 0, 0, P, P, dim_p_pe * seq_len_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy XVCache
    XVCache_reshape = tensor_XVCache.reshape(P, seq_len_p_pe, P, dim_p_pe)
    XVCache_transpose = XVCache_reshape.transpose(0, 2, 1, 3)
    XVCache_reshape = XVCache_transpose.reshape(P, P, seq_len_p_pe * dim_p_pe)
    XVCache_u32 = input_array_to_u32(XVCache_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_XVCache, XVCache_u32, 0, 0, P, P, seq_len_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy O_weight
    O_reshape = tensor_o_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    O_transpose = O_reshape.transpose(0, 2, 1, 3)
    O_reshape = O_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    O_u32 = input_array_to_u32(O_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_O_weight, O_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy UP_weight
    UP_reshape = tensor_up_weight.reshape(P, dim_p_pe, P, ffn_dim_p_pe)
    UP_transpose = UP_reshape.transpose(0, 2, 1, 3)
    UP_reshape = UP_transpose.reshape(P, P, dim_p_pe * ffn_dim_p_pe)
    UP_u32 = input_array_to_u32(UP_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_UP_weight, UP_u32, 0, 0, P, P, dim_p_pe * ffn_dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy GATE_weight
    GATE_reshape = tensor_gate_weight.reshape(P, dim_p_pe, P, ffn_dim_p_pe)
    GATE_transpose = GATE_reshape.transpose(0, 2, 1, 3)
    GATE_reshape = GATE_transpose.reshape(P, P, dim_p_pe * ffn_dim_p_pe)
    GATE_u32 = input_array_to_u32(GATE_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_GATE_weight, GATE_u32, 0, 0, P, P, dim_p_pe * ffn_dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    # Copy DOWN_weight
    DOWN_reshape = tensor_down_weight.reshape(P, ffn_dim_p_pe, P, dim_p_pe)
    DOWN_transpose = DOWN_reshape.transpose(0, 2, 1, 3)
    DOWN_reshape = DOWN_transpose.reshape(P, P, ffn_dim_p_pe * dim_p_pe)
    DOWN_u32 = input_array_to_u32(DOWN_reshape.ravel(), 1, 1)
    runner.memcpy_h2d(
        sym_DOWN_weight, DOWN_u32, 0, 0, P, P, ffn_dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    
  # TODO
    # runner.launch("embedding_query", nonblock=False)



    # -------------------------------------------------------------------------- #
    # ------------------------------ LUT Build---------------------------- #
    # -------------------------------------------------------------------------- #
    #TODO
    # runner.launch("build_lut", nonblock=False)

    # -------------------------------------------------------------------------- #
    # ------------------------------ Retrival---------------------------- #
    # -------------------------------------------------------------------------- #
    #TODO
    # runner.launch("retrieval", nonblock=False)

    # -------------------------------------------------------------------------- #
    # ------------------------------ Data fetch---------------------------- #
    # -------------------------------------------------------------------------- #
    #TODO
    

    # -------------------------------------------------------------------------- #
    # ------------------------------ Run simulator ---------------------------- #
    # -------------------------------------------------------------------------- #
    runner.launch("init_task", nonblock=False)
    
    repeat_steps = 1
    warmup_steps = 0
    runner.launch("decode_host", np.int16(repeat_steps), np.int16(warmup_steps), nonblock=False)
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ D2H memcpy ------------------------------ #
    # -------------------------------------------------------------------------- #
    
    debug_1d_u32 = np.zeros(P * bsz * dim, dtype=np.uint32)
    runner.memcpy_d2h(
        debug_1d_u32, sym_debug, 0, 0, P, P, bsz * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    debug = memcpy_view(debug_1d_u32, np.dtype(np.float16))
    debug = debug.reshape(P, bsz * dim)
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ Timer Check ------------------------------ #
    # -------------------------------------------------------------------------- #
    # Copy back timer_buf from all width x height PEs
    timer_buf_1d_u32 = np.zeros((P*P*3), dtype=np.uint32)
    runner.memcpy_d2h(
        timer_buf_1d_u32, symbol_timer_buf, 0, 0, P, P, 3, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False
    )
    timer_buf_time_hwl = timer_buf_1d_u32.view(np.float32).reshape((P, P, 3))
    
    runner.stop()
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ Debug Check ------------------------------ #
    # -------------------------------------------------------------------------- #
    print("Expected Result:")
    print(X)
    print("Simulated Result:")
    print(debug)
    
    debug_mod = debug_util("out")
    core_offset_x = 4
    core_offset_y = 1
    
    # for px in range(P):
    #     for py in range(P):
    #         # trace_output = debug_mod.read_trace(core_offset_x+px, core_offset_y+py, 'debug_main')
    #         trace_output = debug_mod.read_trace(core_offset_x+px, core_offset_y+py, 'debug_comm')
    #         print("PE: " + str(px) + ", " + str(py) + " ", end="")
    #         print(trace_output)
        
    # -------------------------------------------------------------------------- #
    # ------------------------------ Compute time ------------------------------ #
    # -------------------------------------------------------------------------- #
    cycles_count = np.zeros((P, P))
    for pe_x in range(P):
        for pe_y in range(P):
            cycles_count[pe_y, pe_x] = calculate_cycles(timer_buf_time_hwl[pe_y, pe_x, :])
    
    cycles_count_mean = cycles_count.mean()
    print(f"Host: mean cycles count: {cycles_count_mean/repeat_steps}")

if __name__ == "__main__":
    main()