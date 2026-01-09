import json
import os
import struct
import argparse
import numpy as np
import time
import math

from cerebras.sdk.sdk_utils import input_array_to_u32, memcpy_view, calculate_cycles
from cerebras.sdk.debug.debug_util import debug_util
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime
from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder

# libs for retrieval
from transformers import AutoTokenizer, AutoModel
import faiss
from faiss_build import init_faiss
import torch

cache_dir = "/cra-1118/changqing/hf_cache"
os.environ["HF_HOME"] = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(cache_dir, "hub")

def float_to_hex(f):
    return hex(struct.unpack("<I", struct.pack("<f", f))[0])

def make_u48(words):
    return words[0] + (words[1] << 16) + (words[2] << 32)

def fetch_data(id_list):
    ### TODO
    return ["vector 1", "vector 2"]

class Config:
    def __init__(self):
        # 默认参数（与JSON结构对应）
        self.global_config = {
            "query_precision": 32,
            "batch_size": 1,
            "sequence_length": 64
        }
        self.hardware_layout = {
            "width": 16,
            "height": 16,
            "rows_embedding": 2,
            "rows_selection": 1,
            "rows_lut": 1,
            "rows_retrieval": 4
        }
        self.embedding_config = {
            "embedding_dimension": 384,
            "feature_dimension": 64
        }
        self.faiss_retrieval = {
            "nprobe": 32,
            "topk": 32,
            "num_centroids": 4096,      # IVF聚类数量
            "pq_subvector": 8,          # PQ子向量数量(M)
            "codebook_size": 256,       # 码本大小(K)
            "code_size": 8,             # 编码大小
            "db_size": 10**6            # 数据库大小
        }
        self.transformer_config = {
            "num_heads": 1,
            "num_kv_heads": 1,
            "head_dimension": 64,
            "ffn_dimension": 64
        }
        self.group_config = {
            "group_number": 2
        }
        self.pq_config = {
            "p": 8  # P参数
        }
        self.selector_config = {
            "num_centroids" : 100,
            "column_reduce": 1
        }

def parse_args():
    parser = argparse.ArgumentParser(description="Move to right unit test")
    parser.add_argument("--config", default="config/config.json", type=str, help="Config file")
    parser.add_argument("--faiss_config", default="config/faiss_config.json",type=str,help = "Faiss config to construct dataset")
    args = parser.parse_args()
    return args

def mean_pooling(model_output, attention_mask):
    """均值池化：将token embedding汇聚为句子向量"""
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)

def embed_single_query(query, tokenizer, model):
    """
    对单个查询文本进行嵌入
    
    参数:
        query: 单个查询字符串
        tokenizer: 已加载的分词器
        model: 已加载的模型
        
    返回:
        单个嵌入向量（numpy数组）
    """
    # 将单个查询转为列表，以便复用批量处理逻辑
    texts = [query]
    
    # 设置模型为评估模式
    model.eval()
    device = torch.device("cpu")
    model = model.to(device)
    
    # 编码文本
    encoded_input = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors='pt'
    ).to(device)
    
    # 生成嵌入
    with torch.no_grad():
        model_output = model(**encoded_input)
    
    # 均值池化得到句子向量
    embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    
    # 转换为numpy数组并返回
    return embeddings.cpu().numpy()[0]  # [0]用于取出单个向量


def load_pqcodes_for_lists(index, list_ids):
    """
    读取指定 list_ids 的 PQ codes 和 IDs
    
    Args:
        index: faiss.IndexIVFPQ 对象
        list_ids: list 或 np.ndarray[int]，要加载的 list 编号
        
    Returns:
        pq_codes: np.ndarray[uint8], shape=(total_vectors, M)
        ids: np.ndarray[int64], shape=(total_vectors,)
        offsets: dict[list_id -> (start_idx, end_idx)] 方便定位每个list
    """
    pq = index.pq
    invlists = index.invlists
    print("list_ids dtype:", getattr(list_ids, "dtype", type(list_ids)))
    print("list_ids example:", list_ids[:10] if hasattr(list_ids, "__getitem__") else list_ids)


    all_codes = []
    all_ids = []
    offsets = {}
    cursor = 0

    for lid in list_ids:
        lid = int(lid)
        size = invlists.list_size(lid)
        if size == 0:
            offsets[lid] = (cursor, cursor)
            continue

        # 读取PQ压缩码
        codes_ptr = invlists.get_codes(lid)
        codes = faiss.rev_swig_ptr(codes_ptr, size * pq.M)
        codes = np.frombuffer(codes, dtype=np.uint8).reshape(size, pq.M)

        # 读取ID
        ids_ptr = invlists.get_ids(lid)
        ids = faiss.rev_swig_ptr(ids_ptr, size)
        ids = np.array(ids, dtype=np.int64)

        # 记录偏移范围
        offsets[lid] = (cursor, cursor + size)
        cursor += size

        all_codes.append(codes)
        all_ids.append(ids)

    if len(all_codes) == 0:
        return np.empty((0, pq.M), np.uint8), np.empty((0,), np.int64), offsets

    pq_codes = np.vstack(all_codes)
    ids = np.concatenate(all_ids)
    return pq_codes, ids, offsets

def split_and_replicate_pqcodes(pq_codes_i16, group_num, nprobe):
    """
    将 PQ codes 均分成 group_num 份，每份复制 nprobe 次
    Args:
        pq_codes_i16: np.ndarray[int16], shape=(N, M)
        group_num: int, 组数 (通常 = WIDTH * rows_retrieval // nprobe)
        nprobe: int, 每组复制次数
    Returns:
        pq_codes_grouped: np.ndarray[int16], shape=(group_num * nprobe, top_count, M)
                          每组 + 每 probe 的 PQcodes (已padding)
        chunk_len: int, 每组持有的chunk长度（已padding）
    """
    total_vecs, M = pq_codes_i16.shape
    base_count = total_vecs // group_num
    top_count = math.ceil(total_vecs / group_num)
    padding_needed = top_count * group_num - total_vecs

    # 填充（padding）
    if padding_needed > 0:
        pad = np.zeros((padding_needed, M), dtype=np.int16)
        pq_codes_i16 = np.vstack([pq_codes_i16, pad])

    print(f"[INFO] PQ total: {total_vecs}, each group: {top_count}, padded: {padding_needed}")

    # 均分成 group_num 份
    pq_groups = np.split(pq_codes_i16, group_num)

    # 每份复制 nprobe 次
    pq_replicated = []
    for g in range(group_num):
        for p in range(nprobe):
            pq_replicated.append(pq_groups[g])
    pq_codes_grouped = np.stack(pq_replicated, axis=0)  # [group_num*nprobe, top_count, M]

    return pq_codes_grouped, top_count

def parse_tsc_48bit(tsc_buf, freq_hz=None):
    """安全解析 [3]u16 → 48-bit 时间戳"""
    lo, mid, hi = map(int, tsc_buf[:3])
    value_48 = (hi << 32) | (mid << 16) | lo
    return value_48 if freq_hz is None else value_48 / freq_hz

def validate_config(config):
    """
    验证配置文件中的参数是否一致
    """
    rows_lut = config.hardware_layout["rows_lut"]
    width = config.hardware_layout["width"]
    height = config.hardware_layout["height"]
    nprobe = config.faiss_retrieval["nprobe"]

    # 验证 rows_lut 是否合理
    # if rows_lut <= 0 or rows_lut > height:
    #     raise ValueError(f"rows_lut ({rows_lut}) 必须在 1 和 height ({height}) 之间。")

    # 验证 rows_lut 是否与 nprobe 兼容
    # if height % rows_lut != 0:
    #     raise ValueError(f"height ({height}) 必须是 rows_lut ({rows_lut}) 的整数倍。")

    print(f"[验证通过] rows_lut: {rows_lut}, width: {width}, height: {height}, nprobe: {nprobe}")

def main():
    args = parse_args()
    config = Config()
    print(f"[调试] 当前配置文件路径: {args.config}")
    print(f"[调试] 当前工作目录: {os.getcwd()}")
    print(f"[调试] 文件是否存在: {os.path.exists(args.config)}")

    if os.path.exists(args.config):
        print(f"加载配置文件: {args.config}")
        with open(args.config) as f:
            config_dict = json.load(f)
            # 按模块更新配置
            for module in config_dict:
                if hasattr(config, module):
                    getattr(config, module).update(config_dict[module])
    else:
        print("未找到配置文件，使用默认值")

    # 验证配置
    validate_config(config)

    faiss_config = args.faiss_config

    WIDTH = config.hardware_layout["width"]
    HEIGHT = config.hardware_layout["height"]
    rows_embed = config.hardware_layout["rows_embedding"]
    rows_selector = config.hardware_layout["rows_selection"]
    rows_lut = config.hardware_layout["rows_lut"]
    rows_retrieval = config.hardware_layout["rows_retrieval"]
    
    # 嵌入参数
    embedding_dims = config.embedding_config["embedding_dimension"]
    dim = config.embedding_config["feature_dimension"]
    
    # FAISS检索参数
    nprobe = config.faiss_retrieval["nprobe"]
    top_k = config.faiss_retrieval["topk"]
    num_centroids = config.selector_config["num_centroids"]
    column_reduce = config.selector_config["column_reduce"]
    
    # PQ参数
    P = config.pq_config["p"]
    
    # 分组参数
    group_num = config.group_config["group_number"]
    
    # Transformer参数
    bsz = config.global_config["batch_size"]
    n_heads = config.transformer_config["num_heads"]
    n_kv_heads = config.transformer_config["num_kv_heads"]
    head_dim = config.transformer_config["head_dimension"]
    seq_len = config.global_config["sequence_length"]
    ffn_dim = config.transformer_config["ffn_dimension"]
    
    dim_p_pe = dim // P
    pes_p_head = P // n_heads
    pes_p_kv_head = P // n_kv_heads
    head_dim_p_pe = head_dim // P  
    seq_len_p_pe = seq_len // P
    ffn_dim_p_pe = ffn_dim // P
    
    print(f"Host: P: {P}, Batch size: {bsz}, dim_p_pe: {dim_p_pe}, pes_p_head: {pes_p_head}, pes_p_kv_head: {pes_p_kv_head}, head_dim_p_pe: {head_dim_p_pe}, seq_len_p_pe: {seq_len_p_pe}, ffn_dim_p_pe: {ffn_dim_p_pe}")
    print(f"embedding_dims: {embedding_dims}, nprobe: {nprobe}, top_k: {top_k}")
    io_dtype = MemcpyDataType.MEMCPY_16BIT
    memcpy_order = MemcpyOrder.ROW_MAJOR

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
    print("sym_XKCache", sym_XKCache)
    sym_XVCache = runner.get_id("XVCache")
    sym_O_weight = runner.get_id("O_weight")
    sym_UP_weight = runner.get_id("UP_weight")
    sym_GATE_weight = runner.get_id("GATE_weight")
    sym_DOWN_weight = runner.get_id("DOWN_weight")
    
    # timer symbol list:
    symbol_timer_buf = runner.get_id("timer_buf")
    symbol_timer_ref = runner.get_id("time_ref")
    sym_debug = runner.get_id("debug")

    # ivf selector symbol list:

    symbol_queries = runner.get_id("queries")
    symbol_centroids = runner.get_id("centroids")
    symbol_num_centroids = runner.get_id("num_centroids")



    # TODO: read the input query
    query = "How do you think of cerebras and rag"
    batch = 16
    batch_query = [
        "How do you think of cerebras and rag",
        "What's your opinion on cerebras and rag",
        "How would you evaluate cerebras and rag",
        "What do you think about cerebras and rag",
        "How do you view cerebras in the context of rag",
        "What's your take on cerebras and rag technology",
        "How do you assess cerebras when combined with rag",
        "What are your thoughts on cerebras and rag",
        "How would you comment on cerebras and rag",
        "What's your perspective on cerebras and rag",
        "How do you consider cerebras alongside rag",
        "What do you think of cerebras integrating with rag",
        "How would you judge cerebras and rag systems",
        "What's your viewpoint on cerebras and rag",
        "How do you appraise cerebras and rag applications",
        "What are your opinions on cerebras and rag"
    ]
    # -------------------------------------------------------------------------- #
    # ------------------------------ Initialize IVF LIST selector---------------------------- #
    # -------------------------------------------------------------------------- #
    # Get the IVF list centroids from trained file
    rag_dtype = MemcpyDataType.MEMCPY_32BIT
    # width_computer = WIDTH - column_reduce  # width for computer core
    width_computer = WIDTH   # width for computer core
    selector_start_y = rows_embed           # selector start y position
    num_selector_pe = rows_selector * (width_computer) # num of pe for selector

    centroids = np.load("data/ivf_centroids.npy")
    total_centroids, _ = centroids.shape
    centroid_ids = np.arange(total_centroids, dtype=np.int16).reshape(-1, 1)
    centroids_with_id = np.hstack((centroid_ids, centroids))
    print("Loaded centroids:", centroids.shape)
    print("shape of centroids with id:",centroids_with_id.shape) 

    # ---- 计算每个 PE 的目标数量 ----
    base_count= int(total_centroids / num_selector_pe)
    top_count = int(np.ceil(total_centroids / num_selector_pe))  # 每个PE最终的数量（含padding）
    padded_total = top_count * num_selector_pe
    padding_needed = padded_total - total_centroids

    # 初始化每个PE的存储（每个PE分配top_count个位置）
    pe_centroids = [[] for _ in range(num_selector_pe)]
    current_pe = 0  # 轮询指针

    # 1. 先分配原始数据（轮询到每个PE）
    for idx in range(total_centroids):
        pe_centroids[current_pe].append(centroids_with_id[idx])
        current_pe = (current_pe + 1) % num_selector_pe  # 轮询切换PE

    # 2. 分配padding数据（补充每个PE到top_count）
    pad_id = total_centroids  # padding的ID从原始总数开始
    for pe_idx in range(num_selector_pe):
        need = top_count - len(pe_centroids[pe_idx])  # 该PE还需要多少padding
        if need > 0:
            # 生成padding数据（ID+全0向量）
            pad_ids = np.arange(pad_id, pad_id + need, dtype=np.int16).reshape(-1, 1)
            pad_centroids = np.zeros((need, embedding_dims), dtype=centroids.dtype)
            pad_with_id = np.hstack((pad_ids, pad_centroids))
            # 添加到当前PE
            pe_centroids[pe_idx].extend(pad_with_id)
            pad_id += need  # 更新padding的ID

    # 3. 合并所有PE的数据（按PE顺序拼接，每个PE内部保持顺序）
    centroids_with_id = np.vstack([np.array(pe) for pe in pe_centroids])

    print("Num of PE for selector:", num_selector_pe)
    print("Original centroids:", total_centroids)
    print("Padded total centroids:", padded_total)
    print("Centroids per PE:", top_count)
    print("Shape of centroids with id after padding:", centroids_with_id.shape)
    remainder = total_centroids % num_selector_pe # num of PE need one more centroid
    centroids_per_pe = np.full(num_selector_pe, base_count, dtype=np.int16)
    centroids_per_pe[:remainder] += 1 
    print(f"selector's PE range start from {selector_start_y}")
    print(f"Every PE hosts {base_count} base centroids")

    centroids_per_pe_u32 = input_array_to_u32(centroids_per_pe,1,1)
    # for i in range(num_selector_pe):
    #     print(f"PE {i} hosts {centroids_per_pe[i]} centroids")
    # runner.call("tik",[0],nonblock=True)
    runner.launch("tik", np.int16(-1), nonblock=True)
    runner.memcpy_h2d(
        symbol_num_centroids, centroids_per_pe_u32, 0, selector_start_y, width_computer, rows_selector, 1,
        streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    )
    print("send num_centroids successfully")
    # send the centroids array

    centroids_array_u32 = input_array_to_u32(centroids_with_id.ravel(),1,1)
    runner.memcpy_h2d(
        symbol_centroids, centroids_array_u32, 0, selector_start_y, width_computer, rows_selector, top_count * (embedding_dims+1),
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    print("send centroids successfully")
    # runner.call("toc",[0],nonblock=True)
    runner.launch("toc", np.int16(-1), nonblock=True)
    selector_memcpy_time = np.zeros(3*WIDTH * rows_selector, dtype=np.float32)
    runner.memcpy_d2h(
        selector_memcpy_time, runner.get_id("selector_time_centroids_buf"), 0, selector_start_y, width_computer, rows_selector, 3,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    selector_memcpy_hwl = selector_memcpy_time.view(np.float32).reshape( WIDTH, rows_selector, 3)
    selector_memcpy_time_count = []
    for i in range(WIDTH):
        for j in range(rows_selector):
            selector_memcpy_time_count.append(calculate_cycles(selector_memcpy_hwl[i, j, :]))

    print("[Selector] Selector send centroids time count:", np.mean(selector_memcpy_time_count))
    # -------------------------------------------------------------------------- #
    # ------------------------------ Embedding query---------------------------- #
    # -------------------------------------------------------------------------- #
  
    # START TO EMBED
    # for embed in PE
    # Send the query to Embedding core
    # Query_u32 = input_array_to_u32(token_ids, 1, 1) 
    # runner.memcpy_h2d(
    #     sym_query, Query_u32, 0, 0, WIDTH, rows_embed, 1, streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    # )
    # print(f"Host: Sent {seq_len} tokens to PE embedding module.")
    # runner.launch(embedding_query)
    # prototype
    print(f"\n=== 加载模型：sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 ===")
    # model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model = AutoModel.from_pretrained(model_name)
    # # query = "healthcare and machine learning"
    # query_embedding = embed_single_query(query, tokenizer, model)


    # -------------------------------------------------------------------------- #
    # ------------------------------ Select IVF List---------------------------- #
    # -------------------------------------------------------------------------- #
    #TODO

    query_embedding = np.full(embedding_dims, 1, dtype=np.float32)
    query_embedding_list = np.tile(query_embedding, num_selector_pe)
    print("[Selector] query embeding repeat Shape:", query_embedding_list.shape)
    # print("Example [0][:10]:", query_embedding[0][:10]) 

    # Send the query to inference core
    query_embedding_list_u32 = input_array_to_u32(query_embedding_list.ravel(),1, 1)
    runner.launch("tik", np.int16(0), nonblock=True)
    runner.memcpy_h2d(
        symbol_queries, query_embedding_list_u32, 0, selector_start_y, width_computer, rows_selector, embedding_dims,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    print("[Selector] send query data success")
    runner.launch("toc", np.int16(0), nonblock=True)
    selector_memcpy_time = np.zeros(3*WIDTH * rows_selector, dtype=np.float32)
    runner.memcpy_d2h(
        selector_memcpy_time, runner.get_id("selector_time_memcpy_buf"), 0, selector_start_y, width_computer, rows_selector, 3,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    selector_memcpy_hwl = selector_memcpy_time.view(np.float32).reshape( WIDTH, rows_selector, 3)
    selector_memcpy_time_count = []
    for i in range(WIDTH):
        for j in range(rows_selector):
            selector_memcpy_time_count.append(calculate_cycles(selector_memcpy_hwl[i, j, :]))

    print("[Selector] Selector send query time count:", np.mean(selector_memcpy_time_count))

    runner.launch("start", np.int16(0), nonblock=False)

    # runner.launch("ivf_select", nonblock = False)
    # runner.launch("start_reduce", nonblock = False)
    # task_handle = runner.launch("ivf_select", nonblock = False)
    # print("launch ivf_select successfully")
    # runner.task_wait(task_handle)

    selector_result_array = np.zeros(nprobe * 2, dtype=np.float32)
    selector_symbol = runner.get_id("local_topk_pairs")
    runner.memcpy_d2h(
        selector_result_array, selector_symbol, 0, selector_start_y, 1, 1, nprobe * 2,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    print("[Selector] fetch centroids successfully")
    print(selector_result_array)
    centroid_indices = selector_result_array[::2].astype(int)
    # centroid_indices = [45, 97, 44, 4]
    print("[Selector] 选中的 centroid 索引:", centroid_indices)
    selected_centroids = centroids[centroid_indices]
    print("[Selector] 提取的 centroid 向量形状:", selected_centroids.shape)

    # get the time breakdown
    selector_total_time_buf32   = np.zeros((WIDTH*rows_selector*3), dtype=np.uint32)
    selector_compute_time_buf32 = np.zeros((WIDTH*rows_selector*3), dtype=np.uint32)
    selector_reduce_time_buf32  = np.zeros((WIDTH*rows_selector*3), dtype=np.uint32)

    symbol_selector_time_total = runner.get_id("selector_time_total_buf")
    symbol_selector_time_compute = runner.get_id("selector_time_compute_buf")
    symbol_selector_time_reduce = runner.get_id("selector_time_reduce_buf")

    runner.memcpy_d2h(
        selector_total_time_buf32, symbol_selector_time_total, 0, selector_start_y, WIDTH, rows_selector, 3,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    )
    runner.memcpy_d2h(
        selector_compute_time_buf32, symbol_selector_time_compute, 0, selector_start_y, WIDTH, rows_selector, 3,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    )
    runner.memcpy_d2h(
        selector_reduce_time_buf32, symbol_selector_time_reduce, 0, selector_start_y, WIDTH, rows_selector, 3,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    )   
    timer_selector_compute_hwl = selector_compute_time_buf32.view(np.float32).reshape((WIDTH, rows_selector, 3))
    timer_selector_reduce_hwl = selector_reduce_time_buf32.view(np.float32).reshape((WIDTH, rows_selector, 3))
    timer_selector_total_hwl = selector_total_time_buf32.view(np.float32).reshape((WIDTH, rows_selector, 3))

    timer_selector_compute_hwl= timer_selector_compute_hwl.view(np.float32).reshape((WIDTH, rows_selector, 3))
    timer_selector_reduce_hwl = timer_selector_reduce_hwl.view(np.float32).reshape((WIDTH, rows_selector, 3))
    timer_selector_total_hwl = timer_selector_total_hwl.view(np.float32).reshape((WIDTH, rows_selector, 3))

    selector_cycles_count = np.zeros((WIDTH, rows_selector, 3))
    for i in range(WIDTH):
        for j in range(rows_selector):
            selector_cycles_count[i, j, 0] =  calculate_cycles(timer_selector_compute_hwl[i, j, :])
            selector_cycles_count[i, j, 1] = calculate_cycles(timer_selector_reduce_hwl[i, j, :])
            selector_cycles_count[i, j, 2] = calculate_cycles(timer_selector_total_hwl[i, j, :])
    selector_cycles_mean = selector_cycles_count.mean(axis=(0, 1))
    print("[Selector] Compute Cycles count:", selector_cycles_mean[0])
    print("[Selector] Reduce Cycles count:", selector_cycles_mean[1])
    print("[Selector] Total Cycles count:", selector_cycles_mean[2])

    # -------------------------------------------------------------------------- #
    # ------------------------------ LUT build--------------- #
    # -------------------------------------------------------------------------- #
    # TODO 
    ### set the parameter to config
    m = 8
    dsub = int(embedding_dims / m)
    ## read the data set
    index = faiss.read_index("data/ivf_pq_index.faiss")
    pq = index.pq
    ks = 1 << pq.nbits
    print("[LUT] ks is ", ks)## the dimension of code
    codebooks = faiss.vector_to_array(pq.centroids).reshape(pq.M, ks, pq.dsub)
    print("[LUT] The shape of Codebook", codebooks.shape)

    
    num_pe_lut = WIDTH * rows_lut
    num_pe_group = num_pe_lut / m   ## PEs per group for lut
    lut_start_y = rows_embed + rows_selector
    chunk_len = int(ks / num_pe_group) 
    num_codebook_chunks = int(chunk_len * dsub) ## number of data per PE receive
    print("[LUT] chunk length is ", chunk_len)
    print("[LUT] num of PE for lut: ", num_pe_lut)

    ## prefetch the codebook data to the PE, each PE will receive chunk_len * dsub data, and each data is 16 bit
    codebook_send = codebooks.ravel()
    codebook_symbol = runner.get_id("codebook_chunk_flat")
    runner.launch("tik",np.int16(-2),nonblock = True)
    runner.memcpy_h2d(
        codebook_symbol, codebook_send, 0, lut_start_y, WIDTH, rows_lut, num_codebook_chunks,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    
    print("[LUT] codebook send successfully")
    runner.launch("toc", np.int16(-2), nonblock=True)
    lut_codebook_time = np.zeros(3*WIDTH * rows_lut, dtype=np.float32)
    runner.memcpy_d2h(
        lut_codebook_time, runner.get_id("lut_time_codebook_buf"), 0, lut_start_y, width_computer, rows_lut, 3,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    lut_codebook_hwl = lut_codebook_time.view(np.float32).reshape( WIDTH, rows_lut, 3)
    lut_codebook_time_count = []
    for i in range(WIDTH):
        for j in range(rows_lut):
            lut_codebook_time_count.append(calculate_cycles(lut_codebook_hwl[i, j, :]))

    print("[LUT] Lut send codebook time count:", np.mean(lut_codebook_time_count))
    
    ######################################################

    residuals = query_embedding[None, :] - selected_centroids
    residuals_array = np.reshape(residuals, (m, nprobe, dsub))
    residuals_array = np.repeat(residuals_array, repeats = num_pe_group, axis = 0)
    residuals_array= residuals_array.ravel()

    print("[LUT]  Shape of residuals_array is ", residuals_array.shape)
    residuals_symbol = runner.get_id("residual")
    runner.launch("tik", np.int16(1), nonblock=True)
    runner.memcpy_h2d(
        residuals_symbol, residuals_array, 0, lut_start_y, WIDTH, rows_lut, nprobe * dsub,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    runner.launch("toc", np.int16(1), nonblock=False)
    lut_memcpy_time = np.zeros(3*WIDTH * rows_lut, dtype=np.float32)
    runner.memcpy_d2h(
        lut_memcpy_time, runner.get_id("lut_time_memcpy_buf"), 0, lut_start_y, WIDTH, rows_lut, 3,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    print("[LUT] send residuals successfully")

    lut_memcpy_hwl= lut_memcpy_time.view(np.float32).reshape( WIDTH, rows_lut, 3)
    lut_memcpy_time_count = []
    for i in range(WIDTH):
        for j in range(rows_lut):
            lut_memcpy_time_count.append(calculate_cycles(lut_memcpy_hwl[i, j, :]))
    print("[LUT] Lut send residual time count:", np.mean(lut_memcpy_time_count))

    #########   launch the task
    # runner.launch("build_lut", nonblock = False)
    runner.launch("start", np.int16(1), nonblock=False)

    print("launch lut builder successfully")

    lut_compute_time = np.zeros(WIDTH * rows_lut * 3, dtype=np.float32)
    lut_time_compute_symbol = runner.get_id("lut_time_compute")
    runner.memcpy_d2h(
        lut_compute_time, lut_time_compute_symbol, 0, lut_start_y, WIDTH, rows_lut, 3,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    lut_compute_time_hwl = lut_compute_time.view(np.float32).reshape(WIDTH, rows_lut, 3)
    lut_average_compute_time = [WIDTH * rows_lut]
    for i in range(WIDTH):
        for j in range(rows_lut):
            count_cycle = calculate_cycles(lut_compute_time_hwl[i, j, :])
            lut_average_compute_time.append(count_cycle)
    print("[LUT] Average compute cycles:", np.mean(lut_average_compute_time))

    ## get the output
    lut_result = np.zeros(nprobe * num_pe_lut * chunk_len, dtype=np.float32)
    lut_symbol = runner.get_id("lut")
    runner.memcpy_d2h(
        lut_result, lut_symbol, 0, lut_start_y, WIDTH, rows_lut, nprobe * chunk_len,
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    lut_result = lut_result.reshape(num_pe_lut, nprobe,  chunk_len)
    lut_reordered = np.transpose(lut_result, (1, 0, 2)).reshape(nprobe, num_pe_lut * chunk_len)
    print("[LUT] shape of lut_reordered", lut_reordered.shape)
    

    print("[LUT]  get the result successfully")



    # -------------------------------------------------------------------------- #
    # ------------------------------ PQ Scan --------------- #
    # -------------------------------------------------------------------------- #

    # TODO: Implement the PQ scan logic
    # 1. Prepare the input data for the scan (done
    # 2. Launch the scan kernel (done)
    # 3. Retrieve the results (done)
    scan_start_y = rows_embed + rows_selector + rows_lut

    pq_codes, ids, offsets = load_pqcodes_for_lists(index, centroid_indices)
    print("[PQ scan] Loaded PQ codes shape:", pq_codes.shape)
    group_num = WIDTH * rows_retrieval // nprobe
    print("[PQ scan] group num is ", group_num)
    
    ## load PQcode to the PE, initialize the list_id_array
    symbol_pq_codes = runner.get_id("PQcode")
    pq_codes_i16 = pq_codes.astype(np.int16) # Convert to int16 for transfer
    pq_codes_grouped, chunk_len = split_and_replicate_pqcodes(pq_codes_i16, group_num, nprobe)
    print("[PQ scan] PQ codes grouped shape:", pq_codes_grouped.shape)
    pq_code_u32 = input_array_to_u32(pq_codes_grouped.ravel(), 1, 1)
    runner.launch("tik", np.int16(2), nonblock=True)
    runner.memcpy_h2d(
        symbol_pq_codes, pq_code_u32, 0, scan_start_y, WIDTH, rows_retrieval, pq_codes_grouped.shape[1] * pq_codes_grouped.shape[2],
        streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    )
    # runner.launch("toc", np.int16(2), nonblock=False)
    
    # ## load the LUT to the PE
    # symbol_lut_scan = runner.get_id("lut_scan")
    # lut_repeated = np.tile(lut_reordered[None, :, :], (group_num, 1, 1))
    # print("[PQ scan] The lookup table repeated shape: ", lut_repeated.shape)
    # lut_reordered_flat = lut_repeated.ravel()
    # runner.memcpy_h2d(
    #     symbol_lut_scan, lut_reordered_flat, 0, scan_start_y, WIDTH, rows_retrieval, ks*m,
    #     streaming=False, data_type=rag_dtype, order=memcpy_order, nonblock=False
    # )
    

    # # runner.launch("pq_scan_main", nonblock = False)
    # runner.launch("start", np.int16(2), nonblock=False)
    # print("[PQ scan] launch pq scan successfully")

    # # time.sleep(3)
    # # print("[PQ scan] wait for pq scan to complete")

    # scan_total_time_buf32   = np.zeros((WIDTH*rows_retrieval*3), dtype=np.uint32)
    # scan_compute_time_buf32 = np.zeros((WIDTH*rows_retrieval*3), dtype=np.uint32)
    # scan_reduce_time_buf32  = np.zeros((WIDTH*rows_retrieval*3), dtype=np.uint32)

    # symbol_scan_time_total = runner.get_id("scan_time_total")
    # symbol_scan_time_compute = runner.get_id("scan_time_compute")
    # symbol_scan_time_reduce = runner.get_id("scan_time_reduce")

    # runner.memcpy_d2h(
    #     scan_total_time_buf32, symbol_scan_time_total, 0, scan_start_y, WIDTH, rows_retrieval, 3,
    #     streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    # )
    # runner.memcpy_d2h(
    #     scan_compute_time_buf32, symbol_scan_time_compute, 0, scan_start_y, WIDTH, rows_retrieval, 3,
    #     streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    # )
    # runner.memcpy_d2h(
    #     scan_reduce_time_buf32, symbol_scan_time_reduce, 0, scan_start_y, WIDTH, rows_retrieval, 3,
    #     streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=memcpy_order, nonblock=False
    # )   
    # timer_scan_compute_hwl = scan_compute_time_buf32.view(np.float32).reshape((WIDTH, rows_retrieval, 3))
    # timer_scan_reduce_hwl = scan_reduce_time_buf32.view(np.float32).reshape((WIDTH, rows_retrieval, 3))
    # timer_scan_total_hwl = scan_total_time_buf32.view(np.float32).reshape((WIDTH, rows_retrieval, 3))

    # scan_cycles_count = np.zeros((WIDTH, rows_retrieval, 3))
    # for i in range(WIDTH):
    #     for j in range(rows_retrieval):
    #         scan_cycles_count[i, j, 0] =  calculate_cycles(timer_scan_compute_hwl[i, j, :])
    #         scan_cycles_count[i, j, 1] = calculate_cycles(timer_scan_reduce_hwl[i, j, :])
    #         scan_cycles_count[i, j, 2] = calculate_cycles(timer_scan_total_hwl[i, j, :])
    # scan_cycles_mean = scan_cycles_count.mean(axis=(0, 1))
    # print("[Scan] Compute Cycles count:", scan_cycles_mean[0])
    # print("[Scan] Reduce Cycles count:", scan_cycles_mean[1])
    # print("[Scan] Total Cycles count:", scan_cycles_mean[2])
    # -------------------------------------------------------------------------- #
    # ------------------------------ Send parameters to inference--------------- #
    # -------------------------------------------------------------------------- #


    
    # X_u32 = input_array_to_u32(tensor_X.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_X, X_u32, 0, 0, P, P, bsz*dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
    # W_u32 = input_array_to_u32(tensor_W.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_W, W_u32, 0, 0, P, P, dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
    # # Copy Q_weight
    # Q_reshape = tensor_q_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    # Q_transpose = Q_reshape.transpose(0, 2, 1, 3)
    # Q_reshape = Q_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    # Q_u32 = input_array_to_u32(Q_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_Q_weight, Q_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
    # # Copy K_weight
    # K_reshape = tensor_k_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    # K_transpose = K_reshape.transpose(0, 2, 1, 3)
    # K_reshape = K_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    # K_u32 = input_array_to_u32(K_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_K_weight, K_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
    # # Copy V_weight
    # V_reshape = tensor_v_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    # V_transpose = V_reshape.transpose(0, 2, 1, 3)
    # V_reshape = V_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    # V_u32 = input_array_to_u32(V_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_V_weight, V_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
    # freqs_sin_u32 = input_array_to_u32(tensor_freqs_sin.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_freqs_sin, freqs_sin_u32, 0, 0, P, P, _dim_p_pe//2, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy freqs_cos
    # freqs_cos_u32 = input_array_to_u32(tensor_freqs_cos.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_freqs_cos, freqs_cos_u32, 0, 0, P, P, _dim_p_pe//2, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy XKCache
    # XKCache_reshape = tensor_XKCache.reshape(P, dim_p_pe, P, seq_len_p_pe)
    # XKCache_transpose = XKCache_reshape.transpose(0, 2, 1, 3)
    # XKCache_reshape = XKCache_transpose.reshape(P, P, dim_p_pe * seq_len_p_pe)
    # XKCache_u32 = input_array_to_u32(XKCache_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_XKCache, XKCache_u32, 0, 0, P, P, dim_p_pe * seq_len_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy XVCache
    # XVCache_reshape = tensor_XVCache.reshape(P, seq_len_p_pe, P, dim_p_pe)
    # XVCache_transpose = XVCache_reshape.transpose(0, 2, 1, 3)
    # XVCache_reshape = XVCache_transpose.reshape(P, P, seq_len_p_pe * dim_p_pe)
    # XVCache_u32 = input_array_to_u32(XVCache_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_XVCache, XVCache_u32, 0, 0, P, P, seq_len_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy O_weight
    # O_reshape = tensor_o_weight.reshape(P, dim_p_pe, P, dim_p_pe)
    # O_transpose = O_reshape.transpose(0, 2, 1, 3)
    # O_reshape = O_transpose.reshape(P, P, dim_p_pe * dim_p_pe)
    # O_u32 = input_array_to_u32(O_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_O_weight, O_u32, 0, 0, P, P, dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy UP_weight
    # UP_reshape = tensor_up_weight.reshape(P, dim_p_pe, P, ffn_dim_p_pe)
    # UP_transpose = UP_reshape.transpose(0, 2, 1, 3)
    # UP_reshape = UP_transpose.reshape(P, P, dim_p_pe * ffn_dim_p_pe)
    # UP_u32 = input_array_to_u32(UP_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_UP_weight, UP_u32, 0, 0, P, P, dim_p_pe * ffn_dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy GATE_weight
    # GATE_reshape = tensor_gate_weight.reshape(P, dim_p_pe, P, ffn_dim_p_pe)
    # GATE_transpose = GATE_reshape.transpose(0, 2, 1, 3)
    # GATE_reshape = GATE_transpose.reshape(P, P, dim_p_pe * ffn_dim_p_pe)
    # GATE_u32 = input_array_to_u32(GATE_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_GATE_weight, GATE_u32, 0, 0, P, P, dim_p_pe * ffn_dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # # Copy DOWN_weight
    # DOWN_reshape = tensor_down_weight.reshape(P, ffn_dim_p_pe, P, dim_p_pe)
    # DOWN_transpose = DOWN_reshape.transpose(0, 2, 1, 3)
    # DOWN_reshape = DOWN_transpose.reshape(P, P, ffn_dim_p_pe * dim_p_pe)
    # DOWN_u32 = input_array_to_u32(DOWN_reshape.ravel(), 1, 1)
    # runner.memcpy_h2d(
    #     sym_DOWN_weight, DOWN_u32, 0, 0, P, P, ffn_dim_p_pe * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    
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
    # runner.launch("init_task", nonblock=False)
    
    # repeat_steps = 1
    # warmup_steps = 0
    # runner.launch("decode_host", np.int16(repeat_steps), np.int16(warmup_steps), nonblock=False)
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ D2H memcpy ------------------------------ #
    # -------------------------------------------------------------------------- #
    
    # debug_1d_u32 = np.zeros(P * bsz * dim, dtype=np.uint32)
    # runner.memcpy_d2h(
    #     debug_1d_u32, sym_debug, 0, 0, P, P, bsz * dim_p_pe, streaming=False, data_type=io_dtype, order=memcpy_order, nonblock=False
    # )
    # debug = memcpy_view(debug_1d_u32, np.dtype(np.float16))
    # debug = debug.reshape(P, bsz * dim)
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ Timer Check ------------------------------ #
    # -------------------------------------------------------------------------- #
    # Copy back timer_buf from all width x height PEs
    # timer_buf_1d_u32 = np.zeros((P*P*3), dtype=np.uint32)
    # runner.memcpy_d2h(
    #     timer_buf_1d_u32, symbol_timer_buf, 0, 0, P, P, 3, streaming=False,
    #     data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False
    # )
    # timer_buf_time_hwl = timer_buf_1d_u32.view(np.float32).reshape((P, P, 3))
    
    runner.stop()
    # print("runner stop")
    
    # -------------------------------------------------------------------------- #
    # ------------------------------ Debug Check ------------------------------ #
    # -------------------------------------------------------------------------- #
    # print("Expected Result:")
    # print(X)
    # print("Simulated Result:")
    # print(debug)
    
    # debug_mod = debug_util("out")
    # core_offset_x = 4
    # core_offset_y = 1
    
    # for px in range(P):
    #     for py in range(P):
    #         # trace_output = debug_mod.read_trace(core_offset_x+px, core_offset_y+py, 'debug_main')
    #         trace_output = debug_mod.read_trace(core_offset_x+px, core_offset_y+py, 'debug_comm')
    #         print("PE: " + str(px) + ", " + str(py) + " ", end="")
    #         print(trace_output)
        
    # -------------------------------------------------------------------------- #
    # ------------------------------ Compute time ------------------------------ #
    # -------------------------------------------------------------------------- #
    # cycles_count = np.zeros((P, P))
    # for pe_x in range(P):
    #     for pe_y in range(P):
    #         cycles_count[pe_y, pe_x] = calculate_cycles(timer_buf_time_hwl[pe_y, pe_x, :])
    
    # cycles_count_mean = cycles_count.mean()
    # print(f"Host: mean cycles count: {cycles_count_mean/repeat_steps}")



if __name__ == "__main__":
    main()