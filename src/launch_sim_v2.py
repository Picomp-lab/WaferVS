# pipeline_multi.py
import json
import os
import struct
import argparse
import numpy as np
import time
import math
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional

# ---------------- Cerebras SDK ----------------
from cerebras.sdk.sdk_utils import input_array_to_u32, memcpy_view, calculate_cycles
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime
from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder

# ---------------- Retrieval libs --------------
from transformers import AutoTokenizer, AutoModel
import faiss
import torch


# ============================ 工具函数 ============================

cache_dir = "/cra-1118/changqing/hf_cache"
os.environ["HF_HOME"] = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(cache_dir, "hub")


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)


def embed_text(texts: List[str], model_name: Optional[str], emb_dim_fallback: int) -> np.ndarray:
    """
    批量嵌入：若 model_name=None，则返回常数向量（方便无网/离线）。
    """
    if model_name is None:
        return np.ones((len(texts), emb_dim_fallback), dtype=np.float32)

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    encoded = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        out = model(**encoded)
    emb = mean_pooling(out, encoded["attention_mask"]).cpu().numpy().astype(np.float32)
    return emb


def load_pqcodes_for_lists(index, list_ids):
    pq = index.pq
    invlists = index.invlists

    all_codes, all_ids = [], []
    offsets, cursor = {}, 0

    for lid in list_ids:
        lid = int(lid)
        size = invlists.list_size(lid)
        if size == 0:
            offsets[lid] = (cursor, cursor)
            continue

        codes_ptr = invlists.get_codes(lid)
        codes = faiss.rev_swig_ptr(codes_ptr, size * pq.M)
        codes = np.array(codes, dtype=np.uint8).reshape(size, pq.M)

        ids_ptr = invlists.get_ids(lid)
        ids = faiss.rev_swig_ptr(ids_ptr, size)
        ids = np.array(ids, dtype=np.int64)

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
    total_vecs, M = pq_codes_i16.shape
    top_count = math.ceil(total_vecs / group_num)
    padding_needed = top_count * group_num - total_vecs
    if padding_needed > 0:
        pad = np.zeros((padding_needed, M), dtype=np.int16)
        pq_codes_i16 = np.vstack([pq_codes_i16, pad])

    pq_groups = np.split(pq_codes_i16, group_num)
    pq_replicated = []
    for g in range(group_num):
        for _ in range(nprobe):
            pq_replicated.append(pq_groups[g])
    pq_codes_grouped = np.stack(pq_replicated, axis=0)
    return pq_codes_grouped, top_count


# ============================ 配置与参数 ============================

@dataclass
class Config:
    global_config: Dict = field(default_factory=lambda: {
        "query_precision": 32,
        "batch_size": 1,
        "sequence_length": 64
    })
    hardware_layout: Dict = field(default_factory=lambda: {
        "width": 16,
        "height": 16,
        "rows_embedding": 2,
        "rows_selection": 1,
        "rows_lut": 1,
        "rows_retrieval": 4
    })
    embedding_config: Dict = field(default_factory=lambda: {
        "embedding_dimension": 384,
        "feature_dimension": 64
    })
    faiss_retrieval: Dict = field(default_factory=lambda: {
        "nprobe": 32,
        "topk": 32,
        "num_centroids": 4096,
        "pq_subvector": 8,
        "codebook_size": 256,
        "code_size": 8,
        "db_size": 10 ** 6
    })
    transformer_config: Dict = field(default_factory=lambda: {
        "num_heads": 1,
        "num_kv_heads": 1,
        "head_dimension": 64,
        "ffn_dimension": 64
    })
    group_config: Dict = field(default_factory=lambda: {"group_number": 2})
    pq_config: Dict = field(default_factory=lambda: {"p": 8})
    selector_config: Dict = field(default_factory=lambda: {
        "num_centroids": 100,
        "column_reduce": 1
    })


def parse_args():
    p = argparse.ArgumentParser(description="Multi-Query RAG pipeline on Cerebras (overlapped)")
    p.add_argument("--config", default="config/config.json", type=str)
    p.add_argument("--faiss_config", default="config/faiss_config.json", type=str)
    p.add_argument("--num_queries", default=4, type=int, help="要处理的 query 数量")
    p.add_argument("--model_name", default=None, type=str,
                   help="句向量模型名（留空则用常数向量）")
    return p.parse_args()


# ============================ 多 Query 调度流水线 ============================

class MultiQueryPipeline:
    """
    目标：实现 Selector(q_{i+1}) 与 LUT(q_i) 并行，且 Scan(q_{i-1}) 也可并行。
    调度策略（示意）：
        - S(q1) 阻塞完成 → 启动 L(q1) 非阻塞 + 同时启动 S(q2) 非阻塞
        - 等 L(q1) 完成 → 启动 Scan(q1) 非阻塞
        - 等 S(q2) 完成 → 启动 L(q2) 非阻塞 + 同时启动 S(q3) 非阻塞
        - 以此类推（形成三段重叠：S/ L/ Scan）
    """
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cfg = Config()
        self.runner: Optional[SdkRuntime] = None

        self.WIDTH = None
        self.rows_embed = None
        self.rows_selector = None
        self.rows_lut = None
        self.rows_retrieval = None

        self.io_dtype = MemcpyDataType.MEMCPY_16BIT
        self.rag_dtype = MemcpyDataType.MEMCPY_32BIT
        self.memcpy_order = MemcpyOrder.ROW_MAJOR

        self.sym = {}
        self.faiss_index = None
        self.pq = None
        self.ks = None
        self.codebooks = None
        self.m = None
        self.dsub = None

        # 静态：centroids 及其分发映射
        self.centroids = None
        self.embedding_dims = None
        self.num_selector_pe = None
        self.selector_top_count = None
        self.selector_start_y = None
        self.lut_start_y = None
        self.scan_start_y = None

        # 任务句柄
        self.handles_sel: Dict[int, object] = {}   # query_id -> handle
        self.handles_lut: Dict[int, object] = {}
        self.handles_scan: Dict[int, object] = {}

        # 每个 query 的中间数据
        self.q_query_vec: Dict[int, np.ndarray] = {}
        self.q_selected_idx: Dict[int, np.ndarray] = {}
        self.q_selected_centroids: Dict[int, np.ndarray] = {}
        self.q_lut_reordered: Dict[int, np.ndarray] = {}

        self.timeline = []   # list of dict，每条记录一个阶段
        self.todo=[]
        self.doing=[]

    def log_stage(self, qid, stage, event):
        # event: "start" / "end"
        t = time.time()
        self.timeline.append({
            "query_id": qid,
            "stage": stage,
            "event": event,
            "timestamp": t
        })
    # --------- 初始化配置 ----------
    def stage_config(self):
        print(f"[Config] load: {self.args.config}; cwd={os.getcwd()}")
        if os.path.exists(self.args.config):
            with open(self.args.config) as f:
                cfg_in = json.load(f)
                for k in cfg_in:
                    if hasattr(self.cfg, k):
                        getattr(self.cfg, k).update(cfg_in[k])
        else:
            print("[Config] 未找到配置文件，使用默认值。")

        hw = self.cfg.hardware_layout
        self.WIDTH = hw["width"]
        self.rows_embed = hw["rows_embedding"]
        self.rows_selector = hw["rows_selection"]
        self.rows_lut = hw["rows_lut"]
        self.rows_retrieval = hw["rows_retrieval"]

        self.selector_start_y = self.rows_embed
        self.lut_start_y = self.rows_embed + self.rows_selector
        self.scan_start_y = self.rows_embed + self.rows_selector + self.rows_lut

        self.embedding_dims = self.cfg.embedding_config["embedding_dimension"]

        print(f"[Config] WIDTH={self.WIDTH}, rows: embed={self.rows_embed}, "
              f"selector={self.rows_selector}, lut={self.rows_lut}, retrieval={self.rows_retrieval}")

    # --------- 初始化运行时 ----------
    def stage_runtime(self):
        print("[Runtime] 初始化 SdkRuntime ...")
        self.runner = SdkRuntime("out", simfab_numthreads=64, msg_level='INFO')
        self.runner.load()
        self.runner.run()

        def gid(n): return self.runner.get_id(n)

        # 通用/driver
        self.sym["driver_name"] = "start"

        # Selector
        for n in ["queries", "centroids", "num_centroids", "local_topk_pairs",
                  "selector_time_total_buf", "selector_time_compute_buf", "selector_time_reduce_buf"]:
            self.sym[n] = gid(n)

        # LUT
        for n in ["codebook_chunk_flat", "residual", "lut", "lut_time_compute"]:
            self.sym[n] = gid(n)

        # Scan
        for n in ["PQcode", "lut_scan", "scan_time_total", "scan_time_compute", "scan_time_reduce",'retrieval_topk']:
            self.sym[n] = gid(n)

        print("[Runtime] 符号解析完成。")

    # --------- 静态数据预装：centroids / codebooks ----------
    def stage_static_data(self):
        # centroids（Selector 的静态输入），尽量只下发一次
        self.centroids = np.load("data/ivf_centroids.npy")  # [total_centroids, D]
        total_centroids, D = self.centroids.shape
        assert D == self.embedding_dims, "centroid 维度与 embedding_dims 不一致。"

        self.num_selector_pe = self.rows_selector * self.WIDTH

        base_count = int(total_centroids / self.num_selector_pe)
        top_count = int(np.ceil(total_centroids / self.num_selector_pe))
        padded_total = top_count * self.num_selector_pe
        padding_needed = padded_total - total_centroids

        centroid_ids = np.arange(total_centroids, dtype=np.int16).reshape(-1, 1)
        centroids_with_id_base = np.hstack((centroid_ids, self.centroids))

        # 轮询分发 + padding
        pe_buckets = [[] for _ in range(self.num_selector_pe)]
        cur = 0
        for i in range(total_centroids):
            pe_buckets[cur].append(centroids_with_id_base[i])
            cur = (cur + 1) % self.num_selector_pe

        pad_id = total_centroids
        for pe in range(self.num_selector_pe):
            need = top_count - len(pe_buckets[pe])
            if need > 0:
                pad_ids = np.arange(pad_id, pad_id + need, dtype=np.int16).reshape(-1, 1)
                pad_vecs = np.zeros((need, D), dtype=self.centroids.dtype)
                pe_buckets[pe].extend(np.hstack((pad_ids, pad_vecs)))
                pad_id += need

        centroids_with_id = np.vstack([np.array(pe_buckets[pe]) for pe in range(self.num_selector_pe)])

        # 下发 num_centroids（各 PE 的真实持有数）
        remainder = total_centroids % self.num_selector_pe
        centroids_per_pe = np.full(self.num_selector_pe, base_count, dtype=np.int16)
        centroids_per_pe[:remainder] += 1
        centroids_per_pe_u32 = input_array_to_u32(centroids_per_pe, 1, 1)

        self.runner.memcpy_h2d(
            self.sym["num_centroids"], centroids_per_pe_u32,
            0, self.selector_start_y, self.WIDTH, self.rows_selector, 1,
            streaming=False, data_type=self.io_dtype, order=self.memcpy_order, nonblock=False
        )

        centroids_u32 = input_array_to_u32(centroids_with_id.ravel(), 1, 1)
        self.runner.memcpy_h2d(
            self.sym["centroids"], centroids_u32,
            0, self.selector_start_y, self.WIDTH, self.rows_selector, top_count * (D + 1),
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=False
        )

        self.selector_top_count = top_count
        print(f"[Static] Selector centroids 下发完成。padded_total={padded_total}, perPE={top_count}, padding={padding_needed}")

        # PQ codebooks（LUT 的静态输入），只下发一次
        self.faiss_index = faiss.read_index("data/ivf_pq_index.faiss")
        self.pq = self.faiss_index.pq
        self.ks = 1 << self.pq.nbits
        self.m = self.pq.M
        self.dsub = self.pq.dsub

        codebooks = faiss.vector_to_array(self.pq.centroids).reshape(self.m, self.ks, self.dsub)
        num_pe_lut = self.WIDTH * self.rows_lut
        num_pe_group = num_pe_lut / self.m
        if not num_pe_group.is_integer():
            raise ValueError(f"[LUT] num_pe_group 非整数: {num_pe_lut}/{self.m}")
        num_pe_group = int(num_pe_group)

        chunk_len = self.ks // num_pe_group
        if chunk_len * num_pe_group != self.ks:
            raise ValueError(f"[LUT] ks 不能被 num_pe_group 整除: ks={self.ks}, groups={num_pe_group}")
        num_codebook_chunks = chunk_len * self.dsub

        codebook_send = codebooks.ravel()
        self.runner.memcpy_h2d(
            self.sym["codebook_chunk_flat"], codebook_send,
            0, self.lut_start_y, self.WIDTH, self.rows_lut, num_codebook_chunks,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=False
        )
        print(f"[Static] LUT codebooks 下发完成。m={self.m}, ks={self.ks}, dsub={self.dsub}, chunk_len={chunk_len}")

        # 保存静态拆分参数用于后续
        self.static_lut = {
            "num_pe_lut": num_pe_lut,
            "num_pe_group": num_pe_group,
            "chunk_len": chunk_len
        }

    # --------- Host：启动 Selector（非阻塞），仅 H2D 其 query ---------
    def submit_selector(self, qid: int, query_vec: np.ndarray, nonblock=True):
        # 将本 query 的 embedding 广播给 selector 子网格
        self.log_stage(qid, "selector", "start")
        num_selector_pe = self.num_selector_pe
        q_list = np.tile(query_vec, num_selector_pe)  # 为每个 PE 复制一份
        q_u32 = input_array_to_u32(q_list.ravel(), 1, 1)
        self.runner.memcpy_h2d(
            self.sym["queries"], q_u32,
            0, self.selector_start_y, self.WIDTH, self.rows_selector, self.embedding_dims,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )
        # 启动 selector（非阻塞）
        # h = self.runner.launch(self.sym["driver_name"], np.int16(0), nonblock=True)
        # self.handles_sel[qid] = h
        print(f"[Selector] q{qid} 已提交（非阻塞）。")

    # --------- Host：等待 Selector 完成并拉回 topk → 生成 residual & 启动 LUT（非阻塞） ---------
    def submit_lut(self, qid: int, nonblock=True):
        # 等 selector 完成
        # self.runner.task_wait(self.handles_sel[qid])
        # self.log_stage(qid, "selector", "end")
        
        # print(f"[Selector] q{qid} 完成。拉回 topk 索引 ...")
        id=qid-1
        # 拿到选中的 centroids 索引
        nprobe = self.cfg.faiss_retrieval["nprobe"]
        # selector_pairs = np.zeros(nprobe * 2, dtype=np.float32)
        # self.runner.memcpy_d2h(
        #     selector_pairs, self.sym["local_topk_pairs"],
        #     0, self.selector_start_y, 1, 1, nprobe * 2,
        #     streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=False
        # )
        idx = self.q_selected_idx[id]
        # self.q_selected_idx[qid] = idx
        self.q_selected_centroids[id] = self.centroids[idx]
        print(f"[Selector] q{qid} 选中 lists: {idx[:min(8, len(idx))]} ...")

        # 组装 residuals 并 H2D 给 LUT
        m, dsub = self.m, self.dsub
        residuals = self.q_query_vec[id][None, :] - self.q_selected_centroids[id]  # [nprobe, D]
        residuals_array = np.reshape(residuals, (m, nprobe, dsub))
        residuals_array = np.repeat(residuals_array, repeats=self.static_lut["num_pe_group"], axis=0)
        residuals_flat = residuals_array.ravel()

        self.runner.memcpy_h2d(
            self.sym["residual"], residuals_flat,
            0, self.lut_start_y, self.WIDTH, self.rows_lut, nprobe * dsub,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )

        # 启动 LUT（非阻塞）
        # h = self.runner.launch(self.sym["driver_name"], np.int16(1), nonblock=True)
        # self.handles_lut[qid] = h
        print(f"[LUT] q{qid} 已提交（非阻塞）。")
        # self.log_stage(qid, "lut", "start")
    # --------- Host：等待 LUT 完成并拉回 LUT → 组装 PQcodes & LUT 到 Scan 行 → 启动 Scan（非阻塞） ---------
    def submit_scan(self, qid: int, nonblock=True):
        # self.runner.task_wait(self.handles_lut[qid])
        # self.log_stage(qid, "lut", "end")
        # print(f"[LUT] q{qid} 完成。拉回 LUT ...")
        qid=qid-2
        nprobe = self.cfg.faiss_retrieval["nprobe"]
        num_pe_lut = self.static_lut["num_pe_lut"]
        chunk_len = self.static_lut["chunk_len"]

        # 拉回 LUT（[PE, nprobe, chunk_len] → [nprobe, ks]）
        # lut_raw = np.zeros(nprobe * num_pe_lut * chunk_len, dtype=np.float32)
        # self.runner.memcpy_d2h(
        #     lut_raw, self.sym["lut"],
        #     0, self.lut_start_y, self.WIDTH, self.rows_lut, nprobe * chunk_len,
        #     streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=False
        # )

        # lut_raw = lut_raw.reshape(num_pe_lut, nprobe, chunk_len)
        # lut_reordered = np.transpose(lut_raw, (1, 0, 2)).reshape(nprobe, num_pe_lut * chunk_len)

        # expected_cols = self.ks * self.m   # 注意这里！
        # if lut_reordered.shape[1] != expected_cols:
        #     raise ValueError(
        #         f"[LUT] 重排后应为 ks*m={expected_cols} 列 (ks={self.ks}, m={self.m})，得到 {lut_reordered.shape[1]}"
        #     )
        # self.q_lut_reordered[qid] = lut_reordered
        lut_reordered = self.q_lut_reordered[qid]
        # 组装 PQ codes（按选中lists收集）并 H2D
        pq_codes, ids, offsets = load_pqcodes_for_lists(self.faiss_index, self.q_selected_idx[qid])
        pq_codes_i16 = pq_codes.astype(np.int16)

        group_num = self.WIDTH * self.rows_retrieval // nprobe
        pq_codes_grouped, top_count = split_and_replicate_pqcodes(pq_codes_i16, group_num, nprobe)

        pq_code_u32 = input_array_to_u32(pq_codes_grouped.ravel(), 1, 1)
        self.runner.memcpy_h2d(
            self.sym["PQcode"], pq_code_u32,
            0, self.scan_start_y, self.WIDTH, self.rows_retrieval, pq_codes_grouped.shape[1] * pq_codes_grouped.shape[2],
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )

        # 将 LUT 复制到 Scan 行（按 kernel 预期的 ks*m 或 ks 布局，这里沿用 ks*m）
        lut_repeated = np.tile(lut_reordered[None, :, :], (group_num, 1, 1))  # [group_num, nprobe, ks]
        lut_reordered_flat = lut_repeated.ravel()
        self.runner.memcpy_h2d(
            self.sym["lut_scan"], lut_reordered_flat,
            0, self.scan_start_y, self.WIDTH, self.rows_retrieval, self.ks * self.m,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )

        # 启动 Scan（非阻塞）
        # h = self.runner.launch(self.sym["driver_name"], np.int16(2), nonblock=True)
        # self.handles_scan[qid] = h
        print(f"[Scan] q{qid} 已提交（非阻塞）。")
        # self.log_stage(qid, "scan", "start")

    def get_result_from_select(self, qid: int,nonblock=False):
        nprobe = self.cfg.faiss_retrieval["nprobe"]
        selector_pairs = np.zeros(nprobe * 2, dtype=np.float32)
        self.runner.memcpy_d2h(
            selector_pairs, self.sym["local_topk_pairs"],
            0, self.selector_start_y, 1, 1, nprobe * 2,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )
        idx = selector_pairs[::2].astype(int)
        self.q_selected_idx[qid] = idx
        print(f"[Selector] q{qid} 拉回选中 lists: {idx[:min(8, len(idx))]} ...")
    
    def get_result_from_lut(self, qid: int, nonblock=False):
        qid=qid-1
        nprobe = self.cfg.faiss_retrieval["nprobe"]
        num_pe_lut = self.static_lut["num_pe_lut"]
        chunk_len = self.static_lut["chunk_len"]

        lut_raw = np.zeros(nprobe * num_pe_lut * chunk_len, dtype=np.float32)
        self.runner.memcpy_d2h(
            lut_raw, self.sym["lut"],
            0, self.lut_start_y, self.WIDTH, self.rows_lut, nprobe * chunk_len,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )

        lut_raw = lut_raw.reshape(num_pe_lut, nprobe, chunk_len)
        lut_reordered = np.transpose(lut_raw, (1, 0, 2)).reshape(nprobe, num_pe_lut * chunk_len)
        self.q_lut_reordered[qid] = lut_reordered
    
    def get_result_from_scan(self, qid: int, nonblock=False):
        qid=qid-2
        # nprobe = self.cfg.faiss_retrieval["nprobe"]
        topk = self.cfg.faiss_retrieval["topk"]
        scan_results = np.zeros(2 * topk, dtype=np.float32)
        self.runner.memcpy_d2h(
            scan_results, self.sym["retrieval_topk"],
            0, self.scan_start_y, 1, 1, 2 * topk,
            streaming=False, data_type=self.rag_dtype, order=self.memcpy_order, nonblock=nonblock
        )
        print(f"[Scan] q{qid} 拉回结果，前8个: {scan_results[:8]} ...")
    # --------- 等待 Scan 完成（可在这里拉回最终 topK，本文留接口） ---------
    def wait_scan_and_collect(self, qid: int):
        self.runner.task_wait(self.handles_scan[qid])
        print(f"[Scan] q{qid} 完成。")
        self.log_stage(qid, "scan", "end")
        # TODO：若你的 scan 内核有结果 buffer（如 global_retrieval_results），可在此 D2H 拉回。


# --------- 运行主调度 ----------
    def run(self, queries):
        print(f"{ts()} [Init] 开始运行主调度，共 {len(queries)} 个查询。")

        # 0) 配置阶段
        print(f"{ts()} [Stage 0] 初始化配置与数据。")
        self.stage_config()
        self.stage_runtime()
        self.stage_static_data()
        print(f"{ts()} [Stage 0] 初始化完成。")

        # 1) 准备 query 向量（批量 embed 或常量）
        print(f"{ts()} [Stage 1] 开始生成 Query 向量...")
        embs = embed_text(queries, self.args.model_name, self.embedding_dims)
        for i, q in enumerate(queries):
            self.q_query_vec[i] = embs[i]
            print(f"{ts()} [Stage 1] 已生成向量 q{i}，长度={len(embs[i])}")

        N = len(queries)
        print(f"{ts()} [Driver] 共 {N} 个 query，开始交叠执行。")

        # 主执行循环
        for i in range(N+2): # 多循环两轮以处理最后的 LUT 和 Scan
            print(f"\n{ts()} [Pipeline] === 开始处理 Query {i} ===")
            # self.todo.clear()
            if i < N:
                self.todo.append("selector")

            # 阶段 1：提交任务
            print(f"{ts()} [Stage 2] 提交阶段：当前 todo={self.todo}")
            for j, step in enumerate(self.todo):
                nonblock_flag = (j != len(self.todo) - 1)  # 非最后一个异步，最后一个阻塞
                print(f"{ts()} [Stage 2] 提交任务类型: {step} (nonblock={nonblock_flag})")

                if step == "selector":
                    print(f"{ts()} → submit_selector(q{i})")
                    self.submit_selector(i, self.q_query_vec[i], nonblock=nonblock_flag)

                elif step == "lut":
                    print(f"{ts()} → submit_lut(q{i})")
                    self.submit_lut(i, nonblock=nonblock_flag)

                elif step == "scan":
                    print(f"{ts()} → submit_scan(q{i})")
                    self.submit_scan(i, nonblock=nonblock_flag)

                else:
                    print(f"{ts()} [WARN] 未知任务类型: {step}")

            # 阶段 2：启动运行（nonblock）
            print(f"{ts()} [Stage 3] 启动阶段：todo={self.todo}")
            for j, item in enumerate(self.todo):
                nonblock_flag = (j != len(self.todo) - 1)  # 非最后一个异步，最后一个阻塞
                if item == "selector":
                    print(f"{ts()} → 启动 selector driver (id=0, nonblock={nonblock_flag})")
                    self.runner.launch(self.sym["driver_name"], np.int16(0), nonblock=nonblock_flag)
                    self.doing.append("selector")

                elif item == "lut":
                    print(f"{ts()} → 启动 lut driver (id=1, nonblock={nonblock_flag})")
                    self.runner.launch(self.sym["driver_name"], np.int16(1), nonblock=nonblock_flag)
                    self.doing.append("lut")

                elif item == "scan":
                    print(f"{ts()} → 启动 scan driver (id=2, nonblock={nonblock_flag})")
                    self.runner.launch(self.sym["driver_name"], np.int16(2), nonblock=nonblock_flag)
                    self.doing.append("scan")

                else:
                    print(f"{ts()} [WARN] 未知运行阶段项: {item}")


            print(f"{ts()} [Stage 3] 当前 doing={self.doing}")

            # 清空 todo
            self.todo.clear()

            # 阶段 3：获取结果并推进状态机
            print(f"{ts()} [Stage 4] 获取结果阶段：doing={self.doing}")
            for j, item in enumerate(self.doing):
                # 判断是否为最后一个
                nonblock_flag = (j != len(self.doing) - 1)
                print(f"{ts()} [Stage 4] 开始处理结果 {item} (nonblock={nonblock_flag}) ...")

                if item == "selector":
                    print(f"{ts()} → get_result_from_select(q{i}), nonblock={nonblock_flag}")
                    self.get_result_from_select(i, nonblock=nonblock_flag)
                    print(f"{ts()} → selector 完成，加入 'lut' 到 todo。")
                    self.todo.append("lut")

                elif item == "lut":
                    print(f"{ts()} → get_result_from_lut(q{i}), nonblock={nonblock_flag}")
                    self.get_result_from_lut(i, nonblock=nonblock_flag)
                    print(f"{ts()} → lut 完成，加入 'scan' 到 todo。")
                    self.todo.append("scan")

                elif item == "scan":
                    print(f"{ts()} → get_result_from_scan(q{i}), nonblock={nonblock_flag}")
                    self.get_result_from_scan(i, nonblock=nonblock_flag)
                    print(f"{ts()} → scan 完成。")

                else:
                    print(f"{ts()} [WARN] 未知结果类型: {item}")

            self.doing.clear()
            print(f"{ts()} [Stage 4] Query {i} 完成，下一步 todo={self.todo}")

        # 结束 runner
        print(f"\n{ts()} [Finalize] 停止 runner。")
        self.runner.stop()
        print(f"{ts()} [Driver] 所有 query 流水线执行完成。")


def ts():
    """返回当前时间戳字符串"""
    return time.strftime("[%H:%M:%S]", time.localtime())

def main():
    args = parse_args()

    # 构造一些示例 queries（如无需真实嵌入，可用常量向量）
    default_queries = [
        "How do you think of cerebras and rag",
        "What's your opinion on cerebras and rag",
        "How would you evaluate cerebras and rag",
        "What do you think about cerebras and rag",
        "How do you view cerebras in the context of rag",
        "What's your take on cerebras and rag technology",
    ]
    qN = max(1, args.num_queries)
    queries = default_queries[:qN] if qN <= len(default_queries) else \
        default_queries + [default_queries[-1]] * (qN - len(default_queries))

    pipe = MultiQueryPipeline(args)
    pipe.run(queries)


if __name__ == "__main__":
    main()
