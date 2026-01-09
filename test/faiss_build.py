import os, json, math, random
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import numpy as np
import faiss
import torch
from tqdm import tqdm

# ----------------- 可调参数 -----------------
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# WIKI_VERSION = "20220301.en"          # 全库：20220301 + 语言
WIKI_VERSION = "20231101.en"  # 全库：20231101 + 语言
# Prefer GPU when available, otherwise fall back to CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = int(os.getenv("FAISS_BATCH", "128"))  # 嵌入批大小
MAX_CHUNK_TOKENS = 220                # 每块 token 上限（你之前用 220/overlap=30）
OVERLAP = 30
INDEX_PATH = "data_full/ivf_pq_index.faiss"
META_DIR = Path("data_full/meta_shards")   # 分片保存 chunk→原文映射和文本
META_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = Path("data_full/checkpoint.json")
SAVE_EVERY = int(os.getenv("FAISS_SAVE_EVERY", "100000"))  # 每处理多少个 chunk 就落盘一次索引和分片
# Allow override via env to control memory usage in batch jobs.
TRAIN_SAMPLES = int(os.getenv("FAISS_TRAIN_SAMPLES", "200000"))  # 用于训练IVF-PQ的 chunk 数（可调）
# Use shorter text only during training to speed up embedding; does not affect search speed.
TRAIN_MAX_TOKENS = int(os.getenv("FAISS_TRAIN_MAX_TOKENS", "128"))
# 可选：限制测试规模（文档数 / chunk 数）
MAX_DOCS = int(os.getenv("FAISS_MAX_DOCS", "0"))      # 0 表示不限制
MAX_CHUNKS = int(os.getenv("FAISS_MAX_CHUNKS", "0"))  # 0 表示不限制
CONFIG_PATH = "config/faiss_config.json"  # 读取 d/nlist/m/bits/k
USE_DATA_PARALLEL = True              # 多 GPU 数据并行（仅推理）

# -------------- 实用函数 --------------
def load_faiss_config(p):
    with open(p, "r") as f:
        return json.load(f)


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)

@torch.inference_mode()
def encode_texts(texts, tokenizer, model, device=DEVICE):
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)
    out = model(**enc)
    emb = mean_pooling(out, enc["attention_mask"])
    # Use dtype object to avoid string-based dtype parsing issues in some envs.
    return emb.cpu().numpy().astype(np.float32)

def chunk_tokens(tokens, max_len=MAX_CHUNK_TOKENS, overlap=OVERLAP):
    if len(tokens) <= max_len:
        yield (0, len(tokens))
        return
    start = 0
    while start < len(tokens):
        end = start + max_len
        yield (start, min(end, len(tokens)))
        start = end - overlap
        if start + max_len > len(tokens) and (len(tokens) - start) < 50:
            break

# def iter_wiki_stream(wiki_version=WIKI_VERSION):
#     ds = load_dataset("wikipedia", wiki_version, streaming=True, trust_remote_code=True)
#     for rec in ds["train"]:
#         yield rec["id"], rec.get("title", ""), rec["text"]

def iter_wiki_stream(wiki_version=WIKI_VERSION):
    ds = load_dataset("wikimedia/wikipedia", wiki_version,
                      split="train", streaming=True)
    for rec in ds:
        yield rec["id"], rec.get("title", ""), rec["text"]

def write_meta_shard(shard_id, rows):
    # rows: list of dicts {chunk_id, doc_id, title, text}
    out_path = META_DIR / f"meta_{shard_id:06d}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_path

def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def save_checkpoint(state):
    tmp_path = CHECKPOINT_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(tmp_path, CHECKPOINT_PATH)

# -------------- 主流程：两遍法 --------------
def build_full_wiki_index():
    # 读取索引参数
    cfg = load_faiss_config(CONFIG_PATH)
    d    = cfg["vector_params"]["d"]
    nlist= cfg["ivf_params"]["nlist"]
    m    = cfg["pq_params"]["m"]
    bits = cfg["pq_params"]["bits"]
    k    = cfg["vector_params"]["k"]

    # 模型
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    if DEVICE.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if USE_DATA_PARALLEL and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)

    # ----------------- 第一遍：训练样本收集 -----------------
    print("Pass-1: 抽样训练集（仅用于 index.train）...")
    # reservoir sampling（按 chunk 粒度）
    reservoir = []
    total_chunks_seen = 0
    rng = random.Random(1234)
    ckpt = load_checkpoint()

    need_train = True
    if ckpt and ckpt.get("trained") and Path(INDEX_PATH).exists():
        print("发现已训练索引和 checkpoint，跳过 Pass-1 训练。")
        need_train = False

    if need_train:
        for doc_idx, (doc_id, title, text) in enumerate(
            tqdm(iter_wiki_stream(), desc="遍历文档-训练", total=None)
        ):
            if MAX_DOCS and doc_idx >= MAX_DOCS:
                break
            tokens = tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,      # 允许截断，避免 warning
                max_length=TRAIN_MAX_TOKENS  # 训练阶段更短，加速
            )
            for (s, e) in chunk_tokens(tokens):
                total_chunks_seen += 1
                if MAX_CHUNKS and total_chunks_seen > MAX_CHUNKS:
                    break
                if len(reservoir) < TRAIN_SAMPLES:
                    reservoir.append((doc_id, title, tokens[s:e]))
                else:
                    j = rng.randint(1, total_chunks_seen)
                    if j <= TRAIN_SAMPLES:
                        reservoir[j-1] = (doc_id, title, tokens[s:e])
            if MAX_CHUNKS and total_chunks_seen >= MAX_CHUNKS:
                break

    if need_train:
        print(f"训练样本 chunk 数: {len(reservoir)}")

        # 将训练样本 decode 成文本并嵌入
        xb_train = []
        for i in tqdm(range(0, len(reservoir), BATCH), desc="训练样本嵌入"):
            batch_texts = [
                tokenizer.decode(tok, skip_special_tokens=True)
                for (_, _, tok) in reservoir[i:i+BATCH]
            ]
            xb_train.append(encode_texts(batch_texts, tokenizer, model))
        xb_train = np.vstack(xb_train)
        # Ensure faiss receives a C-contiguous float32 array.
        xb_train = np.ascontiguousarray(xb_train, dtype=np.float32)
        assert xb_train.shape[1] == d, f"维度不符: {xb_train.shape} vs d={d}"

        # 训练索引
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)
        print("训练 IVF-PQ 索引 ...")
        index.train(xb_train)
        faiss.write_index(index, INDEX_PATH)  # 初次落盘
        save_checkpoint({"trained": True, "chunk_id": 0, "shard_id": 0})

    # ----------------- 第二遍：全量建库并落盘元数据 -----------------
    print("Pass-2: 全量建库（流式）...")
    # 载回索引（确保一致性）
    index = faiss.read_index(INDEX_PATH)

    ckpt = load_checkpoint() or {}
    resume_chunk_id = int(ckpt.get("chunk_id", 0))
    chunk_id = 0
    shard_id = int(ckpt.get("shard_id", 0))
    shard_rows = []
    emb_buffer = []
    txt_buffer = []

    def flush_buffers():
        nonlocal shard_id, shard_rows, emb_buffer, txt_buffer, index
        if not emb_buffer:
            return
        X = np.vstack(emb_buffer).astype(np.float32)
        index.add(X)
        faiss.write_index(index, INDEX_PATH)
        meta_path = write_meta_shard(shard_id, shard_rows)
        print(f"[落盘] 索引 ntotal={index.ntotal}, meta={meta_path}")
        save_checkpoint({"trained": True, "chunk_id": chunk_id, "shard_id": shard_id + 1})
        shard_id += 1
        shard_rows = []
        emb_buffer = []
        txt_buffer = []

    for doc_idx, (doc_id, title, text) in enumerate(
        tqdm(iter_wiki_stream(), desc="遍历文档-建库", total=None)
    ):
        if MAX_DOCS and doc_idx >= MAX_DOCS:
            break
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,      # 允许截断，避免 warning
            max_length=8192       # 限制最长 token 序列
        )
        for (s, e) in chunk_tokens(tokens):
            if chunk_id < resume_chunk_id:
                chunk_id += 1
                continue
            chunk_text = tokenizer.decode(tokens[s:e], skip_special_tokens=True)
            txt_buffer.append(chunk_text)
            shard_rows.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": title,
                "text": chunk_text
            })
            chunk_id += 1
            if MAX_CHUNKS and chunk_id >= MAX_CHUNKS:
                break

            # 批量算嵌入
            if len(txt_buffer) >= BATCH:
                emb = encode_texts(txt_buffer, tokenizer, model)
                emb_buffer.append(emb)
                txt_buffer = []

            # 周期性落盘
            if (chunk_id % SAVE_EVERY) == 0:
                if txt_buffer:
                    emb = encode_texts(txt_buffer, tokenizer, model)
                    emb_buffer.append(emb)
                    txt_buffer = []
                flush_buffers()
        if MAX_CHUNKS and chunk_id >= MAX_CHUNKS:
            break

    # 尾批
    if txt_buffer:
        emb = encode_texts(txt_buffer, tokenizer, model)
        emb_buffer.append(emb)
        txt_buffer = []
    flush_buffers()

    print("✅ 全量建立完成！")
    print(f"  索引路径: {INDEX_PATH}")
    print(f"  元数据分片目录: {META_DIR}")
    print(f"  总 chunk 数（最后一个 chunk_id+1）≈ {chunk_id}")
    return INDEX_PATH, META_DIR

if __name__ == "__main__":
    build_full_wiki_index()
