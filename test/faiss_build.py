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
WIKI_VERSION = "20220301.en"          # 全库：20220301 + 语言
DEVICE = "cuda"                        # 或 "cuda"
BATCH = 128                           # 嵌入批大小
MAX_CHUNK_TOKENS = 220                # 每块 token 上限（你之前用 220/overlap=30）
OVERLAP = 30
INDEX_PATH = "data_full/ivf_pq_index.faiss"
META_DIR = Path("data_full/meta_shards")   # 分片保存 chunk→原文映射和文本
META_DIR.mkdir(parents=True, exist_ok=True)
SAVE_EVERY = 100_000                  # 每处理多少个 chunk 就落盘一次索引和分片
TRAIN_SAMPLES = 2_000_000             # 用于训练IVF-PQ的 chunk 数（可调）
CONFIG_PATH = "config/faiss_config.json"  # 读取 d/nlist/m/bits/k

# -------------- 实用函数 --------------
def load_faiss_config(p):
    with open(p, "r") as f:
        return json.load(f)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)

@torch.no_grad()
def encode_texts(texts, tokenizer, model, device=DEVICE):
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)
    out = model(**enc)
    emb = mean_pooling(out, enc["attention_mask"])
    return emb.cpu().numpy().astype("float32")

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

def iter_wiki_stream(wiki_version=WIKI_VERSION):
    ds = load_dataset("wikipedia", wiki_version, streaming=True, trust_remote_code=True)
    for rec in ds["train"]:
        yield rec["id"], rec.get("title", ""), rec["text"]

def write_meta_shard(shard_id, rows):
    # rows: list of dicts {chunk_id, doc_id, title, text}
    out_path = META_DIR / f"meta_{shard_id:06d}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_path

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

    # ----------------- 第一遍：训练样本收集 -----------------
    print("Pass-1: 抽样训练集（仅用于 index.train）...")
    # reservoir sampling（按 chunk 粒度）
    reservoir = []
    total_chunks_seen = 0
    rng = random.Random(1234)

    for doc_id, title, text in tqdm(iter_wiki_stream(), desc="遍历文档-训练", total=None):
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,      # 允许截断，避免 warning
            max_length=8192       # 限制最长 token 序列
        )
        for (s, e) in chunk_tokens(tokens):
            total_chunks_seen += 1
            if len(reservoir) < TRAIN_SAMPLES:
                reservoir.append((doc_id, title, tokens[s:e]))
            else:
                j = rng.randint(1, total_chunks_seen)
                if j <= TRAIN_SAMPLES:
                    reservoir[j-1] = (doc_id, title, tokens[s:e])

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
    assert xb_train.shape[1] == d, f"维度不符: {xb_train.shape} vs d={d}"

    # 训练索引
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)
    print("训练 IVF-PQ 索引 ...")
    index.train(xb_train)
    faiss.write_index(index, INDEX_PATH)  # 初次落盘

    # ----------------- 第二遍：全量建库并落盘元数据 -----------------
    print("Pass-2: 全量建库（流式）...")
    # 载回索引（确保一致性）
    index = faiss.read_index(INDEX_PATH)

    chunk_id = 0
    shard_id = 0
    shard_rows = []
    emb_buffer = []
    txt_buffer = []

    def flush_buffers():
        nonlocal shard_id, shard_rows, emb_buffer, txt_buffer, index
        if not emb_buffer:
            return
        X = np.vstack(emb_buffer).astype("float32")
        index.add(X)
        faiss.write_index(index, INDEX_PATH)
        meta_path = write_meta_shard(shard_id, shard_rows)
        print(f"[落盘] 索引 ntotal={index.ntotal}, meta={meta_path}")
        shard_id += 1
        shard_rows = []
        emb_buffer = []
        txt_buffer = []

    for doc_id, title, text in tqdm(iter_wiki_stream(), desc="遍历文档-建库", total=None):
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,      # 允许截断，避免 warning
            max_length=8192       # 限制最长 token 序列
        )
        for (s, e) in chunk_tokens(tokens):
            chunk_text = tokenizer.decode(tokens[s:e], skip_special_tokens=True)
            txt_buffer.append(chunk_text)
            shard_rows.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": title,
                "text": chunk_text
            })
            chunk_id += 1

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
