from transformers import AutoTokenizer, AutoModel
import faiss
import json
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
import warnings
import os

# --------------------------
# 1. 屏蔽冗余警告（可选但推荐）
# --------------------------
from torchvision import disable_beta_transforms_warning
disable_beta_transforms_warning()
warnings.filterwarnings("ignore", message=".*The torchvision.datapoints.*")

# =========================================================
# 基础函数部分
# =========================================================
def load_faiss_config(config_path):
    """加载FAISS配置文件"""
    with open(config_path, 'r') as f:
        faiss_config = json.load(f)
    return faiss_config


def mean_pooling(model_output, attention_mask):
    """均值池化：将token embedding汇聚为句子向量"""
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)


def text_to_embeddings(texts, tokenizer, model, batch_size=16):
    """文本转向量（CPU）"""
    model.eval()
    device = torch.device("cpu")
    model = model.to(device)
    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="文本→向量（CPU计算）"):
        batch_texts = texts[i:i+batch_size]
        encoded_input = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors='pt'
        ).to(device)  
        with torch.no_grad():
            model_output = model(**encoded_input)
        batch_emb = mean_pooling(model_output, encoded_input['attention_mask'])
        embeddings.append(batch_emb.cpu().numpy())

    return np.vstack(embeddings).astype('float32')

def chunk_texts(texts, tokenizer, max_chunk_length=220, overlap=30):
    """
        Chunks long text into short segments
        Args:
        texts: List of original texts (e.g., Wikipedia documents)
        tokenizer: Tokenizer corresponding to the model
        max_chunk_length: Maximum number of tokens per chunk (must be less than the model's max_length, to allow for [CLS]/[SEP] space)
        overlap: Number of overlapping tokens between chunks (to avoid context loss during splitting, e.g., "AI technology" is not split into "AI" and "technology")
        Returns:
        chunked_texts: List of chunked texts
        chunk_to_original_idx: Mapping table (chunk index → ​​original text index, used for subsequent title matching)
    """
    chunked_texts = []
    chunk_to_original_idx = []  # 记录每个分块属于哪个原始文本
    
    for original_idx, text in tqdm(enumerate(texts), desc="文本分块中"):
        # 1. 将文本转换为token（不截断，获取完整token列表）
        tokens = tokenizer.encode(
            text, 
            add_special_tokens=False,  # 暂不添加[CLS]/[SEP]，后续生成embedding时自动添加
            truncation=False
        )
        
        # 2. 按max_chunk_length拆分token，处理长文本
        if len(tokens) <= max_chunk_length:
            # 短文本直接作为一个分块
            chunk = tokenizer.decode(tokens, skip_special_tokens=True)
            chunked_texts.append(chunk)
            chunk_to_original_idx.append(original_idx)
        else:
            # 长文本滑动窗口分块（带重叠）
            start = 0
            while start < len(tokens):
                # 计算当前分块的token范围（带重叠）
                end = start + max_chunk_length
                chunk_tokens = tokens[start:end]
                # 解码为文本
                chunk = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                chunked_texts.append(chunk)
                chunk_to_original_idx.append(original_idx)
                # 滑动窗口：下一个分块从“当前start + max_chunk_length - overlap”开始
                start = end - overlap
                # 避免最后一个分块过短（可选优化）
                if start + max_chunk_length > len(tokens) and len(tokens) - start < 50:
                    break
    
    print(f"分块完成：原始文本{len(texts)}条 → 分块后{len(chunked_texts)}条")
    return chunked_texts, chunk_to_original_idx


def load_wikipedia_corpus(language='en', sample_size=None):
    """加载Wikipedia语料"""
    print(f"=== 加载Wikipedia语料（{language}） ===")
    valid_version = "20220301"
    dataset_name = f"{valid_version}.{language}"
    try:
        dataset = load_dataset(
            "wikipedia",
            dataset_name,
            trust_remote_code=True,
            cache_dir="./cache/huggingface_datasets"
        )
    except Exception as e:
        raise RuntimeError(f"加载Wikipedia失败: {str(e)}")
    train_data = dataset['train']
    texts = [item['text'] for item in train_data]
    titles = [item['title'] for item in train_data]
    if sample_size and sample_size < len(texts):
        texts, titles = texts[:sample_size], titles[:sample_size]
        print(f"采样 {sample_size} 条数据")
    print(f"=== 加载完成，共 {len(texts)} 条 ===")
    return texts, titles

# =========================================================
# 2. FAISS索引管理逻辑
# =========================================================
def build_faiss_index(xb, d, nlist, m, bits, index_path):
    """训练新索引"""
    print(f"训练新索引: d={d}, nlist={nlist}, m={m}, bits={bits}")
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)
    print("训练索引中...")
    index.train(xb)
    index.add(xb)
    faiss.write_index(index, index_path)
    print(f"新索引已保存到: {index_path}")
    return index


def append_to_faiss_index(index, xb, index_path):
    """向已有索引追加新向量"""
    print(f"向索引添加 {len(xb)} 个新向量...")
    index.add(xb)
    faiss.write_index(index, index_path)
    print(f"索引更新完成，已保存至 {index_path}")
    return index


def query_faiss(index, query_texts, texts, titles, tokenizer, model, k=3):
    """执行查询"""
    print(f"\n=== 开始查询（共 {len(query_texts)} 条）===")
    xq = text_to_embeddings(query_texts, tokenizer, model)
    D, I = index.search(xq, k)
    print("调试：I =", I[:5])
    print("调试：D =", D[:5])
    print("titles数量 =", len(titles))
    print("索引内向量数 =", index.ntotal)

    for query_idx, (distances, indices) in enumerate(zip(D, I)):
        print(f"\n🔍 Query: {query_texts[query_idx]}")
        for rank, (idx, dist) in enumerate(zip(indices, distances)):
            if idx == -1:
                continue
            print(f"  Top{rank+1}:")
            print(f"    Title: {titles[idx]}")
            print(f"    Text: {texts[idx][:100]}...")
            print(f"    Distance: {dist:.4f}")
    return D, I


# =========================================================
# 3. 主入口函数：自动判断 → 加载 / 训练 / 更新
# =========================================================
def init_faiss(config_path, index_path="data/ivf_pq_index.faiss", 
                    language='en', sample_size=10000, new_texts=None, query_texts=None):
    # === 加载配置 ===
    config = load_faiss_config(config_path)
    d = config['vector_params']['d']
    nlist = config['ivf_params']['nlist']
    m = config['pq_params']['m']
    bits = config['pq_params']['bits']
    k = config['vector_params']['k']

    # === 加载模型 ===
    print(f"\n=== 加载模型：sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 ===")
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    # === 处理索引 ===
    if os.path.exists(index_path):
        print(f"\n✅ 检测到已有索引文件：{index_path}")
        index = faiss.read_index(index_path)
        if index.d != d:
            raise ValueError(f"索引维度({index.d})与配置({d})不符，请删除旧索引。")
    # （未找到旧索引时）
    else:
        print(f"\n⚠️ 未找到索引文件，开始训练新索引...")
        # 步骤1：加载原始Wikipedia语料
        raw_texts, raw_titles = load_wikipedia_corpus(language=language, sample_size=sample_size)
        # 步骤2：对原始长文本进行分块（新增）
        chunked_texts, chunk_to_original_idx = chunk_texts(
            texts=raw_texts,
            tokenizer=tokenizer,  # 传入已加载的tokenizer
            max_chunk_length=220, # 预留36个token给[CLS]/[SEP]和padding，确保不超过max_length=256
            overlap=30
        )
        # 步骤3：基于分块文本生成embedding（原代码是用raw_texts，现在改为chunked_texts）
        xb = text_to_embeddings(chunked_texts, tokenizer, model)
        # 步骤4：训练索引（不变）
        index = build_faiss_index(xb, d, nlist, m, bits, index_path)
        # 步骤5：保存分块文本、原始标题、分块映射表（关键：后续检索需匹配原始标题）
        np.save("data/chunked_texts.npy", np.array(chunked_texts, dtype=object))
        np.save("data/raw_titles.npy", np.array(raw_titles, dtype=object))  # 原始标题不变
        np.save("data/chunk_to_original_idx.npy", np.array(chunk_to_original_idx, dtype=int))  # 分块→原始文本的映射

    # === 若有新文本 ===
    if new_texts:
        print("\n🆕 检测到新文本，追加到索引中...")
        new_embeddings = text_to_embeddings(new_texts, tokenizer, model)
        index = append_to_faiss_index(index, new_embeddings, index_path)
        # 追加保存文本
        if os.path.exists("data/texts.npy"):
            old_texts = list(np.load("data/texts.npy", allow_pickle=True))
            old_titles = list(np.load("data/titles.npy", allow_pickle=True))
        else:
            old_texts, old_titles = [], []
        old_texts.extend(new_texts)
        old_titles.extend([f"新增文本 {i+1}" for i in range(len(new_texts))])
        np.save("data/texts.npy", np.array(old_texts, dtype=object))
        np.save("data/titles.npy", np.array(old_titles, dtype=object))
        texts, titles = old_texts, old_titles
    else:
        texts = list(np.load("data/texts.npy", allow_pickle=True))
        titles = list(np.load("data/titles.npy", allow_pickle=True))

    # === 查询模式 ===
    print(f"索引中已有向量数：{index.ntotal}")
    if query_texts:
        query_faiss(index, query_texts, texts, titles, tokenizer, model, k=k)

    print("\n✅ FAISS 初始化完成！")
    return index, texts, titles



def extract_ivf_centroids(index, save_path="data/ivf_centroids.npy", force=False):
    """
    从 IndexIVFPQ（或 IndexIVFFlat）索引中提取 IVF 层质心并保存
    修复了FAISS版本兼容性问题和类型转换问题
    """

    if os.path.exists(save_path) and not force:
        print(f"✅ 检测到已有质心文件：{save_path}，跳过提取。")
        try:
            centroids = np.load(save_path)
            print(f"  已加载质心：shape={centroids.shape}")
            return centroids
        except Exception as e:
            print(f"⚠️ 已存在的质心文件无法读取，将重新提取。原因: {e}")

    if not isinstance(index, faiss.IndexIVF):
        raise TypeError("该索引不是 IVF 类型，无法提取质心。")

    # 尝试多种方式获取质心
    centroids = None
    
    # 方法1: 尝试通过索引的reconstruct方法获取质心
    try:
        centroids_list = []
        for i in range(index.nlist):
            # 为当前质心创建一个空向量
            centroid = np.zeros(index.d, dtype=np.float32)
            # 使用索引的reconstruct方法填充质心向量
            index.quantizer.reconstruct(i, centroid)
            centroids_list.append(centroid)
        # 转换为numpy数组
        centroids = np.array(centroids_list)
        print("方法1成功获取质心")
    except Exception as e:
        print(f"方法1获取质心失败: {e}")
    
    if centroids is not None and isinstance(centroids, np.ndarray):
        print(f"✅ 成功提取 {centroids.shape[0]} 个质心，每个维度 {centroids.shape[1]}")
        np.save(save_path, centroids)
        print(f"💾 已保存到 {save_path}")
        return centroids
    else:
        print("❌ 无法提取质心，可能是不支持的量化器类型或FAISS版本问题")
        print("建议升级FAISS到最新版本: pip install faiss-cpu --upgrade")
        return None

# =========================================================
# 4. 主执行逻辑
# =========================================================
if __name__ == "__main__":
    # 自动模式运行
    index, texts, titles = init_faiss(
        config_path="config/faiss_config.json",
        index_path="data/ivf_pq_index.faiss",
        language='en',
        sample_size=10000,
        # new_texts=[
        #     "Artificial intelligence is transforming the healthcare industry.",
        #     "Quantum computing provides exponential speedups for specific problems."
        # ],
        query_texts=[
            "healthcare and machine learning",
            "applications of quantum computing"
        ]
    )
    centroids = extract_ivf_centroids(index, save_path="data/ivf_centroids.npy")

