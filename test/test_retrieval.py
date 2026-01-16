import os, json, numpy as np
import faiss
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from typing import List, Dict, Optional

# ----------------- 配置参数（需与建库代码一致） -----------------
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEVICE = "cpu"  # 或 "cuda"（加速检索）
INDEX_PATH = "data_full/ivf_pq_index.faiss"  # 建库时的索引路径
META_DIR = Path("data_full/meta_shards")      # 元数据分片目录
CONFIG_PATH = "config/faiss_config.json"      # 索引配置文件
TOP_K = 5  # 检索返回Top-K个结果

# -------------- 复用建库时的核心函数（确保一致性） --------------
def load_faiss_config(p: str) -> Dict:
    """加载FAISS配置"""
    with open(p, "r") as f:
        return json.load(f)

def mean_pooling(model_output, attention_mask):
    """均值池化获取句子嵌入（与建库逻辑一致）"""
    token_embeddings = model_output[0]
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)

@torch.no_grad()
def encode_query(query: str, tokenizer, model, device=DEVICE) -> np.ndarray:
    """编码单个查询为嵌入向量（与建库时的编码逻辑一致）"""
    enc = tokenizer(
        query, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)
    out = model(**enc)
    emb = mean_pooling(out, enc["attention_mask"])
    return emb.cpu().numpy().astype(np.float32)  # 输出shape: (1, d)

# -------------- 新增：加载元数据（chunk_id→原文映射） --------------
class MetaDataLoader:
    """加载所有元数据分片，构建chunk_id到文档信息的映射"""
    def __init__(self, meta_dir: Path):
        self.meta_dir = meta_dir
        self.chunk2meta = self._load_all_shards()  # key: chunk_id, value: {doc_id, title, text}

    def _load_all_shards(self) -> Dict[int, Dict]:
        """加载所有元数据分片文件"""
        chunk2meta = {}
        meta_files = sorted(self.meta_dir.glob("meta_*.jsonl"))  # 按分片ID排序
        if not meta_files:
            raise FileNotFoundError(f"元数据目录 {self.meta_dir} 中无分片文件")
        
        for file in tqdm(meta_files, desc="加载元数据分片"):
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    chunk_id = data["chunk_id"]
                    chunk2meta[chunk_id] = {
                        "doc_id": data["doc_id"],
                        "title": data["title"],
                        "text": data["text"]
                    }
        print(f"✅ 加载元数据完成，共 {len(chunk2meta)} 个chunk")
        return chunk2meta

# -------------- 核心检索类 --------------
class WikiRetriever:
    def __init__(self):
        # 1. 加载配置
        self.cfg = load_faiss_config(CONFIG_PATH)
        self.d = self.cfg["vector_params"]["d"]
        
        # 2. 加载模型和Tokenizer
        print("加载模型和Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
        
        # 3. 加载FAISS索引
        print(f"加载FAISS索引（{INDEX_PATH}）...")
        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(f"索引文件不存在：{INDEX_PATH}")
        self.index = faiss.read_index(INDEX_PATH)
        # IVF索引需要设置搜索参数（nprobe越大，检索越准但越慢，默认1）
        self.index.nprobe = 10  # 可调（建议5-20，根据需求平衡速度和精度）
        print(f"✅ 索引加载完成，总chunk数：{self.index.ntotal}")
        
        # 4. 加载元数据
        self.metadata_loader = MetaDataLoader(META_DIR)
        self.chunk2meta = self.metadata_loader.chunk2meta

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """
        执行检索
        Args:
            query: 检索查询（字符串）
            top_k: 返回Top-K个结果
        Returns:
            结果列表，每个元素包含：distance（距离，越小越相关）、title、text、doc_id、chunk_id
        """
        # 1. 编码查询
        query_emb = encode_query(query, self.tokenizer, self.model)
        # Ensure FAISS gets a contiguous float32 numpy array
        query_emb = np.ascontiguousarray(query_emb, dtype=np.float32)
        assert query_emb.shape == (1, self.d), f"查询嵌入维度错误：{query_emb.shape}"
        
        # 2. 执行FAISS检索（返回距离和对应的chunk_id）
        distances, chunk_ids = self.index.search(query_emb, top_k)  # distances: (1, top_k), chunk_ids: (1, top_k)
        
        # 3. 匹配元数据，整理结果
        results = []
        for idx in range(top_k):
            distance = distances[0][idx]
            chunk_id = int(chunk_ids[0][idx])
            # 查找元数据（可能存在chunk_id缺失的情况，跳过）
            if chunk_id not in self.chunk2meta:
                continue
            meta = self.chunk2meta[chunk_id]
            results.append({
                "rank": idx + 1,
                "distance": round(float(distance), 4),
                "doc_id": meta["doc_id"],
                "title": meta["title"],
                "chunk_text": meta["text"],
                "chunk_id": chunk_id
            })
        return results

# -------------- 可视化结果（美观打印） --------------
def print_retrieval_results(query: str, results: List[Dict]):
    """美观打印检索结果"""
    print("\n" + "="*80)
    print(f"📌 查询：{query}")
    print("="*80)
    if not results:
        print("❌ 未找到相关结果")
        return
    for res in results:
        print(f"\n【第{res['rank']}名】")
        print(f"📚 标题：{res['title']}")
        print(f"📏 距离（越小越相关）：{res['distance']}")
        print(f"🆔 doc_id：{res['doc_id']} | chunk_id：{res['chunk_id']}")
        print(f"📝 文本片段：{res['chunk_text'][:300]}..." if len(res['chunk_text']) > 300 else f"📝 文本片段：{res['chunk_text']}")
        print("-"*60)

# -------------- 测试主函数 --------------
def test_retrieval():
    # 初始化检索器（只需初始化一次）
    retriever = WikiRetriever()
    
    # 测试查询列表（可自定义，覆盖不同领域）
    test_queries = [
        "What is the capital of France?",  # 英文查询（法国首都）
        "法国的首都是什么？",  # 中文查询（对应上一个）
        "爱因斯坦的相对论主要内容",
        "The main content of Einstein's theory of relativity",
        "深度学习和机器学习的区别",
        "How does photosynthesis work?",  # 光合作用原理
        "秦始皇统一中国的时间",
    ]
    
    # 逐个测试查询
    for query in test_queries:
        results = retriever.retrieve(query, top_k=TOP_K)
        print_retrieval_results(query, results)
    
    # 交互式测试（可选）
    print("\n" + "="*80)
    print("🔍 进入交互式测试（输入 'q' 退出）")
    while True:
        query = input("\n请输入查询：")
        if query.lower() == "q":
            break
        if not query.strip():
            print("❌ 查询不能为空！")
            continue
        results = retriever.retrieve(query, top_k=TOP_K)
        print_retrieval_results(query, results)

if __name__ == "__main__":
    test_retrieval()
