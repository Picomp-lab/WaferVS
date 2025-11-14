import os, json, numpy as np
import faiss
import time
from typing import List, Tuple, Dict, Optional
import logging

# ----------------- 配置参数（需与建库代码一致） -----------------
INDEX_PATH = "data_full/ivf_pq_index.faiss"
CONFIG_PATH = "config/faiss_config.json"
CENTROIDS_NPY = "data/ivf_centroids.npy"  # 回退路径
TOP_K = 5
DEVICE = "cpu"
NPROBE = 10

# -------------- 日志配置 -----------------
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# -------------- 工具函数 -----------------
def load_faiss_config(p: str) -> Dict:
    if not os.path.exists(p):
        raise FileNotFoundError(f"配置文件不存在：{p}")
    with open(p, "r") as f:
        return json.load(f)

def time_it(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = round(time.time() - start, 4)
        logger.info(f"【{func.__name__}】耗时：{elapsed} 秒")
        return result, elapsed
    return wrapper

def unwrap_quantizer(q):
    """递归解包 quantizer，直到拿到最底层的 Index"""
    chain = [type(q)]
    while hasattr(q, "index"):
        q = q.index
        chain.append(type(q))
    return q, chain

def get_centroids_from_quantizer(ivf_index, nlist, d) -> np.ndarray:
    """
    尝试从 quantizer 读取质心（优先），失败则抛异常让上层处理回退。
    """
    q = ivf_index.quantizer
    q_flat, chain = unwrap_quantizer(q)
    logger.info(f"Quantizer 解包链：{ ' -> '.join([c.__name__ for c in chain]) }")

    if not isinstance(q_flat, faiss.IndexFlat):
        raise TypeError(f"量化器底层不是 IndexFlat，当前为 {type(q_flat)}")

    # IndexFlat 的质心保存在 xb
    xb = faiss.vector_to_array(q_flat.xb)
    if xb.size != nlist * d:
        raise ValueError(
            f"quantizer.xb 大小不匹配：got {xb.size}, expect {nlist*d} "
            f"(nlist={nlist}, d={d})"
        )
    centroids = xb.reshape(nlist, d).astype(np.float32, copy=False)
    return centroids

def load_centroids_fallback(path: str, nlist: int, d: int) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"无法从 quantizer 读取质心，且找不到回退文件：{path}"
        )
    arr = np.load(path)
    if arr.shape != (nlist, d):
        raise ValueError(
            f"回退质心形状不匹配：{arr.shape}，期望 {(nlist, d)}"
        )
    logger.info(f"已使用回退质心文件：{path}")
    return arr.astype(np.float32, copy=False)

# -------------- 兼容旧版本faiss的检索类 -----------------
class AllOneEmbeddingRetriever:
    def __init__(self):
        self.cfg = None
        self.d = None
        self.nlist = None
        self.all_one_emb = None
        self.index = None
        self.ivf_index = None
        self.ivf_centroids = None
        self._init_with_timing()

    @time_it
    def _load_config(self):
        self.cfg = load_faiss_config(CONFIG_PATH)
        self.d = int(self.cfg["vector_params"]["d"])
        self.nlist = int(self.cfg["ivf_params"]["nlist"])
        logger.info(f"✅ 配置加载完成：d={self.d}，nlist={self.nlist}")

    @time_it
    def _generate_all_one_emb(self):
        self.all_one_emb = np.ones((1, self.d), dtype=np.float32)
        logger.info(f"✅ 全1向量生成：shape={self.all_one_emb.shape}, dtype={self.all_one_emb.dtype}")
    
    @time_it
    def _load_index(self):
        """加载FAISS索引，兼容无 downcast_Index 的旧版本"""
        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(f"索引文件不存在：{INDEX_PATH}")

        # 1️⃣ 读取索引
        self.index = faiss.read_index(INDEX_PATH)

        # 2️⃣ 手动递归解包 index（兼容 IDMap、PreTransform 等包装）
        idx = self.index
        while hasattr(idx, "index"):
            logger.debug(f"解包 index 层：{type(idx)} -> {type(idx.index)}")
            idx = idx.index

        # 3️⃣ 验证类型
        if not isinstance(idx, faiss.IndexIVFPQ):
            raise TypeError(f"索引类型错误：需 IndexIVFPQ，当前为 {type(idx)}")

        self.ivf_index = idx
        self.ivf_index.nprobe = int(NPROBE)

        # 4️⃣ 优先从 quantizer 提取质心，否则回退到 .npy
        try:
            self.ivf_centroids = get_centroids_from_quantizer(
                self.ivf_index, self.nlist, self.d
            )
            logger.info(f"✅ 从 quantizer 提取质心成功：{self.ivf_centroids.shape}")
        except Exception as e:
            logger.warning(f"⚠️ 从 quantizer 提取质心失败：{e}，尝试回退 {CENTROIDS_NPY}")
            self.ivf_centroids = load_centroids_fallback(CENTROIDS_NPY, self.nlist, self.d)

        logger.info(f"✅ 索引加载完成：ntotal={self.index.ntotal}，nprobe={self.ivf_index.nprobe}")

    def _init_with_timing(self):
        logger.info("="*60)
        logger.info("🔧 开始初始化检索器")
        logger.info("="*60)
        _, t1 = self._load_config()
        _, t2 = self._generate_all_one_emb()
        _, t3 = self._load_index()
        logger.info("="*60)
        logger.info(f"✅ 检索器初始化完成，总耗时：{round(t1+t2+t3, 4)} 秒")
        logger.info("="*60)

    @time_it
    def retrieve_all_one(self, top_k: int = TOP_K) -> Tuple[List[Tuple[int, float]], List[int], List[Tuple[int, float]]]:
        """
        用全1向量进行检索：
        1) 先对质心做 numpy L2，选出 nprobe 个 list
        2) 调用 index.search() 做实际检索
        Returns:
            results: [(chunk_id, 距离), ...] 检索结果
            selected_ivf_lists: 选中的IVF列表序号（升序）
            ivf_list_distances: [(列表序号, 与全1向量的L2²距离), ...]（按距离升序）
        """
        logger.info(f"\n📌 开始全1向量检索（Top-{top_k}，nprobe={self.ivf_index.nprobe}）")

        # 1) 选 nprobe 个最相近的 list（手工 L2，避免 quantizer 包装差异）
        q = self.all_one_emb.astype(np.float32, copy=False)  # (1,d)
        # 计算每个IVF列表中心与全1向量的L2²距离（高效计算，避免开根号）
        diffs = self.ivf_centroids - q  # 广播：(nlist, d) - (1, d) → (nlist, d)
        ivf_centroid_distances = np.einsum("nd,nd->n", diffs, diffs)  # 每个列表的L2²距离：(nlist,)
        
        # 筛选距离最小的nprobe个列表
        selected_indices = np.argpartition(ivf_centroid_distances, self.ivf_index.nprobe)[:self.ivf_index.nprobe]
        # 按距离升序排列（便于查看最相似→次相似的列表）
        sorted_idx = np.argsort(ivf_centroid_distances[selected_indices])
        selected_ivf_indices = selected_indices[sorted_idx]
        selected_ivf_distances = ivf_centroid_distances[selected_indices][sorted_idx]

        # 整理输出格式
        selected_ivf_lists = selected_ivf_indices.tolist()  # 列表序号（升序）
        ivf_list_distances = list(zip(
            selected_ivf_indices.tolist(),  # 列表序号
            np.round(selected_ivf_distances, 4).tolist()  # 对应的L2²距离（保留4位小数）
        ))
        main_list_id = int(selected_ivf_lists[0])
        main_list_distance = ivf_list_distances[0][1]

        # 输出选中列表的详细距离信息
        logger.info(f"✅ 选中的 IVF 列表（共 {self.ivf_index.nprobe} 个，按距离升序）：")
        for i, (list_id, dist) in enumerate(ivf_list_distances, 1):
            logger.info(f"   第{i}相似列表 | 序号：{list_id} | 与全1向量L2²距离：{dist}")
        logger.info(f"✅ 主列表（最相似）：序号={main_list_id} | L2²距离={main_list_distance}")

        # 2) 真正检索（在 nprobe 限定下由 Faiss 完成）
        distances, chunk_ids = self.index.search(q, top_k)

        # 3) 整理chunk检索结果
        results = []
        for i in range(top_k):
            cid = int(chunk_ids[0][i])
            if cid >= 0:
                results.append((cid, float(round(distances[0][i], 4))))

        return results, selected_ivf_lists, ivf_list_distances

# -------------- 主函数 -----------------
def main():
    try:
        retriever = AllOneEmbeddingRetriever()
        (results, selected_ivf_lists, ivf_list_distances), retrieve_time = retriever.retrieve_all_one(top_k=TOP_K)

        logger.info("\n" + "="*80)
        logger.info("📊 全1向量检索结果汇总")
        logger.info("="*80)
        logger.info(f"检索总耗时：{retrieve_time} 秒")
        logger.info(f"IVF列表总数：{retriever.nlist}")
        logger.info(f"搜索的IVF列表数（nprobe）：{NPROBE}")
        logger.info(f"选中的IVF列表序号（升序）：{selected_ivf_lists}")
        logger.info(f"选中列表的距离范围：{ivf_list_distances[0][1]}（最小） ~ {ivf_list_distances[-1][1]}（最大）")
        logger.info(f"返回有效结果数：{len(results)} / {TOP_K}")
        logger.info("-"*80)
        
        # 输出选中列表的距离汇总（简洁版）
        logger.info("📏 选中IVF列表-距离映射：")
        ivf_dist_map = ", ".join([f"列表{list_id}:{dist}" for list_id, dist in ivf_list_distances])
        logger.info(f"   {ivf_dist_map}")
        logger.info("-"*80)
        
        # 输出chunk检索结果
        if results:
            for rank, (chunk_id, distance) in enumerate(results, 1):
                logger.info(f"第{rank}名 | chunk_id: {chunk_id} | L2²距离: {distance}")
        else:
            logger.warning("❌ 未找到匹配的chunk")

        logger.info("\n💡 说明：")
        logger.info("1) 所有距离均为 L2²（平方欧氏距离），越小表示越相似，不影响Top-K排序结果；")
        logger.info("2) 选中的IVF列表按与全1向量的距离升序排列，第一列为最相似列表；")
        logger.info("3) 若quantizer中无质心或形状不匹配，已自动回退到预存的.npy质心文件。")

    except Exception as e:
        logger.error(f"\n❌ 检索失败：{str(e)}", exc_info=True)

if __name__ == "__main__":
    main()