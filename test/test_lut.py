import numpy as np
import faiss  # 需确保已安装faiss（如pip install faiss-cpu或faiss-gpu）

m = 8
# 假设embedding_dims已定义（例如从数据中获取）
# embedding_dims = ...  
dsub = embedding_dims / m

## 读取数据集
index = faiss.read_index("data/ivf_pq_index.faiss")
pq = index.pq
ks = 1 << pq.nbits  # 计算码本中每个聚类的数量（2^nbits）
print("ks is:", ks)  # 码本的维度（每个子空间的聚类中心数）

# 将PQ的centroids转换为数组并重塑形状：(M, ks, dsub)
# 其中M是子空间数量，dsub是每个子空间的维度
codebooks = faiss.vector_to_array(pq.centroids).reshape(pq.M, ks, pq.dsub)
print("The shape of Codebook:", codebooks.shape)

num_pe_lut = 8 * 2  # 假设WIDTH=8，rows_lut=2
num_pe_group = num_pe_lut / m  # 每个组的PE数量（用于LUT）
num_pe_group = int(num_pe_group)  # 转换为整数，确保复制次数为整数

# 对第一维度（axis=0）进行相邻复制
codebooks_repeated = np.repeat(codebooks, repeats=num_pe_group, axis=0)
print("复制后codebook形状:", codebooks_repeated.shape)