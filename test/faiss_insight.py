import faiss
import numpy as np

centroids = np.load("data/ivf_centroids.npy")
total_centroids, _ = centroids.shape
print("数据类型:", centroids.dtype)


print(f"总质心数: {total_centroids}")
# print(f"质心示例: {centroids[0]}")

index = faiss.read_index("data/ivf_pq_index.faiss")
pq = index.pq
ks = 1 << pq.nbits
print("ks is ", ks)## the dimension of code
codebooks = faiss.vector_to_array(pq.centroids).reshape(pq.M, ks, pq.dsub)
print(" The shape of Codebook", codebooks.shape)


# print("Index type:", type(index))
# print("维度 d:", index.d)
# print("nlist:", index.nlist)
# print("是否训练:", index.is_trained)
# print("nprobe:", index.nprobe)
# print("已存向量数:", index.ntotal)

# # === Quantizer 部分 ===
# print("\n[Quantizer]")
# print("类型:", type(index.quantizer))
# print("质心数:", index.quantizer.ntotal)

# # === PQ 部分 ===
# print("\n[Product Quantizer]")
# pq = index.pq
# print("子空间数 m:", pq.M)
# print("每子空间位数 bits:", pq.nbits)
# print("每子空间质心数:", 2 ** pq.nbits)
# print("每子空间维度 dsub:", pq.dsub)


# invlists = index.invlists
# for i in range(index.nlist):
#     list_size = invlists.list_size(i)
#     if list_size > 0:
#         ids = faiss.rev_swig_ptr(invlists.get_ids(i), list_size)
#         codes = faiss.rev_swig_ptr(invlists.get_codes(i), list_size * index.pq.code_size)
#         print(f"List {i}: {list_size} vectors, 示例ID {ids[:3]}")
