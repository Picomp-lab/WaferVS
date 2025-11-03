import faiss
import numpy as np

def load_centroids(path="data/ivf_centroids.npy"):
    centroids = np.load(path)
    total_centroids, _ = centroids.shape
    print("数据类型:", centroids.dtype)
    print(f"总质心数: {total_centroids}")
    return centroids

def load_index(path="data/ivf_pq_index.faiss"):
    index = faiss.read_index(path)
    print("Index loaded.")
    return index

def extract_codebooks(pq):
    ks = 1 << pq.nbits
    codebooks = faiss.vector_to_array(pq.centroids).reshape(pq.M, ks, pq.dsub)
    print("ks is", ks)
    print("The shape of Codebook:", codebooks.shape)
    return codebooks

def analyze_inverted_lists(index):
    sizes = [index.invlists.list_size(i) for i in range(index.nlist)]
    print("总向量数:", sum(sizes))
    print("平均大小:", np.mean(sizes))
    print("最大list:", np.max(sizes))
    print("最小list:", np.min(sizes))
    return sizes

def inspect_list(index, list_id):
    invlists = index.invlists
    pq = index.pq
    list_size = invlists.list_size(list_id)
    print(f"List {list_id} size:", list_size)

    codes = faiss.rev_swig_ptr(invlists.get_codes(list_id), list_size * pq.M)
    codes = np.frombuffer(codes, dtype=np.uint8).reshape(list_size, pq.M)

    ids = faiss.rev_swig_ptr(invlists.get_ids(list_id), list_size)
    ids = np.array(ids, dtype=np.int64)

    print("Codes shape:", codes.shape)
    print("Example code:", codes[0])
    print("IDs shape:", ids.shape)
    print("Example id:", ids[0])
    return codes, ids

def summarize_index(index):
    print("Index type:", type(index))
    print("维度 d:", index.d)
    print("nlist:", index.nlist)
    print("是否训练:", index.is_trained)
    print("nprobe:", index.nprobe)
    print("已存向量数:", index.ntotal)

def show_quantizer_info(index):
    print("\n[Quantizer]")
    print("类型:", type(index.quantizer))
    print("质心数:", index.quantizer.ntotal)

def show_pq_info(index):
    pq = index.pq
    print("\n[Product Quantizer]")
    print("子空间数 m:", pq.M)
    print("每子空间位数 bits:", pq.nbits)
    print("每子空间质心数:", 2 ** pq.nbits)
    print("每子空间维度 dsub:", pq.dsub)

def list_all_vectors(index):
    invlists = index.invlists
    for i in range(index.nlist):
        list_size = invlists.list_size(i)
        if list_size > 0:
            ids = faiss.rev_swig_ptr(invlists.get_ids(i), list_size)
            print(f"List {i}: {list_size} vectors, 示例ID {ids[:3]}")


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

    all_codes = []
    all_ids = []
    offsets = {}
    cursor = 0

    for lid in list_ids:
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

centroids = load_centroids()
index = load_index()
codebooks = extract_codebooks(index.pq)
sizes = analyze_inverted_lists(index)
codes, ids = inspect_list(index, list_id=10)
summarize_index(index)
show_quantizer_info(index)
show_pq_info(index)
list_all_vectors(index)
list_ids = [0, 5, 10, 42]

pq_codes, ids, offsets = load_pqcodes_for_lists(index, list_ids)

print("PQ codes shape:", pq_codes.shape)
print("IDs shape:", ids.shape)
print("Offsets map:", offsets)
print(codes.dtype, codes.min(), codes.max())