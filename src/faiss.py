from transformers import AutoTokenizer
import faiss
import json
import numpy as np

def load_faiss_config(config_path):
    with open(config_path, 'r') as f:
        faiss_config = json.load(f)
    return faiss_config

def init_faiss(config_path):
    config = load_faiss_config(config_path)
    d = config['vector_params']['d']
    nb = config['vector_params']['nb']
    nq = config['vector_params']['nq']
    k = config['vector_params']['k']
    
    nlist = config['ivf_params']['nlist']
    m = config['pq_params']['m']
    bits = config['pq_params']['bits']

    if d % m != 0:
        raise ValueError(f"向量维度d({d})必须能被子空间数量m({m})整除")

    # 生成随机数据
    np.random.seed(1234)
    xb = np.random.random((nb, d)).astype('float32')
    xb[:, 0] += np.arange(nb) / 1000.
    xq = np.random.random((nq, d)).astype('float32')
    xq[:, 0] += np.arange(nq) / 1000.
    
    # 创建并训练索引
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)
    
    assert not index.is_trained
    index.train(xb)
    assert index.is_trained
    
    # 添加向量并查询
    index.add(xb)
    index.nprobe = 10  # 可以也将这个参数加入配置文件
    D, I = index.search(xq, k)
    
    # 输出结果示例
    print("查询结果示例 (前5个查询的前3个近邻):")
    for i in range(5):
        print(f"查询 {i}:")
        print(f"  近邻ID: {I[i, :3]}")
        print(f"  距离: {D[i, :3]}")
        print()
