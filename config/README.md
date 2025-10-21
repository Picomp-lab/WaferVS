| Parameter | Variable Name | Config Category | Description |
|------------|----------------|------------------|--------------|
| WIDTH | width | hardware_layout | Physical width of the hardware grid or array. |
| HEIGHT | height | hardware_layout | Physical height of the hardware grid or array. |
| ROWS_EMBED | rows_embedding | hardware_layout | Number of hardware rows allocated for embedding computation. |
| ROWS_SELECT | rows_selection | hardware_layout | Number of hardware rows dedicated to selection operations. |
| ROW_LUT | rows_lut | hardware_layout | Number of rows used for lookup table (LUT) operations. |
| ROWS_RETRIEVAL | rows_retrieval | hardware_layout | Rows allocated for retrieval or search operations. |
| EMBED_DIM | embedding_dimension | embedding_config | Dimensionality of the embedding vectors. |
| NPROBE | nprobe | faiss_retrieval | Number of coarse clusters probed during FAISS retrieval. |
| TOPK | topk | faiss_retrieval | Number of top results to retrieve after distance ranking. |
| QUERY_PRECISION | query_precision | global_config | Numeric precision (e.g., FP16/FP32) used for query computation. |
| P | pq_code_size | faiss_retrieval | Product quantization code size (bytes per vector). |
| GROUP_NUM | group_number | group_config | Number of groups or partitions in grouped computation. |
| BSZ | batch_size | global_config | Number of queries or samples processed in one batch. |
| DIM | feature_dimension | embedding_config | Feature dimension of the input or hidden vectors. |
| N_HEADS | num_heads | transformer_config | Number of attention heads in the Transformer architecture. |
| N_KV_HEADS | num_kv_heads | transformer_config | Number of key/value heads in multi-head attention (used for efficiency). |
| HEAD_DIM | head_dimension | transformer_config | Dimension of each individual attention head. |
| SEQ_LEN | sequence_length | global_config | Length of the input sequence (tokens per query). |
| FFN_DIM | ffn_dimension | transformer_config | Hidden layer dimension of the feed-forward network in Transformer blocks. |
