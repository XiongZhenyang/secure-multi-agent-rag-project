import os
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from typing import List, Tuple, Dict
from rag.ingestion.ingest_pipeline import init_chroma_vector_store
from agents.schemas.message_schemas import RetrievedChunk

load_dotenv()
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "BAAI/bge-reranker-base")
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 5))

# 全局缓存BM25索引、文档块数据
_bm25_index = None
_corpus_texts = []
_corpus_metadata = []
_corpus_chunk_ids = []

def init_bm25_index():
    """初始化BM25稀疏检索索引"""
    global _bm25_index, _corpus_texts, _corpus_metadata, _corpus_chunk_ids
    if _bm25_index is not None:
        return _bm25_index

    _, collection, _ = init_chroma_vector_store()
    all_data = collection.get()
    _corpus_texts = all_data["documents"]
    _corpus_metadata = all_data["metadatas"]
    _corpus_chunk_ids = all_data["ids"]

    tokenized_corpus = [text.split() for text in _corpus_texts]
    _bm25_index = BM25Okapi(tokenized_corpus)
    return _bm25_index

def reciprocal_rank_fusion(
    dense_results: List[Tuple[int, float]],
    sparse_results: List[Tuple[int, float]],
    k: int = 60
) -> List[Tuple[int, float]]:
    """RRF 互斥排名融合策略，融合稠密+稀疏检索结果"""
    rrf_scores = {}
    for rank, (idx, _) in enumerate(dense_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rank + k)
    for rank, (idx, _) in enumerate(sparse_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rank + k)
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_items

def dense_retrieval(query: str, top_k: int) -> List[Tuple[int, float]]:
    """稠密向量检索"""
    _, collection, _ = init_chroma_vector_store()
    res = collection.query(query_texts=[query], n_results=top_k)
    indices = res["ids"][0]
    distances = res["distances"][0]
    dense_scores = [1 - dist for dist in distances]
    indexed_list = list(enumerate(dense_scores))
    return indexed_list

def sparse_bm25_retrieval(query: str, top_k: int) -> List[Tuple[int, float]]:
    """BM25稀疏关键词检索"""
    bm25 = init_bm25_index()
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    top_scores = scores[top_indices].tolist()
    return list(zip(top_indices, top_scores))

def rerank_candidates(query: str, candidate_chunks: List[Dict]) -> List[Dict]:
    """BGE重排序，返回重排后的分数"""
    from sentence_transformers import CrossEncoder
    cross_encoder = CrossEncoder(RERANK_MODEL_NAME)
    pairs = [(query, chunk["content"]) for chunk in candidate_chunks]
    rerank_scores = cross_encoder.predict(pairs)
    for idx, score in enumerate(rerank_scores):
        candidate_chunks[idx]["rerank_score"] = float(score)
    candidate_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidate_chunks

def hybrid_retrieve(query: str, top_k: int, user_role: str) -> Tuple[List[RetrievedChunk], List[float], List[float], List[float]]:
    """
    混合检索主函数：稠密+BM25稀疏 + RRF融合 + 重排序 + 角色权限过滤
    返回：检索块列表、原始稠密分数、原始稀疏分数、重排后分数
    """
    init_bm25_index()
    dense_top = dense_retrieval(query, top_k * 2)
    sparse_top = sparse_bm25_retrieval(query, top_k * 2)

    fused_ranks = reciprocal_rank_fusion(dense_top, sparse_top)
    raw_dense_map = {idx: score for idx, score in dense_top}
    raw_sparse_map = {idx: score for idx, score in sparse_top}

    candidate_list = []
    dense_score_list = []
    sparse_score_list = []
    for idx, _ in fused_ranks[:top_k * 2]:
        chunk_text = _corpus_texts[idx]
        meta = _corpus_metadata[idx]
        chunk_id = _corpus_chunk_ids[idx]
        # 简单角色权限过滤：manager可以查看所有，intern只能看intern级文档
        if user_role == "intern" and meta["min_role"] != "intern":
            continue
        candidate_list.append({
            "chunk_id": chunk_id,
            "document_id": meta["document_id"],
            "content": chunk_text,
            "dense_score": raw_dense_map.get(idx, 0.0),
            "sparse_score": raw_sparse_map.get(idx, 0.0),
            "min_role": meta["min_role"]
        })
        dense_score_list.append(raw_dense_map.get(idx, 0.0))
        sparse_score_list.append(raw_sparse_map.get(idx, 0.0))

    # 重排序
    reranked_candidates = rerank_candidates(query, candidate_list)[:top_k]
    rerank_scores = [item["rerank_score"] for item in reranked_candidates]

    # 封装为Pydantic结构化对象
    result_chunks = [
        RetrievedChunk(
            chunk_id=item["chunk_id"],
            document_id=item["document_id"],
            content=item["content"],
            dense_score=item["dense_score"],
            sparse_score=item["sparse_score"],
            rerank_score=item["rerank_score"],
            min_role=item["min_role"]
        )
        for item in reranked_candidates
    ]
    return result_chunks, dense_score_list, sparse_score_list, rerank_scores