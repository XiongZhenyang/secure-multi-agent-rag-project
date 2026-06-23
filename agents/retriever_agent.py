import os
import json
from dotenv import load_dotenv
from agents.schemas.message_schemas import (
    AgentType,
    RetrievalRequest,
    RetrievalResult
)
from rag.retrieval.hybrid_retriever import hybrid_retrieve

load_dotenv()
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", "./logs/agent_trace.jsonl")

class RetrieverAgent:
    def __init__(self):
        self.agent_id = AgentType.RETRIEVER

    def log_message_trace(self, msg_obj):
        """记录结构化消息流转日志"""
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg_obj.model_dump(), ensure_ascii=False) + "\n")

    def handle_retrieval_request(self, request: RetrievalRequest) -> RetrievalResult:
        """处理来自Orchestrator的检索请求，执行混合检索并返回结构化结果"""
        self.log_message_trace(request)
        chunks, dense_scores, sparse_scores, rerank_scores = hybrid_retrieve(
            query=request.user_query,
            top_k=request.top_k,
            user_role=request.user_role
        )
        result_msg = RetrievalResult(
            sender=self.agent_id,
            recipient=AgentType.ORCHESTRATOR,
            correlation_id=request.correlation_id,
            query=request.user_query,
            chunks=chunks,
            raw_dense_scores=dense_scores,
            raw_sparse_scores=sparse_scores,
            reranked_scores=rerank_scores
        )
        self.log_message_trace(result_msg)
        return result_msg