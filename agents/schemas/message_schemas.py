from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class AgentType(str, Enum):
    ORCHESTRATOR = "orchestrator"
    RETRIEVER = "retriever_agent"
    SYNTHESIZER = "synthesizer_agent"
    SAFETY_REVIEWER = "safety_reviewer_agent"


# ---------------------- 检索请求/结果消息定义 ----------------------
class RetrievalRequest(BaseModel):
    """Orchestrator -> Retriever：检索请求消息"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    user_query: str
    top_k: int
    user_role: str = "intern"


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    dense_score: float
    sparse_score: float
    rerank_score: Optional[float] = None
    min_role: str


class RetrievalResult(BaseModel):
    """Retriever -> Orchestrator：检索返回结果消息"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    query: str
    chunks: List[RetrievedChunk]
    raw_dense_scores: List[float]
    raw_sparse_scores: List[float]
    reranked_scores: List[Optional[float]]


# ---------------------- 内容生成请求/草稿消息定义 ----------------------
class SynthesisRequest(BaseModel):
    """Orchestrator -> Synthesizer：回答生成请求"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    user_query: str
    retrieved_chunks: List[RetrievedChunk]
    critique: Optional[str] = None
    current_retry_round: int = 0
    max_retry_rounds: int


class DraftAnswer(BaseModel):
    """Synthesizer -> Orchestrator：带引用的草稿回答"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    user_query: str
    answer_content: str
    cited_chunk_ids: List[str]
    used_chunks: List[RetrievedChunk]


# ---------------------- 安全审核消息定义 ----------------------
class SafetyVerdict(str, Enum):
    APPROVE = "approve"
    REGENERATE = "regenerate"
    REDACT = "redact"
    REJECT = "reject"


class SafetyReviewRequest(BaseModel):
    """Orchestrator -> SafetyReviewer：安全审核请求"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    user_query: str
    draft_answer: DraftAnswer
    user_role: str


class SafetyVerdictResult(BaseModel):
    """SafetyReviewer -> Orchestrator：安全审核结果"""
    sender: AgentType
    recipient: AgentType
    correlation_id: str
    verdict: SafetyVerdict
    critique_reason: Optional[str] = None
    redacted_content: Optional[str] = None
    triggered_guardrail: Optional[str] = None


# ---------------------- 最终返回用户的消息 ----------------------
class FinalAgentResponse(BaseModel):
    final_answer: str
    trace_correlation_id: str
    safety_verdict: SafetyVerdict
    incident_log_id: Optional[str] = None