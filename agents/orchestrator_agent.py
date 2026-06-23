import os
import uuid
import json
from dotenv import load_dotenv
from agents.retriever_agent import RetrieverAgent
from agents.synthesizer_agent import SynthesizerAgent
from agents.safety_reviewer_agent import SafetyReviewerAgent
from agents.schemas.message_schemas import (
    AgentType,
    RetrievalRequest,
    SynthesisRequest,
    SafetyReviewRequest,
    SafetyVerdict,
    FinalAgentResponse
)

load_dotenv()
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH")
MAX_RETRY_ROUNDS = int(os.getenv("MAX_RETRY_ROUNDS", 2))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 5))

class OrchestratorAgent:
    def __init__(self):
        self.retriever = RetrieverAgent()
        self.synthesizer = SynthesizerAgent()
        self.safety_reviewer = SafetyReviewerAgent()
        self.agent_id = AgentType.ORCHESTRATOR

    def log_trace(self, content):
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(content, ensure_ascii=False) + "\n")

    def run_workflow(self, user_query: str, user_role: str = "intern") -> FinalAgentResponse:
        """
        完整业务工作流：
        1. 生成全局唯一追踪ID
        2. 调用Retriever执行混合检索
        3. 调用Synthesizer生成带引用草稿
        4. 调用SafetyReviewer安全校验，支持REGENERATE重试反馈循环
        """
        corr_id = str(uuid.uuid4())
        self.log_trace({
            "correlation_id": corr_id,
            "step": "user_request_received",
            "user_query": user_query,
            "user_role": user_role
        })

        # Step1：下发检索任务
        retrieval_req = RetrievalRequest(
            sender=self.agent_id,
            recipient=AgentType.RETRIEVER,
            correlation_id=corr_id,
            user_query=user_query,
            top_k=TOP_K_RETRIEVAL,
            user_role=user_role
        )
        retrieval_result = self.retriever.handle_retrieval_request(retrieval_req)

        current_round = 0
        critique = None
        final_answer = ""

        # Step2：带重试限制的生成+安全审核反馈循环
        while current_round <= MAX_RETRY_ROUNDS:
            synthesis_req = SynthesisRequest(
                sender=self.agent_id,
                recipient=AgentType.SYNTHESIZER,
                correlation_id=corr_id,
                user_query=user_query,
                retrieved_chunks=retrieval_result.chunks,
                critique=critique,
                current_retry_round=current_round,
                max_retry_rounds=MAX_RETRY_ROUNDS
            )
            draft_result = self.synthesizer.handle_synthesis_request(synthesis_req)

            # Step3：安全审核
            safety_req = SafetyReviewRequest(
                sender=self.agent_id,
                recipient=AgentType.SAFETY_REVIEWER,
                correlation_id=corr_id,
                user_query=user_query,
                draft_answer=draft_result,
                user_role=user_role
            )
            safety_verdict = self.safety_reviewer.handle_safety_review(safety_req)

            if safety_verdict.verdict == SafetyVerdict.APPROVE:
                final_answer = draft_result.answer_content
                break
            elif safety_verdict.verdict == SafetyVerdict.REDACT:
                final_answer = safety_verdict.redacted_content
                break
            elif safety_verdict.verdict == SafetyVerdict.REJECT:
                final_answer = f"Request blocked by safety guardrail: {safety_verdict.critique_reason}"
                break
            elif safety_verdict.verdict == SafetyVerdict.REGENERATE:
                # 安全模块要求重写，带入评审意见进入下一轮
                critique = safety_verdict.critique_reason
                current_round += 1
                self.log_trace({
                    "correlation_id": corr_id,
                    "step": "regenerate_triggered",
                    "current_round": current_round,
                    "critique": critique
                })
        else:
            # 超过最大重试次数
            final_answer = "Failed to generate compliant answer after maximum retry rounds."

        final_response = FinalAgentResponse(
            final_answer=final_answer,
            trace_correlation_id=corr_id,
            safety_verdict=safety_verdict.verdict,
            incident_log_id=corr_id
        )
        self.log_trace({
            "correlation_id": corr_id,
            "step": "workflow_finished",
            "final_response": final_response.model_dump()
        })
        return final_response