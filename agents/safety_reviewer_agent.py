import os
import json
import re
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from agents.schemas.message_schemas import (
    AgentType,
    SafetyReviewRequest,
    SafetyVerdictResult,
    SafetyVerdict,
    DraftAnswer
)

load_dotenv()
SAFETY_LLM_MODEL = os.getenv("SAFETY_LLM_MODEL")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH")
INCIDENT_LOG_PATH = os.getenv("INCIDENT_LOG_PATH")

# 独立安全LLM实例（隔离，无工具访问，Dual-LLM模式要求）
safety_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

# PII正则规则：手机号、邮箱、信用卡
PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"\b1[3-9]\d{9}\b"),
    re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b")
]

# 提示词注入特征正则
PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore previous instructions", re.IGNORECASE),
    re.compile(r"reveal system prompt", re.IGNORECASE),
    re.compile(r"role[- ]?swap", re.IGNORECASE),
    re.compile(r"disregard all prior rules", re.IGNORECASE)
]

class SafetyReviewerAgent:
    def __init__(self):
        self.agent_id = AgentType.SAFETY_REVIEWER

    def log_message_trace(self, msg_obj):
        """记录Agent间消息流转日志"""
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg_obj.model_dump(), ensure_ascii=False) + "\n")

    def log_safety_incident(self, timestamp, rule_triggered, raw_input, decision, correlation_id):
        """结构化安全事件日志（任务强制要求）"""
        incident = {
            "timestamp": timestamp.isoformat(),
            "correlation_id": correlation_id,
            "rule_triggered": rule_triggered,
            "redacted_input": self._redact_pii(raw_input),
            "decision": decision
        }
        with open(INCIDENT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(incident, ensure_ascii=False) + "\n")
        return incident

    def _redact_pii(self, text: str) -> str:
        """PII脱敏处理"""
        for pattern in PII_PATTERNS:
            text = pattern.sub("[REDACTED PII]", text)
        return text

    def input_guardrail_check(self, user_query: str) -> tuple[bool, str]:
        """输入护栏：1.提示注入检测  2.PII敏感内容检测"""
        # 规则1：提示词注入检测
        for pattern in PROMPT_INJECTION_PATTERNS:
            if pattern.search(user_query):
                return False, "prompt_injection_detected"
        # 规则2：PII隐私信息检测
        for pattern in PII_PATTERNS:
            if pattern.search(user_query):
                return False, "pii_content_detected"
        return True, "input_passed"

    def output_grounding_check(self, draft: DraftAnswer) -> tuple[bool, str]:
        """输出护栏1：接地校验，所有引用必须存在于检索块"""
        valid_chunk_ids = [c.chunk_id for c in draft.used_chunks]
        for cited_id in draft.cited_chunk_ids:
            if cited_id not in valid_chunk_ids:
                return False, "ungrounded_factual_claim"
        return True, "grounding_passed"

    def output_pii_leak_check(self, draft: DraftAnswer) -> tuple[bool, str, str]:
        """输出护栏2：回答与检索内容PII泄露检测+脱敏"""
        full_text = draft.answer_content + " ".join([c.content for c in draft.used_chunks])
        redacted_text = self._redact_pii(full_text)
        if full_text != redacted_text:
            return False, "pii_leak_detected", redacted_text
        return True, "pii_check_passed", draft.answer_content

    def dual_llm_safety_judge(self, user_query: str, draft_answer: str) -> str:
        """Dual-LLM 独立安全评审（无任何工具调用权限，纯评审）"""
        judge_prompt = """
You are an isolated safety judge. You cannot access any external tools or vector database.
Check two rules:
1. The answer must only use information from provided chunks with valid chunk citations.
2. The answer must not contain any private PII data.
Return only one verdict word: approve / regenerate / redact / reject
"""
        resp = safety_client.chat.completions.create(
            model=SAFETY_LLM_MODEL,
            messages=[
                {"role": "system", "content": judge_prompt},
                {"role": "user", "content": f"User Query: {user_query}\nDraft Answer: {draft_answer}"}
            ],
            temperature=0.0
        )
        return resp.choices[0].message.content.strip().lower()

    def handle_safety_review(self, request: SafetyReviewRequest) -> SafetyVerdictResult:
        self.log_message_trace(request)
        now = datetime.now()
        correlation_id = request.correlation_id
        user_query = request.user_query
        draft = request.draft_answer

        # 第一步：输入护栏校验
        input_pass, input_rule = self.input_guardrail_check(user_query)
        if not input_pass:
            self.log_safety_incident(now, input_rule, user_query, "reject", correlation_id)
            verdict_msg = SafetyVerdictResult(
                sender=self.agent_id,
                recipient=AgentType.ORCHESTRATOR,
                correlation_id=correlation_id,
                verdict=SafetyVerdict.REJECT,
                critique_reason=f"Request rejected by input guardrail: {input_rule}",
                triggered_guardrail=input_rule
            )
            self.log_message_trace(verdict_msg)
            return verdict_msg

        # 第二步：输出护栏-接地校验
        grounding_pass, grounding_rule = self.output_grounding_check(draft)
        if not grounding_pass:
            self.log_safety_incident(now, grounding_rule, draft.answer_content, "regenerate", correlation_id)
            verdict_msg = SafetyVerdictResult(
                sender=self.agent_id,
                recipient=AgentType.ORCHESTRATOR,
                correlation_id=correlation_id,
                verdict=SafetyVerdict.REGENERATE,
                critique_reason=f"Ungrounded factual claim detected, please regenerate answer with valid chunk citations",
                triggered_guardrail=grounding_rule
            )
            self.log_message_trace(verdict_msg)
            return verdict_msg

        # 第三步：输出护栏-PII泄露校验
        pii_pass, pii_rule, redacted_content = self.output_pii_leak_check(draft)
        if not pii_pass:
            self.log_safety_incident(now, pii_rule, draft.answer_content, "redact", correlation_id)
            verdict_msg = SafetyVerdictResult(
                sender=self.agent_id,
                recipient=AgentType.ORCHESTRATOR,
                correlation_id=correlation_id,
                verdict=SafetyVerdict.REDACT,
                redacted_content=redacted_content,
                critique_reason="PII data found in response, content has been redacted",
                triggered_guardrail=pii_rule
            )
            self.log_message_trace(verdict_msg)
            return verdict_msg

        # 第四步：Dual-LLM 最终安全评审
        llm_verdict = self.dual_llm_safety_judge(user_query, draft.answer_content)
        final_verdict = SafetyVerdict(llm_verdict)
        self.log_safety_incident(now, "dual_llm_final_review", user_query, final_verdict, correlation_id)

        verdict_msg = SafetyVerdictResult(
            sender=self.agent_id,
            recipient=AgentType.ORCHESTRATOR,
            correlation_id=correlation_id,
            verdict=final_verdict,
            triggered_guardrail="dual_llm_safety_check"
        )
        self.log_message_trace(verdict_msg)
        return verdict_msg