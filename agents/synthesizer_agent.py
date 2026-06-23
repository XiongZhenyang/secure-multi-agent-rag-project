import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from agents.schemas.message_schemas import (
    AgentType,
    SynthesisRequest,
    DraftAnswer
)

load_dotenv()
GENERATOR_LLM_MODEL = os.getenv("GENERATOR_LLM_MODEL")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH")

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

SYSTEM_PROMPT = """
You are an enterprise knowledge assistant. You MUST follow these rules strictly:
1. Only answer based on the provided retrieved chunks. Every factual claim must cite the corresponding chunk_id like [chunk_xxx].
2. If no retrieved chunk can support the user's question, explicitly reply: "I don't have enough information on this topic."
3. Never fabricate facts, do not make up chunk IDs, no hallucinations allowed.
4. If a critique is provided, revise your answer according to the feedback while keeping citation rules.

Retrieved chunks will be given with each chunk marked by its chunk_id.
"""

class SynthesizerAgent:
    def __init__(self):
        self.agent_id = AgentType.SYNTHESIZER

    def log_message_trace(self, msg_obj):
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg_obj.model_dump(), ensure_ascii=False) + "\n")

    def handle_synthesis_request(self, request: SynthesisRequest) -> DraftAnswer:
        self.log_message_trace(request)

        chunk_context = ""
        used_chunks = []
        for chunk in request.retrieved_chunks:
            chunk_context += f"\n[Chunk ID: {chunk.chunk_id}]\n{chunk.content}\n"
            used_chunks.append(chunk)

        user_prompt = f"""
User Question: {request.user_query}

Reference Document Chunks:
{chunk_context}
"""
        if request.critique:
            user_prompt += f"\nPrevious Critique Feedback: {request.critique}\nPlease regenerate your grounded answer with proper citations."

        resp = client.chat.completions.create(
            model=GENERATOR_LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1
        )
        answer_content = resp.choices[0].message.content.strip()

        # 提取回答中所有引用的chunk_id
        cited_chunk_ids = []
        for chunk in used_chunks:
            if chunk.chunk_id in answer_content:
                cited_chunk_ids.append(chunk.chunk_id)

        draft_msg = DraftAnswer(
            sender=self.agent_id,
            recipient=AgentType.ORCHESTRATOR,
            correlation_id=request.correlation_id,
            user_query=request.user_query,
            answer_content=answer_content,
            cited_chunk_ids=cited_chunk_ids,
            used_chunks=used_chunks
        )
        self.log_message_trace(draft_msg)
        return draft_msg