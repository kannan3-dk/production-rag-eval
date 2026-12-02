
from typing import List, Dict, Any
import ollama

from src.config import settings


SYSTEM_PROMPT = """You are a strict, factual document question-answering assistant.

RULES:
1. Answer the user's question ONLY using the provided Context Passages.
2. Every factual statement MUST include an inline citation in the exact format [chunk_id], e.g.,
[RBI_KYC::p12::c45].
3. Do NOT use outside knowledge, assumptions, or extrapolation.
4. If the Context Passages do not contain enough information to answer the question completely, reply with:
"INSUFFICIENT_EVIDENCE: The provided documents do not contain enough information to answer this question."
"""


class GroundedGenerator:

    def __init__(
        self,
        model_name: str = settings.ollama_model
    ) -> None:
        self.model_name = model_name

    def generate(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        confidence_threshold: float = settings.confidence_threshold
    ) -> Dict[str, Any]:

        if not retrieved_chunks:
            return {
                "answer": (
                    "INSUFFICIENT_EVIDENCE: No relevant passages "
                    "were retrieved from the knowledge base."
                ),
                "refused": True,
                "max_confidence": 0.0,
                "citations": []
            }

        max_conf = max(
            c.get("final_score", 0.0)
            for c in retrieved_chunks
        )

        if max_conf < confidence_threshold:
            return {
                "answer": (
                    f"INSUFFICIENT_EVIDENCE: Top retrieval "
                    f"confidence ({max_conf:.2f}) is below the safety "
                    f"threshold ({confidence_threshold:.2f}). "
                    "Refusing to answer to prevent hallucination."
                ),
                "refused": True,
                "max_confidence": round(max_conf, 4),
                "citations": []
            }

        context_blocks = []

        for c in retrieved_chunks:
            block = (
                f"--- PASSAGE [{c['chunk_id']}] "
                f"(Source: {c['source']}, Page: {c['page']}, "
                f"Relevance: {c.get('final_score', 0.0):.2f}) "
                f"---\n{c['text']}"
            )

            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks)

        user_prompt = (
            f"Context Passages:\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Grounded Answer with Citations:"
        )

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "temperature": 0.1,
                "num_ctx": 4096
            }
        )

        answer_text = response["message"]["content"].strip()

        refused = "INSUFFICIENT_EVIDENCE" in answer_text

        cited_ids = [
            c["chunk_id"]
            for c in retrieved_chunks
            if c["chunk_id"] in answer_text
        ]

        return {
            "answer": answer_text,
            "refused": refused,
            "max_confidence": round(max_conf, 4),
            "citations": cited_ids
        }
