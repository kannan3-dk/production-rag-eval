
import json
from typing import List, Dict, Any

import ollama
from src.config import settings


def compute_recall_at_k(
    retrieved_ids: List[str],
    gold_ids: List[str]
) -> float:
    if not gold_ids:
        return 1.0

    hits = sum(1 for gid in gold_ids if gid in retrieved_ids)
    return hits / len(gold_ids)


def compute_mrr_at_k(
    retrieved_ids: List[str],
    gold_ids: List[str]
) -> float:
    if not gold_ids:
        return 1.0

    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_ids:
            return 1.0 / rank

    return 0.0


def judge_faithfulness(
    question: str,
    answer: str,
    contexts: List[str]
) -> Dict[str, Any]:
    """Uses local Ollama model as a strict faithfulness verifier."""

    if "INSUFFICIENT_EVIDENCE" in answer:
        return {
            "faithful": 1.0,
            "reason": "System properly refused."
        }

    context_joined = "\n---\n".join(contexts)

    judge_prompt = f"""You are a strict fact-checking judge.

Determine whether EVERY factual claim in the Answer is supported by
the Context.

Return ONLY valid JSON in this exact format:
{{"faithful": 1, "reason": "short explanation"}}

Use faithful = 1 only when all claims are supported.
Otherwise use faithful = 0.
Keep the reason under 20 words.

Context:
{context_joined}

Question: {question}

Answer: {answer}
"""

    try:
        res = ollama.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "user", "content": judge_prompt}
            ],
            format="json",
            options={
                "temperature": 0.0,
                "num_predict": 96,
                "repeat_penalty": 1.1,
                "repeat_last_n": 64
            }
        )

    except Exception as e:
        return {
            "faithful": 0.0,
            "reason": f"Ollama judge error: {str(e)[:200]}"
        }

    try:
        parsed = json.loads(res["message"]["content"])

        score = float(parsed.get("faithful", 0))

        if score not in (0.0, 1.0):
            score = 0.0

        return {
            "faithful": score,
            "reason": str(parsed.get("reason", ""))
        }

    except Exception:
        return {
            "faithful": 0.0,
            "reason": "Judge JSON parse error"
        }
