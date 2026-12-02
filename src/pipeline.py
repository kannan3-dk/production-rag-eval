
import time
from typing import Dict, Any

from src.retriever import HybridRerankRetriever, RetrievalMode
from src.generator import GroundedGenerator
from src.ops import ResponseCache, RequestTracer


class RAGPipeline:

    def __init__(self) -> None:
        self.retriever = HybridRerankRetriever()
        self.generator = GroundedGenerator()
        self.cache = ResponseCache()
        self.tracer = RequestTracer()

    def query(
        self,
        question: str,
        mode: RetrievalMode = "hybrid_rerank",
        bypass_cache: bool = False
    ) -> Dict[str, Any]:

        t0 = time.perf_counter()

        if not bypass_cache:
            cached = self.cache.get(question, mode)

            if cached is not None:
                total_ms = round(
                    (time.perf_counter() - t0) * 1000,
                    2
                )

                result = {
                    **cached,
                    "cache_hit": True,
                    "latency_ms": {
                        "total": total_ms,
                        "retrieval": 0.0,
                        "generation": 0.0
                    }
                }

                result["trace_id"] = self.tracer.log_trace({
                    "query": question,
                    "mode": mode,
                    "cache_hit": True,
                    "refused": result["refused"],
                    "max_confidence": result["max_confidence"],
                    "latency_ms": result["latency_ms"]
                })

                return result

        t_ret_start = time.perf_counter()

        chunks = self.retriever.retrieve(
            question,
            mode=mode
        )

        t_ret_ms = round(
            (time.perf_counter() - t_ret_start) * 1000,
            2
        )

        t_gen_start = time.perf_counter()

        gen_out = self.generator.generate(
            question,
            chunks
        )

        t_gen_ms = round(
            (time.perf_counter() - t_gen_start) * 1000,
            2
        )

        total_ms = round(
            (time.perf_counter() - t0) * 1000,
            2
        )

        payload = {
            "query": question,
            "mode": mode,
            "answer": gen_out["answer"],
            "refused": gen_out["refused"],
            "max_confidence": gen_out["max_confidence"],
            "citations": gen_out["citations"],
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "page": c["page"],
                    "score": round(
                        c.get("final_score", 0.0),
                        4
                    ),
                    "text": c["text"]
                }
                for c in chunks
            ]
        }

        self.cache.set(
            question,
            mode,
            payload
        )

        latency_ms = {
            "total": total_ms,
            "retrieval": t_ret_ms,
            "generation": t_gen_ms
        }

        trace_id = self.tracer.log_trace({
            "query": question,
            "mode": mode,
            "cache_hit": False,
            "refused": payload["refused"],
            "max_confidence": payload["max_confidence"],
            "retrieved_chunk_ids": [
                c["chunk_id"] for c in chunks
            ],
            "citations": payload["citations"],
            "latency_ms": latency_ms
        })

        return {
            **payload,
            "cache_hit": False,
            "latency_ms": latency_ms,
            "trace_id": trace_id
        }
