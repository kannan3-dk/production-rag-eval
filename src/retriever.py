
import math
import pickle
from typing import List, Dict, Any, Literal

import numpy as np
import torch

from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient

from src.config import settings
from src.ingestion import COLLECTION_NAME, tokenize_for_bm25


RetrievalMode = Literal[
    "dense_only",
    "sparse_only",
    "hybrid_no_rerank",
    "hybrid_rerank"
]


def sigmoid(x: float) -> float:
    return 1.0 / (
        1.0 + math.exp(-max(-20.0, min(20.0, x)))
    )


class HybridRerankRetriever:

    def __init__(self) -> None:
        self.embedder = SentenceTransformer(
            settings.embedding_model,
            device=settings.device
        )

        self.reranker = CrossEncoder(
            settings.reranker_model,
            device=settings.device
        )

        self.qdrant = QdrantClient(
            path=str(settings.qdrant_path)
        )

        with open(settings.bm25_path, "rb") as f:
            bm25_bundle = pickle.load(f)

        self.bm25 = bm25_bundle["bm25"]
        self.chunks: List[Dict[str, Any]] = bm25_bundle["chunks"]

        self.chunk_by_id = {
            c["id"]: c for c in self.chunks
        }

    def _dense_search(
        self,
        query: str,
        top_k: int
    ) -> List[Dict[str, Any]]:

        q_vec = self.embedder.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        hits = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            limit=top_k
        ).points

        results = []

        for rank, hit in enumerate(hits, start=1):
            item = dict(hit.payload)
            item["dense_rank"] = rank
            item["dense_score"] = float(hit.score)
            results.append(item)

        return results

    def _sparse_search(
        self,
        query: str,
        top_k: int
    ) -> List[Dict[str, Any]]:

        tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(tokens)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for rank, idx in enumerate(top_indices, start=1):
            if scores[idx] <= 0:
                continue

            item = dict(self.chunks[int(idx)])
            item["sparse_rank"] = rank
            item["sparse_score"] = float(scores[idx])
            results.append(item)

        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_hits: List[Dict[str, Any]],
        sparse_hits: List[Dict[str, Any]],
        k: int = 60
    ) -> List[Dict[str, Any]]:

        fused: Dict[int, Dict[str, Any]] = {}

        for item in dense_hits:
            cid = item["id"]

            fused.setdefault(cid, dict(item))

            fused[cid]["rrf_score"] = (
                fused[cid].get("rrf_score", 0.0)
                + 1.0 / (k + item["dense_rank"])
            )

        for item in sparse_hits:
            cid = item["id"]

            if cid not in fused:
                fused[cid] = dict(item)

            fused[cid]["rrf_score"] = (
                fused[cid].get("rrf_score", 0.0)
                + 1.0 / (k + item["sparse_rank"])
            )

        return sorted(
            fused.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

    def retrieve(
        self,
        query: str,
        top_k: int = settings.final_top_k,
        mode: RetrievalMode = "hybrid_rerank"
    ) -> List[Dict[str, Any]]:

        if mode == "dense_only":
            hits = self._dense_search(
                query,
                top_k=top_k
            )

            for h in hits:
                h["final_score"] = h["dense_score"]

            return hits

        if mode == "sparse_only":
            hits = self._sparse_search(
                query,
                top_k=top_k
            )

            for h in hits:
                h["final_score"] = sigmoid(
                    h["sparse_score"] / 5.0
                )

            return hits

        dense_hits = self._dense_search(
            query,
            top_k=settings.dense_top_k
        )

        sparse_hits = self._sparse_search(
            query,
            top_k=settings.sparse_top_k
        )

        fused = self._reciprocal_rank_fusion(
            dense_hits,
            sparse_hits
        )[:settings.rerank_candidates]

        if mode == "hybrid_no_rerank" or not fused:
            for h in fused[:top_k]:
                h["final_score"] = h["rrf_score"] * 30.0

            return fused[:top_k]

        # FIX B: Get raw reranker logits without sigmoid activation.
        pairs = [
            (query, c["text"])
            for c in fused
        ]

        raw_logits = self.reranker.predict(
            pairs,
            activation_fct=torch.nn.Identity()
        )

        # Apply sigmoid exactly once to convert logits into scores.
        for chunk, logit in zip(fused, raw_logits):
            chunk["rerank_logit"] = float(logit)
            chunk["final_score"] = sigmoid(float(logit))

        reranked = sorted(
            fused,
            key=lambda x: x["final_score"],
            reverse=True
        )

        return reranked[:top_k]
