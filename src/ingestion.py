
import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.config import settings

COLLECTION_NAME = "rag_documents"


def tokenize_for_bm25(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def load_and_chunk_pdfs(raw_dir: Path) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks: List[Dict[str, Any]] = []
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {raw_dir}. Add PDFs first!"
        )

    chunk_idx = 0

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        doc_name = pdf_path.stem

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = re.sub(r"\s+", " ", raw_text).strip()

            if len(cleaned) < 50:
                continue

            page_chunks = splitter.split_text(cleaned)

            for text in page_chunks:
                chunk_id = f"{doc_name}::p{page_num}::c{chunk_idx}"

                chunks.append({
                    "id": chunk_idx,
                    "chunk_id": chunk_id,
                    "source": pdf_path.name,
                    "doc_name": doc_name,
                    "page": page_num,
                    "text": text
                })

                chunk_idx += 1

    return chunks


def build_indexes() -> None:
    print(
        f"[1/4] Parsing and chunking PDFs from "
        f"{settings.raw_data_dir}..."
    )

    chunks = load_and_chunk_pdfs(settings.raw_data_dir)
    print(f"  Created {len(chunks)} chunks.")

    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    chunks_file = settings.processed_dir / "chunks.jsonl"

    with open(chunks_file, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(
        f"[2/4] Loading embedding model "
        f"{settings.embedding_model} on {settings.device}..."
    )

    embedder = SentenceTransformer(
        settings.embedding_model,
        device=settings.device
    )

    texts = [c["text"] for c in chunks]

    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print(
        f"[3/4] Writing dense vectors to local Qdrant "
        f"at {settings.qdrant_path}..."
    )

    settings.qdrant_path.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(settings.qdrant_path))

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=embeddings.shape[1],
            distance=Distance.COSINE
        )
    )

    points = [
        PointStruct(
            id=c["id"],
            vector=embeddings[i].tolist(),
            payload=c
        )
        for i, c in enumerate(chunks)
    ]

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(
        f"[4/4] Building and saving BM25 sparse index "
        f"to {settings.bm25_path}..."
    )

    tokenized_corpus = [
        tokenize_for_bm25(t) for t in texts
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    with open(settings.bm25_path, "wb") as f:
        pickle.dump(
            {"bm25": bm25, "chunks": chunks},
            f
        )

    # FIX A: Clear old cached answers after rebuilding indexes.
    import diskcache
    diskcache.Cache(str(settings.cache_dir)).clear()

    print(
        "Ingestion complete! Both Dense (Qdrant) "
        "and Sparse (BM25) indexes are ready."
    )


if __name__ == "__main__":
    build_indexes()
