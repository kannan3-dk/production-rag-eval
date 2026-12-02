
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore"
    )

    ollama_model: str = "qwen2.5:3b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    device: str = "cpu"

    chunk_size: int = 600
    chunk_overlap: int = 100

    dense_top_k: int = 15
    sparse_top_k: int = 15
    rerank_candidates: int = 15
    final_top_k: int = 5
    confidence_threshold: float = 0.35

    enable_cache: bool = True

    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    eval_dir: Path = BASE_DIR / "data" / "eval"
    qdrant_path: Path = BASE_DIR / "storage" / "qdrant_db"
    bm25_path: Path = BASE_DIR / "storage" / "bm25_index.pkl"
    cache_dir: Path = BASE_DIR / "storage" / "response_cache"
    traces_path: Path = BASE_DIR / "storage" / "traces" / "traces.jsonl"


settings = Settings()
