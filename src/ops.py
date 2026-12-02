
import hashlib
import json
import uuid

from datetime import datetime, timezone
from typing import Any, Dict, Optional

import diskcache

from src.config import settings


class ResponseCache:

    def __init__(self) -> None:
        settings.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.cache = diskcache.Cache(
            str(settings.cache_dir)
        )

    @staticmethod
    def _make_key(
        query: str,
        mode: str
    ) -> str:

        normalized = (
            f"{mode}::{settings.ollama_model}::"
            f"{query.strip().lower()}"
        )

        return hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

    def get(
        self,
        query: str,
        mode: str
    ) -> Optional[Dict[str, Any]]:

        if not settings.enable_cache:
            return None

        return self.cache.get(
            self._make_key(query, mode)
        )

    def set(
        self,
        query: str,
        mode: str,
        payload: Dict[str, Any]
    ) -> None:

        if settings.enable_cache:
            self.cache.set(
                self._make_key(query, mode),
                payload,
                expire=86400 * 7
            )


class RequestTracer:

    def __init__(self) -> None:
        settings.traces_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def log_trace(
        self,
        trace_record: Dict[str, Any]
    ) -> str:

        trace_id = str(uuid.uuid4())[:8]

        record = {
            "trace_id": trace_id,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            **trace_record
        }

        with open(
            settings.traces_path,
            "a",
            encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

        return trace_id
