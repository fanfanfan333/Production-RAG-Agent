"""
Qdrant client singleton.

Exposes a single QdrantClient instance shared across the application.
"""

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import CollectionInfo, Distance, VectorParams

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

_qdrant_client: AsyncQdrantClient | None = None


def get_qdrant_client() -> AsyncQdrantClient:
    """Return the application-level Qdrant async client (lazy init)."""
    global _qdrant_client
    if _qdrant_client is None:
        settings = get_settings()
        api_key = settings.QDRANT_API_KEY
        _qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=api_key if api_key and api_key.strip() else None,
            timeout=10,
        )
        logger.info("Qdrant client created — url=%s", settings.qdrant_url)
    return _qdrant_client


async def close_qdrant_client() -> None:
    """Gracefully close the Qdrant client on shutdown."""
    global _qdrant_client
    if _qdrant_client is not None:
        await _qdrant_client.close()
        logger.info("Qdrant client closed")
        _qdrant_client = None


def rag_vector_configuration_error(info: CollectionInfo, expected_dimension: int) -> str | None:
    """Check the unnamed cosine vector layout used by RAG search and ingestion."""
    vectors = info.config.params.vectors
    if not isinstance(vectors, VectorParams):
        actual = "缺少单个未命名的稠密向量"
    elif vectors.size != expected_dimension or vectors.distance != Distance.COSINE:
        actual = f"{vectors.size} 维 / {vectors.distance.value}"
    else:
        return None
    return (
        f"向量配置不匹配：当前为 {actual}，预期为 {expected_dimension} 维 / Cosine。"
        "请确认嵌入模型与 EMBEDDING_DIMENSION，或为新模型使用新集合后重新入库；"
        "原集合未修改。"
    )
