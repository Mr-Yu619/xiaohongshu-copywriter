import logging

from zhipuai import ZhipuAI

from config import Config

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """智谱 Embedding 封装"""

    def __init__(self):
        self.client = ZhipuAI(api_key=Config.ZHIPUAI_API_KEY)
        self.model = Config.EMBEDDING_MODEL
        self.dim = Config.EMBEDDING_DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量向量化"""
        if not texts:
            return []
        # zhipuai embedding API 单次最多 2048 条
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def embed_single(self, text: str) -> list[float]:
        """单条向量化"""
        return self.embed([text])[0]
